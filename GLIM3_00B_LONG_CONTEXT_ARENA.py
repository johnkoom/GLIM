#!/usr/bin/env python3
"""GLIM3_00B: long-context arena for locally discovered binary dynamics.

Experiment card
---------------
Question: Does a compact GLIM binary state preserve *and use* 128-step history
          for next-frame prediction in one causal path?
Invariant: Same 58-bit encoder, corpus, 290 readout features, ridge probe,
           row budgets, and seed protocol for every candidate.
Branch: Fixed binary temporal tape and counter/XOR hybrids selected by 00A.
Control: Current-frame only, memory-row temporal ablation, and two vocabulary-row
         permutations that preserve code size/statistics while breaking GLIM geometry.
Metrics: Held-out next-bit gain, top-vocabulary gain, temporal-ablation drop,
         lag-128 recovery, state bits, and operation count.
Gate: One candidate must pass two untouched-window replicates and beat both
      matched-code controls by the registered margin.
Claim boundary: A pass only authorizes one Colab language-training run. It does
                not prove sentence quality, gradient stability, packed execution,
                RWKV superiority, or bit-native learning.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import GLIM3_00_LOCAL_BINARY_DYNAMICS_SEARCH as core


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_00b_long_context_arena_results.json"
LONG_LAGS = (1, 4, 16, 64, 128)
SEQUENCE_LENGTH = 256
TRAIN_BATCH = 80
VAL_BATCH = 40
TRAIN_ROWS = 8192
VAL_ROWS = 4096
CONTROL_SEEDS = (31001, 31002)
HOLDOUT_REPLICATES = 2


def candidate(
    name: str,
    banks: tuple[str, str, str, str],
    shifts: tuple[int, int, int, int],
    *,
    sources: tuple[str, str, str, str] = ("content", "edge", "bound", "content"),
    rotations: tuple[int, int, int, int] = (0, 0, 1, 0),
    delta_mode: str = "slot_level",
    write: tuple[int, int, int, int] = (1, 1, 1, 3),
    counter_max: int = 15,
    read_modes: tuple[str, str, str, str] = ("raw",) * 4,
) -> tuple[str, core.Candidate]:
    return (
        name,
        core.Candidate(
            banks,
            sources,
            shifts,
            rotations,
            delta_mode,
            write[0],
            write[1],
            write[2],
            write[3],
            counter_max,
            read_modes,
        ),
    )


def arena_candidates() -> list[tuple[str, core.Candidate]]:
    delay = ("delay",) * 4
    return [
        candidate("tape_1_4_16_64", delay, (0, 2, 4, 6)),
        candidate("tape_1_4_16_128", delay, (0, 2, 4, 7)),
        candidate("tape_1_4_64_128", delay, (0, 2, 6, 7)),
        candidate("tape_1_16_64_128", delay, (0, 4, 6, 7)),
        candidate("tape_4_16_64_128", delay, (2, 4, 6, 7)),
        candidate("counter_tape_16_64_128", ("counter", "delay", "delay", "delay"), (2, 4, 6, 7)),
        candidate("counter_counter_tape_64_128", ("counter", "counter", "delay", "delay"), (2, 4, 6, 7)),
        candidate("ab_counter_tape_64_128", ("ab", "counter", "delay", "delay"), (2, 4, 6, 7)),
        candidate("counter_counter_xor_tape_128", ("counter", "counter", "xor", "delay"), (2, 4, 6, 7)),
        candidate(
            "counter_counter_xor_tape_128_read",
            ("counter", "counter", "xor", "delay"),
            (2, 4, 6, 7),
            read_modes=("raw", "bind", "match", "raw"),
        ),
        candidate(
            "short_context_control",
            ("counter", "last", "xor", "delay"),
            (2, 4, 6, 2),
            write=(1, 1, 2, 3),
            counter_max=7,
        ),
    ]


def make_rows(
    features: torch.Tensor,
    frames: torch.Tensor,
    ids: torch.Tensor,
    maximum: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    start = max(LONG_LAGS)
    end = frames.size(1) - 1
    x = features[:, start:end].flatten(0, 1)
    targets = [frames[:, start + 1 : end + 1].float()]
    targets.extend(frames[:, start - lag : end - lag].float() for lag in LONG_LAGS)
    y = torch.cat(targets, dim=-1).flatten(0, 1)
    next_ids = ids[:, start + 1 : end + 1].flatten()
    return core._limit_rows(x, y, next_ids, maximum, seed)


def fit_ridge(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    ridge: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = train_x.mean(dim=0, keepdim=True)
    scale = train_x.std(dim=0, keepdim=True).clamp_min(0.05)
    standardized = (train_x - mean) / scale
    standardized = torch.cat(
        (standardized, torch.ones_like(standardized[:, :1])), dim=-1
    ).float()
    gram = standardized.transpose(0, 1) @ standardized / standardized.size(0)
    rhs = standardized.transpose(0, 1) @ train_y.float() / standardized.size(0)
    identity = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
    identity[-1, -1] = 0
    weights = torch.linalg.solve(gram + ridge * identity, rhs)
    return mean, scale, weights


def predict(
    x: torch.Tensor,
    model: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    mean, scale, weights = model
    standardized = (x - mean) / scale
    standardized = torch.cat(
        (standardized, torch.ones_like(standardized[:, :1])), dim=-1
    ).float()
    return standardized @ weights


def top_vocab_accuracy(
    prediction: torch.Tensor,
    ids: torch.Tensor,
    top_map: torch.Tensor,
    top_frames: torch.Tensor,
) -> float:
    targets = top_map[ids]
    valid = targets.ge(0)
    if not valid.any():
        return 0.0
    logits = prediction[valid, : core.FRAME_BITS] @ top_frames.transpose(0, 1).float()
    return float(logits.argmax(dim=-1).eq(targets[valid]).float().mean().item())


@torch.inference_mode()
def evaluate_features(
    train_features: torch.Tensor,
    val_features: torch.Tensor,
    train_frames: torch.Tensor,
    val_frames: torch.Tensor,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    top_map: torch.Tensor,
    top_frames: torch.Tensor,
    seed: int,
) -> dict[str, float]:
    train_x, train_y, _ = make_rows(
        train_features, train_frames, train_ids, TRAIN_ROWS, seed + 1
    )
    val_x, val_y, val_next_ids = make_rows(
        val_features, val_frames, val_ids, VAL_ROWS, seed + 2
    )
    model = fit_ridge(train_x, train_y)
    prediction = predict(val_x, model)
    next_bit = core._balanced_bit_accuracy(
        prediction[:, : core.FRAME_BITS], val_y[:, : core.FRAME_BITS]
    )
    lag_scores = {}
    for index, lag in enumerate(LONG_LAGS, start=1):
        low = index * core.FRAME_BITS
        high = low + core.FRAME_BITS
        lag_scores[f"lag{lag}_balanced_bit_accuracy"] = core._balanced_bit_accuracy(
            prediction[:, low:high], val_y[:, low:high]
        )
    top1 = top_vocab_accuracy(prediction, val_next_ids, top_map, top_frames)

    generator = torch.Generator(device=val_x.device)
    generator.manual_seed(seed + 3)
    order = torch.randperm(val_x.size(0), generator=generator, device=val_x.device)
    ablated_x = val_x.clone()
    if ablated_x.size(1) > core.FRAME_BITS:
        ablated_x[:, core.FRAME_BITS :] = ablated_x[order, core.FRAME_BITS :]
    ablated_prediction = predict(ablated_x, model)
    ablated_bit = core._balanced_bit_accuracy(
        ablated_prediction[:, : core.FRAME_BITS], val_y[:, : core.FRAME_BITS]
    )
    ablated_top1 = top_vocab_accuracy(
        ablated_prediction, val_next_ids, top_map, top_frames
    )
    return {
        "next_balanced_bit_accuracy": next_bit,
        "next_top_vocab_accuracy": top1,
        "temporal_ablation_bit_drop": next_bit - ablated_bit,
        "temporal_ablation_vocab_drop": top1 - ablated_top1,
        **lag_scores,
        "lag_mean_balanced_bit_accuracy": float(np.mean(list(lag_scores.values()))),
    }


@torch.inference_mode()
def evaluate_candidate(
    item: core.Candidate | None,
    train_frames: torch.Tensor,
    val_frames: torch.Tensor,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    top_map: torch.Tensor,
    top_frames: torch.Tensor,
    seed: int,
) -> dict[str, float]:
    if item is None:
        train_features = train_frames.float()
        val_features = val_frames.float()
    else:
        train_features = core.simulate(item, train_frames, retain_all=True)
        val_features = core.simulate(item, val_frames, retain_all=True)
    return evaluate_features(
        train_features,
        val_features,
        train_frames,
        val_frames,
        train_ids,
        val_ids,
        top_map,
        top_frames,
        seed,
    )


def add_gains(metrics: dict[str, float], baseline: dict[str, float]) -> dict[str, float]:
    result = dict(metrics)
    result["next_bit_gain"] = (
        metrics["next_balanced_bit_accuracy"]
        - baseline["next_balanced_bit_accuracy"]
    )
    result["next_top_vocab_gain"] = (
        metrics["next_top_vocab_accuracy"]
        - baseline["next_top_vocab_accuracy"]
    )
    result["arena_score"] = (
        4.0 * result["next_bit_gain"]
        + 2.0 * result["next_top_vocab_gain"]
        + 0.35 * (metrics["lag128_balanced_bit_accuracy"] - 0.5)
        + 1.5 * metrics["temporal_ablation_vocab_drop"]
    )
    result["passed_local_gate"] = bool(
        result["next_bit_gain"] >= 0.004
        and result["next_top_vocab_gain"] >= 0.015
        and metrics["temporal_ablation_vocab_drop"] >= 0.005
        and metrics["lag128_balanced_bit_accuracy"] >= 0.85
    )
    return result


def sampled_set(
    bundle: core.CorpusBundle,
    device: torch.device,
    train_seed: int,
    val_seed: int,
    split: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    train_frames, train_ids = core.sample_windows(
        bundle, TRAIN_BATCH, SEQUENCE_LENGTH, train_seed, "train", device
    )
    val_frames, val_ids = core.sample_windows(
        bundle, VAL_BATCH, SEQUENCE_LENGTH, val_seed, split, device
    )
    return train_frames, train_ids, val_frames, val_ids


def permuted_frames(
    bundle: core.CorpusBundle,
    ids: torch.Tensor,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(bundle.frame_table))
    table = bundle.frame_table[permutation]
    tensor_table = torch.from_numpy(table).to(device=device, dtype=torch.int32)
    frames = tensor_table[ids]
    top_frames = tensor_table[: len(bundle.top_frame_table)].float()
    return frames, top_frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=core.DEFAULT_CORPUS)
    parser.add_argument("--cache", type=Path, default=core.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print("[MODE] no LM training/backward/optimizer; long-context causal arena")
    core.verify_encoder()
    core.verify_integer_core(device)
    bundle = core.build_or_load_corpus(args.corpus, args.cache, core.DEFAULT_SAMPLE_CHARS)
    top_map = torch.from_numpy(bundle.top_map).to(device=device, dtype=torch.long)
    top_frames = torch.from_numpy(bundle.top_frame_table).to(
        device=device, dtype=torch.float32
    )

    train_frames, train_ids, dev_frames, dev_ids = sampled_set(
        bundle, device, core.SEED + 2100, core.SEED + 2101, "search_val"
    )
    baseline = evaluate_candidate(
        None,
        train_frames,
        dev_frames,
        train_ids,
        dev_ids,
        top_map,
        top_frames,
        core.SEED + 2200,
    )
    print(
        f"[BASELINE] bit={baseline['next_balanced_bit_accuracy']:.4f} "
        f"vocab={baseline['next_top_vocab_accuracy']:.4f}"
    )

    records = {}
    formulas = arena_candidates()
    for name, item in formulas:
        metrics = add_gains(
            evaluate_candidate(
                item,
                train_frames,
                dev_frames,
                train_ids,
                dev_ids,
                top_map,
                top_frames,
                core.SEED + 2300,
            ),
            baseline,
        )
        records[name] = {
            "config": asdict(item),
            "label": item.label(),
            "state_bits": core.candidate_state_bits(item),
            "integer_ops_per_token": core.candidate_ops_per_token(item),
            "development": metrics,
            "holdout": None,
            "matched_controls": None,
        }
        print(
            f"[DEV/{name}] score={metrics['arena_score']:+.4f} "
            f"bit+={metrics['next_bit_gain']:+.4f} vocab+={metrics['next_top_vocab_gain']:+.4f} "
            f"drop={metrics['temporal_ablation_vocab_drop']:+.4f} "
            f"lag128={metrics['lag128_balanced_bit_accuracy']:.3f} "
            f"pass={metrics['passed_local_gate']}"
        )

    ranked = sorted(
        formulas,
        key=lambda pair: records[pair[0]]["development"]["arena_score"],
        reverse=True,
    )
    development_passes = [
        pair for pair in ranked if records[pair[0]]["development"]["passed_local_gate"]
    ]
    finalists = (development_passes or ranked)[:4]

    for name, item in finalists:
        replicates = []
        for replicate in range(HOLDOUT_REPLICATES):
            hold_train, hold_train_ids, hold_val, hold_val_ids = sampled_set(
                bundle,
                device,
                core.SEED + 3000 + 10 * replicate,
                core.SEED + 3001 + 10 * replicate,
                "holdout",
            )
            hold_baseline = evaluate_candidate(
                None,
                hold_train,
                hold_val,
                hold_train_ids,
                hold_val_ids,
                top_map,
                top_frames,
                core.SEED + 3100 + replicate,
            )
            hold_metrics = add_gains(
                evaluate_candidate(
                    item,
                    hold_train,
                    hold_val,
                    hold_train_ids,
                    hold_val_ids,
                    top_map,
                    top_frames,
                    core.SEED + 3200 + replicate,
                ),
                hold_baseline,
            )
            replicates.append(hold_metrics)
        records[name]["holdout"] = replicates
        print(
            f"[HOLDOUT/{name}] bit-min={min(x['next_bit_gain'] for x in replicates):+.4f} "
            f"vocab-min={min(x['next_top_vocab_gain'] for x in replicates):+.4f} "
            f"drop-min={min(x['temporal_ablation_vocab_drop'] for x in replicates):+.4f} "
            f"lag128-min={min(x['lag128_balanced_bit_accuracy'] for x in replicates):.3f}"
        )

    selected_name, selected = finalists[0]
    controls = []
    for control_seed in CONTROL_SEEDS:
        control_train, control_top_frames = permuted_frames(
            bundle, train_ids, control_seed, device
        )
        control_dev, _ = permuted_frames(bundle, dev_ids, control_seed, device)
        control_baseline = evaluate_candidate(
            None,
            control_train,
            control_dev,
            train_ids,
            dev_ids,
            top_map,
            control_top_frames,
            control_seed + 100,
        )
        control_metrics = add_gains(
            evaluate_candidate(
                selected,
                control_train,
                control_dev,
                train_ids,
                dev_ids,
                top_map,
                control_top_frames,
                control_seed + 200,
            ),
            control_baseline,
        )
        controls.append(control_metrics)
    records[selected_name]["matched_controls"] = controls

    selected_holdout = records[selected_name]["holdout"] or []
    holdout_pass = bool(
        len(selected_holdout) == HOLDOUT_REPLICATES
        and all(item["passed_local_gate"] for item in selected_holdout)
    )
    control_ceiling = max(item["next_top_vocab_gain"] for item in controls)
    geometry_margin = (
        records[selected_name]["development"]["next_top_vocab_gain"] - control_ceiling
    )
    geometry_pass = geometry_margin >= 0.01
    if records[selected_name]["development"]["passed_local_gate"] and holdout_pass and geometry_pass:
        verdict = "LONG_CONTEXT_OPERATOR_CONFIRMED"
    elif records[selected_name]["development"]["lag128_balanced_bit_accuracy"] >= 0.85:
        verdict = "TAPE_MEMORY_ONLY_NOT_LANGUAGE_READY"
    else:
        verdict = "NO_OPERATOR_READY"

    result = {
        "experiment": "GLIM3_00B_LONG_CONTEXT_ARENA",
        "question": "Can one compact binary path both retain 128-step GLIM history and use it for next-frame prediction?",
        "claim_boundary": "Local detached-probe authorization only; no language-training or packed-execution claim.",
        "sequence_length": SEQUENCE_LENGTH,
        "long_lags": list(LONG_LAGS),
        "feature_budget": core.FRAME_BITS * (1 + core.N_BANKS),
        "baseline": baseline,
        "candidates": records,
        "selected": selected_name,
        "matched_control_vocab_gain_ceiling": control_ceiling,
        "glim_geometry_margin": geometry_margin,
        "holdout_pass": holdout_pass,
        "geometry_pass": geometry_pass,
        "verdict": verdict,
    }
    core.atomic_json_dump(args.results, result)
    print("\n" + "=" * 118)
    print("GLIM3 00B - LONG CONTEXT ARENA VERDICT")
    print("=" * 118)
    print(
        f"selected={selected_name} holdout={holdout_pass} "
        f"GLIM-control margin={geometry_margin:+.4f} geometry={geometry_pass}"
    )
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {args.results}")


if __name__ == "__main__":
    main()
