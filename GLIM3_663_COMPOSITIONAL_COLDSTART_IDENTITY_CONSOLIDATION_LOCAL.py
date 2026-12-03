#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-663: GLIM cold start followed by shared exact-ID causal memory."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_648_SAFE_OOV_COMPOSITION_CALIBRATOR_LOCAL as g648
import GLIM3_658_COUNTERFACTUAL_OOV_CONFLICT_ROUTER_LOCAL as g658
import GLIM3_660_PARTIAL_KEY_SUCCESSOR_LOGIT_LEDGER_LOCAL as g660
import GLIM3_661_HIERARCHICAL_CONTEXTUAL_PARTIAL_KEY_LEDGER_LOCAL as g661


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_663_COMPOSITIONAL_COLDSTART_IDENTITY_CONSOLIDATION_V1"
DEFAULT_SEED = 648_101


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[663-SAVE] {path.resolve()}", flush=True)


def exact_key(
    raw_ids: np.ndarray, context_ids: np.ndarray, position: int, order: int
) -> tuple[int, int, bytes]:
    return (
        int(order), int(raw_ids[position]),
        g661.context_bytes(context_ids, position, order),
    )


def build_exact_ledger(
    raw_ids: np.ndarray, context_ids: np.ndarray, positions: np.ndarray,
    targets: np.ndarray, active: np.ndarray | None = None,
) -> dict[tuple[int, int, bytes], tuple[dict[int, int], int]]:
    if active is None:
        active = np.ones(len(positions), dtype=bool)
    ledger: dict[tuple[int, int, bytes], tuple[dict[int, int], int]] = {}
    for occurrence in np.flatnonzero(active):
        update_after_observation(
            ledger, raw_ids, context_ids, int(positions[occurrence]), int(targets[occurrence])
        )
    return ledger


def clone_ledger(
    ledger: dict[tuple[int, int, bytes], tuple[dict[int, int], int]]
) -> dict[tuple[int, int, bytes], tuple[dict[int, int], int]]:
    return {key: (dict(counts), int(total)) for key, (counts, total) in ledger.items()}


def merge_exact_ledgers(
    ledgers: tuple[dict[tuple[int, int, bytes], tuple[dict[int, int], int]], ...]
) -> dict[tuple[int, int, bytes], tuple[dict[int, int], int]]:
    merged: dict[tuple[int, int, bytes], tuple[dict[int, int], int]] = {}
    for ledger in ledgers:
        for key, (incoming, incoming_total) in ledger.items():
            counts, total = merged.get(key, ({}, 0))
            counts = dict(counts)
            for target, count in incoming.items():
                counts[target] = counts.get(target, 0) + count
            merged[key] = (counts, int(total) + int(incoming_total))
    return merged


def update_after_observation(
    ledger: dict[tuple[int, int, bytes], tuple[dict[int, int], int]],
    raw_ids: np.ndarray, context_ids: np.ndarray, position: int, target: int,
) -> None:
    for order in range(g661.MAX_ORDER + 1):
        key = exact_key(raw_ids, context_ids, position, order)
        counts, total = ledger.get(key, ({}, 0))
        counts = dict(counts)
        counts[int(target)] = counts.get(int(target), 0) + 1
        ledger[key] = (counts, int(total) + 1)


def query_before_observation(
    ledger: dict[tuple[int, int, bytes], tuple[dict[int, int], int]],
    raw_ids: np.ndarray, context_ids: np.ndarray, position: int, target: int,
    background: np.ndarray, beta: float, minimum_count: int,
) -> tuple[float, int]:
    for order in range(g661.MAX_ORDER, -1, -1):
        candidate = ledger.get(exact_key(raw_ids, context_ids, position, order))
        if candidate is None or candidate[1] < int(minimum_count):
            continue
        counts, total = candidate
        probability = (
            counts.get(int(target), 0) + float(beta) * background[int(target)]
        ) / (float(total) + float(beta))
        return float(probability), order
    return float(background[int(target)]), -1


def causal_exact_probabilities(
    initial_ledger: dict[tuple[int, int, bytes], tuple[dict[int, int], int]],
    raw_ids: np.ndarray, context_ids: np.ndarray, positions: np.ndarray,
    targets: np.ndarray, background: np.ndarray, beta: float, minimum_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    ledger = clone_ledger(initial_ledger)
    probabilities = np.empty(len(positions), dtype=np.float64)
    matched_orders = np.full(len(positions), -1, dtype=np.int8)
    prior_exposures = np.empty(len(positions), dtype=np.int64)
    exposures: dict[int, int] = {}
    chronological = np.argsort(positions, kind="mergesort")
    initial_entries = len(ledger)
    for occurrence in chronological:
        position = int(positions[occurrence])
        token_id = int(raw_ids[position])
        target = int(targets[occurrence])
        prior_exposures[occurrence] = exposures.get(token_id, 0)
        probability, order = query_before_observation(
            ledger, raw_ids, context_ids, position, target,
            background, beta, minimum_count,
        )
        probabilities[occurrence] = probability
        matched_orders[occurrence] = order
        update_after_observation(ledger, raw_ids, context_ids, position, target)
        exposures[token_id] = exposures.get(token_id, 0) + 1
    if not np.isfinite(probabilities).all() or np.any(probabilities <= 0.0):
        raise RuntimeError("invalid exact-memory probabilities")
    return probabilities, matched_orders, prior_exposures, {
        "initial_entries": int(initial_entries),
        "final_entries": int(len(ledger)),
        "new_entries": int(len(ledger) - initial_entries),
    }


def gated_mixed_losses(
    body_losses: np.ndarray, memory_probability: np.ndarray,
    matched: np.ndarray, mix: float,
) -> np.ndarray:
    body_probability = np.exp2(-body_losses.astype(np.float64))
    effective_mix = np.where(matched, float(mix), 0.0)
    probability = (1.0 - effective_mix) * body_probability + effective_mix * memory_probability
    return -np.log2(np.clip(probability, 1.0e-30, None))


def tune_shared_handoff(
    ledger: dict[tuple[int, int, bytes], tuple[dict[int, int], int]],
    raw_ids: np.ndarray, context_ids: np.ndarray, positions: np.ndarray,
    targets: np.ndarray, background: np.ndarray,
    body_losses: dict[str, np.ndarray],
) -> tuple[int, float, float, dict[str, Any]]:
    candidates: list[tuple[float, int, float, float, float]] = []
    for minimum_count in g661.MIN_COUNTS:
        for beta in g660.BETAS:
            memory_probability, orders, _, _ = causal_exact_probabilities(
                ledger, raw_ids, context_ids, positions, targets,
                background, float(beta), int(minimum_count),
            )
            matched = orders >= 0
            for mix in g660.MIXES:
                arm_means = [
                    float(gated_mixed_losses(losses, memory_probability, matched, float(mix)).mean())
                    for losses in body_losses.values()
                ]
                candidates.append(
                    (float(np.mean(arm_means)), int(minimum_count), float(beta),
                     float(mix), float(matched.mean()))
                )
    candidates.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    loss, minimum, beta, mix, matched_rate = candidates[0]
    return minimum, beta, mix, {
        "selected_minimum_count": minimum,
        "selected_beta": beta,
        "selected_mix": mix,
        "selected_mean_arm_bpc": loss,
        "mean_body_bpc": float(np.mean([value.mean() for value in body_losses.values()])),
        "matched_rate": matched_rate,
        "candidate_count": int(len(candidates)),
        "selection_objective": "mean_of_TRUE_TOKEN_SHUFFLE_bpc",
    }


def stratum_metrics(
    mask: np.ndarray, combined: dict[str, np.ndarray], body: dict[str, np.ndarray]
) -> dict[str, Any]:
    if not mask.any():
        return {"tokens": 0}
    return {
        "tokens": int(mask.sum()),
        "body_bpc": {name: float(values[mask].mean()) for name, values in body.items()},
        "combined_bpc": {name: float(values[mask].mean()) for name, values in combined.items()},
        "true_advantage": {
            control: float((combined[control][mask] - combined["TRUE"][mask]).mean())
            for control in ("TOKEN", "SHUFFLE")
        },
    }


def evaluate_group(
    grids: dict[str, np.ndarray], selected: dict[str, int],
    ledger: dict[tuple[int, int, bytes], tuple[dict[int, int], int]],
    raw_ids: np.ndarray, context_ids: np.ndarray, positions: np.ndarray,
    targets: np.ndarray, background: np.ndarray,
    minimum_count: int, beta: float, mix: float, seed: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    memory_probability, orders, exposures, growth = causal_exact_probabilities(
        ledger, raw_ids, context_ids, positions, targets,
        background, beta, minimum_count,
    )
    matched = orders >= 0
    body = {name: grids[name][selected[name]].astype(np.float64) for name in g648.ARMS}
    combined = {
        name: gated_mixed_losses(losses, memory_probability, matched, mix)
        for name, losses in body.items()
    }
    gains = {name: body[name] - combined[name] for name in g648.ARMS}
    advantages = {
        control: combined[control] - combined["TRUE"] for control in ("TOKEN", "SHUFFLE")
    }
    result: dict[str, Any] = {
        "shared_memory": {
            "minimum_count": int(minimum_count),
            "beta": float(beta),
            "mix": float(mix),
            "matched_rate": float(matched.mean()),
            "matched_order_histogram": {
                "unmatched": int((orders < 0).sum()),
                **{str(order): int((orders == order).sum()) for order in range(g661.MAX_ORDER + 1)},
            },
            "ledger_growth": growth,
            "memory_only_bpc": float((-np.log2(memory_probability)).mean()),
            "identical_probability_sha256": g647.array_sha256(memory_probability),
        },
        "arms": {},
        "true_advantage": {},
        "exposure_strata": {},
    }
    for index, name in enumerate(g648.ARMS):
        result["arms"][name] = {
            "body_alpha": float(g648.ALPHAS[selected[name]]),
            "body_bpc": float(body[name].mean()),
            "combined_bpc": float(combined[name].mean()),
            "gain": g647.bootstrap(gains[name], seed + 10 + index),
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        result["true_advantage"][f"TRUE_vs_{control}"] = g647.bootstrap(
            advantages[control], seed + 20 + index
        )
    result["exposure_strata"] = {
        "0": stratum_metrics(exposures == 0, combined, body),
        "1_to_3": stratum_metrics((exposures >= 1) & (exposures <= 3), combined, body),
        "4_plus": stratum_metrics(exposures >= 4, combined, body),
    }
    true_gain = result["arms"]["TRUE"]["gain"]
    token = result["true_advantage"]["TRUE_vs_TOKEN"]
    shuffle = result["true_advantage"]["TRUE_vs_SHUFFLE"]
    gates = {
        "true_gain_ge_050_ci_positive": true_gain["mean"] >= 0.50 and true_gain["ci95"][0] > 0.0,
        "true_beats_token_ge_003_ci_positive": token["mean"] >= 0.03 and token["ci95"][0] > 0.0,
        "true_beats_shuffle_ge_003_ci_positive": shuffle["mean"] >= 0.03 and shuffle["ci95"][0] > 0.0,
    }
    return result, gates


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-663")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    split_train = train_all[: min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, generic_ids, k_ids, holdout_audit = g604.select_holdouts(chars, split_train, val)
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    context_ids = remap[val]
    holdout_mask = np.zeros(vocab, dtype=bool)
    holdout_mask[holdout] = True
    split_frequency = np.bincount(split_train, minlength=vocab)
    generic_cal, generic_test, generic_split = g648.split_character_ids(generic_ids, split_frequency)
    k_cal, k_test, k_split = g648.split_character_ids(k_ids, split_frequency)
    generic_train_ids, generic_tune_ids, generic_memory_split = g658.split_router_characters(
        generic_cal, split_frequency
    )
    k_train_ids, k_tune_ids, k_memory_split = g658.split_router_characters(
        k_cal, split_frequency
    )
    positions = {
        "generic_cal": g648.positions_for(val, generic_cal, holdout_mask, args, seed + 31, args.cal_samples),
        "k_cal": g648.positions_for(val, k_cal, holdout_mask, args, seed + 32, args.cal_samples),
        "generic_test": g648.positions_for(val, generic_test, holdout_mask, args, seed + 33, args.test_samples),
        "k_test": g648.positions_for(val, k_test, holdout_mask, args, seed + 34, args.test_samples),
    }
    memory_sets = {
        "generic_cal": (generic_train_ids, generic_tune_ids),
        "k_cal": (k_train_ids, k_tune_ids),
    }
    masks: dict[str, dict[str, np.ndarray]] = {}
    for group, (train_ids, tune_ids) in memory_sets.items():
        current = val[positions[group]]
        train_mask = np.isin(current, train_ids)
        tune_mask = np.isin(current, tune_ids)
        if np.any(train_mask & tune_mask) or not np.all(train_mask | tune_mask):
            raise RuntimeError(f"exact memory split failure: {group}")
        masks[group] = {"train": train_mask, "tune": tune_mask}

    frequency = np.bincount(train, minlength=vocab)
    tables, table_audit = g647.make_code_tables(chars, frequency, seed)
    models = g647.build_models(chars, tables, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    identity = g647.all_unk_identity(models, unk_id, args.seq_len, device)
    endpoint = g648.endpoint_audit(models, val, remap, int(positions["generic_test"][0]), args.seq_len, device)
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    reference = json.loads(args.reference_648.read_text(encoding="utf-8"))
    reference_match = {
        "cache": reference["hashes"]["cache"] == g648.sha256(args.cache),
        "schedule": reference["hashes"]["train_schedule"] == g647.array_sha256(schedule),
        "positions": all(
            reference["hashes"]["positions"][name] == g647.array_sha256(value)
            for name, value in positions.items()
        ),
        "true_table": reference["table_audit"]["true_sha256"] == table_audit["true_sha256"],
        "token_table": reference["table_audit"]["token_sha256"] == table_audit["token_sha256"],
        "shuffle_table": reference["table_audit"]["shuffle_sha256"] == table_audit["shuffle_sha256"],
    }
    if not args.smoke and not all(reference_match.values()):
        raise RuntimeError(f"648 matched-contract failure: {reference_match}")
    if len(set(counts.values())) != 1 or parameter_error != 0.0 or identity["all_unk_step0_max_error"] != 0.0:
        raise RuntimeError("identity/capacity failure")
    curve = g647.train_models(models, train, remap, schedule, args, device)
    calibration_grids = {
        group: {
            name: g648.alpha_loss_grid(model, val, remap, positions[group], args, device)
            for name, model in models.items()
        }
        for group in ("generic_cal", "k_cal")
    }
    combined_cal = {
        name: np.concatenate(
            (calibration_grids["generic_cal"][name], calibration_grids["k_cal"][name]), axis=1
        )
        for name in g648.ARMS
    }
    selected, calibration = g648.calibrate(combined_cal)

    train_positions = np.concatenate(tuple(
        positions[group][masks[group]["train"]] for group in ("generic_cal", "k_cal")
    ))
    tune_positions = np.concatenate(tuple(
        positions[group][masks[group]["tune"]] for group in ("generic_cal", "k_cal")
    ))
    train_ledger = build_exact_ledger(
        val, context_ids, train_positions, val[train_positions + 1]
    )
    train_background = g660.background_distribution(val[train_positions + 1], vocab)
    tune_body_losses = {
        name: np.concatenate(tuple(
            calibration_grids[group][name][selected[name], masks[group]["tune"]]
            for group in ("generic_cal", "k_cal")
        ))
        for name in g648.ARMS
    }
    minimum_count, beta, mix, tuning = tune_shared_handoff(
        train_ledger, val, context_ids, tune_positions, val[tune_positions + 1],
        train_background, tune_body_losses,
    )
    all_cal_positions = np.concatenate(
        (positions["generic_cal"], positions["k_cal"])
    )
    final_ledger = build_exact_ledger(
        val, context_ids, all_cal_positions, val[all_cal_positions + 1]
    )
    background = g660.background_distribution(val[all_cal_positions + 1], vocab)

    test_grids = {
        group: {
            name: g648.alpha_loss_grid(model, val, remap, positions[group], args, device)
            for name, model in models.items()
        }
        for group in ("generic_test", "k_test")
    }
    metrics: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    for index, group in enumerate(("generic_test", "k_test")):
        metrics[group], gates[group] = evaluate_group(
            test_grids[group], selected, final_ledger, val, context_ids,
            positions[group], val[positions[group] + 1], background,
            minimum_count, beta, mix, seed + 100 * index,
        )
    passed = all(all(group.values()) for group in gates.values())
    verdict = "COLDSTART_IDENTITY_CONSOLIDATION_1X_PASS" if passed else "COLDSTART_IDENTITY_CONSOLIDATION_FAIL"
    finite = all(
        np.isfinite(values).all()
        for group in test_grids.values() for values in group.values()
    ) and all(
        bool(torch.isfinite(parameter.detach()).all().cpu())
        for model in models.values() for parameter in model.parameters()
    )
    if not finite:
        raise RuntimeError("finite audit failure")
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": seed,
            "smoke": bool(args.smoke),
            "train_chars_pool": int(len(train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "observed_train_tokens": int(args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "learning_rate": args.lr,
            "cold_start": "GLIM3_648_disjoint_character_global_alpha",
            "consolidation_key": "raw_token_id_plus_remapped_context_suffix",
            "shared_memory_across_arms": True,
            "prediction_before_target_update": True,
            "memory_mix_zero_when_unmatched": True,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g648.sha256(Path(__file__)),
            "dependency_647": g648.sha256(Path(g647.__file__)),
            "dependency_648": g648.sha256(Path(g648.__file__)),
            "cache": g648.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "positions": {name: g647.array_sha256(value) for name, value in positions.items()},
            "reference_648": g648.sha256(args.reference_648),
        },
        "reference_648_matched_contract": reference_match,
        "holdout_audit": holdout_audit,
        "character_split_audit": {
            "generic": generic_split,
            "k_stroke": k_split,
            "memory_generic": generic_memory_split,
            "memory_k_stroke": k_memory_split,
        },
        "table_audit": table_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "all_unk": identity,
            "endpoint": endpoint,
            "heldout_raw_ids_after_remap": int(np.count_nonzero(np.isin(remap[train], holdout))),
            "finite": finite,
        },
        "training_curve": curve,
        "global_calibration": calibration,
        "shared_handoff_tuning": tuning,
        "initial_exact_ledger_storage": {
            "entries": int(len(final_ledger)),
            "observations": int(sum(total for _, total in final_ledger.values())),
        },
        "test": metrics,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "GLIM cold-start plus shared causal exact-ID consolidation on sampled OOV-input "
            "next-known-character positions; no OOV-output or full-LM claim."
        ),
    }
    save_once(args.output, report)
    print(
        f"[663-FINAL] {verdict} generic="
        f"{metrics['generic_test']['arms']['TRUE']['gain']['mean']:+.4f} "
        f"k={metrics['k_test']['arms']['TRUE']['gain']['mean']:+.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument(
        "--reference-648", type=Path,
        default=ROOT / "GLIM3_648_SOCC_1X_SEED648101_20260823.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "GLIM3_663_COMPOSITIONAL_COLDSTART_IDENTITY_CONSOLIDATION_LOCAL.json",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--split-train-chars", type=int, default=10_000_000)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--cal-samples", type=int, default=1_024)
    parser.add_argument("--test-samples", type=int, default=2_048)
    parser.add_argument("--log-every", type=int, default=50)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
