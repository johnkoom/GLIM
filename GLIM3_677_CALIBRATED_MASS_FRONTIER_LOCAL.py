#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-677: choose exact-head mass on calibration, then open one sealed final split."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_651_FREQUENCY_ADAPTIVE_STRUCTURAL_SHRINKAGE_LOCAL as g651
import GLIM3_674_PARALLEL_TRIADIC_AUTOREGRESSIVE_TOKEN_LOCAL as g674
import GLIM3_675_BUDGET_REALLOCATED_TRIADIC_LM_LOCAL as g675
import GLIM3_676_MASS_SPLIT_EXACT_TRIADIC_HYBRID_LOCAL as g676


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_677_CALIBRATED_MASS_FRONTIER_V1"
MASSES = (0.80, 0.90, 0.95)
CONTROLS = ("TRUE", "TOKEN", "SHUFFLE")
DEFAULT_SEED = 677_101
SCALE_UTILITY_GATE = 0.09455


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[677-SAVE] {path.resolve()}", flush=True)


def tag(mass: float, arm: str) -> str:
    return f"M{int(round(mass * 100)):02d}_{arm}"


def prepare_candidate(
    chars: list[str], frequency: np.ndarray, mass: float, seed: int,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    order = np.lexsort((np.arange(len(chars)), -frequency))
    cumulative = np.cumsum(frequency[order], dtype=np.int64) / max(int(frequency.sum()), 1)
    head_count = int(np.searchsorted(cumulative, mass) + 1)
    head_mask = np.zeros(len(chars), dtype=bool)
    head_mask[order[:head_count]] = True
    maps, map_audit = g676.tail_maps(
        chars, frequency, head_mask, seed + int(round(mass * 10_000))
    )
    supports = {
        arm: g676.hybrid_support(chars, component_map, head_mask)
        for arm, component_map in maps.items()
    }
    audit = {
        "mass": mass,
        "head_count": head_count,
        "head_train_mass_realized": float(cumulative[head_count - 1]),
        "head_ids_sha256": g647.array_sha256(np.sort(np.flatnonzero(head_mask)).astype(np.int64)),
        "branch_counts": supports["TRUE"]["counts"].tolist(),
        "map_audit": map_audit,
        "selection_uses_validation_or_losses": False,
    }
    return supports, audit


def build_models(
    vocab: int, candidates: dict[float, dict[str, dict[str, torch.Tensor]]],
    args: argparse.Namespace, device: torch.device, seed: int,
) -> dict[str, nn.Module]:
    g604.seed_all(seed + 17)
    base = g675.DenseBudgetLM(vocab, args.seq_len, args.dim, args.heads)
    target_params = sum(parameter.numel() for parameter in base.parameters())
    models: dict[str, nn.Module] = {"BASE": base}
    for mass, supports in candidates.items():
        counts = supports["TRUE"]["counts"]
        head_vocab, _, tail_other_vocab = map(int, counts.tolist())
        for arm in CONTROLS:
            g604.seed_all(seed + 29 + int(round(mass * 100)))
            models[tag(mass, arm)] = g676.MassSplitHybridLM(
                head_vocab, tail_other_vocab, args.seq_len,
                args.dim, args.heads, target_params,
            )
        for arm in ("TOKEN", "SHUFFLE"):
            g647.copy_parameters(models[tag(mass, "TRUE")], models[tag(mass, arm)])
    return {name: model.to(device) for name, model in models.items()}


def device_supports(
    candidates: dict[float, dict[str, dict[str, torch.Tensor]]], device: torch.device,
) -> dict[str, dict[str, torch.Tensor]]:
    result: dict[str, dict[str, torch.Tensor]] = {}
    for mass, supports in candidates.items():
        for arm, support in supports.items():
            result[tag(mass, arm)] = g674.to_device(support, device)
    return result


@torch.no_grad()
def step0_audit(
    models: dict[str, nn.Module], supports: dict[str, dict[str, torch.Tensor]],
    vocab: int, args: argparse.Namespace, device: torch.device, seed: int,
) -> dict[str, Any]:
    generator = torch.Generator(device=device).manual_seed(seed + 99)
    ids = torch.randint(0, vocab, (4, args.seq_len), generator=generator, device=device)
    targets = torch.randint(0, vocab, (4, args.seq_len), generator=generator, device=device)
    placeholder = supports[tag(MASSES[0], "TRUE")]
    base = models["BASE"]
    base_loss = base.token_nll(base.eval().hidden(ids, placeholder, False), targets, placeholder, False)
    expected = math.log(vocab)
    expected_error = float((base_loss - expected).abs().max())
    arm_error = 0.0
    finite = bool(torch.isfinite(base_loss).all())
    for name, model in models.items():
        if name == "BASE":
            continue
        support = supports[name]
        loss = model.token_nll(model.eval().hidden(ids, support, True), targets, support, True)
        expected_error = max(expected_error, float((loss - expected).abs().max()))
        arm_error = max(arm_error, float((loss - base_loss).abs().max()))
        finite = finite and bool(torch.isfinite(loss).all())
    if expected_error > 2.0e-6 or arm_error > 2.0e-6 or not finite:
        raise RuntimeError(f"step0 failure: {expected_error}, {arm_error}, {finite}")
    return {
        "expected_uniform_nll": expected,
        "max_expected_error": expected_error,
        "max_arm_error": arm_error,
        "finite": finite,
    }


def train_models(
    models: dict[str, nn.Module], supports: dict[str, dict[str, torch.Tensor]],
    train: np.ndarray, schedule: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> list[dict[str, Any]]:
    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    remap = np.arange(max(int(train.max()) + 1, 1), dtype=np.int64)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    rolling = {name: 0.0 for name in models}
    curve: list[dict[str, Any]] = []
    placeholder = supports[tag(MASSES[0], "TRUE")]
    started = time.time()
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, targets = g604.make_batch(train, remap, starts, args.seq_len, device)
        for name, model in models.items():
            support = placeholder if name == "BASE" else supports[name]
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                hidden = model.train().hidden(x, support, name != "BASE")
                loss = model.token_nll(hidden, targets, support, name != "BASE").mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            rolling[name] += float(loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {
                "step": step,
                "seconds": time.time() - started,
                "train_bpc": {name: value / divisor / math.log(2.0) for name, value in rolling.items()},
            }
            curve.append(row)
            summary = [f"BASE={row['train_bpc']['BASE']:.4f}"]
            summary.extend(f"M{int(m*100)}={row['train_bpc'][tag(m,'TRUE')]:.4f}" for m in MASSES)
            print(f"[677-TRAIN {step}/{len(schedule)}] " + " ".join(summary), flush=True)
            rolling = {name: 0.0 for name in models}
    return curve


@torch.no_grad()
def evaluate_names(
    models: dict[str, nn.Module], supports: dict[str, dict[str, torch.Tensor]],
    names: tuple[str, ...], val: np.ndarray, starts: np.ndarray,
    args: argparse.Namespace, device: torch.device,
) -> dict[str, np.ndarray]:
    remap = np.arange(max(int(val.max()) + 1, 1), dtype=np.int64)
    placeholder = supports[tag(MASSES[0], "TRUE")]
    parts = {name: [] for name in names}
    for left in range(0, len(starts), args.eval_batch_size):
        x, targets = g604.make_batch(
            val, remap, starts[left:left + args.eval_batch_size], args.seq_len, device
        )
        for name in names:
            model = models[name]
            support = placeholder if name == "BASE" else supports[name]
            hidden = model.eval().hidden(x, support, name != "BASE")
            loss = model.token_nll(hidden, targets, support, name != "BASE") / math.log(2.0)
            parts[name].append(loss.mean(dim=1).cpu().numpy())
    return {name: np.concatenate(value) for name, value in parts.items()}


def comparisons(
    windows: dict[str, np.ndarray], mass: float, seed: int,
) -> dict[str, Any]:
    true = windows[tag(mass, "TRUE")]
    return {
        "BASE_minus_TRUE": g647.bootstrap(windows["BASE"] - true, seed + 1),
        "TOKEN_minus_TRUE": g647.bootstrap(windows[tag(mass, "TOKEN")] - true, seed + 2),
        "SHUFFLE_minus_TRUE": g647.bootstrap(windows[tag(mass, "SHUFFLE")] - true, seed + 3),
    }


def ownership_eligible(result: dict[str, Any]) -> bool:
    return (
        result["BASE_minus_TRUE"]["mean"] > 0.0
        and result["BASE_minus_TRUE"]["ci95"][0] > 0.0
        and result["TOKEN_minus_TRUE"]["mean"] >= 0.015
        and result["TOKEN_minus_TRUE"]["ci95"][0] > 0.0
        and result["SHUFFLE_minus_TRUE"]["mean"] >= 0.015
        and result["SHUFFLE_minus_TRUE"]["ci95"][0] > 0.0
    )


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-677")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[:min(args.train_chars, len(train_all))]
    frequency = np.bincount(train, minlength=len(chars))
    candidates: dict[float, dict[str, dict[str, torch.Tensor]]] = {}
    candidate_audit: dict[str, Any] = {}
    for mass in MASSES:
        candidates[mass], candidate_audit[str(mass)] = prepare_candidate(chars, frequency, mass, seed)
    supports = device_supports(candidates, device)
    models = build_models(len(chars), candidates, args, device, seed)
    counts = {name: sum(parameter.numel() for parameter in model.parameters()) for name, model in models.items()}
    if len(set(counts.values())) != 1:
        raise RuntimeError(f"parameter budget mismatch: {counts}")
    identity_errors: dict[str, float] = {}
    for mass in MASSES:
        reference = dict(models[tag(mass, "TRUE")].named_parameters())
        identity_errors[str(mass)] = max(
            float((reference[key] - value).abs().max())
            for arm in ("TOKEN", "SHUFFLE")
            for key, value in models[tag(mass, arm)].named_parameters()
        )
    if any(value != 0.0 for value in identity_errors.values()):
        raise RuntimeError(f"candidate identity failure: {identity_errors}")
    step0 = step0_audit(models, supports, len(chars), args, device, seed)
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve = train_models(models, supports, train, schedule, args, device)
    rng = np.random.default_rng(seed + 33)
    population = np.arange(0, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64)
    chosen_positions = rng.choice(
        population, size=args.cal_windows + args.final_windows, replace=False
    )
    cal_starts = np.sort(chosen_positions[:args.cal_windows])
    final_starts = np.sort(chosen_positions[args.cal_windows:])
    overlap = int(np.intersect1d(cal_starts, final_starts).size)
    if overlap:
        raise RuntimeError("cal/final overlap")
    all_names = ("BASE",) + tuple(tag(mass, arm) for mass in MASSES for arm in CONTROLS)
    cal_windows = evaluate_names(models, supports, all_names, val, cal_starts, args, device)
    cal_result: dict[str, Any] = {}
    eligible: list[float] = []
    for index, mass in enumerate(MASSES):
        result = comparisons(cal_windows, mass, seed + 100 * index)
        is_eligible = ownership_eligible(result)
        cal_result[str(mass)] = {
            "bpc": {
                "BASE": float(cal_windows["BASE"].mean()),
                **{arm: float(cal_windows[tag(mass, arm)].mean()) for arm in CONTROLS},
            },
            "comparisons": result,
            "eligible": is_eligible,
        }
        if is_eligible:
            eligible.append(mass)
    selected_mass = min(
        eligible,
        key=lambda mass: (float(cal_windows[tag(mass, "TRUE")].mean()), mass),
        default=None,
    )
    final_result = None
    final_gates = None
    if selected_mass is not None:
        final_names = ("BASE",) + tuple(tag(selected_mass, arm) for arm in CONTROLS)
        final_windows = evaluate_names(
            models, supports, final_names, val, final_starts, args, device
        )
        final_comparisons = comparisons(final_windows, selected_mass, seed + 900)
        final_result = {
            "selected_mass": selected_mass,
            "bpc": {
                "BASE": float(final_windows["BASE"].mean()),
                **{arm: float(final_windows[tag(selected_mass, arm)].mean()) for arm in CONTROLS},
            },
            "comparisons": final_comparisons,
        }
        final_gates = {
            "utility_ge_009455_ci_positive": (
                final_comparisons["BASE_minus_TRUE"]["mean"] >= SCALE_UTILITY_GATE
                and final_comparisons["BASE_minus_TRUE"]["ci95"][0] > 0.0
            ),
            "token_ownership_ge_0015_ci_positive": (
                final_comparisons["TOKEN_minus_TRUE"]["mean"] >= 0.015
                and final_comparisons["TOKEN_minus_TRUE"]["ci95"][0] > 0.0
            ),
            "shuffle_ownership_ge_0015_ci_positive": (
                final_comparisons["SHUFFLE_minus_TRUE"]["mean"] >= 0.015
                and final_comparisons["SHUFFLE_minus_TRUE"]["ci95"][0] > 0.0
            ),
        }
    passed = final_gates is not None and all(final_gates.values())
    verdict = "CALIBRATED_MASS_FRONTIER_4X_PASS" if passed else "CALIBRATED_MASS_FRONTIER_FAIL"
    finite = all(
        bool(torch.isfinite(parameter.detach()).all().cpu())
        for model in models.values() for parameter in model.parameters()
    ) and all(np.isfinite(value).all() for value in cal_windows.values())
    if not finite:
        raise RuntimeError("finite audit failure")
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": seed,
            "smoke": bool(args.smoke),
            "candidate_masses": list(MASSES),
            "scale_utility_gate": SCALE_UTILITY_GATE,
            "train_chars_pool": int(len(train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "observed_train_tokens": int(args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "base_layers": g675.BASE_LAYERS,
            "hybrid_layers": g676.HYBRID_LAYERS,
            "heads": args.heads,
            "learning_rate": args.lr,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g651.sha256(Path(__file__)),
            "dependency_676": g651.sha256(Path(g676.__file__)),
            "cache": g651.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "cal_starts": g647.array_sha256(cal_starts),
            "final_starts": g647.array_sha256(final_starts),
        },
        "candidate_audit": candidate_audit,
        "budget_audit": {
            "all_parameter_counts": counts,
            "candidate_identity_errors": identity_errors,
            "padding_parameters": {
                str(mass): int(models[tag(mass, "TRUE")].budget_padding.numel())
                for mass in MASSES
            },
            "adapter_widths": {
                str(mass): int(models[tag(mass, "TRUE")].adapter_up.out_features)
                for mass in MASSES
            },
            "step0": step0,
            "finite": finite,
        },
        "split_audit": {
            "cal_windows": int(len(cal_starts)),
            "final_windows": int(len(final_starts)),
            "overlap": overlap,
            "final_evaluated_after_selection": selected_mass is not None,
            "selection_uses_final": False,
        },
        "training_curve": curve,
        "calibration": cal_result,
        "selected_mass": selected_mass,
        "final": final_result,
        "final_gates": final_gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "One-seed 40M calibrated mass-frontier scout with disjoint validation calibration/final "
            "windows; selected mass requires fixed-seed replication before promotion."
        ),
    }
    save_once(args.output, report)
    if final_result is None:
        print(f"[677-FINAL] {verdict} no eligible mass", flush=True)
    else:
        cmp = final_result["comparisons"]
        print(
            f"[677-FINAL] {verdict} mass={selected_mass:.2f} "
            f"utility={cmp['BASE_minus_TRUE']['mean']:+.5f} "
            f"token={cmp['TOKEN_minus_TRUE']['mean']:+.5f} "
            f"shuffle={cmp['SHUFFLE_minus_TRUE']['mean']:+.5f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_677_CMF_LOCAL.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-chars", type=int, default=40_000_000)
    parser.add_argument("--steps", type=int, default=1_200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--cal-windows", type=int, default=128)
    parser.add_argument("--final-windows", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.train_chars = min(args.train_chars, 100_000)
        args.steps = min(args.steps, 3)
        args.batch_size = min(args.batch_size, 4)
        args.eval_batch_size = min(args.eval_batch_size, 4)
        args.cal_windows = min(args.cal_windows, 8)
        args.final_windows = min(args.final_windows, 8)
        args.log_every = 1
    run(args)


if __name__ == "__main__":
    main()
