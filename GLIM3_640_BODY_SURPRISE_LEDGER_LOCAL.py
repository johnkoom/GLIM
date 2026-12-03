#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-640 GBSL: selective body-surprise ledger over GLIM context addresses."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM_155_BCTM_PREFLIGHT_LOCAL as bctm
import GLIM3_636_GLIM120_JAMO_PARTIAL_MEMORY_OWNERSHIP_LOCAL as g636
import GLIM3_638_VDJAL_ORACLE_PREFLIGHT_LOCAL as g638


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM3_640_BODY_SURPRISE_LEDGER_LOCAL.json"
SMOKE_OUTPUT = ROOT / "GLIM3_640_BODY_SURPRISE_LEDGER_SMOKE.json"
EXPERIMENT = "GLIM3_640_GBSL_V1"
SEED = 640_136_003
TRAIN_CHARS = 1_000_000
MAX_DEPTH = 4
CAL_WINDOWS = 8
TEST_WINDOWS = 32
BATCH = 2
GROUPS = 3
ALPHA = 4.0
MIN_SUPPORT = 16
Z_THRESHOLD = 2.0
DELTA_CLIP = 2.0
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
LN2 = math.log(2.0)


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[640-SAVE] {path.resolve()}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def quotient_map(chars: list[str]) -> np.ndarray:
    result = np.full(len(chars), 2, dtype=np.int64)
    for token_id, character in enumerate(chars):
        if len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3:
            result[token_id] = 0 if (ord(character) - 0xAC00) % 28 == 0 else 1
    return result


def context_codes(projected: np.ndarray, depth: int, radix: int) -> np.ndarray:
    if projected.ndim != 2 or projected.shape[1] < depth:
        raise ValueError("invalid projected context shape")
    width = projected.shape[1] - depth + 1
    code = np.zeros((projected.shape[0], width), dtype=np.uint64)
    with np.errstate(over="raise"):
        for offset in range(depth):
            code *= np.uint64(radix)
            code += projected[:, offset : offset + width].astype(np.uint64, copy=False)
    return code


def group_mass(logits: torch.Tensor, quotient: torch.Tensor) -> torch.Tensor:
    probability = torch.softmax(logits.float(), dim=-1)
    output = torch.zeros(
        (*probability.shape[:-1], GROUPS), dtype=probability.dtype, device=probability.device
    )
    index = quotient.view(1, 1, -1).expand_as(probability)
    output.scatter_add_(-1, index, probability)
    return output


def fit_tables(
    model: torch.nn.Module,
    train: np.ndarray,
    projections: dict[str, np.ndarray],
    quotient: np.ndarray,
    max_depth: int,
    batch_size: int,
    device: torch.device,
    min_support: int,
) -> tuple[dict[str, dict[int, dict[str, np.ndarray]]], dict[str, Any]]:
    seq = bctm.base.g136.SEQ
    usable = ((len(train) - 1) // seq) * seq
    starts = np.arange(0, usable, seq, dtype=np.int64)
    q_gpu = torch.as_tensor(quotient, dtype=torch.long, device=device)
    collected: dict[str, dict[int, dict[str, list[np.ndarray]]]] = {
        name: {
            depth: {"keys": [], "obs": [], "exp": [], "var": []}
            for depth in range(1, max_depth + 1)
        }
        for name in projections
    }
    body_tokens = 0
    started = time.time()
    for left in range(0, len(starts), batch_size):
        active = starts[left : left + batch_size]
        x_np = np.stack([train[start : start + seq] for start in active]).astype(np.int64)
        y_np = np.stack([train[start + 1 : start + seq + 1] for start in active]).astype(np.int64)
        x = torch.as_tensor(x_np, dtype=torch.long, device=device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        mass = group_mass(logits, q_gpu).cpu().numpy().astype(np.float32, copy=False)
        observed = quotient[y_np]
        for name, projection in projections.items():
            projected = projection[x_np]
            radix = int(projection.max()) + 1
            for depth in range(1, max_depth + 1):
                keys = context_codes(projected, depth, radix).reshape(-1)
                obs = observed[:, depth - 1 :].reshape(-1)
                exp = mass[:, depth - 1 :, :].reshape(-1, GROUPS)
                bucket = collected[name][depth]
                bucket["keys"].append(keys)
                bucket["obs"].append(obs.astype(np.int8, copy=False))
                bucket["exp"].append(exp)
                bucket["var"].append((exp * (1.0 - exp)).astype(np.float32, copy=False))
        body_tokens += int(y_np.size)
        if left == 0 or (left // batch_size + 1) % 100 == 0:
            print(
                f"[640-FIT] windows={min(left+batch_size,len(starts))}/{len(starts)} "
                f"tokens={body_tokens:,} sec={time.time()-started:.1f}", flush=True
            )
        del x, logits, mass

    tables: dict[str, dict[int, dict[str, np.ndarray]]] = {name: {} for name in projections}
    audit: dict[str, Any] = {"body_tokens": body_tokens, "arms": {}}
    for name in projections:
        audit["arms"][name] = []
        for depth in range(1, max_depth + 1):
            raw = collected[name][depth]
            keys = np.concatenate(raw["keys"])
            obs = np.concatenate(raw["obs"]).astype(np.int64, copy=False)
            expected_rows = np.concatenate(raw["exp"])
            variance_rows = np.concatenate(raw["var"])
            unique, inverse = np.unique(keys, return_inverse=True)
            support = np.bincount(inverse, minlength=len(unique)).astype(np.int64)
            observed_count = np.bincount(
                inverse.astype(np.int64) * GROUPS + obs,
                minlength=len(unique) * GROUPS,
            ).reshape(len(unique), GROUPS).astype(np.float64)
            expected = np.stack(
                [np.bincount(inverse, weights=expected_rows[:, group], minlength=len(unique))
                 for group in range(GROUPS)], axis=1
            )
            variance = np.stack(
                [np.bincount(inverse, weights=variance_rows[:, group], minlength=len(unique))
                 for group in range(GROUPS)], axis=1
            )
            z = np.abs(observed_count - expected) / np.sqrt(np.maximum(variance, 1.0e-9))
            active = (support >= min_support) & (z.max(axis=1) >= Z_THRESHOLD)
            delta = np.log((observed_count + ALPHA) / (expected + ALPHA))
            delta = np.clip(delta, -DELTA_CLIP, DELTA_CLIP).astype(np.float32)
            delta[~active] = 0.0
            tables[name][depth] = {
                "keys": unique,
                "active": active,
                "delta": delta,
                "support": support,
            }
            audit["arms"][name].append({
                "depth": depth,
                "rows": int(len(keys)),
                "unique_keys": int(len(unique)),
                "active_keys": int(active.sum()),
                "active_support": int(support[active].sum()),
                "max_abs_delta": float(np.max(np.abs(delta))) if len(delta) else 0.0,
            })
            del keys, obs, expected_rows, variance_rows, unique, inverse
            gc.collect()
    audit["seconds"] = time.time() - started
    return tables, audit


def lookup_rows(
    token_rows: np.ndarray,
    projection: np.ndarray,
    depth_tables: dict[int, dict[str, np.ndarray]],
    max_depth: int,
) -> tuple[np.ndarray, np.ndarray]:
    rows, seq = token_rows.shape
    output = np.zeros((rows, seq, GROUPS), dtype=np.float32)
    selected_depth = np.zeros((rows, seq), dtype=np.int8)
    projected = projection[token_rows]
    radix = int(projection.max()) + 1
    for depth in range(1, max_depth + 1):
        codes = context_codes(projected, depth, radix)
        table = depth_tables[depth]
        locations = np.searchsorted(table["keys"], codes.reshape(-1))
        valid = locations < len(table["keys"])
        matched = np.zeros(len(locations), dtype=bool)
        if np.any(valid):
            index = np.flatnonzero(valid)
            matched[index] = table["keys"][locations[index]] == codes.reshape(-1)[index]
        live = matched.copy()
        if np.any(live):
            live[live] &= table["active"][locations[live]]
            values = np.zeros((len(locations), GROUPS), dtype=np.float32)
            values[live] = table["delta"][locations[live]]
            output[:, depth - 1 :, :][live.reshape(rows, -1)] = values[live]
            selected_depth[:, depth - 1 :][live.reshape(rows, -1)] = depth
    return output, selected_depth


def score(
    model: torch.nn.Module,
    sequences: np.ndarray,
    prefix: int,
    projections: dict[str, np.ndarray],
    tables: dict[str, dict[int, dict[str, np.ndarray]]],
    quotient: np.ndarray,
    max_depth: int,
    device: torch.device,
    selected_weights: dict[str, float] | None,
) -> dict[str, Any]:
    seq = bctm.base.g136.SEQ
    q_gpu = torch.as_tensor(quotient, dtype=torch.long, device=device)
    sums = {name: {weight: 0.0 for weight in WEIGHTS} for name in projections}
    window_bits: dict[str, list[float]] = {"A_body": []}
    chosen_depths: dict[str, list[np.ndarray]] = {name: [] for name in projections}
    for name in projections:
        window_bits[name] = []
    tokens = 0
    for left in range(0, len(sequences), BATCH):
        active = sequences[left : left + BATCH]
        x_np = active[:, prefix : prefix + seq].astype(np.int64)
        y_np = active[:, prefix + 1 : prefix + seq + 1].astype(np.int64)
        x = torch.as_tensor(x_np, dtype=torch.long, device=device)
        targets = torch.as_tensor(y_np, dtype=torch.long, device=device)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        body_log = torch.log_softmax(logits.float(), dim=-1)
        body_nll = -body_log.gather(-1, targets[..., None]).squeeze(-1)
        window_bits["A_body"].extend((body_nll.mean(1) / LN2).cpu().tolist())
        for name, projection in projections.items():
            delta_np, depths = lookup_rows(x_np, projection, tables[name], max_depth)
            chosen_depths[name].append(depths)
            delta = torch.as_tensor(delta_np, device=device)
            candidate_delta = delta.gather(-1, q_gpu.view(1, 1, -1).expand(*x.shape, -1))
            chosen_weight = None if selected_weights is None else float(selected_weights[name])
            for weight in WEIGHTS:
                adjusted = body_log + float(weight) * candidate_delta
                nll = torch.logsumexp(adjusted, dim=-1) - adjusted.gather(
                    -1, targets[..., None]
                ).squeeze(-1)
                sums[name][weight] += float(nll.sum())
                if chosen_weight is not None and abs(weight - chosen_weight) < 1.0e-9:
                    window_bits[name].extend((nll.mean(1) / LN2).cpu().tolist())
        tokens += int(targets.numel())
        del x, targets, logits, body_log, body_nll
    best = {
        name: min(WEIGHTS, key=lambda weight: sums[name][weight]) for name in projections
    }
    result: dict[str, Any] = {
        "tokens": tokens,
        "body_bpc": float(np.mean(window_bits["A_body"])),
        "best_weights": {name: float(value) for name, value in best.items()},
        "grid_bpc": {
            name: {str(weight): sums[name][weight] / tokens / LN2 for weight in WEIGHTS}
            for name in projections
        },
    }
    if selected_weights is not None:
        result["bpc"] = {name: float(np.mean(window_bits[name])) for name in window_bits}
        result["window_bpc"] = window_bits
        result["depth_histograms"] = {
            name: {
                str(depth): int(np.sum(np.concatenate(chosen_depths[name]) == depth))
                for depth in range(max_depth + 1)
            }
            for name in projections
        }
    return result


def bootstrap(difference: np.ndarray, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(difference), size=(10_000, len(difference)))
    means = difference[draws].mean(axis=1)
    return {
        "mean": float(difference.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    train_chars = 65_536 if args.smoke else args.train_chars
    max_depth = 2 if args.smoke else args.max_depth
    cal_windows = 2 if args.smoke else args.cal_windows
    test_windows = 4 if args.smoke else args.test_windows
    min_support = 4 if args.smoke else MIN_SUPPORT
    bctm.base.g136._configure()
    train, val, chars = bctm._load_data_light(train_chars)
    model, checkpoint = g638.load_body(chars, device)
    frequency = np.bincount(train.astype(np.int64), minlength=len(chars))
    _, true_ct, _, shuffle_ct, shuffle_audit = g636.component_maps(chars, frequency, SEED)
    projections = {
        "B_token": np.arange(len(chars), dtype=np.uint64),
        "D_true": true_ct.astype(np.uint64, copy=False),
        "E_shuffle": shuffle_ct.astype(np.uint64, copy=False),
    }
    quotient = quotient_map(chars)
    prefix = max_depth - 1
    cal_starts, test_starts, split_audit = bctm._heldout_starts(
        val, prefix, cal_windows, test_windows
    )
    cal = bctm._sequences(val, cal_starts, prefix, bctm.base.g136.SEQ)
    test = bctm._sequences(val, test_starts, prefix, bctm.base.g136.SEQ)
    tables, fit_audit = fit_tables(
        model, train, projections, quotient, max_depth, args.batch, device, min_support
    )
    calibration = score(
        model, cal, prefix, projections, tables, quotient, max_depth, device, None
    )
    weights = calibration["best_weights"]
    test_result = score(
        model, test, prefix, projections, tables, quotient, max_depth, device, weights
    )
    bpc = test_result["bpc"]
    utility = bpc["A_body"] - bpc["D_true"]
    beat_token = bpc["B_token"] - bpc["D_true"]
    ownership = bpc["E_shuffle"] - bpc["D_true"]
    windows = {name: np.asarray(value) for name, value in test_result["window_bpc"].items()}
    paired = {
        "D_minus_A": bootstrap(windows["D_true"] - windows["A_body"], SEED + 1),
        "D_minus_B": bootstrap(windows["D_true"] - windows["B_token"], SEED + 2),
        "D_minus_E": bootstrap(windows["D_true"] - windows["E_shuffle"], SEED + 3),
    }
    structural = bool(
        checkpoint["strict"]
        and shuffle_audit["tuple_multiset_equal"]
        and split_audit["target_overlap"] is False
        and np.isfinite(list(bpc.values())).all()
    )
    if not structural:
        verdict = "INVALID_AUDIT"
    elif utility <= 0.0 or beat_token <= 0.0 or ownership <= 0.0:
        verdict = "DEAD_NO_UTILITY_OR_OWNERSHIP"
    else:
        verdict = "PREFLIGHT_SIGNAL_NEEDS_10M_3SEED"
    payload = {
        "experiment": EXPERIMENT,
        "smoke": bool(args.smoke),
        "verdict": verdict,
        "question": "Can significant GLIM-addressed body surprise beat body, token-address, and matched shuffle without probability double counting?",
        "configuration": {
            "train_chars": train_chars,
            "max_depth": max_depth,
            "groups": ["hangul_no_coda", "hangul_coda", "non_hangul"],
            "alpha": ALPHA,
            "minimum_support": min_support,
            "z_threshold": Z_THRESHOLD,
            "delta_clip": DELTA_CLIP,
            "weights": list(WEIGHTS),
        },
        "checkpoint": checkpoint,
        "hashes": {
            "code": sha256_file(Path(__file__)),
            "train_ids": array_sha256(train),
            "quotient": array_sha256(quotient),
        },
        "split_audit": split_audit,
        "shuffle_audit": shuffle_audit,
        "fit": fit_audit,
        "calibration": calibration,
        "test": test_result,
        "gains": {
            "A_minus_D_utility": utility,
            "B_minus_D_structural_sharing": beat_token,
            "E_minus_D_ownership": ownership,
        },
        "paired": paired,
        "claim_boundary": "Single-seed selective body-surprise preflight; no promotion without 10M, 3 seeds, 4x retention, and positive paired ownership CI.",
    }
    output = Path(args.output) if args.output else (SMOKE_OUTPUT if args.smoke else OUTPUT)
    save_once(output, payload)
    print(
        f"[640-FINAL] {verdict} A-D={utility:+.6f} B-D={beat_token:+.6f} "
        f"E-D={ownership:+.6f}", flush=True
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--max-depth", type=int, default=MAX_DEPTH)
    parser.add_argument("--cal-windows", type=int, default=CAL_WINDOWS)
    parser.add_argument("--test-windows", type=int, default=TEST_WINDOWS)
    parser.add_argument("--batch", type=int, default=BATCH)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
