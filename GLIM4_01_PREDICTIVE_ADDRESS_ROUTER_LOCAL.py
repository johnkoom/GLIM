#!/usr/bin/env python3
"""Cross-fitted mixture over non-exact GLIM structural induction addresses."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM4_01_STRUCTURAL_INDUCTION_LEDGER_LOCAL as ledger
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_PREDICTIVE_ADDRESS_ROUTER_100K.json"
SCHEMA = "GLIM4_01_PREDICTIVE_ADDRESS_ROUTER_V1"
SEED = 40_101_602
EM_ITERATIONS = 100
WEIGHT_FLOOR = 1e-8


@njit
def family_target_probabilities(
    ids: np.ndarray,
    frames: np.ndarray,
    fields: np.ndarray,
    unigram: np.ndarray,
    window: int,
    prior_beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    rows = len(ids) - 2
    output = np.empty((rows, 7), dtype=np.float64)
    audit = np.zeros(3, dtype=np.int64)
    for row in range(rows):
        t = row + 2
        q0 = int(ids[t - 2])
        q1 = int(ids[t - 1])
        target = int(ids[t])
        left = max(1, t - window - 1)
        counts = np.zeros(7, dtype=np.int64)
        hits = np.zeros(7, dtype=np.int64)
        for j in range(left, t - 1):
            m0 = int(ids[j - 1])
            m1 = int(ids[j])
            if frames[q0] == frames[m0] and frames[q1] == frames[m1]:
                audit[0] += 1
                continue
            flags = ledger.family_flags(fields, q0, q1, m0, m1)
            successor = int(ids[j + 1])
            target_match = frames[successor] == frames[target]
            for family in range(7):
                if flags[family]:
                    counts[family] += 1
                    if target_match:
                        hits[family] += 1
        active = 0
        for family in range(7):
            output[row, family] = (
                hits[family] + prior_beta * unigram[target]
            ) / (counts[family] + prior_beta)
            if counts[family] > 0:
                active += 1
        audit[1] += active
        if active > 0:
            audit[2] += 1
    return output, audit


def fit_mixture(experts: np.ndarray) -> np.ndarray:
    weights = np.full(experts.shape[1], 1.0 / experts.shape[1], dtype=np.float64)
    safe = np.clip(experts, 1e-30, 1.0)
    for _ in range(EM_ITERATIONS):
        weighted = safe * weights[None, :]
        responsibilities = weighted / np.clip(weighted.sum(axis=1, keepdims=True), 1e-30, None)
        updated = responsibilities.mean(axis=0) + WEIGHT_FLOOR
        updated /= updated.sum()
        if float(np.max(np.abs(updated - weights))) < 1e-12:
            weights = updated
            break
        weights = updated
    return weights


def run_arm(
    name: str,
    calibration: np.ndarray,
    test: np.ndarray,
    frames: np.ndarray,
    counts: np.ndarray,
    unigram: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    fields = ledger.frame_fields(frames)
    cal_family, cal_audit = family_target_probabilities(
        calibration, frames, fields, unigram, ledger.WINDOW, ledger.PRIOR_BETA,
    )
    cal_bigram, _ = ledger.bigram_probabilities(calibration, counts, unigram)
    cal_experts = np.column_stack((cal_bigram, cal_family))
    weights = fit_mixture(cal_experts)
    test_family, test_audit = family_target_probabilities(
        test, frames, fields, unigram, ledger.WINDOW, ledger.PRIOR_BETA,
    )
    test_bigram, _ = ledger.bigram_probabilities(test, counts, unigram)
    test_experts = np.column_stack((test_bigram, test_family))
    mixed = test_experts @ weights
    mixed_losses = ledger.losses(mixed)
    base_losses = ledger.losses(test_bigram)
    labels = (
        "BIGRAM", "CURRENT_CHO", "CURRENT_JUNG", "CURRENT_JONG",
        "SEAM_JONG_CHO", "VOWEL_FLOW", "CURRENT_CHO_JUNG", "CURRENT_JUNG_JONG",
    )
    metrics = {
        "arm": name,
        "weights": {label: float(weight) for label, weight in zip(labels, weights, strict=True)},
        "calibration_bpc": float(np.mean(ledger.losses(cal_experts @ weights))),
        "exact_bigram_bpc": float(np.mean(base_losses)),
        "mixture_bpc": float(np.mean(mixed_losses)),
        "gain_over_exact_bigram": float(np.mean(base_losses - mixed_losses)),
        "structural_weight": float(weights[1:].sum()),
        "finite": bool(np.isfinite(mixed_losses).all()),
        "calibration_audit": cal_audit.tolist(),
        "test_audit": {
            "exact_pair_candidates_excluded": int(test_audit[0]),
            "mean_active_families": float(test_audit[1] / max(len(test) - 2, 1)),
            "query_coverage": float(test_audit[2] / max(len(test) - 2, 1)),
        },
    }
    return metrics, mixed_losses, base_losses


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--calibration-chars", type=int, default=25_000)
    parser.add_argument("--test-chars", type=int, default=25_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    cache = np.load(args.cache, allow_pickle=True)
    all_train = cache["train"].astype(np.int64, copy=False)
    all_val = cache["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in cache["chars"].tolist()]
    train = all_train[:args.train_chars]
    calibration = all_train[args.train_chars:args.train_chars + args.calibration_chars]
    test = all_val[:args.test_chars]
    true_frames, true_audit = g712.true_frames(chars)
    frequency = np.bincount(train, minlength=len(chars))
    shuffle_frames, shuffle_audit = g712.permuted_frames(
        true_frames, chars, frequency, SEED + 100, True,
    )
    token_frames, token_audit = g712.permuted_frames(
        true_frames, chars, frequency, SEED + 200, False,
    )
    counts, unigram = ledger.train_bigram(train, len(chars))
    arms: dict[str, Any] = {}
    arm_losses: dict[str, np.ndarray] = {}
    base_losses = None
    for name, frames in (("TRUE", true_frames), ("SHUFFLE", shuffle_frames), ("TOKEN", token_frames)):
        print(f"[PAR-{name}]", flush=True)
        arms[name], arm_losses[name], current_base = run_arm(
            name, calibration, test, frames, counts, unigram,
        )
        if base_losses is None:
            base_losses = current_base
        elif not np.allclose(base_losses, current_base, atol=1e-12, rtol=0.0):
            raise RuntimeError("bigram floor changed")
    assert base_losses is not None
    base_minus_true = causal.block_ci(base_losses - arm_losses["TRUE"])
    shuffle_minus_true = causal.block_ci(arm_losses["SHUFFLE"] - arm_losses["TRUE"])
    token_minus_true = causal.block_ci(arm_losses["TOKEN"] - arm_losses["TRUE"])
    gates = {
        "base_minus_true_ge_0_10": base_minus_true["delta_bpc"] >= 0.10,
        "base_minus_true_ci_positive": base_minus_true["ci95_low"] > 0.0,
        "shuffle_minus_true_ge_0_05": shuffle_minus_true["delta_bpc"] >= 0.05,
        "shuffle_minus_true_ci_positive": shuffle_minus_true["ci95_low"] > 0.0,
        "token_minus_true_ge_0_05": token_minus_true["delta_bpc"] >= 0.05,
        "token_minus_true_ci_positive": token_minus_true["ci95_low"] > 0.0,
        "true_structural_weight_positive": arms["TRUE"]["structural_weight"] > 0.0,
        "all_finite": all(row["finite"] for row in arms.values()),
        "matched_frame_multisets": bool(
            shuffle_audit["full_multiset_equal"] and token_audit["full_multiset_equal"]
        ),
    }
    verdict = "PASS_PREDICTIVE_ADDRESS_ROUTER_SCALE" if all(gates.values()) else "KILL_PREDICTIVE_ADDRESS_ROUTER"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "configuration": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "window_characters": ledger.WINDOW,
            "address_families": 7,
            "em_iterations": EM_ITERATIONS,
            "weight_floor": WEIGHT_FLOOR,
        },
        "algorithm": {
            "state": "last 64 causal GLIM frames",
            "address": "seven non-exact field-equality successor distributions",
            "router": "calibration-only likelihood EM over 7 scalar address reliabilities plus bigram",
            "embedding_attention_matrix_multiply": False,
        },
        "arms": arms,
        "comparisons": {
            "exact_bigram_minus_true": base_minus_true,
            "shuffle_minus_true": shuffle_minus_true,
            "token_minus_true": token_minus_true,
        },
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(ROOT / "GLIM4_01_PREDICTIVE_ADDRESS_ROUTER_사전설계.md"),
            "ledger_dependency_sha256": provenance.sha256_file(ROOT / "GLIM4_01_STRUCTURAL_INDUCTION_LEDGER_LOCAL.py"),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_frame_audit": true_audit,
            "shuffle_frame_audit": shuffle_audit,
            "token_frame_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[PAR] base={arms['TRUE']['exact_bigram_bpc']:.6f} "
        f"true={arms['TRUE']['mixture_bpc']:.6f} gain={base_minus_true['delta_bpc']:+.6f} "
        f"shuffle_gap={shuffle_minus_true['delta_bpc']:+.6f} "
        f"token_gap={token_minus_true['delta_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
