#!/usr/bin/env python3
"""GLIM4-01 non-exact, in-context structural induction ledger audit."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_STRUCTURAL_INDUCTION_LEDGER_100K.json"
SCHEMA = "GLIM4_01_STRUCTURAL_INDUCTION_LEDGER_V1"
SEED = 40_101_601
WINDOW = 64
PRIOR_BETA = 0.25
BIGRAM_BETA = 16.0
ALPHA_GRID = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)


def frame_fields(frames: np.ndarray) -> np.ndarray:
    """Return special/cho/jung/jong equality fields from fixed GLIM58 frames."""
    output = np.zeros((len(frames), 4), dtype=np.uint32)
    for index, raw in enumerate(frames):
        frame = int(raw)
        if (frame >> 63) == 0:
            special = frame + 1
            output[index] = (special, special, special, special)
            continue
        payload = (frame >> 5) & ((1 << 58) - 1)
        cho_len = (payload >> 53) & 31
        cho_slot = (payload >> 37) & 0xFFFF
        jung_len = (payload >> 33) & 15
        jung_slot = (payload >> 23) & 0x3FF
        jong_len = (payload >> 18) & 31
        jong_slot = payload & 0x3FFFF
        output[index, 0] = 0
        output[index, 1] = np.uint32((cho_len << 16) | cho_slot)
        output[index, 2] = np.uint32((jung_len << 10) | jung_slot)
        output[index, 3] = np.uint32((jong_len << 18) | jong_slot)
    return output


def train_bigram(train: np.ndarray, vocab: int) -> tuple[np.ndarray, np.ndarray]:
    pairs = train[:-1].astype(np.int64) * vocab + train[1:].astype(np.int64)
    counts = np.bincount(pairs, minlength=vocab * vocab).reshape(vocab, vocab).astype(np.uint32)
    unigram = np.bincount(train, minlength=vocab).astype(np.float64) + 0.5
    unigram /= unigram.sum()
    return counts, unigram


@njit
def family_flags(fields: np.ndarray, q0: int, q1: int, m0: int, m1: int) -> np.ndarray:
    flags = np.zeros(7, dtype=np.uint8)
    # Specials remain legal addresses, but Hangul field equality never aliases a special.
    flags[0] = fields[q1, 1] == fields[m1, 1]
    flags[1] = fields[q1, 2] == fields[m1, 2]
    flags[2] = fields[q1, 3] == fields[m1, 3]
    flags[3] = fields[q0, 3] == fields[m0, 3] and fields[q1, 1] == fields[m1, 1]
    flags[4] = fields[q0, 2] == fields[m0, 2] and fields[q1, 2] == fields[m1, 2]
    flags[5] = fields[q1, 1] == fields[m1, 1] and fields[q1, 2] == fields[m1, 2]
    flags[6] = fields[q1, 2] == fields[m1, 2] and fields[q1, 3] == fields[m1, 3]
    return flags


@njit
def memory_target_probabilities(
    ids: np.ndarray,
    frames: np.ndarray,
    fields: np.ndarray,
    unigram: np.ndarray,
    window: int,
    prior_beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    count = len(ids) - 2
    output = np.empty(count, dtype=np.float64)
    audit = np.zeros(6, dtype=np.int64)
    for row in range(count):
        t = row + 2
        q0 = int(ids[t - 2])
        q1 = int(ids[t - 1])
        target = int(ids[t])
        left = max(1, t - window - 1)
        family_counts = np.zeros(7, dtype=np.int64)
        for j in range(left, t - 1):
            m0 = int(ids[j - 1])
            m1 = int(ids[j])
            if frames[q0] == frames[m0] and frames[q1] == frames[m1]:
                audit[0] += 1
                continue
            flags = family_flags(fields, q0, q1, m0, m1)
            for family in range(7):
                family_counts[family] += int(flags[family])
        total_weight = 0.0
        target_weight = 0.0
        active = 0
        candidate_rows = 0
        for family in range(7):
            if family_counts[family] > 0:
                active += 1
        for j in range(left, t - 1):
            m0 = int(ids[j - 1])
            m1 = int(ids[j])
            if frames[q0] == frames[m0] and frames[q1] == frames[m1]:
                continue
            flags = family_flags(fields, q0, q1, m0, m1)
            candidate_weight = 0.0
            for family in range(7):
                if flags[family] and family_counts[family] > 0:
                    candidate_weight += 1.0 / family_counts[family]
            if candidate_weight > 0.0:
                candidate_rows += 1
                total_weight += candidate_weight
                successor = int(ids[j + 1])
                if frames[successor] == frames[target]:
                    target_weight += candidate_weight
        output[row] = (target_weight + prior_beta * unigram[target]) / (total_weight + prior_beta)
        if active > 0:
            audit[1] += 1
        audit[2] += active
        audit[3] += candidate_rows
        if candidate_rows > audit[4]:
            audit[4] = candidate_rows
        audit[5] += max(0, t - 1 - left)
    return output, audit


def bigram_probabilities(
    ids: np.ndarray, counts: np.ndarray, unigram: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    previous = ids[1:-1]
    targets = ids[2:]
    numerator = counts[previous, targets].astype(np.float64) + BIGRAM_BETA * unigram[targets]
    denominator = counts[previous].sum(axis=1).astype(np.float64) + BIGRAM_BETA
    return numerator / denominator, targets


def losses(probability: np.ndarray) -> np.ndarray:
    return -np.log2(np.clip(probability, 1e-30, 1.0))


def run_arm(
    name: str,
    calibration: np.ndarray,
    test: np.ndarray,
    frames: np.ndarray,
    counts: np.ndarray,
    unigram: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    fields = frame_fields(frames)
    cal_memory, cal_audit = memory_target_probabilities(
        calibration, frames, fields, unigram, WINDOW, PRIOR_BETA,
    )
    cal_bigram, _ = bigram_probabilities(calibration, counts, unigram)
    grid: dict[str, float] = {}
    for alpha in ALPHA_GRID:
        grid[str(alpha)] = float(np.mean(losses((1.0 - alpha) * cal_bigram + alpha * cal_memory)))
    selected = min(ALPHA_GRID, key=lambda alpha: (grid[str(alpha)], alpha))
    test_memory, test_audit = memory_target_probabilities(
        test, frames, fields, unigram, WINDOW, PRIOR_BETA,
    )
    test_bigram, _ = bigram_probabilities(test, counts, unigram)
    mixed = (1.0 - selected) * test_bigram + selected * test_memory
    mixed_losses = losses(mixed)
    base_losses = losses(test_bigram)
    rows = max(len(test) - 2, 1)
    metrics = {
        "arm": name,
        "selected_alpha": selected,
        "calibration_bpc_by_alpha": grid,
        "exact_bigram_bpc": float(np.mean(base_losses)),
        "ledger_only_bpc": float(np.mean(losses(test_memory))),
        "mixture_bpc": float(np.mean(mixed_losses)),
        "gain_over_exact_bigram": float(np.mean(base_losses - mixed_losses)),
        "finite": bool(np.isfinite(mixed_losses).all()),
        "calibration_audit_raw": cal_audit.tolist(),
        "test_audit": {
            "exact_pair_candidates_excluded": int(test_audit[0]),
            "query_coverage": float(test_audit[1] / rows),
            "mean_active_address_families": float(test_audit[2] / rows),
            "mean_candidate_rows": float(test_audit[3] / rows),
            "maximum_candidate_rows": int(test_audit[4]),
            "mean_causal_rows_examined": float(test_audit[5] / rows),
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
    counts, unigram = train_bigram(train, len(chars))
    arms: dict[str, Any] = {}
    arm_losses: dict[str, np.ndarray] = {}
    base_losses = None
    for name, frames in (("TRUE", true_frames), ("SHUFFLE", shuffle_frames), ("TOKEN", token_frames)):
        print(f"[SIL-{name}]", flush=True)
        arms[name], arm_losses[name], current_base = run_arm(
            name, calibration, test, frames, counts, unigram,
        )
        if base_losses is None:
            base_losses = current_base
        elif not np.allclose(base_losses, current_base, atol=1e-12, rtol=0.0):
            raise RuntimeError("bigram floor changed between arms")
    assert base_losses is not None
    base_minus_true = causal.block_ci(base_losses - arm_losses["TRUE"])
    shuffle_minus_true = causal.block_ci(arm_losses["SHUFFLE"] - arm_losses["TRUE"])
    token_minus_true = causal.block_ci(arm_losses["TOKEN"] - arm_losses["TRUE"])
    gates = {
        "base_minus_true_ge_0_05": base_minus_true["delta_bpc"] >= 0.05,
        "base_minus_true_ci_positive": base_minus_true["ci95_low"] > 0.0,
        "shuffle_minus_true_ge_0_02": shuffle_minus_true["delta_bpc"] >= 0.02,
        "shuffle_minus_true_ci_positive": shuffle_minus_true["ci95_low"] > 0.0,
        "token_minus_true_ge_0_05": token_minus_true["delta_bpc"] >= 0.05,
        "token_minus_true_ci_positive": token_minus_true["ci95_low"] > 0.0,
        "true_alpha_positive": arms["TRUE"]["selected_alpha"] > 0.0,
        "exact_pair_candidates_excluded": arms["TRUE"]["test_audit"]["exact_pair_candidates_excluded"] > 0,
        "all_finite": all(row["finite"] for row in arms.values()),
        "matched_frame_multisets": bool(
            shuffle_audit["full_multiset_equal"] and token_audit["full_multiset_equal"]
        ),
    }
    verdict = "PASS_STRUCTURAL_INDUCTION_LEDGER_SCALE" if all(gates.values()) else "KILL_STRUCTURAL_INDUCTION_LEDGER"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "configuration": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "window_characters": WINDOW, "address_families": 7,
            "prior_beta": PRIOR_BETA, "bigram_beta": BIGRAM_BETA,
            "alpha_grid": ALPHA_GRID,
        },
        "algorithm": {
            "state": "last 64 causal GLIM frames",
            "address": "seven field-equality inverted lookups; exact two-frame match forbidden",
            "value": "causal successor GLIM frame vote",
            "global_training_event_knn": False,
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
            "design_sha256": provenance.sha256_file(ROOT / "GLIM4_01_STRUCTURAL_INDUCTION_LEDGER_사전설계.md"),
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
        f"[SIL] base={arms['TRUE']['exact_bigram_bpc']:.6f} "
        f"true={arms['TRUE']['mixture_bpc']:.6f} gain={base_minus_true['delta_bpc']:+.6f} "
        f"shuffle_gap={shuffle_minus_true['delta_bpc']:+.6f} "
        f"token_gap={token_minus_true['delta_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
