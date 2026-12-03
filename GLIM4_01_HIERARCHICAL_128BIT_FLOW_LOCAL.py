#!/usr/bin/env python3
"""GLIM4-01 hierarchical 64 -> 128 executable-bit context predictor."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_PARALLEL_ROLE_TAPES_LOCAL as role_parent


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_HIERARCHICAL_128BIT_FLOW_1M.json"
SCHEMA = "GLIM4_01_HIERARCHICAL_128BIT_FLOW_V1"
SEED = 40_101_602
ORDER = 128
BETA = 8.0
ALPHA_GRID = np.asarray([0.0, 0.25, 0.5, 1.0], dtype=np.float64)


@njit
def context_key(older: np.uint64, recent: np.uint64) -> np.uint64:
    return g712.mix64(older ^ g712.mix64(recent ^ np.uint64(0xD1B54A32D192ED03)))


@njit
def train_context128(
    ids: np.ndarray, codes: np.ndarray, lengths: np.ndarray, table_bits: int,
) -> tuple:
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    zero = np.zeros(size, dtype=np.uint32)
    one = np.zeros(size, dtype=np.uint32)
    older = np.uint64(0)
    recent = np.uint64(0)
    seen = 0
    inserted = 0
    matched = 0
    dropped = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if seen >= ORDER:
                key = context_key(older, recent)
                slot, found = g712.locate_slot(keys, used, key, mask)
                if slot >= 0:
                    if not found:
                        used[slot] = 1
                        keys[slot] = key
                        inserted += 1
                    else:
                        matched += 1
                    if bit == 0:
                        zero[slot] += 1
                    else:
                        one[slot] += 1
                else:
                    dropped += 1
            older = (older << np.uint64(1)) | (recent >> np.uint64(63))
            recent = (recent << np.uint64(1)) | np.uint64(bit)
            seen += 1
    stats = np.asarray([inserted, matched, dropped, seen], dtype=np.int64)
    return keys, used, zero, one, stats


@njit
def score_grid(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    raw_keys: np.ndarray,
    raw_used: np.ndarray,
    raw_zero: np.ndarray,
    raw_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    raw_stats: np.ndarray,
    context_keys: np.ndarray,
    context_used: np.ndarray,
    context_zero: np.ndarray,
    context_one: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    losses = np.zeros(len(alphas), dtype=np.float64)
    older = np.uint64(0)
    recent = np.uint64(0)
    seen = 0
    active = 0
    scored = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            parent_p = role_parent.raw_probability_one(
                recent, seen, raw_keys, raw_used, raw_zero, raw_one,
                short_zero, short_one, raw_stats,
            )
            parent_logit = math.log(parent_p / (1.0 - parent_p))
            residual = 0.0
            if seen >= ORDER:
                key = context_key(older, recent)
                slot, found = g712.locate_slot(
                    context_keys, context_used, key, len(context_keys) - 1
                )
                if found:
                    zero = float(context_zero[slot])
                    one = float(context_one[slot])
                    total = zero + one
                    if total >= 2.0:
                        posterior = (one + BETA * parent_p) / (total + BETA)
                        if posterior < g712.PROBABILITY_FLOOR:
                            posterior = g712.PROBABILITY_FLOOR
                        elif posterior > 1.0 - g712.PROBABILITY_FLOOR:
                            posterior = 1.0 - g712.PROBABILITY_FLOOR
                        residual = math.log(posterior / (1.0 - posterior)) - parent_logit
                        active += 1
            for alpha_index in range(len(alphas)):
                logit = parent_logit + alphas[alpha_index] * residual
                if logit >= 0.0:
                    mixed = 1.0 / (1.0 + math.exp(-logit))
                else:
                    exp_value = math.exp(logit)
                    mixed = exp_value / (1.0 + exp_value)
                probability = mixed if bit == 1 else 1.0 - mixed
                if probability < g712.PROBABILITY_FLOOR:
                    probability = g712.PROBABILITY_FLOOR
                losses[alpha_index] -= math.log2(probability)
            older = (older << np.uint64(1)) | (recent >> np.uint64(63))
            recent = (recent << np.uint64(1)) | np.uint64(bit)
            seen += 1
            scored += 1
    result = np.empty(len(alphas) + 2, dtype=np.float64)
    result[: len(alphas)] = losses
    result[len(alphas)] = scored
    result[len(alphas) + 1] = active / max(scored, 1)
    return result


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    raw_table_bits: int,
    context_table_bits: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[H128-{name}] train 64 and 128 bit tables", flush=True)
    raw_tables = g713.train_tables_variable(train, codes, lengths, raw_table_bits)
    context_tables = train_context128(train, codes, lengths, context_table_bits)
    *raw_model, raw_stats = raw_tables
    *context_model, context_stats = context_tables
    calibration_score = score_grid(
        calibration, codes, lengths, *raw_model, raw_stats,
        *context_model, ALPHA_GRID,
    )
    grid = {
        str(float(alpha)): float(calibration_score[index] / len(calibration))
        for index, alpha in enumerate(ALPHA_GRID)
    }
    selected_index = min(
        range(len(ALPHA_GRID)),
        key=lambda index: (grid[str(float(ALPHA_GRID[index]))], float(ALPHA_GRID[index])),
    )
    selected = float(ALPHA_GRID[selected_index])
    print(f"[H128-{name}] test alpha={selected}", flush=True)
    test_score = score_grid(
        test, codes, lengths, *raw_model, raw_stats,
        *context_model, ALPHA_GRID[[0, selected_index]],
    )
    parent_bpc = float(test_score[0] / len(test))
    combined_bpc = float(test_score[1] / len(test))
    raw_attempts = int(raw_stats[0] + raw_stats[1] + raw_stats[2])
    context_attempts = int(context_stats[0] + context_stats[1] + context_stats[2])
    result = {
        "arm": name,
        "selected_alpha": selected,
        "calibration_bpc_by_alpha": grid,
        "parent_64_bpc": parent_bpc,
        "hierarchical_128_bpc": combined_bpc,
        "gain_over_parent": parent_bpc - combined_bpc,
        "test_128_active_rate": float(test_score[-1]),
        "raw_hash": {
            "inserted": int(raw_stats[0]), "matched": int(raw_stats[1]),
            "dropped": int(raw_stats[2]),
            "drop_rate": float(raw_stats[2] / max(raw_attempts, 1)),
            "load": float(raw_stats[0] / (1 << raw_table_bits)),
        },
        "context_hash": {
            "inserted": int(context_stats[0]), "matched": int(context_stats[1]),
            "dropped": int(context_stats[2]),
            "drop_rate": float(context_stats[2] / max(context_attempts, 1)),
            "load": float(context_stats[0] / (1 << context_table_bits)),
        },
        "finite": bool(np.isfinite(calibration_score).all() and np.isfinite(test_score).all()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del raw_tables, context_tables, raw_model, context_model, raw_stats, context_stats
    gc.collect()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=1_000_000)
    parser.add_argument("--calibration-chars", type=int, default=100_000)
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--raw-table-bits", type=int, default=24)
    parser.add_argument("--context-table-bits", type=int, default=24)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    if args.train_chars + args.calibration_chars > len(all_train):
        raise ValueError("train plus calibration exceeds corpus")
    train = all_train[: args.train_chars]
    calibration = all_train[args.train_chars : args.train_chars + args.calibration_chars]
    test = all_val[: args.validation_chars]
    frequency = np.bincount(train, minlength=len(chars))
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, args.seed + 100, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, args.seed + 200, False,
    )
    if true_audit["roundtrip_failures"] != 0:
        raise RuntimeError(true_audit)
    if not shuffle_audit["pair_multiset_equal"] or not token_audit["pair_multiset_equal"]:
        raise RuntimeError("control changed codeword pair multiset")
    print(
        f"[H128-DATA] train={len(train):,} cal={len(calibration):,} test={len(test):,} "
        f"raw=2^{args.raw_table_bits} h128=2^{args.context_table_bits}", flush=True,
    )
    arms = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    ):
        arms[name] = run_arm(
            name, train, calibration, test, codes, lengths,
            args.raw_table_bits, args.context_table_bits,
        )
    gain = arms["TRUE"]["gain_over_parent"]
    token_gap = arms["TOKEN"]["hierarchical_128_bpc"] - arms["TRUE"]["hierarchical_128_bpc"]
    shuffle_gap = arms["SHUFFLE"]["hierarchical_128_bpc"] - arms["TRUE"]["hierarchical_128_bpc"]
    ten_million = len(train) == 10_000_000
    correctness = (
        all(row["finite"] for row in arms.values())
        and true_audit["roundtrip_failures"] == 0
        and shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"]
    )
    gates = {
        "true_gain_ge_0_15_at_10m": (not ten_million) or gain >= 0.15,
        "token_minus_true_ge_0_10_at_10m": (not ten_million) or token_gap >= 0.10,
        "shuffle_minus_true_ge_0_10_at_10m": (not ten_million) or shuffle_gap >= 0.10,
        "all_hash_drop_lt_0_01": max(
            max(row["raw_hash"]["drop_rate"], row["context_hash"]["drop_rate"])
            for row in arms.values()
        ) < 0.01,
        "correctness": correctness,
    }
    if ten_million:
        verdict = (
            "PASS_HIERARCHICAL_128BIT_FLOW_BUILD_GRAMMAR_MODEL"
            if all(gates.values()) else "KILL_HIERARCHICAL_128BIT_FLOW"
        )
    else:
        verdict = "H128_1M_SCREEN_COMPLETE_OPEN_10M" if correctness else "INVALID_H128"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "configuration": {
            **vars(args), "cache": str(args.cache), "output": str(args.output),
            "order": ORDER, "beta": BETA, "alpha_grid": ALPHA_GRID.tolist(),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "algorithm": {
            "state": "two packed uint64 words shifted directly per executable GLIM bit",
            "address": "fixed 128-bit suffix fingerprint",
            "learning": "integer zero/one counts hierarchically smoothed by sealed order64 parent",
            "token_id_embedding_hidden_vector": False,
        },
        "arms": arms,
        "comparisons": {
            "parent64_minus_true128": gain,
            "token_minus_true": token_gap,
            "shuffle_minus_true": shuffle_gap,
        },
        "gates": gates,
        "provenance": {
            "code_sha256": g713.file_sha256(Path(__file__)),
            "source_713_sha256": g713.file_sha256(Path(g713.__file__)),
            "cache_sha256": g713.file_sha256(args.cache),
            "train_sha256": g713.array_sha256(train),
            "calibration_sha256": g713.array_sha256(calibration),
            "test_sha256": g713.array_sha256(test),
            "true_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[H128] parent={arms['TRUE']['parent_64_bpc']:.6f} "
        f"true={arms['TRUE']['hierarchical_128_bpc']:.6f} gain={gain:+.6f} "
        f"token_gap={token_gap:+.6f} shuffle_gap={shuffle_gap:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
