#!/usr/bin/env python3
"""Direct raw-bit multi-depth context mixer for GLIM4-01."""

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
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
DESIGN = ROOT / "GLIM4_01_RAW_CONTEXT_TREE_MIXER_사전설계.md"
SEED = 40101
ORDERS = np.asarray([128, 512, 2048], dtype=np.int64)
ALPHAS = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
POLY = np.uint64(0x9E3779B185EBCA87)
KEY_SALT = np.uint64(0xA0761D6478BD642F)
BLOOM_A = np.uint64(0xE7037ED1A0B428DB)
BLOOM_B = np.uint64(0x8EBC6AF09C88C6E3)
MIN_COUNT = 4.0
SHRINK = 16.0
MAX_INCREMENTAL_BYTES = 512 * 1024 * 1024


@njit
def context_key(state: np.uint64, order_index: int) -> np.uint64:
    key = g712.mix64(state ^ KEY_SALT ^ (np.uint64(order_index + 1) * np.uint64(0x94D049BB133111EB)))
    if key == 0:
        return np.uint64(1)
    return key


@njit
def locate(keys: np.ndarray, key: np.uint64) -> tuple:
    mask = np.int64(len(keys) - 1)
    slot = np.int64(g712.mix64(key) & np.uint64(mask))
    for _ in range(8):
        current = keys[slot]
        if current == 0:
            return slot, False
        if current == key:
            return slot, True
        slot = (slot + np.int64(1)) & mask
    return -1, False


@njit
def bloom_seen(key: np.uint64, bloom: np.ndarray, bloom_mask: int) -> bool:
    first = int(g712.mix64(key ^ BLOOM_A) & np.uint64(bloom_mask))
    second = int(g712.mix64(key ^ BLOOM_B) & np.uint64(bloom_mask))
    word_a = first >> 6
    word_b = second >> 6
    mask_a = np.uint64(1) << np.uint64(first & 63)
    mask_b = np.uint64(1) << np.uint64(second & 63)
    result = (bloom[word_a] & mask_a) != 0 and (bloom[word_b] & mask_b) != 0
    bloom[word_a] |= mask_a
    bloom[word_b] |= mask_b
    return result


@njit
def append_bit(
    bit: int,
    states: np.ndarray,
    fills: np.ndarray,
    ring: np.ndarray,
    seen: int,
    powers: np.ndarray,
) -> int:
    encoded = np.uint64(bit + 1)
    ring_size = len(ring)
    for index in range(len(ORDERS)):
        order = int(ORDERS[index])
        state = states[index] * POLY + encoded
        if int(fills[index]) >= order:
            state -= np.uint64(int(ring[(seen - order) % ring_size]) + 1) * powers[index]
        else:
            fills[index] += 1
        states[index] = state
    ring[seen % ring_size] = np.uint8(bit)
    return seen + 1


@njit
def train_long_contexts(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    table_bits: int,
    bloom_bits: int,
) -> tuple:
    keys = np.zeros(1 << table_bits, dtype=np.uint64)
    zero = np.zeros(1 << table_bits, dtype=np.uint16)
    one = np.zeros(1 << table_bits, dtype=np.uint16)
    bloom = np.zeros(1 << (bloom_bits - 6), dtype=np.uint64)
    bloom_mask = (1 << bloom_bits) - 1
    states = np.zeros(len(ORDERS), dtype=np.uint64)
    fills = np.zeros(len(ORDERS), dtype=np.int32)
    ring = np.zeros(int(ORDERS[-1]), dtype=np.uint8)
    powers = np.empty(len(ORDERS), dtype=np.uint64)
    for index in range(len(ORDERS)):
        value = np.uint64(1)
        for _ in range(int(ORDERS[index])):
            value *= POLY
        powers[index] = value
    stats = np.zeros(6, dtype=np.int64)
    seen = 0
    for raw_token in ids:
        token = int(raw_token)
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            for index in range(len(ORDERS)):
                if int(fills[index]) < int(ORDERS[index]):
                    continue
                stats[0] += 1
                key = context_key(states[index], index)
                if not bloom_seen(key, bloom, bloom_mask):
                    stats[4] += 1
                    continue
                slot, found = locate(keys, key)
                if slot < 0:
                    stats[3] += 1
                    continue
                if not found:
                    keys[slot] = key
                    stats[1] += 1
                else:
                    stats[2] += 1
                if bit == 0:
                    if zero[slot] < np.uint16(65535):
                        zero[slot] += np.uint16(1)
                else:
                    if one[slot] < np.uint16(65535):
                        one[slot] += np.uint16(1)
            seen = append_bit(bit, states, fills, ring, seen, powers)
            stats[5] += 1
    return keys, zero, one, bloom, powers, stats


@njit
def base_probability_one(
    rolling: np.uint64,
    bits_seen: int,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
) -> float:
    global_probability = (float(stats[4]) + 0.5) / (float(stats[3] + stats[4]) + 1.0)
    if bits_seen >= g712.LONG_ORDER:
        slot, found = g712.locate_slot(keys, used, rolling, len(keys) - 1)
        if found:
            total = float(long_zero[slot] + long_one[slot])
            if total >= 2.0:
                return (float(long_one[slot]) + 0.5) / (total + 1.0)
    if bits_seen >= g712.SHORT_ORDER:
        slot = int(rolling & np.uint64(len(short_zero) - 1))
        total = float(short_zero[slot] + short_one[slot])
        if total >= 1.0:
            return (float(short_one[slot]) + 0.5) / (total + 1.0)
    return global_probability


@njit
def score_grid(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    base_keys: np.ndarray,
    base_used: np.ndarray,
    base_long_zero: np.ndarray,
    base_long_one: np.ndarray,
    base_short_zero: np.ndarray,
    base_short_one: np.ndarray,
    base_stats: np.ndarray,
    tree_keys: np.ndarray,
    tree_zero: np.ndarray,
    tree_one: np.ndarray,
    powers: np.ndarray,
    alphas: np.ndarray,
) -> tuple:
    losses = np.zeros(len(alphas), dtype=np.float64)
    usage = np.zeros(len(ORDERS), dtype=np.int64)
    states = np.zeros(len(ORDERS), dtype=np.uint64)
    fills = np.zeros(len(ORDERS), dtype=np.int32)
    ring = np.zeros(int(ORDERS[-1]), dtype=np.uint8)
    rolling = np.uint64(0)
    bits_seen = 0
    seen = 0
    for raw_token in ids:
        token = int(raw_token)
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            base_one = base_probability_one(
                rolling, bits_seen, base_keys, base_used, base_long_zero, base_long_one,
                base_short_zero, base_short_one, base_stats,
            )
            mixed_one = base_one
            for index in range(len(ORDERS)):
                if int(fills[index]) < int(ORDERS[index]):
                    continue
                key = context_key(states[index], index)
                slot, found = locate(tree_keys, key)
                if not found:
                    continue
                zero = float(tree_zero[slot])
                one = float(tree_one[slot])
                total = zero + one
                if total < MIN_COUNT:
                    continue
                current = (one + 0.5) / (total + 1.0)
                reliability = total / (total + SHRINK)
                mixed_one = reliability * current + (1.0 - reliability) * mixed_one
                usage[index] += 1
            for alpha_index in range(len(alphas)):
                alpha = alphas[alpha_index]
                probability_one = (1.0 - alpha) * base_one + alpha * mixed_one
                probability = probability_one if bit == 1 else 1.0 - probability_one
                losses[alpha_index] -= math.log2(max(probability, 1e-30))
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            seen = append_bit(bit, states, fills, ring, seen, powers)
    return losses, usage, seen


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    base_table_bits: int,
    tree_table_bits: int,
    bloom_bits: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[RCTM-{name}] train base order20/64 table=2^{base_table_bits}", flush=True)
    base = g713.train_tables_variable(train, codes, lengths, base_table_bits)
    *base_arrays, base_stats = base
    print(
        f"[RCTM-{name}] train raw contexts {ORDERS.tolist()} table=2^{tree_table_bits}",
        flush=True,
    )
    tree = train_long_contexts(train, codes, lengths, tree_table_bits, bloom_bits)
    tree_keys, tree_zero, tree_one, bloom, powers, tree_stats = tree
    calibration_score = score_grid(
        calibration, codes, lengths, *base_arrays, base_stats,
        tree_keys, tree_zero, tree_one, powers, ALPHAS,
    )
    selected_index = min(
        range(len(ALPHAS)), key=lambda index: (calibration_score[0][index], ALPHAS[index]),
    )
    test_score = score_grid(
        test, codes, lengths, *base_arrays, base_stats,
        tree_keys, tree_zero, tree_one, powers, ALPHAS,
    )
    losses, usage, scored_bits = test_score
    attempts = max(int(tree_stats[0]), 1)
    incremental_bytes = int(tree_keys.nbytes + tree_zero.nbytes + tree_one.nbytes + bloom.nbytes)
    result = {
        "arm": name,
        "selected_alpha": float(ALPHAS[selected_index]),
        "calibration_raw_bpc_by_alpha": {
            str(float(alpha)): float(calibration_score[0][index] / len(calibration))
            for index, alpha in enumerate(ALPHAS)
        },
        "test_raw_bpc_by_alpha": {
            str(float(alpha)): float(losses[index] / len(test))
            for index, alpha in enumerate(ALPHAS)
        },
        "base_raw_bpc": float(losses[0] / len(test)),
        "mixed_raw_bpc": float(losses[selected_index] / len(test)),
        "gain_over_base_raw_bpc": float((losses[0] - losses[selected_index]) / len(test)),
        "validation_bits": int(scored_bits),
        "mean_bits_per_char": float(scored_bits / len(test)),
        "context_usage_rate": {
            str(int(order)): float(usage[index] / max(scored_bits, 1))
            for index, order in enumerate(ORDERS)
        },
        "incremental_bytes": incremental_bytes,
        "tree_entries": int(tree_stats[1]),
        "tree_load": float(tree_stats[1] / len(tree_keys)),
        "tree_matched": int(tree_stats[2]),
        "tree_dropped": int(tree_stats[3]),
        "tree_drop_rate": float(tree_stats[3] / attempts),
        "bloom_first_seen": int(tree_stats[4]),
        "train_bits": int(tree_stats[5]),
        "base_hash_load": float(base_stats[0] / (1 << base_table_bits)),
        "base_hash_drop_rate": float(
            base_stats[2] / max(int(base_stats[0] + base_stats[1] + base_stats[2]), 1)
        ),
        "finite": bool(np.isfinite(calibration_score[0]).all() and np.isfinite(losses).all()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del base, base_arrays, base_stats, tree, tree_keys, tree_zero, tree_one, bloom
    gc.collect()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--base-table-bits", type=int, required=True)
    parser.add_argument("--tree-table-bits", type=int, required=True)
    parser.add_argument("--bloom-bits", type=int, required=True)
    parser.add_argument("--calibration-chars", type=int, default=100_000)
    parser.add_argument("--test-chars", type=int, default=200_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    with np.load(args.cache, allow_pickle=True) as cache:
        all_train = np.asarray(cache["train"])
        validation = np.asarray(cache["val"])
        chars = [str(value) for value in cache["chars"].tolist()]
    train = all_train[:args.train_chars]
    calibration = validation[:args.calibration_chars]
    test = validation[args.calibration_chars:args.calibration_chars + args.test_chars]
    if len(train) != args.train_chars or len(calibration) != args.calibration_chars or len(test) != args.test_chars:
        raise ValueError("requested split exceeds cache")
    frequency = np.bincount(train, minlength=len(chars))
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 1, False,
    )
    arms = {}
    for name, (codes, lengths) in {
        "TRUE": (true_codes, true_lengths),
        "SHUFFLE": (shuffle_codes, shuffle_lengths),
        "TOKEN": (token_codes, token_lengths),
    }.items():
        arms[name] = run_arm(
            name, train, calibration, test, codes, lengths, args.base_table_bits,
            args.tree_table_bits, args.bloom_bits,
        )
    margins = {
        name: arms[name]["mixed_raw_bpc"] - arms["TRUE"]["mixed_raw_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    allocations = {row["incremental_bytes"] for row in arms.values()}
    gates = {
        "true_gain_ge_0_05": arms["TRUE"]["gain_over_base_raw_bpc"] >= 0.05,
        "true_alpha_positive": arms["TRUE"]["selected_alpha"] > 0.0,
        "controls_not_better_than_true": min(margins.values()) >= 0.0,
        "tree_drop_lt_0_10": max(row["tree_drop_rate"] for row in arms.values()) < 0.10,
        "incremental_bytes_le_512MiB": max(row["incremental_bytes"] for row in arms.values()) <= MAX_INCREMENTAL_BYTES,
        "allocated_bytes_identical": len(allocations) == 1,
        "base_hash_load_lt_0_85": max(row["base_hash_load"] for row in arms.values()) < 0.85,
        "base_hash_drop_lt_0_10": max(row["base_hash_drop_rate"] for row in arms.values()) < 0.10,
        "control_pair_multisets_equal": bool(
            shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"]
        ),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_RAW_CONTEXT_TREE_TO_EXACT_PROJECTION" if all(gates.values()) else "FAIL_RAW_CONTEXT_TREE_MIXER"
    result = {
        "schema": "GLIM4_01_RAW_CONTEXT_TREE_MIXER_V1",
        "verdict": verdict,
        "configuration": {
            **{key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
            "orders": ORDERS.tolist(), "alphas": ALPHAS.tolist(),
            "minimum_count": MIN_COUNT, "shrink": SHRINK,
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[RCTM] train={len(train):,} gain={arms['TRUE']['gain_over_base_raw_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
