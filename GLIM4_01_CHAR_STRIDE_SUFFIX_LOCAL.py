#!/usr/bin/env python3
"""GLIM4-01 CSS8: 8-character fingerprint suffix as far backoff into 4-01 bitflow.

Each finished character collapses to an 8-bit XOR of its executable bits.
The last 8 such fingerprints are an exact 64-bit key (character stride, not
bit-order 128). Used only when the local last-64 long table misses.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import bit_at, local_p_one, pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_CHAR_STRIDE_SUFFIX.json"
SCHEMA = "GLIM4_01_CSS8_V1"
SEED = 40_103_901
STRIDE = 8
T64 = {2_000_000: 4.924108, 4_000_000: 4.357859, 10_000_000: 3.991713}


@njit
def char_fingerprint(code: np.uint64, length: int) -> int:
    acc = 0
    for start_index in range(length):
        acc ^= bit_at(code, length, start_index) << (start_index % 8)
    return acc & 255


@njit
def train_stride(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    table_bits: int,
) -> tuple:
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    zero = np.zeros(size, dtype=np.uint32)
    one = np.zeros(size, dtype=np.uint32)
    packed = np.uint64(0)
    inserted = 0
    dropped = 0
    for char_index in range(len(ids)):
        token = int(ids[char_index])
        code = codes[token]
        length = int(lengths[token])
        if char_index >= STRIDE:
            for start_index in range(length):
                bit = bit_at(code, length, start_index)
                slot, found = g712.locate_slot(keys, used, packed, mask)
                if slot >= 0:
                    if not found:
                        used[slot] = 1
                        keys[slot] = packed
                        inserted += 1
                    if bit == 0:
                        zero[slot] += 1
                    else:
                        one[slot] += 1
                else:
                    dropped += 1
        packed = (packed << np.uint64(8)) | np.uint64(char_fingerprint(code, length))
    return keys, used, zero, one, np.asarray([inserted, dropped], dtype=np.int64)


@njit
def score_backoff(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    train_stats: np.ndarray,
    far_keys: np.ndarray,
    far_used: np.ndarray,
    far_zero: np.ndarray,
    far_one: np.ndarray,
    use_far: int,
) -> np.ndarray:
    global_zero = float(train_stats[3])
    global_one = float(train_stats[4])
    global_p = (global_one + 0.5) / (global_zero + global_one + 1.0)
    far_mask = len(far_keys) - 1
    packed = np.uint64(0)
    rolling = np.uint64(0)
    bits_seen = 0
    loss_local = 0.0
    loss_mix = 0.0
    scored = 0
    far_used_n = 0
    long_hits = 0
    for char_index in range(len(ids)):
        token = int(ids[char_index])
        code = codes[token]
        length = int(lengths[token])
        for start_index in range(length):
            bit = bit_at(code, length, start_index)
            p_local, _mass, kind = local_p_one(
                rolling, bits_seen, keys, used, long_zero, long_one,
                short_zero, short_one, global_p,
            )
            p_mix = p_local
            if kind == 2:
                long_hits += 1
            if use_far == 1 and kind != 2 and char_index >= STRIDE:
                slot, found = g712.locate_slot(far_keys, far_used, packed, far_mask)
                if found:
                    fz = float(far_zero[slot])
                    fo = float(far_one[slot])
                    total = fz + fo
                    if total >= 2.0:
                        p_mix = (fo + 0.5) / (total + 1.0)
                        far_used_n += 1
            if p_local < g712.PROBABILITY_FLOOR:
                p_local = g712.PROBABILITY_FLOOR
            elif p_local > 1.0 - g712.PROBABILITY_FLOOR:
                p_local = 1.0 - g712.PROBABILITY_FLOOR
            if p_mix < g712.PROBABILITY_FLOOR:
                p_mix = g712.PROBABILITY_FLOOR
            elif p_mix > 1.0 - g712.PROBABILITY_FLOOR:
                p_mix = 1.0 - g712.PROBABILITY_FLOOR
            chosen_local = p_local if bit == 1 else 1.0 - p_local
            chosen_mix = p_mix if bit == 1 else 1.0 - p_mix
            loss_local -= math.log2(chosen_local)
            loss_mix -= math.log2(chosen_mix)
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            scored += 1
        packed = (packed << np.uint64(8)) | np.uint64(char_fingerprint(code, length))
    return np.asarray(
        [loss_local, loss_mix, float(scored), float(len(ids)), float(far_used_n), float(long_hits)],
        dtype=np.float64,
    )


def run_arm(
    name: str,
    train: np.ndarray,
    val: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    local_bits: int,
    far_bits: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[{name}] local {local_bits}b + css8 {far_bits}b", flush=True)
    keys, used, long_zero, long_one, short_zero, short_one, stats = g713.train_tables_variable(
        train, codes, lengths, local_bits,
    )
    far_keys, far_used, far_zero, far_one, far_stats = train_stride(
        train, codes, lengths, far_bits,
    )
    local_row = score_backoff(
        val, codes, lengths, keys, used, long_zero, long_one, short_zero, short_one,
        stats, far_keys, far_used, far_zero, far_one, 0,
    )
    mix_row = score_backoff(
        val, codes, lengths, keys, used, long_zero, long_one, short_zero, short_one,
        stats, far_keys, far_used, far_zero, far_one, 1,
    )
    n_chars = float(mix_row[3])
    result = {
        "arm": name,
        "local_char_bpc": float(local_row[0] / n_chars),
        "mix_char_bpc": float(mix_row[1] / n_chars),
        "far_gain_bpc": float((local_row[0] - mix_row[1]) / n_chars),
        "far_backoff_rate": float(mix_row[4] / mix_row[2]),
        "local_long_hit_rate": float(mix_row[5] / mix_row[2]),
        "far_inserted": int(far_stats[0]),
        "far_dropped": int(far_stats[1]),
        "far_bytes": int(far_keys.nbytes + far_used.nbytes + far_zero.nbytes + far_one.nbytes),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_char_bpc']:.4f} "
        f"mix={result['mix_char_bpc']:.4f} dFar={result['far_gain_bpc']:+.4f} "
        f"backoff={result['far_backoff_rate']:.3f}",
        flush=True,
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=400_000)
    parser.add_argument("--val-chars", type=int, default=8_000)
    parser.add_argument("--local-bits", type=int, default=22)
    parser.add_argument("--far-bits", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = payload["train"].astype(np.int64, copy=False)[: args.train_chars]
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    frequency = np.bincount(train, minlength=len(chars))
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    token_codes, token_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 200, False,
    )
    arms = {
        "TRUE": run_arm("TRUE", train, val, true_codes, true_lengths, args.local_bits, args.far_bits),
        "SHUFFLE": run_arm("SHUFFLE", train, val, shuffle_codes, shuffle_lengths, args.local_bits, args.far_bits),
        "TOKEN": run_arm("TOKEN", train, val, token_codes, token_lengths, args.local_bits, args.far_bits),
    }
    true = arms["TRUE"]
    gates = {
        "far_helps_true": true["far_gain_bpc"] >= 0.02,
        "mix_beats_shuffle": true["mix_char_bpc"] < arms["SHUFFLE"]["mix_char_bpc"],
        "mix_beats_token": true["mix_char_bpc"] < arms["TOKEN"]["mix_char_bpc"],
        "does_not_hurt_local": true["far_gain_bpc"] >= -0.005,
    }
    passed = all(gates.values())
    t64 = T64.get(args.train_chars)
    verdict = "PASS_CSS8_SMOKE_GATES" if passed else "HOLD_CSS8_NO_FAR_HELP"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "char_stride_suffix8_backoff",
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "t64_reference_projected_bpc": t64,
        "arms": arms,
        "gates": gates,
        "passed_smoke_gates": passed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
