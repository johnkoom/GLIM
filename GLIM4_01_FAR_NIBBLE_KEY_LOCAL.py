#!/usr/bin/env python3
"""GLIM4-01 far-nibble key: splice xor8(char t-8) into the 4-01 64-bit lookup key.

One table, one p_one. Oldest 8 bits of the rolling key are XORed with the far
character's executable xor8. Key width stays 64; order-128 is not opened.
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
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import bit_at, pick_cache
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import xor8_code


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_FAR_NIBBLE_KEY.json"
SCHEMA = "GLIM4_01_FNK_V1"
SEED = 40_104_101
LAG = 8
FAR_SHIFT = np.uint64(56)


@njit
def spliced_key(rolling: np.uint64, far_addr: int) -> np.uint64:
    return rolling ^ (np.uint64(far_addr) << FAR_SHIFT)


@njit
def train_spliced(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    table_bits: int,
    lag: int,
) -> tuple:
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    long_zero = np.zeros(size, dtype=np.uint32)
    long_one = np.zeros(size, dtype=np.uint32)
    short_size = 1 << g712.SHORT_ORDER
    short_zero = np.zeros(short_size, dtype=np.uint32)
    short_one = np.zeros(short_size, dtype=np.uint32)
    rolling = np.uint64(0)
    bits_seen = 0
    inserted = 0
    matched = 0
    dropped = 0
    global_zero = 0
    global_one = 0
    short_mask = short_size - 1
    fps = np.zeros(len(ids), dtype=np.int32)
    for char_index in range(len(ids)):
        token = int(ids[char_index])
        code = codes[token]
        length = int(lengths[token])
        fps[char_index] = xor8_code(code, length)
        far_addr = int(fps[char_index - lag]) if char_index >= lag else 0
        for start_index in range(length):
            bit = bit_at(code, length, start_index)
            if bits_seen >= g712.LONG_ORDER:
                key = spliced_key(rolling, far_addr)
                slot, found = g712.locate_slot(keys, used, key, mask)
                if slot >= 0:
                    if not found:
                        used[slot] = 1
                        keys[slot] = key
                        inserted += 1
                    else:
                        matched += 1
                    if bit == 0:
                        long_zero[slot] += 1
                    else:
                        long_one[slot] += 1
                else:
                    dropped += 1
            if bits_seen >= g712.SHORT_ORDER:
                short = int(rolling & np.uint64(short_mask))
                if bit == 0:
                    short_zero[short] += 1
                else:
                    short_one[short] += 1
            if bit == 0:
                global_zero += 1
            else:
                global_one += 1
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
    stats = np.asarray(
        [inserted, matched, dropped, global_zero, global_one, bits_seen],
        dtype=np.int64,
    )
    return keys, used, long_zero, long_one, short_zero, short_one, stats


@njit
def score_spliced(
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
    lag: int,
    use_splice: int,
) -> np.ndarray:
    mask = len(keys) - 1
    short_mask = len(short_zero) - 1
    global_zero = float(train_stats[3])
    global_one = float(train_stats[4])
    global_p = (global_one + 0.5) / (global_zero + global_one + 1.0)
    rolling = np.uint64(0)
    bits_seen = 0
    loss = 0.0
    scored = 0
    long_hits = 0
    fps = np.zeros(len(ids), dtype=np.int32)
    for char_index in range(len(ids)):
        token = int(ids[char_index])
        code = codes[token]
        length = int(lengths[token])
        fps[char_index] = xor8_code(code, length)
        far_addr = int(fps[char_index - lag]) if (use_splice == 1 and char_index >= lag) else 0
        for start_index in range(length):
            bit = bit_at(code, length, start_index)
            p_one = global_p
            used_model = 0
            if bits_seen >= g712.LONG_ORDER:
                key = spliced_key(rolling, far_addr) if use_splice == 1 else rolling
                slot, found = g712.locate_slot(keys, used, key, mask)
                if found:
                    zero = float(long_zero[slot])
                    one = float(long_one[slot])
                    total = zero + one
                    if total >= 2.0:
                        p_one = (one + 0.5) / (total + 1.0)
                        used_model = 2
                        long_hits += 1
            if used_model == 0 and bits_seen >= g712.SHORT_ORDER:
                short = int(rolling & np.uint64(short_mask))
                zero = float(short_zero[short])
                one = float(short_one[short])
                total = zero + one
                if total >= 1.0:
                    p_one = (one + 0.5) / (total + 1.0)
            if p_one < g712.PROBABILITY_FLOOR:
                p_one = g712.PROBABILITY_FLOOR
            elif p_one > 1.0 - g712.PROBABILITY_FLOOR:
                p_one = 1.0 - g712.PROBABILITY_FLOOR
            chosen = p_one if bit == 1 else 1.0 - p_one
            loss -= math.log2(chosen)
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            scored += 1
    return np.asarray([loss, float(scored), float(len(ids)), float(long_hits)], dtype=np.float64)


def run_arm(name, train, val, codes, lengths, table_bits):
    started = time.perf_counter()
    print(f"[{name}] vanilla vs far-nibble key lag={LAG}", flush=True)
    v_tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *v_model, v_stats = v_tables
    vanilla = score_spliced(val, codes, lengths, *v_model, v_stats, LAG, 0)
    s_tables = train_spliced(train, codes, lengths, table_bits, LAG)
    *s_model, s_stats = s_tables
    spliced = score_spliced(val, codes, lengths, *s_model, s_stats, LAG, 1)
    n_chars = float(vanilla[2])
    result = {
        "arm": name,
        "vanilla_char_bpc": float(vanilla[0] / n_chars),
        "spliced_char_bpc": float(spliced[0] / n_chars),
        "far_gain_bpc": float((vanilla[0] - spliced[0]) / n_chars),
        "vanilla_long_hit_rate": float(vanilla[3] / vanilla[1]),
        "spliced_long_hit_rate": float(spliced[3] / spliced[1]),
        "spliced_dropped": int(s_stats[2]),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} vanilla={result['vanilla_char_bpc']:.4f} "
        f"splice={result['spliced_char_bpc']:.4f} dFar={result['far_gain_bpc']:+.4f} "
        f"hit {result['vanilla_long_hit_rate']:.3f}->{result['spliced_long_hit_rate']:.3f}",
        flush=True,
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=400_000)
    parser.add_argument("--val-chars", type=int, default=8_000)
    parser.add_argument("--local-bits", type=int, default=22)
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
        "TRUE": run_arm("TRUE", train, val, true_codes, true_lengths, args.local_bits),
        "SHUFFLE": run_arm("SHUFFLE", train, val, shuffle_codes, shuffle_lengths, args.local_bits),
        "TOKEN": run_arm("TOKEN", train, val, token_codes, token_lengths, args.local_bits),
    }
    true = arms["TRUE"]
    gates = {
        "far_helps_true": true["far_gain_bpc"] >= 0.02,
        "splice_beats_shuffle": true["spliced_char_bpc"] < arms["SHUFFLE"]["spliced_char_bpc"],
        "splice_beats_token": true["spliced_char_bpc"] < arms["TOKEN"]["spliced_char_bpc"],
        "does_not_hurt_local": true["far_gain_bpc"] >= -0.005,
    }
    passed = all(gates.values())
    verdict = "PASS_FNK_SMOKE_GATES" if passed else "HOLD_FNK_NO_FAR_HELP"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "far_nibble_key_lag8",
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output), "lag": LAG},
        "arms": arms,
        "gates": gates,
        "passed_smoke_gates": passed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
