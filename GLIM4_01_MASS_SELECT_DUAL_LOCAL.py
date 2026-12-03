#!/usr/bin/env python3
"""GLIM4-01 mass-select dual suffix.

4-01 last-64 bit table is unchanged. A second table keys the last 8 character
xor8 fingerprints (character-stride 64-bit) to the next bit. When both hit,
use the table with larger count. No p_one average, no splicing the local key.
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
DEFAULT_OUTPUT = ROOT / "GLIM4_01_MASS_SELECT_DUAL.json"
SCHEMA = "GLIM4_01_MSDS_V1"
SEED = 40_104_301
STRIDE = 8


@njit
def lookup_long(rolling, keys, used, long_zero, long_one):
    mask = len(keys) - 1
    slot, found = g712.locate_slot(keys, used, rolling, mask)
    if not found:
        return 0.5, 0.0
    zero = float(long_zero[slot])
    one = float(long_one[slot])
    total = zero + one
    if total < 2.0:
        return 0.5, 0.0
    return (one + 0.5) / (total + 1.0), total


@njit
def train_stride(ids, codes, lengths, table_bits):
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    zero = np.zeros(size, dtype=np.uint32)
    one = np.zeros(size, dtype=np.uint32)
    packed = np.uint64(0)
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
                    if bit == 0:
                        zero[slot] += 1
                    else:
                        one[slot] += 1
        packed = (packed << np.uint64(8)) | np.uint64(xor8_code(code, length))
    return keys, used, zero, one


@njit
def score_select(
    ids, codes, lengths, keys, used, long_zero, long_one,
    short_zero, short_one, stats,
    s_keys, s_used, s_zero, s_one, use_select,
):
    short_mask = len(short_zero) - 1
    s_mask = len(s_keys) - 1
    global_p = (float(stats[4]) + 0.5) / (float(stats[3] + stats[4]) + 1.0)
    rolling = np.uint64(0)
    packed = np.uint64(0)
    bits_seen = 0
    loss_local = 0.0
    loss_sel = 0.0
    scored = 0
    picked_stride = 0
    for char_index in range(len(ids)):
        token = int(ids[char_index])
        code = codes[token]
        length = int(lengths[token])
        for start_index in range(length):
            bit = bit_at(code, length, start_index)
            p_long, m_long = lookup_long(rolling, keys, used, long_zero, long_one)
            p_one = global_p
            kind = 0
            if bits_seen >= g712.LONG_ORDER and m_long >= 2.0:
                p_one = p_long
                kind = 2
            if kind == 0 and bits_seen >= g712.SHORT_ORDER:
                short = int(rolling & np.uint64(short_mask))
                zero = float(short_zero[short])
                one = float(short_one[short])
                total = zero + one
                if total >= 1.0:
                    p_one = (one + 0.5) / (total + 1.0)
                    kind = 1
            p_local = p_one
            p_sel = p_one
            if use_select == 1 and char_index >= STRIDE:
                slot, found = g712.locate_slot(s_keys, s_used, packed, s_mask)
                m_s = 0.0
                p_s = 0.5
                if found:
                    zero = float(s_zero[slot])
                    one = float(s_one[slot])
                    m_s = zero + one
                    if m_s >= 2.0:
                        p_s = (one + 0.5) / (m_s + 1.0)
                if m_s >= 2.0 and m_s > m_long:
                    p_sel = p_s
                    picked_stride += 1
                elif kind == 2:
                    p_sel = p_long
            if p_local < g712.PROBABILITY_FLOOR:
                p_local = g712.PROBABILITY_FLOOR
            elif p_local > 1.0 - g712.PROBABILITY_FLOOR:
                p_local = 1.0 - g712.PROBABILITY_FLOOR
            if p_sel < g712.PROBABILITY_FLOOR:
                p_sel = g712.PROBABILITY_FLOOR
            elif p_sel > 1.0 - g712.PROBABILITY_FLOOR:
                p_sel = 1.0 - g712.PROBABILITY_FLOOR
            chosen_l = p_local if bit == 1 else 1.0 - p_local
            chosen_s = p_sel if bit == 1 else 1.0 - p_sel
            loss_local -= math.log2(chosen_l)
            loss_sel -= math.log2(chosen_s)
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            scored += 1
        packed = (packed << np.uint64(8)) | np.uint64(xor8_code(code, length))
    return np.asarray(
        [loss_local, loss_sel, float(scored), float(len(ids)), float(picked_stride)],
        dtype=np.float64,
    )


def run_arm(name, train, val, codes, lengths, local_bits, stride_bits):
    started = time.perf_counter()
    print(f"[{name}] MSDS local {local_bits}b stride {stride_bits}b", flush=True)
    keys, used, long_zero, long_one, short_zero, short_one, stats = g713.train_tables_variable(
        train, codes, lengths, local_bits,
    )
    s_keys, s_used, s_zero, s_one = train_stride(train, codes, lengths, stride_bits)
    local_row = score_select(
        val, codes, lengths, keys, used, long_zero, long_one, short_zero, short_one, stats,
        s_keys, s_used, s_zero, s_one, 0,
    )
    sel_row = score_select(
        val, codes, lengths, keys, used, long_zero, long_one, short_zero, short_one, stats,
        s_keys, s_used, s_zero, s_one, 1,
    )
    n_chars = float(local_row[3])
    result = {
        "arm": name,
        "local_char_bpc": float(local_row[0] / n_chars),
        "select_char_bpc": float(sel_row[1] / n_chars),
        "far_gain_bpc": float((local_row[0] - sel_row[1]) / n_chars),
        "stride_pick_rate": float(sel_row[4] / sel_row[2]),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_char_bpc']:.4f} "
        f"sel={result['select_char_bpc']:.4f} dFar={result['far_gain_bpc']:+.4f} "
        f"pick={result['stride_pick_rate']:.3f}",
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
    parser.add_argument("--stride-bits", type=int, default=20)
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
        "TRUE": run_arm("TRUE", train, val, true_codes, true_lengths, args.local_bits, args.stride_bits),
        "SHUFFLE": run_arm("SHUFFLE", train, val, shuffle_codes, shuffle_lengths, args.local_bits, args.stride_bits),
        "TOKEN": run_arm("TOKEN", train, val, token_codes, token_lengths, args.local_bits, args.stride_bits),
    }
    true = arms["TRUE"]
    gates = {
        "far_helps_true": true["far_gain_bpc"] >= 0.02,
        "select_beats_shuffle": true["select_char_bpc"] < arms["SHUFFLE"]["select_char_bpc"],
        "select_beats_token": true["select_char_bpc"] < arms["TOKEN"]["select_char_bpc"],
        "does_not_hurt_local": true["far_gain_bpc"] >= -0.005,
    }
    passed = all(gates.values())
    verdict = "PASS_MSDS_SMOKE_GATES" if passed else "HOLD_MSDS_NO_FAR_HELP"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "mass_select_char_stride8",
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "arms": arms,
        "gates": gates,
        "passed_smoke_gates": passed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
