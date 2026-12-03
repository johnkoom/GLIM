#!/usr/bin/env python3
"""Oracle: fixed 48/56-bit rolling backoff on 4-01 long misses only.

CAM2 mixed widths 21..63 so short keys filled at 1M. This keeps last-64,
and on miss reads a single fixed width (48 or 56) — still inside 64, not
a 128-bit ledger. Measures true-path long-miss fill and next-bit majority
accuracy vs short20 at 1M and 10M. No official mix until fill grows.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import TABLE_BITS_BY_TRAIN
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_BIT_MID_FILL_ORACLE_1M10M.json"
MID_A = 48
MID_B = 56


@njit
def mask_key(rolling, width):
    bits = (np.uint64(1) << np.uint64(width)) - np.uint64(1)
    return rolling & bits


@njit
def train_mids(ids, codes, lengths, table_bits):
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    long_zero = np.zeros(size, dtype=np.uint32)
    long_one = np.zeros(size, dtype=np.uint32)
    a_keys = np.zeros(size, dtype=np.uint64)
    a_used = np.zeros(size, dtype=np.uint8)
    a_zero = np.zeros(size, dtype=np.uint32)
    a_one = np.zeros(size, dtype=np.uint32)
    b_keys = np.zeros(size, dtype=np.uint64)
    b_used = np.zeros(size, dtype=np.uint8)
    b_zero = np.zeros(size, dtype=np.uint32)
    b_one = np.zeros(size, dtype=np.uint32)
    short_size = 1 << g712.SHORT_ORDER
    short_zero = np.zeros(short_size, dtype=np.uint32)
    short_one = np.zeros(short_size, dtype=np.uint32)
    rolling = np.uint64(0)
    bits_seen = 0
    short_mask = short_size - 1
    for token in ids:
        code = codes[int(token)]
        length = int(lengths[int(token)])
        for start_index in range(length):
            bit = int((code >> np.uint64(length - 1 - start_index)) & np.uint64(1))
            if bits_seen >= g712.LONG_ORDER:
                slot, found = g712.locate_slot(keys, used, rolling, mask)
                if slot >= 0:
                    if not found:
                        used[slot] = 1
                        keys[slot] = rolling
                    if bit == 0:
                        long_zero[slot] += 1
                    else:
                        long_one[slot] += 1
            if bits_seen >= MID_A:
                ka = mask_key(rolling, MID_A)
                sa, fa = g712.locate_slot(a_keys, a_used, ka, mask)
                if sa >= 0:
                    if not fa:
                        a_used[sa] = 1
                        a_keys[sa] = ka
                    if bit == 0:
                        a_zero[sa] += 1
                    else:
                        a_one[sa] += 1
            if bits_seen >= MID_B:
                kb = mask_key(rolling, MID_B)
                sb, fb = g712.locate_slot(b_keys, b_used, kb, mask)
                if sb >= 0:
                    if not fb:
                        b_used[sb] = 1
                        b_keys[sb] = kb
                    if bit == 0:
                        b_zero[sb] += 1
                    else:
                        b_one[sb] += 1
            if bits_seen >= g712.SHORT_ORDER:
                short = int(rolling & np.uint64(short_mask))
                if bit == 0:
                    short_zero[short] += 1
                else:
                    short_one[short] += 1
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
    return (
        keys, used, long_zero, long_one,
        a_keys, a_used, a_zero, a_one,
        b_keys, b_used, b_zero, b_one,
        short_zero, short_one,
    )


@njit
def lookup_pred(keys, used, zero, one, key, mask):
    slot, found = g712.locate_slot(keys, used, key, mask)
    if not found:
        return 0, 0, 0
    total = float(zero[slot] + one[slot])
    if total < 2.0:
        return 1, 0, 0
    pred = 1 if float(one[slot]) >= float(zero[slot]) else 0
    return 1, 1, pred


@njit
def score_true_path(
    ids, codes, lengths, selected,
    keys, used, long_zero, long_one,
    a_keys, a_used, a_zero, a_one,
    b_keys, b_used, b_zero, b_one,
    short_zero, short_one,
):
    mask = len(keys) - 1
    short_mask = len(short_zero) - 1
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    n_sel = 0
    long_hit = 0
    long_miss = 0
    a_hit = 0
    a_ready = 0
    a_ok = 0
    b_hit = 0
    b_ready = 0
    b_ok = 0
    short_ok = 0
    for position in range(len(ids)):
        token = int(ids[position])
        tally = 0
        if cursor < len(selected) and position == int(selected[cursor]):
            tally = 1
            cursor += 1
        code = codes[token]
        length = int(lengths[token])
        for start_index in range(length):
            bit = int((code >> np.uint64(length - 1 - start_index)) & np.uint64(1))
            if tally == 1 and bits_seen >= g712.LONG_ORDER:
                n_sel += 1
                slot, found = g712.locate_slot(keys, used, rolling, mask)
                long_ok = 0
                if found:
                    total = float(long_zero[slot] + long_one[slot])
                    if total >= 2.0:
                        long_ok = 1
                if long_ok == 1:
                    long_hit += 1
                else:
                    long_miss += 1
                    ha, ra, pred_a = lookup_pred(a_keys, a_used, a_zero, a_one, mask_key(rolling, MID_A), mask)
                    a_hit += ha
                    a_ready += ra
                    if ra == 1 and pred_a == bit:
                        a_ok += 1
                    hb, rb, pred_b = lookup_pred(b_keys, b_used, b_zero, b_one, mask_key(rolling, MID_B), mask)
                    b_hit += hb
                    b_ready += rb
                    if rb == 1 and pred_b == bit:
                        b_ok += 1
                    short = int(rolling & np.uint64(short_mask))
                    pred_s = 1 if float(short_one[short]) >= float(short_zero[short]) else 0
                    if pred_s == bit:
                        short_ok += 1
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
    return np.asarray(
        [
            float(n_sel), float(long_hit), float(long_miss),
            float(a_hit), float(a_ready), float(a_ok),
            float(b_hit), float(b_ready), float(b_ok),
            float(short_ok),
        ],
        dtype=np.float64,
    )


def pack_row(score):
    n_sel = float(score[0])
    miss = float(score[2])
    a_ready = float(score[4])
    b_ready = float(score[6])
    return {
        "selected_bits": n_sel,
        "long_hit_rate": float(score[1] / n_sel) if n_sel else 0.0,
        "long_miss_rate": miss / n_sel if n_sel else 0.0,
        "mid48_found_on_miss": float(score[3] / miss) if miss else 0.0,
        "mid48_ready_on_miss": a_ready / miss if miss else 0.0,
        "mid48_acc_when_ready": float(score[5] / a_ready) if a_ready else 0.0,
        "mid56_found_on_miss": float(score[7] / miss) if miss else 0.0,
        "mid56_ready_on_miss": b_ready / miss if miss else 0.0,
        "mid56_acc_when_ready": float(score[8] / b_ready) if b_ready else 0.0,
        "short_acc_on_miss": float(score[9] / miss) if miss else 0.0,
    }


def run_scale(train, val, selected, codes, lengths, table_bits):
    packed = train_mids(train, codes, lengths, table_bits)
    score = score_true_path(val, codes, lengths, selected, *packed)
    return pack_row(score)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    parser.add_argument("--linspace-start", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    result = {
        "schema": "GLIM4_01_BIT_MID_FILL_V1",
        "verdict": "ORACLE_BIT_MID_FILL",
        "config": {"mid_a": MID_A, "mid_b": MID_B},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[FILL] train={n} bits={table_bits}", flush=True)
        row = run_scale(train, val, selected, true_codes, true_lengths, table_bits)
        result["scales"][str(n)] = row
        print(
            f"[FILL] n={n} long_hit={row['long_hit_rate']:.3f} miss={row['long_miss_rate']:.3f} "
            f"m48={row['mid48_ready_on_miss']:.3f}/{row['mid48_acc_when_ready']:.3f} "
            f"m56={row['mid56_ready_on_miss']:.3f}/{row['mid56_acc_when_ready']:.3f} "
            f"short={row['short_acc_on_miss']:.3f}",
            flush=True,
        )
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_BIT_MID_FILL", flush=True)


if __name__ == "__main__":
    main()
