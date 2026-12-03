#!/usr/bin/env python3
"""Oracle: 4-01 true-path bit NLL by GLIM field phase, after-space vs mid-word."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import TABLE_BITS_BY_TRAIN
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import bit_at, field_phase, pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_SPACE_PHASE_LOSS_ORACLE_1M10M.json"
N_PHASE = 8


@njit
def score_phase(
    ids, codes, lengths, selected_positions,
    keys, used, long_zero, long_one, short_zero, short_one, stats,
    space_mask,
):
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    n_space = 0
    n_mid = 0
    space_nll = np.zeros(N_PHASE, dtype=np.float64)
    mid_nll = np.zeros(N_PHASE, dtype=np.float64)
    space_bits = np.zeros(N_PHASE, dtype=np.float64)
    mid_bits = np.zeros(N_PHASE, dtype=np.float64)
    space_char = 0.0
    mid_char = 0.0

    global_p = (float(stats[4]) + 0.5) / (float(stats[3] + stats[4]) + 1.0)
    for position in range(len(ids)):
        token = int(ids[position])
        code = codes[token]
        length = int(lengths[token])
        after_space = 1 if position > 0 and int(space_mask[int(ids[position - 1])]) == 1 else 0
        take = 0
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
            take = 1
            if after_space == 1:
                n_space += 1
            else:
                n_mid += 1
        char_nll = 0.0
        for start_index in range(length):
            bit = bit_at(code, length, start_index)
            p_one = global_p
            if bits_seen >= g712.LONG_ORDER:
                slot, found = g712.locate_slot(keys, used, rolling, len(keys) - 1)
                if found:
                    zero = float(long_zero[slot])
                    one = float(long_one[slot])
                    total = zero + one
                    if total >= 2.0:
                        p_one = (one + 0.5) / (total + 1.0)
                    else:
                        found = False
                if not found and bits_seen >= g712.SHORT_ORDER:
                    short = int(rolling & np.uint64(len(short_zero) - 1))
                    zero = float(short_zero[short])
                    one = float(short_one[short])
                    total = zero + one
                    if total >= 1.0:
                        p_one = (one + 0.5) / (total + 1.0)
            elif bits_seen >= g712.SHORT_ORDER:
                short = int(rolling & np.uint64(len(short_zero) - 1))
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
            nll = -math.log2(chosen)
            phase = field_phase(code, length, start_index)
            if take == 1:
                char_nll += nll
                if after_space == 1:
                    space_nll[phase] += nll
                    space_bits[phase] += 1.0
                else:
                    mid_nll[phase] += nll
                    mid_bits[phase] += 1.0
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
        if take == 1:
            if after_space == 1:
                space_char += char_nll
            else:
                mid_char += char_nll
            cursor += 1
    return n_space, n_mid, space_char, mid_char, space_nll, mid_nll, space_bits, mid_bits


def pack_side(n, char_sum, phase_nll, phase_bits):
    nf = float(n) if n else 1.0
    phases = []
    for i in range(N_PHASE):
        bits = float(phase_bits[i])
        nll = float(phase_nll[i])
        phases.append({
            "bit_n": bits,
            "char_share": nll / nf,
            "mean_bit": nll / bits if bits else 0.0,
        })
    return {"n": float(n), "char_bpc": char_sum / nf, "phase": phases}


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
    space_mask = np.zeros(len(chars), dtype=np.int8)
    for index, ch in enumerate(chars):
        if ch in (" ", "\n", "\t", "\r"):
            space_mask[index] = 1
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    names = ["kind/special", "cho_len", "cho", "jung_len", "jung", "jong_len", "jong", "tail"]
    result = {
        "schema": "GLIM4_01_SPACE_PHASE_LOSS_V1",
        "verdict": "ORACLE_SPACE_PHASE_LOSS",
        "phase_names": names,
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[SPH] train={n}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        n_space, n_mid, space_char, mid_char, space_nll, mid_nll, space_bits, mid_bits = score_phase(
            val, true_codes, true_lengths, selected, *model, stats, space_mask,
        )
        row = {
            "after_space": pack_side(n_space, space_char, space_nll, space_bits),
            "mid_word": pack_side(n_mid, mid_char, mid_nll, mid_bits),
        }
        result["scales"][str(n)] = row
        print(f"[SPH] n={n} space_bpc={row['after_space']['char_bpc']:.4f} mid_bpc={row['mid_word']['char_bpc']:.4f}", flush=True)
        for i, name in enumerate(names):
            print(
                f"[SPH]   {name}: space={row['after_space']['phase'][i]['char_share']:.3f} "
                f"mid={row['mid_word']['phase'][i]['char_share']:.3f}",
                flush=True,
            )
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_SPACE_PHASE_LOSS", flush=True)


if __name__ == "__main__":
    main()
