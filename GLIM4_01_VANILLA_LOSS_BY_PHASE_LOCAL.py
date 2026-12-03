#!/usr/bin/env python3
"""Where vanilla 4-01 actually pays: first bit, field phase, start_index buckets."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import bit_at, field_phase, pick_cache


@njit
def score_by_pos(ids, codes, lengths, keys, used, long_zero, long_one, short_zero, short_one, stats):
    mask = len(keys) - 1
    short_mask = len(short_zero) - 1
    global_p = (float(stats[4]) + 0.5) / (float(stats[3] + stats[4]) + 1.0)
    rolling = np.uint64(0)
    bits_seen = 0
    n = 0
    for token in ids:
        n += int(lengths[int(token)])
    nll = np.zeros(n, dtype=np.float64)
    start_idx = np.zeros(n, dtype=np.int16)
    phase = np.zeros(n, dtype=np.int16)
    used_m = np.zeros(n, dtype=np.int8)
    cursor = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for start_index in range(length):
            bit = bit_at(code, length, start_index)
            p_one = global_p
            model = 0
            if bits_seen >= g712.LONG_ORDER:
                slot, found = g712.locate_slot(keys, used, rolling, mask)
                if found:
                    zero = float(long_zero[slot])
                    one = float(long_one[slot])
                    total = zero + one
                    if total >= 2.0:
                        p_one = (one + 0.5) / (total + 1.0)
                        model = 2
            if model == 0 and bits_seen >= g712.SHORT_ORDER:
                short = int(rolling & np.uint64(short_mask))
                zero = float(short_zero[short])
                one = float(short_one[short])
                total = zero + one
                if total >= 1.0:
                    p_one = (one + 0.5) / (total + 1.0)
                    model = 1
            if p_one < g712.PROBABILITY_FLOOR:
                p_one = g712.PROBABILITY_FLOOR
            elif p_one > 1.0 - g712.PROBABILITY_FLOOR:
                p_one = 1.0 - g712.PROBABILITY_FLOOR
            chosen = p_one if bit == 1 else 1.0 - p_one
            nll[cursor] = -math.log2(chosen)
            start_idx[cursor] = start_index
            phase[cursor] = field_phase(code, length, start_index)
            used_m[cursor] = model
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            cursor += 1
    return nll, start_idx, phase, used_m


def main() -> None:
    payload = np.load(pick_cache(), allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = payload["train"].astype(np.int64, copy=False)[:400_000]
    val = payload["val"].astype(np.int64, copy=False)[:8_000]
    codes, lengths, _ = g713.true_codewords(chars)
    tables = g713.train_tables_variable(train, codes, lengths, 22)
    *model, stats = tables
    nll, start_idx, phase, used_m = score_by_pos(val, codes, lengths, *model, stats)
    n_chars = float(len(val))
    print(f"char_bpc={float(nll.sum()) / n_chars:.4f} bits={len(nll)}", flush=True)

    def dump(title, mask):
        if not np.any(mask):
            print(f"{title} empty")
            return
        chunk = nll[mask]
        print(
            f"{title} n={int(mask.sum())} mean_bit={float(chunk.mean()):.4f} "
            f"char_share={float(chunk.sum()) / n_chars:.4f} frac={mask.mean():.3f}",
            flush=True,
        )

    dump("start0", start_idx == 0)
    dump("start1", start_idx == 1)
    dump("start2_4", (start_idx >= 2) & (start_idx <= 4))
    dump("start5p", start_idx >= 5)
    for value in range(8):
        dump(f"phase{value}", phase == value)
    dump("long", used_m == 2)
    dump("short", used_m == 1)
    dump("global", used_m == 0)

    by_start = defaultdict(list)
    for loss, index in zip(nll.tolist(), start_idx.tolist()):
        bucket = index if index <= 12 else 13
        by_start[bucket].append(loss)
    print("start_index mean_bit:", flush=True)
    for bucket in sorted(by_start):
        vals = np.asarray(by_start[bucket], dtype=np.float64)
        label = str(bucket) if bucket <= 12 else "13+"
        print(f"  {label}: n={len(vals)} mean={vals.mean():.4f} char_share={vals.sum() / n_chars:.4f}", flush=True)


if __name__ == "__main__":
    main()
