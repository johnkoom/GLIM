#!/usr/bin/env python3
"""Oracle: after-space next-syllable from previous word ending.

Hard tail is half word-initial. Last-64 after space is useful at 10M, so
we do not drop it. This asks whether the previous word's last 1/2/3
hangul syllables predict the first syllable after space, and whether
that fill/quality grows 1→10 on after-space positions only.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_AFTER_SPACE_CROSS_ORACLE_1M10M.json"
MIN_N = 2
PEAK_FRAC = 0.50
GOLDEN = 0x9E3779B97F4A7C15


def is_space_char(ch):
    return ch in (" ", "\n", "\t", "\r")


def mix_hash(acc, value):
    return ((acc * GOLDEN) ^ (int(value) + 1)) & 0xFFFFFFFFFFFFFFFF


def ending_hash(ids, space_mask, pos, k):
    """Hash the last k non-space tokens before the space at pos-1."""
    acc = 0
    got = 0
    cursor = pos - 2
    while cursor >= 0 and got < k:
        tok = int(ids[cursor])
        if int(space_mask[tok]) == 1:
            cursor -= 1
            continue
        acc = mix_hash(acc, tok)
        got += 1
        cursor -= 1
    if got < k:
        return None
    return acc


def eval_k(train, val, selected, space_mask, k):
    nxt = defaultdict(lambda: defaultdict(int))
    for i in range(2, len(train)):
        if int(space_mask[int(train[i - 1])]) != 1:
            continue
        key = ending_hash(train, space_mask, i, k)
        if key is None:
            continue
        nxt[key][int(train[i])] += 1
    totals = {key: sum(bucket.values()) for key, bucket in nxt.items()}
    eligible = 0
    fill = 0
    peaked = 0
    peaked_hit = 0
    mass_sum = 0.0
    for pos in selected.tolist():
        i = int(pos)
        if i < 2 or int(space_mask[int(val[i - 1])]) != 1:
            continue
        eligible += 1
        key = ending_hash(val, space_mask, i, k)
        if key is None:
            continue
        total = totals.get(key, 0)
        if total < MIN_N:
            continue
        fill += 1
        bucket = nxt[key]
        true = int(val[i])
        mass_sum += bucket.get(true, 0) / total
        best_n = -1
        winner = -1
        for tok, c in bucket.items():
            if c > best_n:
                best_n = c
                winner = tok
        if best_n / total >= PEAK_FRAC:
            peaked += 1
            if winner == true:
                peaked_hit += 1
    return {
        "eligible": eligible,
        "fill_rate": fill / eligible if eligible else 0.0,
        "mean_hist_mass": mass_sum / fill if fill else 0.0,
        "peak_rate": peaked / fill if fill else 0.0,
        "peak_acc": peaked_hit / peaked if peaked else 0.0,
        "n_keys": len(totals),
    }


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
        if is_space_char(ch):
            space_mask[index] = 1
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    result = {
        "schema": "GLIM4_01_AFTER_SPACE_CROSS_V1",
        "verdict": "ORACLE_AFTER_SPACE_CROSS",
        "config": {"min_n": MIN_N, "peak_frac": PEAK_FRAC, "ks": [1, 2, 3]},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[ASC] train={n}", flush=True)
        scale = {}
        for k in (1, 2, 3):
            row = eval_k(train, val, selected, space_mask, k)
            scale[f"k{k}"] = row
            print(
                f"[ASC] n={n} k={k} elig={row['eligible']} fill={row['fill_rate']:.3f} "
                f"hist_p={row['mean_hist_mass']:.3f} peak_acc={row['peak_acc']:.3f} "
                f"peak_rate={row['peak_rate']:.3f} keys={row['n_keys']}",
                flush=True,
            )
        result["scales"][str(n)] = scale
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_AFTER_SPACE_CROSS", flush=True)


if __name__ == "__main__":
    main()
