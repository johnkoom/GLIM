#!/usr/bin/env python3
"""Oracle: do long exact codeword n-grams stay empty at 1M and fill at 10M?

Not CDSA longest-match (that finds frequent k≈5). Fixed k in {6,8,12}.
Not xor8. Reports fill (train count>=2) and next-token peaked accuracy
on the locked 1024 far positions. No 4-01 mix yet.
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
DEFAULT_OUTPUT = ROOT / "GLIM4_01_RARE_NGRAM_FILL_ORACLE_1M10M.json"
MIN_N = 2
PEAK_FRAC = 0.5
GOLDEN = 0x9E3779B97F4A7C15


def gram_hash(ids, start, k):
    acc = 0
    for offset in range(k):
        acc = ((acc * GOLDEN) ^ (int(ids[start + offset]) + 1)) & 0xFFFFFFFFFFFFFFFF
    return acc


def build_counts(train, k):
    nxt = defaultdict(lambda: defaultdict(int))
    n = len(train)
    for i in range(k, n):
        key = gram_hash(train, i - k, k)
        nxt[key][int(train[i])] += 1
    totals = {key: sum(bucket.values()) for key, bucket in nxt.items()}
    return nxt, totals


def eval_scale(train, val, selected, k):
    nxt, totals = build_counts(train, k)
    fill = 0
    peaked = 0
    peaked_hit = 0
    mass_sum = 0.0
    eligible = 0
    for pos in selected.tolist():
        i = int(pos)
        if i < k:
            continue
        eligible += 1
        key = gram_hash(val, i - k, k)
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
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    result = {
        "schema": "GLIM4_01_RARE_NGRAM_FILL_V1",
        "verdict": "ORACLE_RARE_NGRAM_FILL",
        "config": {"min_n": MIN_N, "peak_frac": PEAK_FRAC, "ks": [6, 8, 12]},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[FILL] train={n}", flush=True)
        scale = {}
        for k in (6, 8, 12):
            row = eval_scale(train, val, selected, k)
            scale[f"k{k}"] = row
            print(
                f"[FILL] n={n} k={k} fill={row['fill_rate']:.3f} "
                f"hist_p={row['mean_hist_mass']:.3f} peak_acc={row['peak_acc']:.3f} "
                f"peak_rate={row['peak_rate']:.3f} keys={row['n_keys']}",
                flush=True,
            )
        result["scales"][str(n)] = scale
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_RARE_NGRAM_FILL", flush=True)


if __name__ == "__main__":
    main()
