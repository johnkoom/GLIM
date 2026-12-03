#!/usr/bin/env python3
"""Oracle: far 713 prefix paired with the local previous-char prefix.

T64's last layer at the 2nd syllable still puts 0.71 of attention on
distance >= 8 at 10M. CS64 asked whether the nearest 4/8 prefixes name
the next token — they do not, and TOKEN wins. This is a different
address: (prefix8(t-d), prefix8(t-1)) for d in {8,16,32}.

Not X2OV (that was the last two xor8s). Not 4-02 (same bit-index skip).
Not W64CI (not an ID bag). TRUE / frequency-binned SHUFFLE / TOKEN
id-pairs. Mix is licensed only if w2 hist grows 1→10 and TRUE beats
both controls.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CS64_PREFIX_HIST_ORACLE_LOCAL import prefix8, word_index
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_FAR_PAIR_PREFIX_ORACLE.json"
MIN_N = 2
PEAK_FRAC = 0.50
LAGS = (8, 16, 32)
GOLDEN = 0x9E3779B97F4A7C15


def space_mask_of(chars):
    mask = np.zeros(len(chars), dtype=np.int8)
    for index, ch in enumerate(chars):
        if ch in (" ", "\n", "\t", "\r"):
            mask[index] = 1
    return mask


def pair_key(ids, i, lag, kind, p8):
    if i < lag + 1:
        return None
    local = int(ids[i - 1])
    far = int(ids[i - lag])
    if kind == "p8":
        return (int(p8[far]) << 8) | int(p8[local])
    return ((int(far) + 1) * GOLDEN) ^ (int(local) + 1)


def eval_arm(train, val, selected, space_mask, lag, kind, p8):
    needed = set()
    queries = []
    for pos in selected.tolist():
        i = int(pos)
        key = pair_key(val, i, lag, kind, p8)
        if key is None:
            continue
        needed.add(key)
        queries.append((i, key, word_index(val, space_mask, i), int(val[i])))
    nxt = {key: defaultdict(int) for key in needed}
    for i in range(lag + 1, len(train)):
        key = pair_key(train, i, lag, kind, p8)
        bucket = nxt.get(key)
        if bucket is not None:
            bucket[int(train[i])] += 1
    buckets = {"all": [], "w2": [], "w3": []}
    for i, key, wi, true in queries:
        bucket = nxt[key]
        total = sum(bucket.values())
        hist = (bucket.get(true, 0) / total) if total >= MIN_N else None
        peaked = False
        hit = False
        if total >= MIN_N:
            winner, best = max(bucket.items(), key=lambda item: item[1])
            peaked = best / total >= PEAK_FRAC
            hit = peaked and winner == true
        names = ["all"]
        if wi == 2:
            names.append("w2")
        elif wi == 3:
            names.append("w3")
        for name in names:
            buckets[name].append((total >= MIN_N, hist, peaked, hit))

    def pack(rows):
        eligible = len(rows)
        filled = [row for row in rows if row[0]]
        hist_vals = [row[1] for row in filled if row[1] is not None]
        peaked = [row for row in filled if row[2]]
        return {
            "eligible": eligible,
            "fill_rate": len(filled) / eligible if eligible else 0.0,
            "mean_hist_mass": float(sum(hist_vals) / len(hist_vals)) if hist_vals else 0.0,
            "peak_rate": len(peaked) / len(filled) if filled else 0.0,
            "peak_acc": (sum(1 for row in peaked if row[3]) / len(peaked)) if peaked else 0.0,
        }

    return {name: pack(rows) for name, rows in buckets.items()}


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
    space_mask = space_mask_of(chars)
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    true_p8 = np.array([prefix8(true_codes[i], true_lengths[i]) for i in range(len(chars))], dtype=np.int64)
    result = {
        "schema": "GLIM4_01_FAR_PAIR_PREFIX_V1",
        "verdict": "ORACLE_FAR_PAIR_PREFIX",
        "config": {"lags": list(LAGS), "min_n": MIN_N, "peak_frac": PEAK_FRAC},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[FAR] train={n}", flush=True)
        freq = np.bincount(train, minlength=len(chars)).astype(np.int64)
        shuf_codes, shuf_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, freq, 40_164_009, True,
        )
        shuf_p8 = np.array([prefix8(shuf_codes[i], shuf_lengths[i]) for i in range(len(chars))], dtype=np.int64)
        row = {}
        for lag in LAGS:
            for name, kind, p8 in (
                (f"p8_d{lag}", "p8", true_p8),
                (f"p8_d{lag}_shuf", "p8", shuf_p8),
                (f"id_d{lag}", "id", true_p8),
            ):
                stats = eval_arm(train, val, selected, space_mask, lag, kind, p8)
                row[name] = stats
                w2 = stats["w2"]
                print(
                    f"[FAR] n={n} {name} w2 fill={w2['fill_rate']:.3f} "
                    f"hist={w2['mean_hist_mass']:.3f} peak={w2['peak_rate']:.3f} "
                    f"acc={w2['peak_acc']:.3f}",
                    flush=True,
                )
        result["scales"][str(n)] = row
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_FAR_PAIR_PREFIX", flush=True)


if __name__ == "__main__":
    main()
