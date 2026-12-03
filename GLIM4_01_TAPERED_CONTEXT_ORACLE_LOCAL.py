#!/usr/bin/env python3
"""Oracle: tapered context — exact near codewords, cho-only far syllables.

Uniform token 8-grams stay empty-quality. Uniform cho 6-grams fill at 1M.
Hard-tail targets are common types in unseen 64-bit bit-suffixes, so the
address should be exact on the last syllable and partial (onset) on older
ones. Parsed from executable codewords. No 4-01 mix until fill is low at
1M and both fill and accuracy grow 1→10.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import encode_fields
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import encode_codes
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_TAPERED_CONTEXT_ORACLE_1M10M.json"
MIN_N = 2
PEAK_FRAC = 0.50
GOLDEN = 0x9E3779B97F4A7C15
SHAPES = (
    ("F1C4", 1, 4),
    ("F1C6", 1, 6),
    ("F1C8", 1, 8),
    ("F2C4", 2, 4),
)


def mix_hash(acc, value):
    return ((acc * GOLDEN) ^ (int(value) + 1)) & 0xFFFFFFFFFFFFFFFF


def tapered_hash(codes, cho, pos, n_full, n_cho):
    acc = 0
    far = pos - n_full - n_cho
    for offset in range(n_cho):
        acc = mix_hash(acc, int(cho[far + offset]))
    for offset in range(n_full):
        acc = mix_hash(acc, int(codes[pos - n_full + offset]))
    return acc


def eval_shape(train_codes, train_cho, train_ids, val_codes, val_cho, val_ids, selected, n_full, n_cho):
    need = n_full + n_cho
    nxt = defaultdict(lambda: defaultdict(int))
    n = len(train_ids)
    for i in range(need, n):
        key = tapered_hash(train_codes, train_cho, i, n_full, n_cho)
        nxt[key][int(train_ids[i])] += 1
    totals = {key: sum(bucket.values()) for key, bucket in nxt.items()}
    fill = 0
    peaked = 0
    peaked_hit = 0
    mass_sum = 0.0
    eligible = 0
    for pos in selected.tolist():
        i = int(pos)
        if i < need:
            continue
        eligible += 1
        key = tapered_hash(val_codes, val_cho, i, n_full, n_cho)
        total = totals.get(key, 0)
        if total < MIN_N:
            continue
        fill += 1
        bucket = nxt[key]
        true = int(val_ids[i])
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
        "n_full": n_full,
        "n_cho": n_cho,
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
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    val_codes = encode_codes(val, true_codes)
    _vk, val_cho, _vj, _vg = encode_fields(val, true_codes, true_lengths)
    result = {
        "schema": "GLIM4_01_TAPERED_CONTEXT_V1",
        "verdict": "ORACLE_TAPERED_CONTEXT",
        "config": {"min_n": MIN_N, "peak_frac": PEAK_FRAC, "shapes": [name for name, _, _ in SHAPES]},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[TAPER] train={n}", flush=True)
        train_codes = encode_codes(train, true_codes)
        _tk, train_cho, _tj, _tg = encode_fields(train, true_codes, true_lengths)
        scale = {}
        for name, n_full, n_cho in SHAPES:
            row = eval_shape(
                train_codes, train_cho, train, val_codes, val_cho, val, selected, n_full, n_cho,
            )
            scale[name] = row
            print(
                f"[TAPER] n={n} {name} fill={row['fill_rate']:.3f} "
                f"hist_p={row['mean_hist_mass']:.3f} peak_acc={row['peak_acc']:.3f} "
                f"peak_rate={row['peak_rate']:.3f} keys={row['n_keys']}",
                flush=True,
            )
        result["scales"][str(n)] = scale
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_TAPERED_CONTEXT", flush=True)


if __name__ == "__main__":
    main()
