#!/usr/bin/env python3
"""Oracle: last-64 key → next-char collision at hole vs rank-1 points.

4-01 may not grow the 64-bit exact suffix. If hole keys already have
high next-char entropy in train, that leftover is information-theoretically
outside the allowed body class. Same 1024 linspace, not a body.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit, types
from numba.typed import Dict

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_KEY_COLLISION_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"


@njit
def boundary_rollings(ids, codes, lengths, selected):
    rolling = np.uint64(0)
    bits_seen = 0
    keys = np.zeros(len(selected), dtype=np.uint64)
    ready = np.zeros(len(selected), dtype=np.uint8)
    cursor = 0
    for position in range(len(ids)):
        if cursor < len(selected) and position == int(selected[cursor]):
            keys[cursor] = rolling
            ready[cursor] = 1 if bits_seen >= g712.LONG_ORDER else 0
            cursor += 1
        token = int(ids[position])
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return keys, ready


@njit
def count_nexts(ids, codes, lengths, key_to_slot, n_slots, vocab):
    totals = np.zeros(n_slots, dtype=np.int64)
    counts = np.zeros((n_slots, vocab), dtype=np.int32)
    rolling = np.uint64(0)
    bits_seen = 0
    for position in range(len(ids) - 1):
        if bits_seen >= g712.LONG_ORDER and rolling in key_to_slot:
            slot = int(key_to_slot[rolling])
            nxt = int(ids[position])
            counts[slot, nxt] += 1
            totals[slot] += 1
        token = int(ids[position])
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return totals, counts


def entropy_of(row):
    total = float(row.sum())
    if total <= 0:
        return 0.0, 0, 0.0
    mass = row[row > 0].astype(np.float64)
    p = mass / total
    ent = float(-(p * np.log2(p)).sum())
    peak = float(mass.max() / total)
    return ent, int((row > 0).sum()), peak


def pack_slice(mask, totals, counts, true_ids, slots, ready):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {"n": 0.0}
    ents = []
    distincts = []
    peaks = []
    matches = []
    p_true = []
    ready_n = 0.0
    for row in idx.tolist():
        if int(ready[row]) == 0:
            continue
        ready_n += 1.0
        slot = int(slots[row])
        ent, dist, peak = entropy_of(counts[slot])
        ents.append(ent)
        distincts.append(dist)
        peaks.append(peak)
        matches.append(int(totals[slot]))
        total = float(totals[slot])
        p_true.append(float(counts[slot, int(true_ids[row])] / total) if total > 0 else 0.0)
    if not ents:
        return {"n": float(len(idx)), "ready_n": 0.0}
    arr_m = np.asarray(matches, dtype=np.float64)
    return {
        "n": float(len(idx)),
        "ready_n": ready_n,
        "mean_matches": float(arr_m.mean()),
        "median_matches": float(np.median(arr_m)),
        "mean_distinct_next": float(np.mean(distincts)),
        "mean_entropy": float(np.mean(ents)),
        "mean_peak": float(np.mean(peaks)),
        "mean_p_true": float(np.mean(p_true)),
        "zero_match_rate": float((arr_m == 0).mean()),
        "p_true_ge_half": float((np.asarray(p_true) >= 0.5).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    points = np.load(args.points)
    chars = [str(value) for value in payload["chars"].tolist()]
    val = payload["val"].astype(np.int64, copy=False)[:200_000]
    selected = points["selected"].astype(np.int64, copy=False)
    labels = points["labels"]
    word_idx = points["word_idx"]
    t64_rank = points["t64_rank"]
    g30 = points["rank_30000000"]
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    keys, ready = boundary_rollings(val, true_codes, true_lengths, selected)
    unique, slots = np.unique(keys, return_inverse=True)
    key_to_slot = Dict.empty(key_type=types.uint64, value_type=types.int32)
    for index, key in enumerate(unique.tolist()):
        key_to_slot[np.uint64(key)] = np.int32(index)
    true_ids = val[selected]
    hole = (g30 >= 11.0) & (t64_rank <= 10.0)
    slices = {
        "all": np.ones(len(selected), dtype=bool),
        "rank1": g30 <= 1.0,
        "tail": g30 >= 11.0,
        "hole": hole,
        "hole_novel": hole & (labels == 3),
        "hole_far": hole & (labels == 2),
        "hole_after_space": hole & (labels == 3) & (word_idx == 1),
        "t64_r1": t64_rank <= 1.0,
    }
    result = {
        "schema": "GLIM4_01_KEY_COLLISION_V1",
        "verdict": "ORACLE_KEY_COLLISION",
        "unique_keys": int(len(unique)),
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000, 30_000_000):
        print(f"[KC] train={n}", flush=True)
        train = payload["train"].astype(np.int64, copy=False)[:n]
        totals, counts = count_nexts(
            train, true_codes, true_lengths, key_to_slot, len(unique), len(chars),
        )
        row = {name: pack_slice(mask, totals, counts, true_ids, slots, ready) for name, mask in slices.items()}
        result["scales"][str(n)] = row
        h = row["hole"]
        r = row["rank1"]
        print(
            f"[KC] n={n} hole H={h.get('mean_entropy')} p={h.get('mean_p_true')} "
            f"match={h.get('mean_matches')} | r1 H={r.get('mean_entropy')} "
            f"p={r.get('mean_p_true')} match={r.get('mean_matches')}",
            flush=True,
        )
        del train, totals, counts
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_KEY_COLLISION", flush=True)


if __name__ == "__main__":
    main()
