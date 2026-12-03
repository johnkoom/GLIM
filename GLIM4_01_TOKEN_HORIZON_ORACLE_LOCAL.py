#!/usr/bin/env python3
"""Oracle: hole-key leftover vs TOKEN n-gram horizon.

ctx4 T64 slope already matched 4-01. last-64 bits hold ~3 characters.
Asks how many previous *token IDs* are needed to drop hole H(next)
to rank-1 level. Not a body. TOKEN n-gram tables stay forbidden.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from numba import njit, types
from numba.typed import Dict

from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_TOKEN_HORIZON_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"
KS = (1, 2, 3, 4, 8, 16, 32, 64)
PRIME = np.uint64(1_000_003)


@njit
def gram_hash(ids, pos, k):
    if pos < k:
        return np.uint64(0), np.uint8(0)
    h = np.uint64(0)
    start = pos - k
    for index in range(k):
        h = h * PRIME + np.uint64(int(ids[start + index]) + 1)
    return h, np.uint8(1)


@njit
def val_hashes(ids, selected, k):
    out = np.zeros(len(selected), dtype=np.uint64)
    ok = np.zeros(len(selected), dtype=np.uint8)
    for index in range(len(selected)):
        h, ready = gram_hash(ids, int(selected[index]), k)
        out[index] = h
        ok[index] = ready
    return out, ok


@njit
def count_grams(ids, key_to_slot, k, n_slots, vocab):
    totals = np.zeros(n_slots, dtype=np.int64)
    counts = np.zeros((n_slots, vocab), dtype=np.int32)
    for pos in range(k, len(ids)):
        h, ready = gram_hash(ids, pos, k)
        if ready == 0 or h not in key_to_slot:
            continue
        slot = int(key_to_slot[h])
        nxt = int(ids[pos])
        counts[slot, nxt] += 1
        totals[slot] += 1
    return totals, counts


def entropy_of(row):
    total = float(row.sum())
    if total <= 0:
        return 0.0, 0.0, 0
    mass = row[row > 0].astype(np.float64)
    p = mass / total
    return float(-(p * np.log2(p)).sum()), total, int(len(mass))


def pack_slice(mask, ready, slots, totals, counts, true_ids):
    idx = [i for i in np.flatnonzero(mask).tolist() if int(ready[i]) == 1]
    if not idx:
        return {"n": 0.0}
    ents = []
    p_true = []
    matches = []
    distincts = []
    for i in idx:
        slot = int(slots[i])
        ent, total, dist = entropy_of(counts[slot])
        if total <= 0:
            continue
        ents.append(ent)
        p_true.append(float(counts[slot, int(true_ids[i])] / total))
        matches.append(total)
        distincts.append(dist)
    if not ents:
        return {"n": float(len(idx)), "ready_n": float(len(idx)), "matched_n": 0.0}
    return {
        "n": float(len(idx)),
        "matched_n": float(len(ents)),
        "mean_entropy": float(np.mean(ents)),
        "mean_p_true": float(np.mean(p_true)),
        "mean_matches": float(np.mean(matches)),
        "mean_distinct": float(np.mean(distincts)),
    }


def decode_ctx(chars, ids, pos, left=12):
    start = max(0, pos - left)
    prev = "".join(chars[int(ids[i])] for i in range(start, pos))
    tgt = chars[int(ids[pos])]
    return prev.replace("\n", "↵").replace("\t", "⇥"), tgt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=30_000_000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    points = np.load(args.points)
    chars = [str(value) for value in payload["chars"].tolist()]
    val = payload["val"].astype(np.int64, copy=False)[:200_000]
    train = payload["train"].astype(np.int64, copy=False)[: args.train_chars]
    selected = points["selected"].astype(np.int64, copy=False)
    labels = points["labels"]
    word_idx = points["word_idx"]
    t64_rank = points["t64_rank"]
    g30 = points["rank_30000000"]
    true_ids = val[selected]
    hole = (g30 >= 11.0) & (t64_rank <= 10.0)
    slices = {
        "all": np.ones(len(selected), dtype=bool),
        "rank1": g30 <= 1.0,
        "hole": hole,
        "hole_novel": hole & (labels == 3),
        "hole_after_space": hole & (labels == 3) & (word_idx == 1),
    }
    result = {
        "schema": "GLIM4_01_TOKEN_HORIZON_V1",
        "verdict": "ORACLE_TOKEN_HORIZON",
        "train_chars": args.train_chars,
        "ks": list(KS),
        "horizons": {},
        "hole_examples": [],
        "elapsed_seconds": 0.0,
    }
    hole_idx = np.flatnonzero(hole).tolist()[:12]
    for i in hole_idx:
        pos = int(selected[i])
        prev, tgt = decode_ctx(chars, val, pos)
        result["hole_examples"].append({
            "pos": pos,
            "label": int(labels[i]),
            "word_idx": int(word_idx[i]),
            "g_rank": float(g30[i]),
            "t64_rank": float(t64_rank[i]),
            "ctx": prev,
            "tgt": tgt,
        })
    for k in KS:
        hashes, ready = val_hashes(val, selected, k)
        unique, slots = np.unique(hashes, return_inverse=True)
        key_to_slot = Dict.empty(key_type=types.uint64, value_type=types.int32)
        for index, key in enumerate(unique.tolist()):
            if int(key) == 0 and k > 0:
                continue
            key_to_slot[np.uint64(key)] = np.int32(index)
        print(f"[TH] k={k} unique={len(unique)}", flush=True)
        totals, counts = count_grams(train, key_to_slot, k, len(unique), len(chars))
        row = {name: pack_slice(mask, ready, slots, totals, counts, true_ids) for name, mask in slices.items()}
        result["horizons"][str(k)] = row
        h = row["hole"]
        r = row["rank1"]
        print(
            f"[TH] k={k} hole H={h.get('mean_entropy')} p={h.get('mean_p_true')} "
            f"| r1 H={r.get('mean_entropy')} p={r.get('mean_p_true')}",
            flush=True,
        )
        del totals, counts
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_TOKEN_HORIZON", flush=True)


if __name__ == "__main__":
    main()
