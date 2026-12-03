#!/usr/bin/env python3
"""Oracle: character-synchronous 713 prefixes as a long-horizon key.

4-01 last-64 bits cover ~2.75 characters. T64's mid-word slope uses a
64-character window. This does not grow that 64-bit stream suffix. It
asks whether packing each character's leading 8 executable bits
(kind + cho_len + first strokes) for the last 4/8 characters names the
next token on the mid-word slices (w2, w3) and whether that hist grows
1→10 / 10→30.

TRUE uses real 713 prefixes. SHUFFLE uses frequency-binned permuted
codewords. TOKEN uses the last 4/8 token ids. Not CHO_FIXED (that was
cho-identity n-grams, no TOKEN/SHUFFLE, not mid-word gated). Not W64CI
(not a 64-id cache mix).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from glim_encoder import CHO_LEN_BITS


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_CS64_PREFIX_HIST_ORACLE.json"
MIN_N = 2
PEAK_FRAC = 0.50
GOLDEN = 0x9E3779B97F4A7C15


def space_mask_of(chars):
    mask = np.zeros(len(chars), dtype=np.int8)
    for index, ch in enumerate(chars):
        if ch in (" ", "\n", "\t", "\r"):
            mask[index] = 1
    return mask


def word_index(ids, space_mask, position):
    if position <= 0:
        return 1
    idx = 1
    cursor = position - 1
    while cursor >= 0:
        if int(space_mask[int(ids[cursor])]) == 1:
            break
        idx += 1
        cursor -= 1
        if idx > 12:
            break
    return idx


def prefix8(code, length):
    length = int(length)
    if length <= 0:
        return 0
    if length >= 8:
        return int((int(code) >> (length - 8)) & 255)
    return int(int(code) << (8 - length)) & 255


def cho_len_of(code, length):
    length = int(length)
    if length <= CHO_LEN_BITS:
        return 0
    if int((int(code) >> (length - 1)) & 1) == 0:
        return 0
    value = 0
    for offset in range(CHO_LEN_BITS):
        value = (value << 1) | int((int(code) >> (length - 1 - (1 + offset))) & 1)
    return value


def mix_hash(acc, value):
    return ((acc * GOLDEN) ^ (int(value) + 1)) & 0xFFFFFFFFFFFFFFFF


def key_at(ids, i, k, kind, p8, clen):
    if i < k:
        return None
    if kind == "p8":
        acc = 0
        for j in range(k):
            acc = (acc << 8) | int(p8[int(ids[i - k + j])])
        return acc
    if kind == "clen":
        acc = 0
        for j in range(k):
            acc = (acc << 6) | (int(clen[int(ids[i - k + j])]) & 63)
        return acc
    acc = 0
    for j in range(k):
        acc = mix_hash(acc, int(ids[i - k + j]))
    return acc


def eval_arm(train, val, selected, space_mask, k, kind, p8, clen):
    needed = set()
    queries = []
    for pos in selected.tolist():
        i = int(pos)
        if i < k:
            continue
        key = key_at(val, i, k, kind, p8, clen)
        needed.add(key)
        queries.append((i, key, word_index(val, space_mask, i), int(val[i])))
    nxt = {key: defaultdict(int) for key in needed}
    for i in range(k, len(train)):
        key = key_at(train, i, k, kind, p8, clen)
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
            "n_query_keys": len(needed),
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
    true_cl = np.array([cho_len_of(true_codes[i], true_lengths[i]) for i in range(len(chars))], dtype=np.int64)
    arms = (
        ("p8_k4", 4, "p8", "true"),
        ("p8_k8", 8, "p8", "true"),
        ("clen_k8", 8, "clen", "true"),
        ("id_k4", 4, "id", "token"),
        ("id_k8", 8, "id", "token"),
        ("p8_k8_shuf", 8, "p8", "shuffle"),
    )
    result = {
        "schema": "GLIM4_01_CS64_PREFIX_HIST_V1",
        "verdict": "ORACLE_CS64_PREFIX_HIST",
        "config": {"min_n": MIN_N, "peak_frac": PEAK_FRAC},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[CS64] train={n}", flush=True)
        freq = np.bincount(train, minlength=len(chars)).astype(np.int64)
        shuf_codes, shuf_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, freq, 40_164_008, True,
        )
        shuf_p8 = np.array([prefix8(shuf_codes[i], shuf_lengths[i]) for i in range(len(chars))], dtype=np.int64)
        row = {}
        for name, k, kind, source in arms:
            p8 = shuf_p8 if source == "shuffle" else true_p8
            stats = eval_arm(train, val, selected, space_mask, k, kind, p8, true_cl)
            row[name] = stats
            w2 = stats["w2"]
            w3 = stats["w3"]
            print(
                f"[CS64] n={n} {name} w2 fill={w2['fill_rate']:.3f} hist={w2['mean_hist_mass']:.3f} "
                f"peak={w2['peak_rate']:.3f} | w3 fill={w3['fill_rate']:.3f} hist={w3['mean_hist_mass']:.3f}",
                flush=True,
            )
        result["scales"][str(n)] = row
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_CS64_PREFIX_HIST", flush=True)


if __name__ == "__main__":
    main()
