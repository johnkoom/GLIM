#!/usr/bin/env python3
"""Oracle: hangul_far n-gram fill/hist at 1M/10M/30M.

CS64 was w2/w3 not far-labeled. TOKEN_HORIZON was 30M holes only.
This asks whether exact k-grams on far-copy points have the Δg>0.40
shape, and whether TRUE 713 prefix8 owns that vs SHUFFLE/TOKEN.

Not a body. TOKEN n-gram tables stay forbidden.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit, types
from numba.typed import Dict

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import SEED
from GLIM4_01_CS64_PREFIX_HIST_ORACLE_LOCAL import prefix8
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_FAR_KGRAM_SCALE_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"
KS = (4, 8)
SCALES = (1_000_000, 10_000_000, 30_000_000)
MIN_N = 2
PRIME = np.uint64(1_000_003)


@njit
def stream_hash(stream, pos, k):
    if pos < k:
        return np.uint64(0), np.uint8(0)
    h = np.uint64(0)
    start = pos - k
    for index in range(k):
        h = h * PRIME + np.uint64(int(stream[start + index]) + 1)
    return h, np.uint8(1)


@njit
def val_hashes(stream, selected, k):
    out = np.zeros(len(selected), dtype=np.uint64)
    ok = np.zeros(len(selected), dtype=np.uint8)
    for index in range(len(selected)):
        h, ready = stream_hash(stream, int(selected[index]), k)
        out[index] = h
        ok[index] = ready
    return out, ok


@njit
def count_needed(key_stream, next_ids, key_to_slot, k, n_slots, vocab):
    totals = np.zeros(n_slots, dtype=np.int64)
    counts = np.zeros((n_slots, vocab), dtype=np.int32)
    for pos in range(k, len(key_stream)):
        h, ready = stream_hash(key_stream, pos, k)
        if ready == 0 or h not in key_to_slot:
            continue
        slot = int(key_to_slot[h])
        nxt = int(next_ids[pos])
        counts[slot, nxt] += 1
        totals[slot] += 1
    return totals, counts


def pack(mask, ready, slots, totals, counts, true_ids):
    idx = [i for i in np.flatnonzero(mask).tolist() if int(ready[i]) == 1]
    if not idx:
        return {"n": 0.0}
    filled = 0
    hist = []
    p_true = []
    matches = []
    for i in idx:
        slot = int(slots[i])
        total = int(totals[slot])
        if total < MIN_N:
            continue
        filled += 1
        tgt = int(true_ids[i])
        p = float(counts[slot, tgt] / total)
        hist.append(p)
        p_true.append(p)
        matches.append(total)
    n = float(len(idx))
    return {
        "n": n,
        "fill_rate": filled / n if n else 0.0,
        "matched_n": float(filled),
        "mean_hist": float(np.mean(hist)) if hist else 0.0,
        "mean_matches": float(np.mean(matches)) if matches else 0.0,
    }


def encode_p8(ids, p8):
    out = np.empty(len(ids), dtype=np.int64)
    for i in range(len(ids)):
        out[i] = int(p8[int(ids[i])])
    return out


def score_stream(train_keys, train_ids, val_keys, selected, true_ids, masks, k, vocab):
    hashes, ready = val_hashes(val_keys, selected, k)
    unique, slots = np.unique(hashes, return_inverse=True)
    key_to_slot = Dict.empty(key_type=types.uint64, value_type=types.int32)
    for index, key in enumerate(unique.tolist()):
        key_to_slot[np.uint64(int(key))] = np.int32(index)
    totals, counts = count_needed(train_keys, train_ids, key_to_slot, k, len(unique), vocab)
    return {name: pack(mask, ready, slots, totals, counts, true_ids) for name, mask in masks.items()}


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
    vocab = len(chars)
    val = payload["val"].astype(np.int64, copy=False)[:200_000]
    selected = points["selected"].astype(np.int64, copy=False)
    labels = points["labels"]
    word_idx = points["word_idx"]
    true_ids = val[selected]
    masks = {
        "all": np.ones(len(selected), dtype=bool),
        "hangul_far": labels == 2,
        "hangul_novel": labels == 3,
        "w2": word_idx == 2,
        "w2_far": (word_idx == 2) & (labels == 2),
        "w2_novel": (word_idx == 2) & (labels == 3),
    }
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    true_p8 = np.array([prefix8(true_codes[i], true_lengths[i]) for i in range(vocab)], dtype=np.int64)
    val_p8_true = encode_p8(val, true_p8)
    scales = {}
    for n in SCALES:
        train = payload["train"].astype(np.int64, copy=False)[:n]
        frequency = np.bincount(train, minlength=vocab)
        shuf_codes, shuf_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, SEED + 100, True,
        )
        shuf_p8 = np.array([prefix8(shuf_codes[i], shuf_lengths[i]) for i in range(vocab)], dtype=np.int64)
        train_p8_true = encode_p8(train, true_p8)
        train_p8_shuf = encode_p8(train, shuf_p8)
        val_p8_shuf = encode_p8(val, shuf_p8)
        scale_row = {}
        for k in KS:
            print(f"[FKS] n={n} k={k}", flush=True)
            scale_row[f"TOKEN_k{k}"] = score_stream(
                train, train, val, selected, true_ids, masks, k, vocab,
            )
            scale_row[f"TRUE_p8_k{k}"] = score_stream(
                train_p8_true, train, val_p8_true, selected, true_ids, masks, k, vocab,
            )
            scale_row[f"SHUFFLE_p8_k{k}"] = score_stream(
                train_p8_shuf, train, val_p8_shuf, selected, true_ids, masks, k, vocab,
            )
        scales[str(n)] = scale_row
        del train
    def fill_hist(scale, arm, bucket):
        row = scales[scale][arm][bucket]
        return {"fill": row.get("fill_rate"), "hist": row.get("mean_hist"), "matched_n": row.get("matched_n")}

    growth = {}
    for arm in ("TOKEN_k4", "TOKEN_k8", "TRUE_p8_k4", "TRUE_p8_k8", "SHUFFLE_p8_k4", "SHUFFLE_p8_k8"):
        growth[arm] = {}
        for bucket in masks:
            a = fill_hist("1000000", arm, bucket)
            b = fill_hist("10000000", arm, bucket)
            c = fill_hist("30000000", arm, bucket)
            growth[arm][bucket] = {
                "1m": a,
                "10m": b,
                "30m": c,
                "fill_1_10": (b["fill"] - a["fill"]) if a["fill"] is not None else None,
                "hist_1_10": (b["hist"] - a["hist"]) if a["hist"] is not None else None,
            }
    result = {
        "schema": "GLIM4_01_FAR_KGRAM_SCALE_V1",
        "verdict": "ORACLE_FAR_KGRAM_SCALE",
        "ks": list(KS),
        "scales": scales,
        "growth": growth,
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Far-copy n-gram fill shape; not a TOKEN table body.",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    far8 = growth["TOKEN_k8"]["hangul_far"]
    true8 = growth["TRUE_p8_k8"]["hangul_far"]
    print(
        f"[FKS] far TOKEN8 fill {far8['1m']['fill']:.3f}→{far8['10m']['fill']:.3f} "
        f"hist {far8['1m']['hist']:.3f}→{far8['10m']['hist']:.3f} | "
        f"TRUE_p8 {true8['1m']['fill']:.3f}→{true8['10m']['fill']:.3f} "
        f"hist {true8['1m']['hist']:.3f}→{true8['10m']['hist']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
