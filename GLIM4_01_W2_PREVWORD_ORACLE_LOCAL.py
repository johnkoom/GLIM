#!/usr/bin/env python3
"""Oracle: previous-word × current-prefix → next char on w2/w3.

T64's extra 1→10 lives in the word (especially 2nd syllable, +0.633) and
ctx4 T64 already matches 4-01, so the hole is ctx64. Exact val-window
pairs are not T64's channel (hyp 74). This asks whether a TRAIN
word-relation table (prev word + syl1 → syl2) has delayed fill that can
buy Δg>0.400.

Not a body. Not growing the 4-01 64-bit suffix ledger. Word-ID tables
stay forbidden. TRUE uses 713 prefix8 of the previous word; TOKEN uses
token ids; SHUFFLE uses frequency-permuted prefix8.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import SEED
from GLIM4_01_CS64_PREFIX_HIST_ORACLE_LOCAL import prefix8, space_mask_of, word_index
from GLIM4_01_KGRAM_REPLACE_CEILING_ORACLE_LOCAL import (
    DROP_401_1030,
    DROP_401_110,
    NLL_KEYS,
    T64_1030,
    T64_110,
)
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from GLIM4_01_PREV_WORD_ORACLE_LOCAL import prev_word_span


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_W2_PREVWORD_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"
SCALES = (1_000_000, 10_000_000, 30_000_000)
MIN_N = 2
GOLDEN = 0x9E3779B97F4A7C15


def mix_hash(acc, value):
    return ((acc * GOLDEN) ^ (int(value) + 1)) & 0xFFFFFFFFFFFFFFFF


def hash_span(ids, start, end, mapper):
    acc = 0
    for i in range(start, end):
        acc = mix_hash(acc, int(mapper[int(ids[i])]))
    return acc


def space_before(ids, space_mask, pos):
    cursor = int(pos)
    while cursor >= 0 and int(space_mask[int(ids[cursor])]) != 1:
        cursor -= 1
    return cursor


def event_key(ids, space_mask, pos, mapper, kind):
    i = int(pos)
    if i < 1:
        return None
    sp = space_before(ids, space_mask, i)
    if sp < 0:
        return None
    span = prev_word_span(ids, space_mask, sp)
    if span is None:
        return None
    acc = hash_span(ids, span[0], span[1], mapper)
    if kind == "w2_word":
        return acc
    if kind == "w2_word_syl1":
        return mix_hash(acc, int(mapper[int(ids[i - 1])]))
    if kind == "w3_word_pref2":
        if i < 2:
            return None
        acc = mix_hash(acc, int(mapper[int(ids[i - 2])]))
        acc = mix_hash(acc, int(mapper[int(ids[i - 1])]))
        return acc
    raise ValueError(kind)


def pack_slice(mask, keys, totals, counts, true_ids):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return {"n": 0}
    filled = 0
    hist = []
    for i in idx.tolist():
        key = keys[i]
        if key is None:
            continue
        total = totals.get(key, 0)
        if total < MIN_N:
            continue
        filled += 1
        true = int(true_ids[i])
        hist.append(counts[key].get(true, 0) / total)
    n = int(idx.size)
    return {
        "n": n,
        "fill_rate": filled / n if n else 0.0,
        "matched_n": filled,
        "mean_hist": float(np.mean(hist)) if hist else 0.0,
    }


def replace_nlls(keys, totals, counts, true_ids, base):
    out = base.copy()
    replaced = 0
    for i in range(len(base)):
        key = keys[i]
        if key is None:
            continue
        total = totals.get(key, 0)
        if total < MIN_N:
            continue
        c = counts[key].get(int(true_ids[i]), 0)
        if c <= 0:
            continue
        out[i] = math.log2(float(total) / float(c))
        replaced += 1
    return out, replaced / len(base)


def count_train(train, space_mask, mapper, needed_by_kind):
    totals = {kind: {key: 0 for key in keys} for kind, keys in needed_by_kind.items()}
    counts = {kind: {key: {} for key in keys} for kind, keys in needed_by_kind.items()}
    wi = 0
    for i in range(len(train)):
        tok = int(train[i])
        if int(space_mask[tok]) == 1:
            wi = 0
            continue
        wi += 1
        kinds = []
        if wi == 2:
            kinds.extend(("w2_word_syl1", "w2_word"))
        elif wi == 3:
            kinds.append("w3_word_pref2")
        for kind in kinds:
            needed = needed_by_kind[kind]
            if not needed:
                continue
            key = event_key(train, space_mask, i, mapper, kind)
            if key is None or key not in needed:
                continue
            bucket = counts[kind][key]
            bucket[tok] = bucket.get(tok, 0) + 1
            totals[kind][key] += 1
    return totals, counts


def val_keys(val, selected, space_mask, mapper, kind, gate):
    keys = []
    for i, pos in enumerate(selected.tolist()):
        if not bool(gate[i]):
            keys.append(None)
            continue
        keys.append(event_key(val, space_mask, int(pos), mapper, kind))
    return keys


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
    space_mask = space_mask_of(chars)
    val = payload["val"].astype(np.int64, copy=False)[:200_000]
    selected = points["selected"].astype(np.int64, copy=False)
    labels = points["labels"]
    word_idx = points["word_idx"]
    true_ids = val[selected]
    t64 = points["t64_nll"].astype(np.float64)
    g30 = points["nll_30000000"].astype(np.float64)
    identity = np.arange(vocab, dtype=np.int64)
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    true_p8 = np.array([prefix8(true_codes[i], true_lengths[i]) for i in range(vocab)], dtype=np.int64)
    far = labels == 2
    soft = far & (t64 >= 1.0) & (t64 + 0.5 < g30)
    slices = {
        "all": np.ones(len(selected), dtype=bool),
        "w2": word_idx == 2,
        "w3": word_idx == 3,
        "w2_far": (word_idx == 2) & far,
        "w2_novel": (word_idx == 2) & (labels == 3),
        "w3_novel": (word_idx == 3) & (labels == 3),
        "soft_far_w2": soft & (word_idx == 2),
    }
    kinds = ("w2_word_syl1", "w2_word", "w3_word_pref2")
    kind_gate = {
        "w2_word_syl1": word_idx == 2,
        "w2_word": word_idx == 2,
        "w3_word_pref2": word_idx == 3,
    }
    mapper_names = ("TOKEN", "TRUE_p8", "SHUFFLE_p8")
    scales = {}
    for n in SCALES:
        print(f"[WPW] train={n}", flush=True)
        train = payload["train"].astype(np.int64, copy=False)[:n]
        frequency = np.bincount(train, minlength=vocab)
        shuf_codes, shuf_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, SEED + 100, True,
        )
        shuf_p8 = np.array([prefix8(shuf_codes[i], shuf_lengths[i]) for i in range(vocab)], dtype=np.int64)
        mappers = {"TOKEN": identity, "TRUE_p8": true_p8, "SHUFFLE_p8": shuf_p8}
        base = points[NLL_KEYS[n]].astype(np.float64, copy=False)
        row = {}
        for mname, mapper in mappers.items():
            keys_by_kind = {
                kind: val_keys(val, selected, space_mask, mapper, kind, kind_gate[kind])
                for kind in kinds
            }
            needed_by_kind = {
                kind: {key for key in keys if key is not None} for kind, keys in keys_by_kind.items()
            }
            totals_by_kind, counts_by_kind = count_train(
                train, space_mask, mapper, needed_by_kind,
            )
            for kind in kinds:
                keys = keys_by_kind[kind]
                totals = totals_by_kind[kind]
                counts = counts_by_kind[kind]
                mixed, apply_rate = replace_nlls(keys, totals, counts, true_ids, base)
                packed_slices = {
                    name: pack_slice(mask, keys, totals, counts, true_ids) for name, mask in slices.items()
                }
                row[f"{mname}:{kind}"] = {
                    "base_bpc": float(base.mean()),
                    "mix_bpc": float(mixed.mean()),
                    "gain": float(base.mean()) - float(mixed.mean()),
                    "apply_rate": apply_rate,
                    "slices": packed_slices,
                }
                w2s = packed_slices["w2" if kind.startswith("w2") else "w3"]
                print(
                    f"[WPW] {mname}:{kind} fill={w2s['fill_rate']:.3f} hist={w2s['mean_hist']:.3f} "
                    f"gain={row[f'{mname}:{kind}']['gain']:+.3f}",
                    flush=True,
                )
        scales[str(n)] = row
        del train
    arms = []
    for kind in kinds:
        for mname in mapper_names:
            arm = f"{mname}:{kind}"
            g1 = scales["1000000"][arm]["gain"]
            g10 = scales["10000000"][arm]["gain"]
            g30 = scales["30000000"][arm]["gain"]
            d110 = DROP_401_110 + (g10 - g1)
            d1030 = DROP_401_1030 + (g30 - g10)
            arms.append({
                "arm": arm,
                "g_1m": g1,
                "g_10m": g10,
                "g_30m": g30,
                "delta_g_1_10": g10 - g1,
                "delta_g_10_30": g30 - g10,
                "drop_1_10": d110,
                "drop_10_30": d1030,
                "beats_t64_1_10": d110 > T64_110,
                "beats_t64_10_30": d1030 > T64_1030,
            })
    result = {
        "schema": "GLIM4_01_W2_PREVWORD_V1",
        "verdict": "ORACLE_W2_PREVWORD",
        "need_delta_g_1_10": T64_110 - DROP_401_110,
        "need_delta_g_10_30": T64_1030 - DROP_401_1030,
        "scales": scales,
        "arms": arms,
        "any_beats_both_slopes": any(r["beats_t64_1_10"] and r["beats_t64_10_30"] for r in arms),
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Word-relation replace ceiling; not a word-ID table body.",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    tok = next(r for r in arms if r["arm"] == "TOKEN:w2_word_syl1")
    true = next(r for r in arms if r["arm"] == "TRUE_p8:w2_word_syl1")
    print(
        f"[WPW] TOKEN w2+syl1 Δg1-10={tok['delta_g_1_10']:+.3f} drop={tok['drop_1_10']:.3f} | "
        f"TRUE_p8 Δg={true['delta_g_1_10']:+.3f} drop={true['drop_1_10']:.3f} need=0.400",
        flush=True,
    )


if __name__ == "__main__":
    main()
