#!/usr/bin/env python3
"""Oracle: n-gram replace ceiling vs 4-01 NLL on the locked 1024 points.

When a k-gram key is filled (count>=2) and p(true)>0, replace 4-01 NLL
with -log2(p). Otherwise keep 4-01. Upper bound for an exact-match sidecar
with perfect backoff. Not a body. TOKEN tables stay forbidden.

Closed-vocab note: TRUE full-codeword k-gram == TOKEN k-gram on the TRUE
arm. Partial 713 prefix8 is the only non-isomorphic key tested here.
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
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import SEED
from GLIM4_01_CS64_PREFIX_HIST_ORACLE_LOCAL import prefix8
from GLIM4_01_FAR_KGRAM_SCALE_ORACLE_LOCAL import (
    SCALES,
    count_needed,
    encode_p8,
    val_hashes,
)
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_KGRAM_REPLACE_CEILING_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"
KS = (4, 8)
MIN_N = 2
DROP_401_110 = 0.9009552205154954
DROP_401_1030 = 0.26669179802269527
T64_110 = 1.3009
T64_1030 = 0.3406
NLL_KEYS = {
    1_000_000: "nll_1000000",
    10_000_000: "nll_10000000",
    30_000_000: "nll_30000000",
}


@njit
def mix_nlls(ready, slots, totals, counts, true_ids, base_nlls, min_n):
    out = np.empty(len(base_nlls), dtype=np.float64)
    replaced = np.zeros(len(base_nlls), dtype=np.uint8)
    for i in range(len(base_nlls)):
        out[i] = base_nlls[i]
        if int(ready[i]) == 0:
            continue
        slot = int(slots[i])
        total = int(totals[slot])
        if total < min_n:
            continue
        c = int(counts[slot, int(true_ids[i])])
        if c <= 0:
            continue
        out[i] = math.log2(float(total) / float(c))
        replaced[i] = 1
    return out, replaced


def eval_arm(train_keys, train_ids, val_keys, selected, true_ids, base_nlls, k, vocab):
    hashes, ready = val_hashes(val_keys, selected, k)
    unique, slots = np.unique(hashes, return_inverse=True)
    key_to_slot = Dict.empty(key_type=types.uint64, value_type=types.int32)
    for index, key in enumerate(unique.tolist()):
        key_to_slot[np.uint64(int(key))] = np.int32(index)
    totals, counts = count_needed(train_keys, train_ids, key_to_slot, k, len(unique), vocab)
    mixed, replaced = mix_nlls(ready, slots, totals, counts, true_ids, base_nlls, MIN_N)
    return float(mixed.mean()), float(replaced.mean()), mixed


def pack_scale(bpc, apply_rate, base):
    return {
        "base_bpc": float(base.mean()),
        "mix_bpc": bpc,
        "gain": float(base.mean()) - bpc,
        "apply_rate": apply_rate,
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
    vocab = len(chars)
    val = payload["val"].astype(np.int64, copy=False)[:200_000]
    selected = points["selected"].astype(np.int64, copy=False)
    true_ids = val[selected]
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    true_p8 = np.array([prefix8(true_codes[i], true_lengths[i]) for i in range(vocab)], dtype=np.int64)
    val_p8_true = encode_p8(val, true_p8)
    scales = {}
    for n in SCALES:
        train = payload["train"].astype(np.int64, copy=False)[:n]
        base = points[NLL_KEYS[n]].astype(np.float64, copy=False)
        frequency = np.bincount(train, minlength=vocab)
        shuf_codes, shuf_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, SEED + 100, True,
        )
        shuf_p8 = np.array([prefix8(shuf_codes[i], shuf_lengths[i]) for i in range(vocab)], dtype=np.int64)
        train_p8_true = encode_p8(train, true_p8)
        train_p8_shuf = encode_p8(train, shuf_p8)
        val_p8_shuf = encode_p8(val, shuf_p8)
        row = {}
        for k in KS:
            print(f"[KRC] n={n} k={k}", flush=True)
            tok_bpc, tok_app, _ = eval_arm(
                train, train, val, selected, true_ids, base, k, vocab,
            )
            true_bpc, true_app, _ = eval_arm(
                train_p8_true, train, val_p8_true, selected, true_ids, base, k, vocab,
            )
            shuf_bpc, shuf_app, _ = eval_arm(
                train_p8_shuf, train, val_p8_shuf, selected, true_ids, base, k, vocab,
            )
            row[f"TOKEN_k{k}"] = pack_scale(tok_bpc, tok_app, base)
            row[f"TRUE_p8_k{k}"] = pack_scale(true_bpc, true_app, base)
            row[f"SHUFFLE_p8_k{k}"] = pack_scale(shuf_bpc, shuf_app, base)
        scales[str(n)] = row
        del train
    arms = []
    for arm in ("TOKEN_k4", "TOKEN_k8", "TRUE_p8_k4", "TRUE_p8_k8", "SHUFFLE_p8_k4", "SHUFFLE_p8_k8"):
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
    # ownership: TRUE_p8 vs SHUFFLE_p8 mix BPC at each scale
    ownership = {}
    for k in KS:
        t_name, s_name = f"TRUE_p8_k{k}", f"SHUFFLE_p8_k{k}"
        ownership[f"k{k}"] = {
            scale: {
                "true_mix": scales[scale][t_name]["mix_bpc"],
                "shuffle_mix": scales[scale][s_name]["mix_bpc"],
                "token_mix": scales[scale][f"TOKEN_k{k}"]["mix_bpc"],
                "true_beats_shuffle": scales[scale][t_name]["mix_bpc"] < scales[scale][s_name]["mix_bpc"],
                "true_beats_token": scales[scale][t_name]["mix_bpc"] < scales[scale][f"TOKEN_k{k}"]["mix_bpc"],
            }
            for scale in scales
        }
    result = {
        "schema": "GLIM4_01_KGRAM_REPLACE_CEILING_V1",
        "verdict": "ORACLE_KGRAM_REPLACE_CEILING",
        "need_delta_g_1_10": T64_110 - DROP_401_110,
        "need_delta_g_10_30": T64_1030 - DROP_401_1030,
        "scales": scales,
        "arms": arms,
        "ownership": ownership,
        "any_beats_both_slopes": any(
            r["beats_t64_1_10"] and r["beats_t64_10_30"] for r in arms
        ),
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Replace ceiling with 4-01 backoff; not a TOKEN/prefix table body.",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    tok8 = next(r for r in arms if r["arm"] == "TOKEN_k8")
    p88 = next(r for r in arms if r["arm"] == "TRUE_p8_k8")
    print(
        f"[KRC] TOKEN8 Δg1-10={tok8['delta_g_1_10']:+.3f} drop={tok8['drop_1_10']:.3f} | "
        f"TRUE_p8_8 Δg={p88['delta_g_1_10']:+.3f} drop={p88['drop_1_10']:.3f} need=1.301",
        flush=True,
    )


if __name__ == "__main__":
    main()
