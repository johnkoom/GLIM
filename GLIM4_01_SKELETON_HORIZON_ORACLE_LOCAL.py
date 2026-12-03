#!/usr/bin/env python3
"""Oracle: 713 length-skeleton n-grams vs SHUFFLE on hole sparsity.

TOKEN 8-grams match 17/61 hole points. CEPS already lost lexical residual
by tying next-char to grammar branches. This asks whether last-k *length
fields* (kind, cho_len, jung_len, jong_len) fill the unseen 8-grams with
TRUE>SHUFFLE. Not a body. Not CEPS rerun.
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
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import parse_fields
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from GLIM4_01_TOKEN_HORIZON_ORACLE_LOCAL import pack_slice, val_hashes, gram_hash
from glim_encoder import CHO_LEN_BITS, JONG_LEN_BITS, JUNG_LEN_BITS


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_SKELETON_HORIZON_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"
KS = (4, 8)


def skeleton_code(code, length):
    kind, cho, jung, jong = parse_fields(code, length)
    if int(kind) == 0:
        return 0x4000 | (int(cho) & 0x3FFF)
    bits = int(length)
    raw = int(code)
    if bits <= 0:
        return 0
    pos = 1
    cho_len = 0
    for offset in range(CHO_LEN_BITS):
        if pos + offset >= bits:
            return 1
        cho_len = (cho_len << 1) | ((raw >> (bits - 1 - (pos + offset))) & 1)
    pos += CHO_LEN_BITS + cho_len
    jung_len = 0
    for offset in range(JUNG_LEN_BITS):
        if pos + offset >= bits:
            return 1 | (cho_len << 1)
        jung_len = (jung_len << 1) | ((raw >> (bits - 1 - (pos + offset))) & 1)
    pos += JUNG_LEN_BITS + jung_len
    jong_len = 0
    for offset in range(JONG_LEN_BITS):
        if pos + offset >= bits:
            return 1 | (cho_len << 1) | (jung_len << 6)
        jong_len = (jong_len << 1) | ((raw >> (bits - 1 - (pos + offset))) & 1)
    return 1 | (cho_len << 1) | (jung_len << 6) | (jong_len << 10)


def remap_ids(ids, table):
    return table[ids].astype(np.int64)


@njit
def count_ctx_next(ctx_ids, next_ids, key_to_slot, k, n_slots, next_vocab):
    totals = np.zeros(n_slots, dtype=np.int64)
    counts = np.zeros((n_slots, next_vocab), dtype=np.int32)
    for pos in range(k, len(ctx_ids)):
        h, ready = gram_hash(ctx_ids, pos, k)
        if ready == 0 or h not in key_to_slot:
            continue
        slot = int(key_to_slot[h])
        nxt = int(next_ids[pos])
        counts[slot, nxt] += 1
        totals[slot] += 1
    return totals, counts


def eval_arm(train_ctx, val_ctx, train_next, selected, true_ids, slices, k, next_vocab):
    hashes, ready = val_hashes(val_ctx, selected, k)
    unique, slots = np.unique(hashes, return_inverse=True)
    key_to_slot = Dict.empty(key_type=types.uint64, value_type=types.int32)
    for index, key in enumerate(unique.tolist()):
        key_to_slot[np.uint64(key)] = np.int32(index)
    totals, counts = count_ctx_next(train_ctx, train_next, key_to_slot, k, len(unique), next_vocab)
    packed = {name: pack_slice(mask, ready, slots, totals, counts, true_ids) for name, mask in slices.items()}
    return packed, int(len(unique))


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
    val_src = payload["val"].astype(np.int64, copy=False)[:200_000]
    train_src = payload["train"].astype(np.int64, copy=False)[: args.train_chars]
    selected = points["selected"].astype(np.int64, copy=False)
    labels = points["labels"]
    word_idx = points["word_idx"]
    t64_rank = points["t64_rank"]
    g30 = points["rank_30000000"]
    true_ids = val_src[selected]
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    freq = np.bincount(train_src, minlength=len(chars))
    shuf_codes, shuf_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, freq, 40_164_010, True,
    )
    skel_true = np.array(
        [skeleton_code(true_codes[i], int(true_lengths[i])) for i in range(len(chars))],
        dtype=np.int64,
    )
    skel_shuf = np.array(
        [skeleton_code(shuf_codes[i], int(shuf_lengths[i])) for i in range(len(chars))],
        dtype=np.int64,
    )
    train_true = remap_ids(train_src, skel_true)
    val_true = remap_ids(val_src, skel_true)
    train_shuf = remap_ids(train_src, skel_shuf)
    val_shuf = remap_ids(val_src, skel_shuf)
    hole = (g30 >= 11.0) & (t64_rank <= 10.0)
    slices = {
        "all": np.ones(len(selected), dtype=bool),
        "rank1": g30 <= 1.0,
        "hole": hole,
        "hole_novel": hole & (labels == 3),
        "hole_after_space": hole & (labels == 3) & (word_idx == 1),
    }
    result = {
        "schema": "GLIM4_01_SKELETON_HORIZON_V1",
        "verdict": "ORACLE_SKELETON_HORIZON",
        "unique_true_skel": int(len(np.unique(skel_true))),
        "unique_shuf_skel": int(len(np.unique(skel_shuf))),
        "horizons": {},
        "elapsed_seconds": 0.0,
    }
    print(
        f"[SK] true_skel={result['unique_true_skel']} shuf_skel={result['unique_shuf_skel']}",
        flush=True,
    )
    next_vocab = len(chars)
    for k in KS:
        true_row, n_true = eval_arm(
            train_true, val_true, train_src, selected, true_ids, slices, k, next_vocab,
        )
        shuf_row, n_shuf = eval_arm(
            train_shuf, val_shuf, train_src, selected, true_ids, slices, k, next_vocab,
        )
        result["horizons"][str(k)] = {"TRUE": true_row, "SHUFFLE": shuf_row, "unique_keys_true": n_true, "unique_keys_shuf": n_shuf}
        th = true_row["hole"]
        sh = shuf_row["hole"]
        print(
            f"[SK] k={k} TRUE hole match={th.get('matched_n')} H={th.get('mean_entropy')} "
            f"p={th.get('mean_p_true')} | SHUF match={sh.get('matched_n')} "
            f"H={sh.get('mean_entropy')} p={sh.get('mean_p_true')}",
            flush=True,
        )
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_SKELETON_HORIZON", flush=True)


if __name__ == "__main__":
    main()
