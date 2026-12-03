#!/usr/bin/env python3
"""10M/40M oracle: are xor8 length-8 SA hits real GLIM copies or hash collisions?

Does not retune X8SA vote_cap/MAX_L. Builds an 8-gram inverted index (not a
full suffix array) and compares next-char vote accuracy with GLIM field filters.

Filters use cho/jung payloads parsed from the executable codeword, not Unicode
identity tables and not a 4-01 key enlargement.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from glim_encoder import CHO_LEN_BITS, JUNG_LEN_BITS


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_X8SA_FIELD_VERIFY_ORACLE_10M.json"
SCHEMA = "GLIM4_01_X8FV_ORACLE_V1"
K = 8
VOTE_CAP = 32
PEAK_FRAC = 0.50


@njit
def encode_xor8(ids, codes, lengths):
    out = np.zeros(len(ids), dtype=np.uint8)
    for index in range(len(ids)):
        token = int(ids[index])
        code = codes[token]
        length = int(lengths[token])
        acc = 0
        for start_index in range(length):
            bit = int((code >> np.uint64(length - 1 - start_index)) & np.uint64(1))
            acc ^= bit << (start_index % 8)
        out[index] = acc & 255
    return out


@njit
def cho_jung_id(code, length):
    if length <= 0:
        return np.int64(0)
    first = int((code >> np.uint64(length - 1)) & np.uint64(1))
    if first == 0:
        sid = 0
        lim = length if length < 5 else 5
        for i in range(1, lim):
            sid = (sid << 1) | int((code >> np.uint64(length - 1 - i)) & np.uint64(1))
        return np.int64(0x40000000 | sid)
    pos = 1
    cho_len = 0
    for offset in range(CHO_LEN_BITS):
        if pos + offset >= length:
            return np.int64(0)
        cho_len = (cho_len << 1) | int(
            (code >> np.uint64(length - 1 - (pos + offset))) & np.uint64(1)
        )
    pos += CHO_LEN_BITS
    cho = 0
    for offset in range(cho_len):
        if pos + offset >= length:
            break
        cho = (cho << 1) | int(
            (code >> np.uint64(length - 1 - (pos + offset))) & np.uint64(1)
        )
    pos += cho_len
    jung_len = 0
    for offset in range(JUNG_LEN_BITS):
        if pos + offset >= length:
            return np.int64(cho << 16)
        jung_len = (jung_len << 1) | int(
            (code >> np.uint64(length - 1 - (pos + offset))) & np.uint64(1)
        )
    pos += JUNG_LEN_BITS
    jung = 0
    for offset in range(jung_len):
        if pos + offset >= length:
            break
        jung = (jung << 1) | int(
            (code >> np.uint64(length - 1 - (pos + offset))) & np.uint64(1)
        )
    return np.int64((cho << 16) | jung)


@njit
def encode_chojung(ids, codes, lengths):
    out = np.zeros(len(ids), dtype=np.int64)
    for index in range(len(ids)):
        token = int(ids[index])
        out[index] = cho_jung_id(codes[token], int(lengths[token]))
    return out


def pack_xor8_grams(stream: np.ndarray, k: int) -> np.ndarray:
    n = len(stream) - k + 1
    grams = np.zeros(n, dtype=np.uint64)
    acc = np.uint64(0)
    mask = np.uint64((1 << (8 * k)) - 1) if k < 8 else np.uint64(0xFFFFFFFFFFFFFFFF)
    for i, sym in enumerate(stream):
        acc = ((acc << np.uint64(8)) | np.uint64(int(sym))) & mask
        if i >= k - 1:
            grams[i - (k - 1)] = acc
    return grams


@njit
def peaked_from_nexts(nexts):
    total = len(nexts)
    if total <= 0:
        return -1, 0
    seen = np.full(VOTE_CAP, -1, dtype=np.int32)
    counts = np.zeros(VOTE_CAP, dtype=np.int32)
    n_unique = 0
    for i in range(total):
        nxt = int(nexts[i])
        found = -1
        for u in range(n_unique):
            if int(seen[u]) == nxt:
                found = u
                break
        if found < 0:
            if n_unique >= VOTE_CAP:
                continue
            found = n_unique
            seen[found] = nxt
            n_unique += 1
        counts[found] += 1
    best_n = -1
    winner = -1
    for u in range(n_unique):
        if counts[u] > best_n:
            best_n = int(counts[u])
            winner = int(seen[u])
    if winner >= 0 and best_n / float(total) >= PEAK_FRAC:
        return winner, total
    return -1, total


def window_agree(query_ids, query_cj, train_ids, train_cj, pos, k):
    exact = 0
    cj = 0
    for offset in range(k):
        qpos = len(query_ids) - k + offset
        tpos = pos + offset
        if int(query_ids[qpos]) == int(train_ids[tpos]):
            exact += 1
        if int(query_cj[qpos]) == int(train_cj[tpos]):
            cj += 1
    return exact, cj


def summarize_arm(name, hits):
    def rate(mask_correct, mask_apply):
        apply_n = int(mask_apply.sum())
        if apply_n <= 0:
            return {"apply": 0.0, "acc": 0.0, "n": 0}
        return {
            "apply": apply_n / len(hits),
            "acc": float(mask_correct[mask_apply].mean()),
            "n": apply_n,
        }

    exact8 = np.array([h["frac_occ_exact"] >= 0.999 for h in hits], dtype=np.bool_)
    cj8 = np.array([h["frac_occ_cj"] >= 0.999 for h in hits], dtype=np.bool_)
    cj_last2 = np.array([h["frac_occ_last2"] >= 0.999 for h in hits], dtype=np.bool_)
    raw_apply = np.array([h["raw_winner"] >= 0 for h in hits], dtype=np.bool_)
    raw_ok = np.array([h["raw_winner"] == h["target"] for h in hits], dtype=np.bool_)
    cj_apply = np.array([h["cj_winner"] >= 0 for h in hits], dtype=np.bool_)
    cj_ok = np.array([h["cj_winner"] == h["target"] for h in hits], dtype=np.bool_)
    exact_apply = np.array([h["exact_winner"] >= 0 for h in hits], dtype=np.bool_)
    exact_ok = np.array([h["exact_winner"] == h["target"] for h in hits], dtype=np.bool_)
    last2_apply = np.array([h["last2_winner"] >= 0 for h in hits], dtype=np.bool_)
    last2_ok = np.array([h["last2_winner"] == h["target"] for h in hits], dtype=np.bool_)
    occ = np.array([h["occ"] for h in hits], dtype=np.float64)
    exact_frac = np.array([h["exact"] / K for h in hits], dtype=np.float64)
    cj_frac = np.array([h["cj"] / K for h in hits], dtype=np.float64)
    return {
        "arm": name,
        "n_with_context": len(hits),
        "mean_occ": float(occ.mean()) if len(hits) else 0.0,
        "median_occ": float(np.median(occ)) if len(hits) else 0.0,
        "frac_queries_all_occ_exact8": float(exact8.mean()) if len(hits) else 0.0,
        "frac_queries_all_occ_chojung8": float(cj8.mean()) if len(hits) else 0.0,
        "mean_pos_exact_agree": float(exact_frac.mean()) if len(hits) else 0.0,
        "mean_pos_chojung_agree": float(cj_frac.mean()) if len(hits) else 0.0,
        "mean_frac_occ_exact8": float(np.mean([h["frac_occ_exact"] for h in hits])) if hits else 0.0,
        "mean_frac_occ_chojung8": float(np.mean([h["frac_occ_cj"] for h in hits])) if hits else 0.0,
        "mean_frac_occ_chojung_last2": float(np.mean([h["frac_occ_last2"] for h in hits])) if hits else 0.0,
        "raw_xor8": rate(raw_ok, raw_apply),
        "filter_chojung8": rate(cj_ok, cj_apply),
        "filter_chojung_last2": rate(last2_ok, last2_apply),
        "filter_exact8": rate(exact_ok, exact_apply),
    }


def run_arm(name, train, val, codes, lengths, selected):
    print(f"[{name}] xor8-8 field-verify oracle n={len(train)}", flush=True)
    train_xor = encode_xor8(train, codes, lengths)
    val_xor = encode_xor8(val, codes, lengths)
    train_cj = encode_chojung(train, codes, lengths)
    val_cj = encode_chojung(val, codes, lengths)
    grams = pack_xor8_grams(train_xor, K)
    order = np.argsort(grams, kind="mergesort")
    sorted_g = grams[order]
    hits = []
    for position in selected:
        pos = int(position)
        if pos < K:
            continue
        acc = np.uint64(0)
        for offset in range(K):
            acc = (acc << np.uint64(8)) | np.uint64(int(val_xor[pos - K + offset]))
        lo = int(np.searchsorted(sorted_g, acc, side="left"))
        hi = int(np.searchsorted(sorted_g, acc, side="right"))
        span = hi - lo
        if span <= 0:
            continue
        take = span if span < VOTE_CAP else VOTE_CAP
        step = 1 if span <= VOTE_CAP else span // VOTE_CAP
        raw_next = []
        cj_next = []
        last2_next = []
        exact_next = []
        exact_sum = 0
        cj_sum = 0
        exact_full = 0
        cj_full = 0
        last2_full = 0
        used = 0
        query_slice = val[pos - K : pos]
        query_cj_slice = val_cj[pos - K : pos]
        for i in range(take):
            start = int(order[lo + i * step])
            nxt_i = start + K
            if nxt_i >= len(train):
                continue
            nxt = int(train[nxt_i])
            exact, cj = window_agree(query_slice, query_cj_slice, train, train_cj, start, K)
            exact_sum += exact
            cj_sum += cj
            last2 = 0
            if int(query_cj_slice[K - 2]) == int(train_cj[start + K - 2]):
                last2 += 1
            if int(query_cj_slice[K - 1]) == int(train_cj[start + K - 1]):
                last2 += 1
            used += 1
            raw_next.append(nxt)
            if cj == K:
                cj_next.append(nxt)
                cj_full += 1
            if last2 == 2:
                last2_next.append(nxt)
                last2_full += 1
            if exact == K:
                exact_next.append(nxt)
                exact_full += 1
        if used <= 0:
            continue
        raw_next_a = np.asarray(raw_next, dtype=np.int64)
        cj_next_a = np.asarray(cj_next, dtype=np.int64) if cj_next else np.zeros(0, dtype=np.int64)
        last2_a = np.asarray(last2_next, dtype=np.int64) if last2_next else np.zeros(0, dtype=np.int64)
        exact_a = np.asarray(exact_next, dtype=np.int64) if exact_next else np.zeros(0, dtype=np.int64)
        raw_w, _ = peaked_from_nexts(raw_next_a)
        cj_w, _ = peaked_from_nexts(cj_next_a) if len(cj_next_a) else (-1, 0)
        last2_w, _ = peaked_from_nexts(last2_a) if len(last2_a) else (-1, 0)
        exact_w, _ = peaked_from_nexts(exact_a) if len(exact_a) else (-1, 0)
        hits.append(
            {
                "target": int(val[pos]),
                "occ": span,
                "exact": exact_sum / used,
                "cj": cj_sum / used,
                "frac_occ_exact": exact_full / used,
                "frac_occ_cj": cj_full / used,
                "frac_occ_last2": last2_full / used,
                "raw_winner": int(raw_w),
                "cj_winner": int(cj_w),
                "last2_winner": int(last2_w),
                "exact_winner": int(exact_w),
            }
        )
    summary = summarize_arm(name, hits)
    print(
        f"[ORACLE] {name} hits={summary['n_with_context']} "
        f"occ~{summary['mean_occ']:.1f} occ_exact={summary['mean_frac_occ_exact8']:.3f} "
        f"occ_cj={summary['mean_frac_occ_chojung8']:.3f} "
        f"raw_acc={summary['raw_xor8']['acc']:.3f}@{summary['raw_xor8']['apply']:.3f} "
        f"cj_acc={summary['filter_chojung8']['acc']:.3f}@{summary['filter_chojung8']['apply']:.3f} "
        f"ex_acc={summary['filter_exact8']['acc']:.3f}@{summary['filter_exact8']['apply']:.3f}",
        flush=True,
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    parser.add_argument("--linspace-start", type=int, default=1)
    parser.add_argument("--true-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = payload["train"].astype(np.int64, copy=False)[: args.train_chars]
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    sample_count = min(args.sample_positions, len(val) - 1)
    start = max(K, args.linspace_start)
    selected = np.unique(np.linspace(start, len(val) - 1, sample_count, dtype=np.int64))
    frequency = np.bincount(train, minlength=len(chars))
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    named = [("TRUE", true_codes, true_lengths)]
    if not args.true_only:
        shuffle_codes, shuffle_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, 40_105_501, True,
        )
        token_codes, token_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, 40_105_601, False,
        )
        named.extend(
            (
                ("SHUFFLE", shuffle_codes, shuffle_lengths),
                ("TOKEN", token_codes, token_lengths),
            )
        )
    arms = {}
    for name, codes, lengths in named:
        arms[name] = run_arm(name, train, val, codes, lengths, selected)
    result = {
        "schema": SCHEMA,
        "verdict": "ORACLE_X8_FIELD_VERIFY",
        "hypothesis": "xor8_8gram_glim_field_collision",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "sample_positions": int(len(selected)),
            "k": K,
            "vote_cap": VOTE_CAP,
            "peak_frac": PEAK_FRAC,
            "linspace_start": start,
            "true_only": args.true_only,
        },
        "arms": arms,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_X8_FIELD_VERIFY", flush=True)


if __name__ == "__main__":
    main()
