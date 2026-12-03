#!/usr/bin/env python3
"""GLIM4-01 CJSA: suffix-array longest match on GLIM cho+jung payloads over 4-01.

xor8 is too coarse (K frozen ~8). Full codewords are too fine (CDSA intercept
+0.086 frozen 1M→30M). This stream is the cho and jung payloads parsed from
the executable codeword — hangul onset-nucleus, not a next-jamo identity table.
Next character is still a full-token peaked vote mixed into 4-01.

Alphabet sits between xor8 and full codes, so match length can grow 1→10
without analogical xor8 collisions. MIN_USE=4. Not 4-01 key growth.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from glim_encoder import CHO_LEN_BITS, JUNG_LEN_BITS


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_CJSA_FAR_1M.json"
SCHEMA = "GLIM4_01_CJSA_V1"
SEED = 40_105_901
MIN_USE = 4
MAX_L = 64
VOTE_CAP = 32
PEAK_FRAC = 0.50
LAMBDA = 0.20
T64_PROJECTED = {
    400_000: 6.099937,
    1_000_000: 5.290300,
    2_000_000: 4.924108,
    4_000_000: 4.357859,
    10_000_000: 3.991713,
    40_000_000: 3.540328,
    100_000_000: 3.245217,
}
TABLE_BITS_BY_TRAIN = {
    400_000: 22,
    1_000_000: 24,
    4_000_000: 24,
    10_000_000: 25,
    30_000_000: 26,
    40_000_000: 26,
    100_000_000: 27,
}


@njit
def cho_jung_id(code, length):
    if length <= 0:
        return np.uint64(0)
    first = int((code >> np.uint64(length - 1)) & np.uint64(1))
    if first == 0:
        sid = 0
        lim = length if length < 5 else 5
        for i in range(1, lim):
            sid = (sid << 1) | int((code >> np.uint64(length - 1 - i)) & np.uint64(1))
        return np.uint64(0x40000000 | sid)
    pos = 1
    cho_len = 0
    for offset in range(CHO_LEN_BITS):
        if pos + offset >= length:
            return np.uint64(0)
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
            return np.uint64(cho << 16)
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
    return np.uint64((cho << 16) | jung)


@njit
def encode_chojung(ids, codes, lengths):
    out = np.empty(len(ids), dtype=np.uint64)
    for index in range(len(ids)):
        token = int(ids[index])
        out[index] = cho_jung_id(codes[token], int(lengths[token]))
    return out


def build_sa(stream: np.ndarray) -> np.ndarray:
    n = int(stream.shape[0])
    sa = np.argsort(stream, kind="mergesort").astype(np.int64)
    rank = np.empty(n, dtype=np.int64)
    sorted_s = stream[sa]
    delta = np.zeros(n, dtype=np.int64)
    delta[1:] = (sorted_s[1:] != sorted_s[:-1]).astype(np.int64)
    rank[sa] = np.cumsum(delta)
    width = 1
    keys = np.empty(n, dtype=np.int64)
    second = np.empty(n, dtype=np.int64)
    while width < n and int(rank[sa[n - 1]]) < n - 1:
        second.fill(-1)
        second[: n - width] = rank[width:]
        keys[:] = rank * np.int64(n + 2) + (second + 1)
        sa = np.argsort(keys, kind="mergesort")
        sorted_keys = keys[sa]
        delta[0] = 0
        delta[1:] = (sorted_keys[1:] != sorted_keys[:-1]).astype(np.int64)
        rank[sa] = np.cumsum(delta)
        width *= 2
    return sa


@njit
def cmp_prefix(stream, pos, val_xor, start, length):
    n = len(stream)
    for i in range(length):
        if pos + i >= n:
            return -1
        left = int(stream[pos + i])
        right = int(val_xor[start + i])
        if left < right:
            return -1
        if left > right:
            return 1
    return 0


@njit
def prefix_range(stream, sa, val_xor, start, length):
    n_sa = len(sa)
    lo = 0
    hi = n_sa
    while lo < hi:
        mid = (lo + hi) // 2
        if cmp_prefix(stream, int(sa[mid]), val_xor, start, length) < 0:
            lo = mid + 1
        else:
            hi = mid
    left = lo
    hi = n_sa
    while lo < hi:
        mid = (lo + hi) // 2
        if cmp_prefix(stream, int(sa[mid]), val_xor, start, length) <= 0:
            lo = mid + 1
        else:
            hi = mid
    return left, lo


@njit
def longest_match(stream, sa, val_xor, target):
    max_k = target if target < MAX_L else MAX_L
    if max_k < MIN_USE:
        return 0, 0, 0
    low = MIN_USE
    high = max_k
    best = 0
    best_lo = 0
    best_hi = 0
    while low <= high:
        mid = (low + high) // 2
        start = target - mid
        left, right = prefix_range(stream, sa, val_xor, start, mid)
        if right > left:
            best = mid
            best_lo = left
            best_hi = right
            low = mid + 1
        else:
            high = mid - 1
    return best, best_lo, best_hi


@njit
def peaked_vote(stream, sa, train_ids, lo, hi, match_len):
    span = hi - lo
    if span <= 0:
        return -1, 0
    take = span if span < VOTE_CAP else VOTE_CAP
    step = 1 if span <= VOTE_CAP else span // VOTE_CAP
    total = 0
    best_n = -1
    winner = -1
    seen = np.full(VOTE_CAP, -1, dtype=np.int32)
    counts = np.zeros(VOTE_CAP, dtype=np.int32)
    n_unique = 0
    n_train = len(train_ids)
    for i in range(take):
        idx = lo + i * step
        pos = int(sa[idx])
        nxt_i = pos + match_len
        if nxt_i >= n_train:
            continue
        nxt = int(train_ids[nxt_i])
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
        total += 1
    if total <= 0:
        return -1, 0
    for u in range(n_unique):
        if counts[u] > best_n:
            best_n = int(counts[u])
            winner = int(seen[u])
    if winner >= 0 and best_n / float(total) >= PEAK_FRAC:
        return winner, total
    return -1, total


@njit
def score_sa(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    train_ids, train_xor, val_xor, sa,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_proj = 0.0
    mix_proj = 0.0
    applied = 0
    found_hits = 0
    sum_k = 0.0
    sum_apply_k = 0.0
    max_k = 0

    for position in range(len(ids)):
        token = int(ids[position])
        if selection_cursor < len(selected_positions) and position == int(selected_positions[selection_cursor]):
            node_log2[0] = 0.0
            node_rolling[0] = rolling
            for node in range(1, len(parents)):
                parent = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent]
                one = g714.probability_one(
                    parent_rolling,
                    bits_seen + int(depths[parent]),
                    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
                )
                probability = one if bit == 1 else 1.0 - one
                node_log2[node] = node_log2[parent] + math.log2(probability)
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)

            target_node = int(token_terminals[token])
            _raw, proj_l, log2_mass = projected_nll_from_logs(node_log2, legal_terminals, target_node)
            local_proj += proj_l
            p401 = 2.0 ** (node_log2[target_node] - log2_mass)
            pmix = p401
            match_k, lo, hi = longest_match(train_xor, sa, val_xor, position)
            if match_k >= MIN_USE:
                found_hits += 1
                sum_k += float(match_k)
                if match_k > max_k:
                    max_k = match_k
                winner, _total = peaked_vote(train_xor, sa, train_ids, lo, hi, match_k)
                if winner >= 0:
                    p_mode = 1.0 if token == winner else 0.0
                    pmix = (1.0 - LAMBDA) * p401 + LAMBDA * p_mode
                    applied += 1
                    sum_apply_k += float(match_k)
            if pmix < 1.0e-12:
                pmix = 1.0e-12
            mix_proj += -math.log2(pmix)
            selection_cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    count_sel = float(selection_cursor)
    return np.asarray(
        [
            local_proj, mix_proj, count_sel, float(applied), float(found_hits),
            sum_k, sum_apply_k, float(max_k),
        ],
        dtype=np.float64,
    )


def run_arm(name, train, val, codes, lengths, selected, trie, legal_codes, legal_lengths, table_bits):
    started = time.perf_counter()
    print(f"[{name}] CJSA cho+jung suffix-array mix", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model, stats = tables
    train_xor = encode_chojung(train, codes, lengths)
    val_xor = encode_chojung(val, codes, lengths)
    sa_started = time.perf_counter()
    sa = build_sa(train_xor)
    sa_seconds = time.perf_counter() - sa_started
    print(f"[{name}] suffix array n={len(train_xor)} {sa_seconds:.1f}s", flush=True)
    score = score_sa(
        val, codes, lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats,
        train, train_xor, val_xor, sa,
    )
    count = float(score[2])
    applied = float(score[3])
    found = float(score[4])
    result = {
        "arm": name,
        "local_projected_bpc": float(score[0] / count),
        "mix_projected_bpc": float(score[1] / count),
        "sa_gain_projected_bpc": float((score[0] - score[1]) / count),
        "apply_rate": applied / count,
        "found_rate": found / count,
        "mean_k_found": float(score[5] / found) if found > 0 else 0.0,
        "mean_k_applied": float(score[6] / applied) if applied > 0 else 0.0,
        "max_k": int(score[7]),
        "sa_seconds": sa_seconds,
        "sample_count": int(count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"mix={result['mix_projected_bpc']:.4f} d={result['sa_gain_projected_bpc']:+.4f} "
        f"apply={result['apply_rate']:.3f} found={result['found_rate']:.3f} "
        f"Kapp={result['mean_k_applied']:.2f} Kmax={result['max_k']}",
        flush=True,
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=400_000)
    parser.add_argument("--val-chars", type=int, default=20_000)
    parser.add_argument("--sample-positions", type=int, default=128)
    parser.add_argument("--local-bits", type=int, default=0)
    parser.add_argument("--linspace-start", type=int, default=8)
    parser.add_argument("--true-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    table_bits = args.local_bits or TABLE_BITS_BY_TRAIN.get(args.train_chars, 22)
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = payload["train"].astype(np.int64, copy=False)[: args.train_chars]
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    sample_count = min(args.sample_positions, len(val) - 1)
    start = max(1, args.linspace_start)
    selected = np.unique(np.linspace(start, len(val) - 1, sample_count, dtype=np.int64))
    frequency = np.bincount(train, minlength=len(chars))
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    named = [("TRUE", true_codes, true_lengths)]
    if not args.true_only:
        shuffle_codes, shuffle_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, SEED + 100, True,
        )
        token_codes, token_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, SEED + 200, False,
        )
        named.extend(
            (
                ("SHUFFLE", shuffle_codes, shuffle_lengths),
                ("TOKEN", token_codes, token_lengths),
            )
        )
    arms = {}
    for name, codes, lengths in named:
        arms[name] = run_arm(
            name, train, val, codes, lengths, selected, trie,
            legal_codes, legal_lengths, table_bits,
        )
    true = arms["TRUE"]
    gates = {
        "sa_helps_true": true["sa_gain_projected_bpc"] >= 0.02,
        "not_exploded": true["mix_projected_bpc"] < true["local_projected_bpc"] + 0.50,
        "sometimes_applies": true["apply_rate"] >= 0.01,
        "longer_than_x8le_mean": true["mean_k_applied"] >= 8.0 or true["apply_rate"] < 0.01,
    }
    if "SHUFFLE" in arms:
        gates["mix_beats_shuffle"] = true["mix_projected_bpc"] < arms["SHUFFLE"]["mix_projected_bpc"]
        gates["true_gain_beats_shuffle_gain"] = (
            true["sa_gain_projected_bpc"] > arms["SHUFFLE"]["sa_gain_projected_bpc"] + 0.005
        )
    if "TOKEN" in arms:
        gates["mix_beats_token"] = true["mix_projected_bpc"] < arms["TOKEN"]["mix_projected_bpc"]
    ownership = gates.get("mix_beats_shuffle", True) and gates.get("mix_beats_token", True)
    if gates["sa_helps_true"] and ownership and gates["sometimes_applies"]:
        verdict = "PASS_CJSA_SMOKE_GATES"
    elif gates["not_exploded"] and true["sa_gain_projected_bpc"] > 0.0:
        verdict = "HOLD_CJSA_SCALE"
    elif gates["not_exploded"]:
        verdict = "HOLD_CJSA_SILENT_OR_FLAT"
    else:
        verdict = "HOLD_CJSA_DEAD"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "glim_chojung_suffix_array_longest_match",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "sample_positions": args.sample_positions,
            "local_bits": table_bits,
            "min_use": MIN_USE,
            "max_l": MAX_L,
            "vote_cap": VOTE_CAP,
            "peak_frac": PEAK_FRAC,
            "lambda": LAMBDA,
            "linspace_start": start,
            "true_only": args.true_only,
        },
        "t64_projected_hint": T64_PROJECTED.get(args.train_chars),
        "arms": arms,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
