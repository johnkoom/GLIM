#!/usr/bin/env python3
"""Oracle: exact suffix except last context char matched by Hangul onset.

CDSA exact copy stays ~10% peaked-acc on the p401<0.05 tail. This keeps
the older history exact, but lets the last context syllable be any token
with the same cho payload parsed from the codeword, then votes the next
token. Not MIN_USE/λ retune, not cho+jung SA, not xor8. No official mix
until hard-tail peaked acc actually grows 1→10.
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
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import encode_fields
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import (
    LAMBDA,
    MAX_L,
    MIN_USE,
    PEAK_FRAC,
    TABLE_BITS_BY_TRAIN,
    VOTE_CAP,
    build_sa,
    encode_codes,
    longest_match,
)
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_LAST_CHO_WILDCARD_ORACLE_1M10M.json"
HARD_P = 0.05


@njit
def analogical_vote(
    sa, lo, hi, match_len, n_train, train_ids, train_cho, train_jung,
    want_cho, want_jung, use_jung,
):
    span = hi - lo
    take = span if span < VOTE_CAP else VOTE_CAP
    step = 1 if span <= VOTE_CAP else span // VOTE_CAP
    nxt = np.full(VOTE_CAP, -1, dtype=np.int64)
    total = 0
    for i in range(take):
        pos = int(sa[lo + i * step])
        last_i = pos + match_len
        pred_i = last_i + 1
        if pred_i >= n_train:
            continue
        if int(train_cho[last_i]) != want_cho:
            continue
        if use_jung == 1 and int(train_jung[last_i]) != want_jung:
            continue
        nxt[total] = int(train_ids[pred_i])
        total += 1
    if total <= 0:
        return -1, 0, 0, 0.0
    seen = np.full(VOTE_CAP, -1, dtype=np.int64)
    counts = np.zeros(VOTE_CAP, dtype=np.int32)
    n_unique = 0
    for i in range(total):
        val = int(nxt[i])
        found = -1
        for u in range(n_unique):
            if int(seen[u]) == val:
                found = u
                break
        if found < 0:
            if n_unique >= VOTE_CAP:
                continue
            found = n_unique
            seen[found] = val
            n_unique += 1
        counts[found] += 1
    best_n = -1
    winner = -1
    for u in range(n_unique):
        if counts[u] > best_n:
            best_n = int(counts[u])
            winner = int(seen[u])
    peaked = 1 if winner >= 0 and best_n / float(total) >= PEAK_FRAC else 0
    return winner, total, peaked, float(best_n) / float(total)


@njit
def exact_vote(sa, lo, hi, match_len, n_train, train_ids):
    span = hi - lo
    take = span if span < VOTE_CAP else VOTE_CAP
    step = 1 if span <= VOTE_CAP else span // VOTE_CAP
    nxt = np.full(VOTE_CAP, -1, dtype=np.int64)
    total = 0
    for i in range(take):
        pos = int(sa[lo + i * step])
        pred_i = pos + match_len
        if pred_i >= n_train:
            continue
        nxt[total] = int(train_ids[pred_i])
        total += 1
    if total <= 0:
        return -1, 0, 0
    seen = np.full(VOTE_CAP, -1, dtype=np.int64)
    counts = np.zeros(VOTE_CAP, dtype=np.int32)
    n_unique = 0
    for i in range(total):
        val = int(nxt[i])
        found = -1
        for u in range(n_unique):
            if int(seen[u]) == val:
                found = u
                break
        if found < 0:
            if n_unique >= VOTE_CAP:
                continue
            found = n_unique
            seen[found] = val
            n_unique += 1
        counts[found] += 1
    best_n = -1
    winner = -1
    for u in range(n_unique):
        if counts[u] > best_n:
            best_n = int(counts[u])
            winner = int(seen[u])
    peaked = 1 if winner >= 0 and best_n / float(total) >= PEAK_FRAC else 0
    return winner, total, peaked


@njit
def mix_bpc(p401, p_sa, applied):
    if applied == 0:
        pmix = p401
    else:
        pmix = (1.0 - LAMBDA) * p401 + LAMBDA * p_sa
    if pmix < 1.0e-12:
        pmix = 1.0e-12
    return -math.log2(pmix)


@njit
def score_oracle(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    train_ids, train_stream, val_stream, sa,
    train_cho, train_jung, val_cho, val_jung,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    n_train = len(train_ids)
    local_sum = 0.0
    exact_sum = 0.0
    cho_sum = 0.0
    cj_sum = 0.0
    n = 0
    n_hard = 0
    exact_apply = 0
    exact_hit = 0
    cho_apply = 0
    cho_hit = 0
    cj_apply = 0
    cj_hit = 0
    hard_exact_apply = 0
    hard_exact_hit = 0
    hard_cho_apply = 0
    hard_cho_hit = 0
    hard_cj_apply = 0
    hard_cj_hit = 0
    hard_local = 0.0
    hard_exact = 0.0
    hard_cho = 0.0
    hard_cj = 0.0
    sum_k_exact = 0.0
    sum_k_cho = 0.0
    sum_k_cj = 0.0

    for position in range(len(ids)):
        token = int(ids[position])
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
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
            p401 = 2.0 ** (node_log2[target_node] - log2_mass)
            nll401 = proj_l

            p_exact = 0.0
            a_exact = 0
            match_k, lo, hi = longest_match(train_stream, sa, val_stream, position)
            if match_k >= MIN_USE:
                winner, _tot, peaked = exact_vote(sa, lo, hi, match_k, n_train, train_ids)
                sum_k_exact += float(match_k)
                if peaked == 1:
                    a_exact = 1
                    exact_apply += 1
                    if winner == token:
                        p_exact = 1.0
                        exact_hit += 1

            p_cho = 0.0
            a_cho = 0
            p_cj = 0.0
            a_cj = 0
            if position >= 2:
                mk, lo2, hi2 = longest_match(train_stream, sa, val_stream, position - 1)
                if mk >= MIN_USE:
                    want_c = int(val_cho[position - 1])
                    want_j = int(val_jung[position - 1])
                    w1, _t1, pk1, _f1 = analogical_vote(
                        sa, lo2, hi2, mk, n_train, train_ids, train_cho, train_jung,
                        want_c, want_j, 0,
                    )
                    sum_k_cho += float(mk)
                    if pk1 == 1:
                        a_cho = 1
                        cho_apply += 1
                        if w1 == token:
                            p_cho = 1.0
                            cho_hit += 1
                    w2, _t2, pk2, _f2 = analogical_vote(
                        sa, lo2, hi2, mk, n_train, train_ids, train_cho, train_jung,
                        want_c, want_j, 1,
                    )
                    sum_k_cj += float(mk)
                    if pk2 == 1:
                        a_cj = 1
                        cj_apply += 1
                        if w2 == token:
                            p_cj = 1.0
                            cj_hit += 1

            nll_e = mix_bpc(p401, p_exact, a_exact)
            nll_c = mix_bpc(p401, p_cho, a_cho)
            nll_j = mix_bpc(p401, p_cj, a_cj)
            n += 1
            local_sum += nll401
            exact_sum += nll_e
            cho_sum += nll_c
            cj_sum += nll_j
            if p401 < HARD_P:
                n_hard += 1
                hard_local += nll401
                hard_exact += nll_e
                hard_cho += nll_c
                hard_cj += nll_j
                if a_exact == 1:
                    hard_exact_apply += 1
                    if p_exact >= 1.0:
                        hard_exact_hit += 1
                if a_cho == 1:
                    hard_cho_apply += 1
                    if p_cho >= 1.0:
                        hard_cho_hit += 1
                if a_cj == 1:
                    hard_cj_apply += 1
                    if p_cj >= 1.0:
                        hard_cj_hit += 1
            cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    nf = float(n) if n else 1.0
    nh = float(n_hard) if n_hard else 1.0
    return np.asarray(
        [
            nf, nh,
            local_sum / nf, exact_sum / nf, cho_sum / nf, cj_sum / nf,
            hard_local / nh, hard_exact / nh, hard_cho / nh, hard_cj / nh,
            float(exact_apply) / nf, float(exact_hit) / float(exact_apply) if exact_apply else 0.0,
            float(cho_apply) / nf, float(cho_hit) / float(cho_apply) if cho_apply else 0.0,
            float(cj_apply) / nf, float(cj_hit) / float(cj_apply) if cj_apply else 0.0,
            float(hard_exact_apply) / nh, float(hard_exact_hit) / float(hard_exact_apply) if hard_exact_apply else 0.0,
            float(hard_cho_apply) / nh, float(hard_cho_hit) / float(hard_cho_apply) if hard_cho_apply else 0.0,
            float(hard_cj_apply) / nh, float(hard_cj_hit) / float(hard_cj_apply) if hard_cj_apply else 0.0,
            sum_k_exact / nf, sum_k_cho / nf, sum_k_cj / nf,
        ],
        dtype=np.float64,
    )


def pack_row(score):
    keys = [
        "n", "n_hard",
        "bpc_401", "bpc_exact", "bpc_cho", "bpc_cj",
        "hard_bpc_401", "hard_bpc_exact", "hard_bpc_cho", "hard_bpc_cj",
        "exact_apply", "exact_acc",
        "cho_apply", "cho_acc",
        "cj_apply", "cj_acc",
        "hard_exact_apply", "hard_exact_acc",
        "hard_cho_apply", "hard_cho_acc",
        "hard_cj_apply", "hard_cj_acc",
        "mean_k_exact", "mean_k_cho", "mean_k_cj",
    ]
    row = {key: float(score[i]) for i, key in enumerate(keys)}
    row["gain_exact"] = row["bpc_401"] - row["bpc_exact"]
    row["gain_cho"] = row["bpc_401"] - row["bpc_cho"]
    row["gain_cj"] = row["bpc_401"] - row["bpc_cj"]
    return row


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
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    val_stream = encode_codes(val, true_codes)
    _vk, val_cho, val_jung, _vg = encode_fields(val, true_codes, true_lengths)
    result = {
        "schema": "GLIM4_01_LCW_ORACLE_V1",
        "verdict": "ORACLE_LAST_CHO_WILDCARD",
        "config": {
            "hard_p": HARD_P,
            "lambda": LAMBDA,
            "min_use": MIN_USE,
            "max_l": MAX_L,
            "vote_cap": VOTE_CAP,
            "peak_frac": PEAK_FRAC,
        },
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[LCW] train={n} bits={table_bits}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        train_stream = encode_codes(train, true_codes)
        sa = build_sa(train_stream)
        _tk, train_cho, train_jung, _tg = encode_fields(train, true_codes, true_lengths)
        score = score_oracle(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats,
            train, train_stream, val_stream, sa,
            train_cho, train_jung, val_cho, val_jung,
        )
        row = pack_row(score)
        result["scales"][str(n)] = row
        print(
            f"[LCW] n={n} 401={row['bpc_401']:.4f} exact={row['bpc_exact']:.4f} "
            f"({row['gain_exact']:+.4f}) cho={row['bpc_cho']:.4f} ({row['gain_cho']:+.4f}) "
            f"cj={row['bpc_cj']:.4f} ({row['gain_cj']:+.4f}) "
            f"hard_acc exact={row['hard_exact_acc']:.3f} cho={row['hard_cho_acc']:.3f} "
            f"cj={row['hard_cj_acc']:.3f}",
            flush=True,
        )
        del train
    s1 = result["scales"]["1000000"]
    s10 = result["scales"]["10000000"]
    result["drop_401"] = s1["bpc_401"] - s10["bpc_401"]
    result["drop_exact"] = s1["bpc_exact"] - s10["bpc_exact"]
    result["drop_cho"] = s1["bpc_cho"] - s10["bpc_cho"]
    result["drop_cj"] = s1["bpc_cj"] - s10["bpc_cj"]
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[LCW] 1→10 401={result['drop_401']:.4f} exact={result['drop_exact']:.4f} "
        f"cho={result['drop_cho']:.4f} cj={result['drop_cj']:.4f} T64=1.3009",
        flush=True,
    )
    print("[VERDICT] ORACLE_LAST_CHO_WILDCARD", flush=True)


if __name__ == "__main__":
    main()
