#!/usr/bin/env python3
"""1M oracle: CDSA longest-match neighborhood, token vs Hangul-field votes.

Does not retune CDSA MIN_USE/λ/vote_cap/MAX_L/peak_frac. Asks whether
next-cho / cho+jung class is peaked when the full next token is not, and
whether histogram or field-staged mix would change 1M BPC without tanking
the CDSA intercept. Fields are parsed from the executable codeword.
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
from glim_encoder import CHO_LEN_BITS, JONG_LEN_BITS, JUNG_LEN_BITS


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_CDSA_FIELD_STAGE_ORACLE_1M.json"
SCHEMA = "GLIM4_01_CDSA_FSSA_ORACLE_V1"


@njit
def parse_fields(code, length):
    if length <= 0:
        return np.int64(0), np.int64(0), np.int64(0), np.int64(0)
    first = int((code >> np.uint64(length - 1)) & np.uint64(1))
    if first == 0:
        sid = 0
        lim = length if length < 5 else 5
        for i in range(1, lim):
            sid = (sid << 1) | int((code >> np.uint64(length - 1 - i)) & np.uint64(1))
        return np.int64(0), np.int64(0x40000000 | sid), np.int64(0), np.int64(0)
    pos = 1
    cho_len = 0
    for offset in range(CHO_LEN_BITS):
        if pos + offset >= length:
            return np.int64(0), np.int64(0), np.int64(0), np.int64(0)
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
            return np.int64(1), np.int64(cho), np.int64(0), np.int64(0)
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
    pos += jung_len
    jong_len = 0
    for offset in range(JONG_LEN_BITS):
        if pos + offset >= length:
            return np.int64(1), np.int64(cho), np.int64(jung), np.int64(0)
        jong_len = (jong_len << 1) | int(
            (code >> np.uint64(length - 1 - (pos + offset))) & np.uint64(1)
        )
    pos += JONG_LEN_BITS
    jong = 0
    for offset in range(jong_len):
        if pos + offset >= length:
            break
        jong = (jong << 1) | int(
            (code >> np.uint64(length - 1 - (pos + offset))) & np.uint64(1)
        )
    return np.int64(1), np.int64(cho), np.int64(jung), np.int64(jong)


@njit
def encode_fields(ids, codes, lengths):
    n = len(ids)
    kind = np.empty(n, dtype=np.int64)
    cho = np.empty(n, dtype=np.int64)
    jung = np.empty(n, dtype=np.int64)
    jong = np.empty(n, dtype=np.int64)
    for index in range(n):
        token = int(ids[index])
        kind[index], cho[index], jung[index], jong[index] = parse_fields(
            codes[token], int(lengths[token])
        )
    return kind, cho, jung, jong


@njit
def gather_nexts(sa, lo, hi, match_len, n_train, train_ids, train_kind, train_cho, train_jung, train_jong):
    span = hi - lo
    take = span if span < VOTE_CAP else VOTE_CAP
    step = 1 if span <= VOTE_CAP else span // VOTE_CAP
    nxt = np.full(VOTE_CAP, -1, dtype=np.int64)
    kind = np.zeros(VOTE_CAP, dtype=np.int64)
    cho = np.zeros(VOTE_CAP, dtype=np.int64)
    jung = np.zeros(VOTE_CAP, dtype=np.int64)
    jong = np.zeros(VOTE_CAP, dtype=np.int64)
    total = 0
    for i in range(take):
        pos = int(sa[lo + i * step])
        nxt_i = pos + match_len
        if nxt_i >= n_train:
            continue
        nxt[total] = int(train_ids[nxt_i])
        kind[total] = int(train_kind[nxt_i])
        cho[total] = int(train_cho[nxt_i])
        jung[total] = int(train_jung[nxt_i])
        jong[total] = int(train_jong[nxt_i])
        total += 1
    return nxt, kind, cho, jung, jong, total


@njit
def mix_nll(p401, p_sa, applied):
    if applied == 0:
        pmix = p401
    else:
        pmix = (1.0 - LAMBDA) * p401 + LAMBDA * p_sa
    if pmix < 1.0e-12:
        pmix = 1.0e-12
    return -math.log2(pmix)


@njit
def peaked_id(values, total):
    if total <= 0:
        return -1, 0, 0, 0
    seen = np.full(VOTE_CAP, -1, dtype=np.int64)
    counts = np.zeros(VOTE_CAP, dtype=np.int32)
    n_unique = 0
    for i in range(total):
        val = int(values[i])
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
    return winner, best_n, peaked, n_unique


@njit
def hist_mass(values, total, target):
    if total <= 0:
        return 0.0
    hit = 0
    for i in range(total):
        if int(values[i]) == target:
            hit += 1
    return hit / float(total)


@njit
def pair_key(a, b):
    return (int(a) << 32) ^ (int(b) & 0xFFFFFFFF)


@njit
def score_oracle(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    train_ids, train_codes_stream, val_codes_stream, sa,
    train_kind, train_cho, train_jung, train_jong,
    val_kind, val_cho, val_jung, val_jong,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_proj = 0.0
    peaked_proj = 0.0
    hist_proj = 0.0
    staged_proj = 0.0
    found_hits = 0
    peaked_apply = 0
    peaked_hit = 0
    hist_mass_sum = 0.0
    cho_peak_n = 0
    cho_peak_hit = 0
    cj_peak_n = 0
    cj_peak_hit = 0
    extra_cj_n = 0
    extra_cj_hit = 0
    extra_cho_n = 0
    extra_cho_hit = 0
    unique_sum = 0.0
    span_sum = 0.0
    bin_n = np.zeros(4, dtype=np.float64)
    bin_hist = np.zeros(4, dtype=np.float64)
    bin_peak_n = np.zeros(4, dtype=np.float64)
    bin_peak_hit = np.zeros(4, dtype=np.float64)
    bin_hist_gain = np.zeros(4, dtype=np.float64)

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
            p_peaked = 0.0
            p_hist = 0.0
            p_staged = 0.0
            applied_peaked = 0
            applied_hist = 0
            applied_staged = 0
            match_k, lo, hi = longest_match(train_codes_stream, sa, val_codes_stream, position)
            if match_k >= MIN_USE:
                found_hits += 1
                nxt, _kind, cho, jung, _jong, total = gather_nexts(
                    sa, lo, hi, match_k, len(train_ids),
                    train_ids, train_kind, train_cho, train_jung, train_jong,
                )
                if total > 0:
                    span_sum += float(hi - lo)
                    tok_w, _tok_n, tok_pk, n_unique = peaked_id(nxt, total)
                    unique_sum += float(n_unique)
                    p_hist = hist_mass(nxt, total, token)
                    hist_mass_sum += p_hist
                    applied_hist = 1
                    t_cho = int(val_cho[position])
                    t_jung = int(val_jung[position])
                    cj = np.empty(VOTE_CAP, dtype=np.int64)
                    for i in range(total):
                        cj[i] = pair_key(int(cho[i]), int(jung[i]))
                    cho_w, _cho_n, cho_pk, _cho_u = peaked_id(cho, total)
                    cj_w, _cj_n, cj_pk, _cj_u = peaked_id(cj, total)
                    if cho_pk == 1:
                        cho_peak_n += 1
                        if cho_w == t_cho:
                            cho_peak_hit += 1
                    if cj_pk == 1:
                        cj_peak_n += 1
                        if cj_w == pair_key(t_cho, t_jung):
                            cj_peak_hit += 1
                    if tok_pk == 1:
                        applied_peaked = 1
                        applied_staged = 1
                        peaked_apply += 1
                        if tok_w == token:
                            peaked_hit += 1
                            p_peaked = 1.0
                        p_staged = p_peaked
                    elif cj_pk == 1:
                        extra_cj_n += 1
                        applied_staged = 1
                        if cj_w == pair_key(t_cho, t_jung):
                            extra_cj_hit += 1
                            p_staged = 1.0
                    elif cho_pk == 1:
                        extra_cho_n += 1
                        applied_staged = 1
                        if cho_w == t_cho:
                            extra_cho_hit += 1
                            p_staged = 1.0
            peaked_proj += mix_nll(p401, p_peaked, applied_peaked)
            hist_proj += mix_nll(p401, p_hist, applied_hist)
            staged_proj += mix_nll(p401, p_staged, applied_staged)
            bucket = 0
            if p401 >= 0.40:
                bucket = 3
            elif p401 >= 0.15:
                bucket = 2
            elif p401 >= 0.05:
                bucket = 1
            bin_n[bucket] += 1.0
            bin_hist[bucket] += p_hist
            if applied_peaked == 1:
                bin_peak_n[bucket] += 1.0
                if p_peaked >= 1.0:
                    bin_peak_hit[bucket] += 1.0
            bin_hist_gain[bucket] += mix_nll(p401, 0.0, 0) - mix_nll(p401, p_hist, applied_hist)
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
            local_proj, peaked_proj, hist_proj, staged_proj, count_sel,
            float(found_hits), float(peaked_apply), float(peaked_hit),
            hist_mass_sum, float(cho_peak_n), float(cho_peak_hit),
            float(cj_peak_n), float(cj_peak_hit),
            float(extra_cj_n), float(extra_cj_hit),
            float(extra_cho_n), float(extra_cho_hit),
            unique_sum, span_sum,
            bin_n[0], bin_n[1], bin_n[2], bin_n[3],
            bin_hist[0], bin_hist[1], bin_hist[2], bin_hist[3],
            bin_peak_n[0], bin_peak_n[1], bin_peak_n[2], bin_peak_n[3],
            bin_peak_hit[0], bin_peak_hit[1], bin_peak_hit[2], bin_peak_hit[3],
            bin_hist_gain[0], bin_hist_gain[1], bin_hist_gain[2], bin_hist_gain[3],
        ],
        dtype=np.float64,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=1_000_000)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    parser.add_argument("--local-bits", type=int, default=0)
    parser.add_argument("--linspace-start", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    table_bits = args.local_bits or TABLE_BITS_BY_TRAIN.get(args.train_chars, 24)
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = payload["train"].astype(np.int64, copy=False)[: args.train_chars]
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    sample_count = min(args.sample_positions, len(val) - 1)
    start = max(1, args.linspace_start)
    selected = np.unique(np.linspace(start, len(val) - 1, sample_count, dtype=np.int64))
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
    *model, stats = tables
    train_stream = encode_codes(train, true_codes)
    val_stream = encode_codes(val, true_codes)
    print(f"[ORACLE] suffix array n={len(train_stream)}", flush=True)
    sa = build_sa(train_stream)
    train_kind, train_cho, train_jung, train_jong = encode_fields(train, true_codes, true_lengths)
    val_kind, val_cho, val_jung, val_jong = encode_fields(val, true_codes, true_lengths)
    score = score_oracle(
        val, true_codes, true_lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats,
        train, train_stream, val_stream, sa,
        train_kind, train_cho, train_jung, train_jong,
        val_kind, val_cho, val_jung, val_jong,
    )
    count = float(score[4])
    found = float(score[5])
    peaked_apply = float(score[6])

    def _bin_row(arr, idx, count_sel):
        n = float(arr[19 + idx])
        peak_n = float(arr[27 + idx])
        return {
            "n": n,
            "frac": n / count_sel if count_sel else 0.0,
            "mean_hist_mass": float(arr[23 + idx] / n) if n else 0.0,
            "peaked_apply": peak_n / n if n else 0.0,
            "peaked_acc": float(arr[31 + idx] / peak_n) if peak_n else 0.0,
            "hist_gain_contrib": float(arr[35 + idx] / count_sel) if count_sel else 0.0,
        }
    result = {
        "schema": SCHEMA,
        "verdict": "ORACLE_CDSA_FIELD_STAGE",
        "hypothesis": "cdsa_match_field_stage_counterfactual",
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
        },
        "arms": {
            "TRUE": {
                "local_projected_bpc": float(score[0] / count),
                "peaked_mix_bpc": float(score[1] / count),
                "hist_mix_bpc": float(score[2] / count),
                "staged_mix_bpc": float(score[3] / count),
                "peaked_gain": float((score[0] - score[1]) / count),
                "hist_gain": float((score[0] - score[2]) / count),
                "staged_gain": float((score[0] - score[3]) / count),
                "found_rate": found / count,
                "peaked_apply": peaked_apply / count,
                "peaked_acc": float(score[7] / peaked_apply) if peaked_apply else 0.0,
                "mean_hist_mass_on_true": float(score[8] / found) if found else 0.0,
                "cho_peak_rate": float(score[9] / found) if found else 0.0,
                "cho_peak_acc": float(score[10] / score[9]) if score[9] else 0.0,
                "cj_peak_rate": float(score[11] / found) if found else 0.0,
                "cj_peak_acc": float(score[12] / score[11]) if score[11] else 0.0,
                "extra_cj_rate": float(score[13] / count),
                "extra_cj_acc": float(score[14] / score[13]) if score[13] else 0.0,
                "extra_cho_rate": float(score[15] / count),
                "extra_cho_acc": float(score[16] / score[15]) if score[15] else 0.0,
                "mean_winner_count": float(score[17] / found) if found else 0.0,
                "mean_span": float(score[18] / found) if found else 0.0,
                "p401_bins": {
                    "p_lt_0.05": _bin_row(score, 0, count),
                    "p_0.05_0.15": _bin_row(score, 1, count),
                    "p_0.15_0.40": _bin_row(score, 2, count),
                    "p_ge_0.40": _bin_row(score, 3, count),
                },
                "sample_count": int(count),
            }
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    true = result["arms"]["TRUE"]
    print(
        f"[ORACLE] local={true['local_projected_bpc']:.4f} "
        f"peaked={true['peaked_mix_bpc']:.4f}({true['peaked_gain']:+.4f}) "
        f"hist={true['hist_mix_bpc']:.4f}({true['hist_gain']:+.4f}) "
        f"staged={true['staged_mix_bpc']:.4f}({true['staged_gain']:+.4f})",
        flush=True,
    )
    print(
        f"[ORACLE] peaked_acc={true['peaked_acc']:.3f} hist_p={true['mean_hist_mass_on_true']:.3f} "
        f"cj_acc={true['cj_peak_acc']:.3f} extra_cj={true['extra_cj_rate']:.3f}/{true['extra_cj_acc']:.3f} "
        f"extra_cho={true['extra_cho_rate']:.3f}/{true['extra_cho_acc']:.3f}",
        flush=True,
    )
    for name, row in true["p401_bins"].items():
        print(
            f"[BIN] {name} frac={row['frac']:.3f} hist_p={row['mean_hist_mass']:.3f} "
            f"peak_acc={row['peaked_acc']:.3f} hist_d={row['hist_gain_contrib']:+.4f}",
            flush=True,
        )
    print("[VERDICT] ORACLE_CDSA_FIELD_STAGE", flush=True)


if __name__ == "__main__":
    main()
