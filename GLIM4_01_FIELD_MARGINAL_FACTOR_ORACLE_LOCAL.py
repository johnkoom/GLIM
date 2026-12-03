#!/usr/bin/env python3
"""Oracle: factor 4-01's legal-syllable mass into Hangul fields, recompose.

Not FIPP (no context n-grams). Not SA field-stage (no neighbor votes).
Same 4-01 last-64 joint, parsed from executable codewords, then
P(kind)P(cho)P(jung)P(jong) and peaked-cho collapse. Asks whether the
hard tail's *field* rank grows 1→10 enough to buy slope.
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
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import parse_fields
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import TABLE_BITS_BY_TRAIN
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_FIELD_MARGINAL_FACTOR_ORACLE_1M10M.json"
HARD_P = 0.05
LAMBDA = 0.20


def dense_fields(legal_codes, legal_lengths, legal_terminals, n_nodes):
    kinds = np.zeros(n_nodes, dtype=np.int32)
    raw_cho = np.zeros(n_nodes, dtype=np.int64)
    raw_jung = np.zeros(n_nodes, dtype=np.int64)
    raw_jong = np.zeros(n_nodes, dtype=np.int64)
    cho_map = {}
    jung_map = {}
    jong_map = {}
    for index in range(len(legal_terminals)):
        node = int(legal_terminals[index])
        kind, cho, jung, jong = parse_fields(legal_codes[index], int(legal_lengths[index]))
        kinds[node] = int(kind)
        if cho not in cho_map:
            cho_map[cho] = len(cho_map)
        if jung not in jung_map:
            jung_map[jung] = len(jung_map)
        if jong not in jong_map:
            jong_map[jong] = len(jong_map)
        raw_cho[node] = cho_map[cho]
        raw_jung[node] = jung_map[jung]
        raw_jong[node] = jong_map[jong]
    return (
        kinds,
        raw_cho.astype(np.int32),
        raw_jung.astype(np.int32),
        raw_jong.astype(np.int32),
        np.int32(len(cho_map)),
        np.int32(len(jung_map)),
        np.int32(len(jong_map)),
    )


@njit
def score_factor(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    kinds, cho_of, jung_of, jong_of, n_cho, n_jung, n_jong,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    cho_mass = np.empty(n_cho, dtype=np.float64)
    jung_mass = np.empty(n_jung, dtype=np.float64)
    jong_mass = np.empty(n_jong, dtype=np.float64)
    spec_mass = np.empty(n_cho, dtype=np.float64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    n = 0
    n_hard = 0
    local_sum = 0.0
    prod_sum = 0.0
    coll_sum = 0.0
    mix_prod_sum = 0.0
    mix_coll_sum = 0.0
    hard_local = 0.0
    hard_mix_prod = 0.0
    hard_mix_coll = 0.0
    cho_top1 = 0
    hard_cho_top1 = 0
    cho_top3 = 0
    hard_cho_top3 = 0
    jung_top1 = 0
    hard_jung_top1 = 0
    sum_cho_rank = 0.0
    sum_cho_rank_hard = 0.0
    prod_mass_true = 0.0
    coll_hit = 0
    hard_coll_hit = 0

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

            target = int(token_terminals[token])
            maximum = -1.0e300
            for terminal in legal_terminals:
                value = node_log2[int(terminal)]
                if value > maximum:
                    maximum = value
            scaled_sum = 0.0
            for terminal in legal_terminals:
                scaled_sum += 2.0 ** (node_log2[int(terminal)] - maximum)
            log2_mass = maximum + math.log2(scaled_sum)
            p401 = 2.0 ** (node_log2[target] - log2_mass)
            local_nll = -math.log2(p401) if p401 > 1.0e-300 else 1000.0

            for i in range(n_cho):
                cho_mass[i] = 0.0
                spec_mass[i] = 0.0
            for i in range(n_jung):
                jung_mass[i] = 0.0
            for i in range(n_jong):
                jong_mass[i] = 0.0
            kind0 = 0.0
            kind1 = 0.0
            for terminal in legal_terminals:
                node = int(terminal)
                p = 2.0 ** (node_log2[node] - log2_mass)
                k = int(kinds[node])
                if k == 0:
                    kind0 += p
                    spec_mass[int(cho_of[node])] += p
                else:
                    kind1 += p
                    cho_mass[int(cho_of[node])] += p
                    jung_mass[int(jung_of[node])] += p
                    jong_mass[int(jong_of[node])] += p

            tk = int(kinds[target])
            tc = int(cho_of[target])
            tj = int(jung_of[target])
            tg = int(jong_of[target])
            cho_rank = 1
            if tk == 1:
                for i in range(n_cho):
                    if cho_mass[i] > cho_mass[tc] + 1.0e-18:
                        cho_rank += 1
            jung_rank_hit = 1
            if tk == 1:
                best_j = jung_mass[tj]
                for i in range(n_jung):
                    if jung_mass[i] > best_j + 1.0e-18:
                        jung_rank_hit = 0
                        break

            best_c = 0.0
            arg_c = 0
            for i in range(n_cho):
                if cho_mass[i] > best_c:
                    best_c = cho_mass[i]
                    arg_c = i
            collapse_ok = 1 if tk == 1 and arg_c == tc else 0

            # independent product, then normalize
            prod_unnorm_target = 0.0
            prod_total = 0.0
            coll_target = 0.0
            coll_total = 0.0
            hang = kind1 if kind1 > 1.0e-18 else 1.0
            spec_z = kind0 if kind0 > 1.0e-18 else 1.0
            for terminal in legal_terminals:
                node = int(terminal)
                k = int(kinds[node])
                c = int(cho_of[node])
                if k == 0:
                    unnorm = spec_mass[c]
                    ckeep = 0.0
                else:
                    unnorm = kind1 * (cho_mass[c] / hang) * (
                        jung_mass[int(jung_of[node])] / hang
                    ) * (jong_mass[int(jong_of[node])] / hang)
                    p_term = 2.0 ** (node_log2[node] - log2_mass)
                    ckeep = p_term if c == arg_c else 0.0
                prod_total += unnorm
                coll_total += ckeep
                if node == target:
                    prod_unnorm_target = unnorm
                    coll_target = ckeep
            p_prod = (prod_unnorm_target / prod_total) if prod_total > 1.0e-18 else 0.0
            # peaked cho: hangul mass kept on argmax cho, specials keep 4-01
            # coll_total so far is only hangul-kept. add specials.
            spec_keep = 0.0
            if tk == 0:
                spec_keep = 2.0 ** (node_log2[target] - log2_mass)
            coll_total = coll_total + kind0
            if tk == 0:
                p_coll = spec_keep / coll_total if coll_total > 1.0e-18 else 0.0
            else:
                p_coll = coll_target / coll_total if coll_total > 1.0e-18 else 0.0

            p_mix_p = (1.0 - LAMBDA) * p401 + LAMBDA * p_prod
            p_mix_c = (1.0 - LAMBDA) * p401 + LAMBDA * p_coll
            nll_prod = -math.log2(p_prod) if p_prod > 1.0e-300 else 1000.0
            nll_coll = -math.log2(p_coll) if p_coll > 1.0e-300 else 1000.0
            nll_mp = -math.log2(p_mix_p) if p_mix_p > 1.0e-300 else 1000.0
            nll_mc = -math.log2(p_mix_c) if p_mix_c > 1.0e-300 else 1000.0

            n += 1
            local_sum += local_nll
            prod_sum += nll_prod
            coll_sum += nll_coll
            mix_prod_sum += nll_mp
            mix_coll_sum += nll_mc
            prod_mass_true += p_prod
            sum_cho_rank += float(cho_rank)
            if cho_rank == 1:
                cho_top1 += 1
            if cho_rank <= 3:
                cho_top3 += 1
            if jung_rank_hit == 1 and tk == 1:
                jung_top1 += 1
            if collapse_ok == 1:
                coll_hit += 1
            if p401 < HARD_P:
                n_hard += 1
                hard_local += local_nll
                hard_mix_prod += nll_mp
                hard_mix_coll += nll_mc
                sum_cho_rank_hard += float(cho_rank)
                if cho_rank == 1:
                    hard_cho_top1 += 1
                if cho_rank <= 3:
                    hard_cho_top3 += 1
                if jung_rank_hit == 1 and tk == 1:
                    hard_jung_top1 += 1
                if collapse_ok == 1:
                    hard_coll_hit += 1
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
            float(n), float(n_hard),
            local_sum / nf, prod_sum / nf, coll_sum / nf,
            mix_prod_sum / nf, mix_coll_sum / nf,
            hard_local / nh, hard_mix_prod / nh, hard_mix_coll / nh,
            float(cho_top1) / nf, float(hard_cho_top1) / nh,
            float(cho_top3) / nf, float(hard_cho_top3) / nh,
            sum_cho_rank / nf, sum_cho_rank_hard / nh,
            float(jung_top1) / nf, float(hard_jung_top1) / nh,
            prod_mass_true / nf,
            float(coll_hit) / nf, float(hard_coll_hit) / nh,
        ],
        dtype=np.float64,
    )


def pack_row(score):
    keys = [
        "n", "n_hard",
        "bpc_401", "bpc_prod", "bpc_coll",
        "bpc_mix_prod", "bpc_mix_coll",
        "hard_bpc_401", "hard_bpc_mix_prod", "hard_bpc_mix_coll",
        "cho_top1", "hard_cho_top1",
        "cho_top3", "hard_cho_top3",
        "mean_cho_rank", "mean_cho_rank_hard",
        "jung_top1", "hard_jung_top1",
        "mean_p_prod",
        "coll_hit", "hard_coll_hit",
    ]
    return {key: float(score[i]) for i, key in enumerate(keys)}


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
    n_nodes = int(len(parents))
    kinds, cho_of, jung_of, jong_of, n_cho, n_jung, n_jong = dense_fields(
        legal_codes, legal_lengths, legal_terminals, n_nodes,
    )
    result = {
        "schema": "GLIM4_01_FMF_ORACLE_V1",
        "verdict": "ORACLE_FIELD_MARGINAL_FACTOR",
        "config": {"hard_p": HARD_P, "lambda": LAMBDA, "n_cho": int(n_cho), "n_jung": int(n_jung), "n_jong": int(n_jong)},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    print(f"[FMF] fields cho={int(n_cho)} jung={int(n_jung)} jong={int(n_jong)}", flush=True)
    for n in (1_000_000, 10_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[FMF] train={n} bits={table_bits}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        score = score_factor(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats,
            kinds, cho_of, jung_of, jong_of, int(n_cho), int(n_jung), int(n_jong),
        )
        row = pack_row(score)
        row["gain_mix_prod"] = row["bpc_401"] - row["bpc_mix_prod"]
        row["gain_mix_coll"] = row["bpc_401"] - row["bpc_mix_coll"]
        result["scales"][str(n)] = row
        print(
            f"[FMF] n={n} 401={row['bpc_401']:.4f} mixP={row['bpc_mix_prod']:.4f} "
            f"({row['gain_mix_prod']:+.4f}) mixC={row['bpc_mix_coll']:.4f} "
            f"({row['gain_mix_coll']:+.4f}) hard_cho1={row['hard_cho_top1']:.3f} "
            f"hard_choR={row['mean_cho_rank_hard']:.2f} hard_coll={row['hard_coll_hit']:.3f}",
            flush=True,
        )
        del train
    s1 = result["scales"]["1000000"]
    s10 = result["scales"]["10000000"]
    result["drop_401"] = s1["bpc_401"] - s10["bpc_401"]
    result["drop_mix_prod"] = s1["bpc_mix_prod"] - s10["bpc_mix_prod"]
    result["drop_mix_coll"] = s1["bpc_mix_coll"] - s10["bpc_mix_coll"]
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[FMF] 1→10 401={result['drop_401']:.4f} mixP={result['drop_mix_prod']:.4f} "
        f"mixC={result['drop_mix_coll']:.4f} T64=1.3009",
        flush=True,
    )
    print("[VERDICT] ORACLE_FIELD_MARGINAL_FACTOR", flush=True)


if __name__ == "__main__":
    main()
