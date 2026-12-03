#!/usr/bin/env python3
"""Oracle: F1C8 tapered fill on p401-hard positions, plus λ=0.2 mix BPC."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import encode_fields
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import LAMBDA, TABLE_BITS_BY_TRAIN, encode_codes
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from GLIM4_01_TAPERED_CONTEXT_ORACLE_LOCAL import MIN_N, PEAK_FRAC, tapered_hash


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_TAPERED_F1C8_HARD_ORACLE_1M10M.json"
HARD_P = 0.05
N_FULL = 1
N_CHO = 8


def build_table(train_codes, train_cho, train_ids):
    nxt = defaultdict(lambda: defaultdict(int))
    need = N_FULL + N_CHO
    for i in range(need, len(train_ids)):
        key = tapered_hash(train_codes, train_cho, i, N_FULL, N_CHO)
        nxt[key][int(train_ids[i])] += 1
    totals = {key: sum(bucket.values()) for key, bucket in nxt.items()}
    return nxt, totals


def lookup(nxt, totals, key, true):
    total = totals.get(key, 0)
    if total < MIN_N:
        return 0.0, 0, 0, 0.0
    bucket = nxt[key]
    hist = bucket.get(true, 0) / total
    best_n = -1
    winner = -1
    for tok, c in bucket.items():
        if c > best_n:
            best_n = c
            winner = tok
    peaked = 1 if best_n / total >= PEAK_FRAC else 0
    hit = 1 if peaked == 1 and winner == true else 0
    return hist, peaked, hit, float(total)


@njit
def score_p401(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    p401s = np.empty(len(selected_positions), dtype=np.float64)
    nlls = np.empty(len(selected_positions), dtype=np.float64)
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
            p401s[cursor] = 2.0 ** (node_log2[target_node] - log2_mass)
            nlls[cursor] = proj_l
            cursor += 1
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return p401s, nlls


def pack_mix(p401, nll401, hist, peaked, hit):
    p_peak = 1.0 if hit else 0.0
    pmix_h = (1.0 - LAMBDA) * p401 + LAMBDA * hist
    pmix_p = (1.0 - LAMBDA) * p401 + LAMBDA * p_peak if peaked else p401
    if pmix_h < 1.0e-12:
        pmix_h = 1.0e-12
    if pmix_p < 1.0e-12:
        pmix_p = 1.0e-12
    return -math.log2(pmix_h), -math.log2(pmix_p)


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
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    val_codes = encode_codes(val, true_codes)
    _vk, val_cho, _vj, _vg = encode_fields(val, true_codes, true_lengths)
    result = {
        "schema": "GLIM4_01_TAPERED_F1C8_HARD_V1",
        "verdict": "ORACLE_TAPERED_F1C8_HARD",
        "config": {"hard_p": HARD_P, "lambda": LAMBDA, "n_full": N_FULL, "n_cho": N_CHO},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[F1C8H] train={n}", flush=True)
        train_codes = encode_codes(train, true_codes)
        _tk, train_cho, _tj, _tg = encode_fields(train, true_codes, true_lengths)
        nxt, totals = build_table(train_codes, train_cho, train)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        p401s, nlls = score_p401(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals, *model, stats,
        )
        n_all = 0
        n_hard = 0
        fill = 0
        hard_fill = 0
        hist_sum = 0.0
        hard_hist = 0.0
        peak_n = 0
        peak_hit = 0
        hard_peak_n = 0
        hard_peak_hit = 0
        local = 0.0
        mixh = 0.0
        mixp = 0.0
        for idx, pos in enumerate(selected.tolist()):
            i = int(pos)
            p401 = float(p401s[idx])
            nll401 = float(nlls[idx])
            hist, peaked, hit, _tot = (0.0, 0, 0, 0.0)
            if i >= N_FULL + N_CHO:
                key = tapered_hash(val_codes, val_cho, i, N_FULL, N_CHO)
                hist, peaked, hit, _tot = lookup(nxt, totals, key, int(val[i]))
            nll_h, nll_p = pack_mix(p401, nll401, hist, peaked, hit)
            n_all += 1
            local += nll401
            mixh += nll_h
            mixp += nll_p
            if hist > 0.0 or peaked or _tot >= MIN_N:
                # filled if totals>=MIN_N; lookup returns hist even if 0
                pass
            filled = 1 if i >= N_FULL + N_CHO and totals.get(
                tapered_hash(val_codes, val_cho, i, N_FULL, N_CHO), 0
            ) >= MIN_N else 0
            if filled:
                fill += 1
                hist_sum += hist
                if peaked:
                    peak_n += 1
                    peak_hit += hit
            if p401 < HARD_P:
                n_hard += 1
                if filled:
                    hard_fill += 1
                    hard_hist += hist
                    if peaked:
                        hard_peak_n += 1
                        hard_peak_hit += hit
        row = {
            "n": float(n_all),
            "n_hard": float(n_hard),
            "bpc_401": local / n_all,
            "bpc_mix_hist": mixh / n_all,
            "bpc_mix_peak": mixp / n_all,
            "gain_hist": (local - mixh) / n_all,
            "gain_peak": (local - mixp) / n_all,
            "fill": fill / n_all,
            "hard_fill": hard_fill / n_hard if n_hard else 0.0,
            "hist_p": hist_sum / fill if fill else 0.0,
            "hard_hist_p": hard_hist / hard_fill if hard_fill else 0.0,
            "peak_acc": peak_hit / peak_n if peak_n else 0.0,
            "hard_peak_acc": hard_peak_hit / hard_peak_n if hard_peak_n else 0.0,
            "hard_peak_apply": hard_peak_n / n_hard if n_hard else 0.0,
        }
        result["scales"][str(n)] = row
        print(
            f"[F1C8H] n={n} 401={row['bpc_401']:.4f} mixH={row['bpc_mix_hist']:.4f} "
            f"({row['gain_hist']:+.4f}) mixP={row['bpc_mix_peak']:.4f} ({row['gain_peak']:+.4f}) "
            f"fill={row['fill']:.3f} hard_fill={row['hard_fill']:.3f} "
            f"hard_hist={row['hard_hist_p']:.3f} hard_peak_acc={row['hard_peak_acc']:.3f}",
            flush=True,
        )
        del train
    s1 = result["scales"]["1000000"]
    s10 = result["scales"]["10000000"]
    result["drop_401"] = s1["bpc_401"] - s10["bpc_401"]
    result["drop_hist"] = s1["bpc_mix_hist"] - s10["bpc_mix_hist"]
    result["drop_peak"] = s1["bpc_mix_peak"] - s10["bpc_mix_peak"]
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[F1C8H] 1→10 401={result['drop_401']:.4f} hist={result['drop_hist']:.4f} "
        f"peak={result['drop_peak']:.4f} T64=1.3009",
        flush=True,
    )
    print("[VERDICT] ORACLE_TAPERED_F1C8_HARD", flush=True)


if __name__ == "__main__":
    main()
