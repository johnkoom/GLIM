#!/usr/bin/env python3
"""4-01 projected BPC on the locked far points, after-space vs mid-word.

Same 1024 linspace as T64. Adds the 30M point so the opponent slice has a
matched 4-01 board. Does not mix or retune.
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
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import TABLE_BITS_BY_TRAIN
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_BOUNDARY_BPC_ORACLE_1M10M30M.json"


@njit
def word_index(ids, space_mask, position):
    if position <= 0:
        return 1
    idx = 1
    cursor = position - 1
    while cursor >= 0:
        tok = int(ids[cursor])
        if int(space_mask[tok]) == 1:
            break
        idx += 1
        cursor -= 1
        if idx > 12:
            break
    return idx


@njit
def score_bound(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    space_mask,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    n = 0
    n_space = 0
    n_mid = 0
    sum_all = 0.0
    sum_space = 0.0
    sum_mid = 0.0
    w_n = np.zeros(5, dtype=np.int64)
    w_sum = np.zeros(5, dtype=np.float64)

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
            _r, nll, _m = projected_nll_from_logs(node_log2, legal_terminals, target)
            after = 1 if position > 0 and int(space_mask[int(ids[position - 1])]) == 1 else 0
            wi = word_index(ids, space_mask, position)
            if wi > 4:
                wi = 4
            n += 1
            sum_all += nll
            w_n[wi] += 1
            w_sum[wi] += nll
            if after == 1:
                n_space += 1
                sum_space += nll
            else:
                n_mid += 1
                sum_mid += nll
            cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    out = np.zeros(16, dtype=np.float64)
    out[0] = float(n)
    out[1] = sum_all / float(n) if n else 0.0
    out[2] = float(n_space)
    out[3] = sum_space / float(n_space) if n_space else 0.0
    out[4] = float(n_mid)
    out[5] = sum_mid / float(n_mid) if n_mid else 0.0
    for i in range(1, 5):
        out[4 + i * 2] = float(w_n[i])
        out[5 + i * 2] = w_sum[i] / float(w_n[i]) if w_n[i] else 0.0
    return out


def pack_row(score):
    return {
        "n": float(score[0]),
        "bpc": float(score[1]),
        "n_space": float(score[2]),
        "space_bpc": float(score[3]),
        "n_mid": float(score[4]),
        "mid_bpc": float(score[5]),
        "w1_n": float(score[6]),
        "w1_bpc": float(score[7]),
        "w2_n": float(score[8]),
        "w2_bpc": float(score[9]),
        "w3_n": float(score[10]),
        "w3_bpc": float(score[11]),
        "w4_n": float(score[12]),
        "w4_bpc": float(score[13]),
    }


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
    space_mask = np.zeros(len(chars), dtype=np.int8)
    for index, ch in enumerate(chars):
        if ch in (" ", "\n", "\t", "\r"):
            space_mask[index] = 1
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
    result = {
        "schema": "GLIM4_01_BOUNDARY_BPC_V1",
        "verdict": "ORACLE_BOUNDARY_BPC",
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000, 30_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[BPC] train={n} bits={table_bits}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        row = pack_row(
            score_bound(
                val, true_codes, true_lengths, terminals, selected,
                parents, edge_bits, depths, legal_terminals,
                *model, stats, space_mask,
            )
        )
        result["scales"][str(n)] = row
        print(
            f"[BPC] n={n} all={row['bpc']:.4f} space={row['space_bpc']:.4f} "
            f"mid={row['mid_bpc']:.4f} w1={row['w1_bpc']:.4f} w2={row['w2_bpc']:.4f}",
            flush=True,
        )
        del train
    s1 = result["scales"]["1000000"]
    s10 = result["scales"]["10000000"]
    s30 = result["scales"]["30000000"]
    result["drop_1_10"] = {
        "all": s1["bpc"] - s10["bpc"],
        "space": s1["space_bpc"] - s10["space_bpc"],
        "mid": s1["mid_bpc"] - s10["mid_bpc"],
        "w1": s1["w1_bpc"] - s10["w1_bpc"],
        "w2": s1["w2_bpc"] - s10["w2_bpc"],
    }
    result["drop_10_30"] = {
        "all": s10["bpc"] - s30["bpc"],
        "space": s10["space_bpc"] - s30["space_bpc"],
        "mid": s10["mid_bpc"] - s30["mid_bpc"],
        "w1": s10["w1_bpc"] - s30["w1_bpc"],
        "w2": s10["w2_bpc"] - s30["w2_bpc"],
    }
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[BPC] 1→10 all={result['drop_1_10']['all']:.4f} "
        f"space={result['drop_1_10']['space']:.4f} mid={result['drop_1_10']['mid']:.4f}",
        flush=True,
    )
    print("[VERDICT] ORACLE_BOUNDARY_BPC", flush=True)


if __name__ == "__main__":
    main()
