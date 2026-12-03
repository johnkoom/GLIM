#!/usr/bin/env python3
"""Oracle: 4-01 rank of the true legal syllable, overall vs p401<0.05.

If hard-tail rank improves 1→10, calibration could be a slope body.
If rank is stuck, sidecar n-grams cannot buy the missing 0.40.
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
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_TRUE_RANK_ORACLE_1M10M.json"
HARD_P = 0.05


@njit
def score_ranks(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    n = 0
    n_hard = 0
    sum_p = 0.0
    sum_p_hard = 0.0
    sum_rank = 0.0
    sum_rank_hard = 0.0
    top1 = 0
    top5 = 0
    top20 = 0
    hard_top1 = 0
    hard_top5 = 0
    hard_top20 = 0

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
            maximum = -1.0e300
            for terminal in legal_terminals:
                value = node_log2[int(terminal)]
                if value > maximum:
                    maximum = value
            scaled_sum = 0.0
            for terminal in legal_terminals:
                scaled_sum += 2.0 ** (node_log2[int(terminal)] - maximum)
            log2_mass = maximum + math.log2(scaled_sum)
            p401 = 2.0 ** (node_log2[target_node] - log2_mass)
            better = 0
            for terminal in legal_terminals:
                if node_log2[int(terminal)] > node_log2[target_node] + 1.0e-12:
                    better += 1
            rank = better + 1
            n += 1
            sum_p += p401
            sum_rank += float(rank)
            if rank == 1:
                top1 += 1
            if rank <= 5:
                top5 += 1
            if rank <= 20:
                top20 += 1
            if p401 < HARD_P:
                n_hard += 1
                sum_p_hard += p401
                sum_rank_hard += float(rank)
                if rank == 1:
                    hard_top1 += 1
                if rank <= 5:
                    hard_top5 += 1
                if rank <= 20:
                    hard_top20 += 1
            cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    return np.asarray(
        [
            float(n), float(n_hard), sum_p, sum_p_hard, sum_rank, sum_rank_hard,
            float(top1), float(top5), float(top20),
            float(hard_top1), float(hard_top5), float(hard_top20),
        ],
        dtype=np.float64,
    )


def pack_row(score):
    n = float(score[0])
    n_hard = float(score[1])
    return {
        "n": n,
        "hard_frac": n_hard / n if n else 0.0,
        "mean_p": float(score[2] / n) if n else 0.0,
        "mean_p_hard": float(score[3] / n_hard) if n_hard else 0.0,
        "mean_rank": float(score[4] / n) if n else 0.0,
        "mean_rank_hard": float(score[5] / n_hard) if n_hard else 0.0,
        "top1": float(score[6] / n) if n else 0.0,
        "top5": float(score[7] / n) if n else 0.0,
        "top20": float(score[8] / n) if n else 0.0,
        "hard_top1": float(score[9] / n_hard) if n_hard else 0.0,
        "hard_top5": float(score[10] / n_hard) if n_hard else 0.0,
        "hard_top20": float(score[11] / n_hard) if n_hard else 0.0,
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
        "schema": "GLIM4_01_TRUE_RANK_V1",
        "verdict": "ORACLE_TRUE_RANK",
        "config": {"hard_p": HARD_P},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[RANK] train={n} bits={table_bits}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        score = score_ranks(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats,
        )
        row = pack_row(score)
        result["scales"][str(n)] = row
        print(
            f"[RANK] n={n} hard={row['hard_frac']:.3f} rank={row['mean_rank']:.1f} "
            f"hard_rank={row['mean_rank_hard']:.1f} top1={row['top1']:.3f} "
            f"hard_top1={row['hard_top1']:.3f} hard_top5={row['hard_top5']:.3f} "
            f"hard_top20={row['hard_top20']:.3f}",
            flush=True,
        )
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_TRUE_RANK", flush=True)


if __name__ == "__main__":
    main()
