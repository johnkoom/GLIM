#!/usr/bin/env python3
"""Oracle: are p401-hard targets rare types or common types in new contexts?"""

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
DEFAULT_OUTPUT = ROOT / "GLIM4_01_HARD_TAIL_TYPE_ORACLE_1M10M.json"
HARD_P = 0.05


@njit
def score_type(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    train_count,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    n = 0
    n_hard = 0
    hard_cnt = 0.0
    easy_cnt = 0.0
    hard_zero = 0
    hard_lt5 = 0
    hard_lt20 = 0
    easy_zero = 0
    easy_lt5 = 0
    hard_log = 0.0
    easy_log = 0.0
    n_easy = 0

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
            _raw, _proj, log2_mass = projected_nll_from_logs(node_log2, legal_terminals, target_node)
            p401 = 2.0 ** (node_log2[target_node] - log2_mass)
            cnt = float(train_count[token])
            n += 1
            if p401 < HARD_P:
                n_hard += 1
                hard_cnt += cnt
                hard_log += math.log(cnt + 1.0)
                if cnt <= 0.0:
                    hard_zero += 1
                if cnt < 5.0:
                    hard_lt5 += 1
                if cnt < 20.0:
                    hard_lt20 += 1
            else:
                n_easy += 1
                easy_cnt += cnt
                easy_log += math.log(cnt + 1.0)
                if cnt <= 0.0:
                    easy_zero += 1
                if cnt < 5.0:
                    easy_lt5 += 1
            cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    nf = float(n) if n else 1.0
    nh = float(n_hard) if n_hard else 1.0
    ne = float(n_easy) if n_easy else 1.0
    return np.asarray(
        [
            nf, nh, ne,
            hard_cnt / nh, easy_cnt / ne,
            hard_log / nh, easy_log / ne,
            float(hard_zero) / nh, float(hard_lt5) / nh, float(hard_lt20) / nh,
            float(easy_zero) / ne, float(easy_lt5) / ne,
        ],
        dtype=np.float64,
    )


def pack_row(score):
    keys = [
        "n", "n_hard", "n_easy",
        "hard_mean_count", "easy_mean_count",
        "hard_mean_log1p", "easy_mean_log1p",
        "hard_unseen", "hard_lt5", "hard_lt20",
        "easy_unseen", "easy_lt5",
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
    result = {
        "schema": "GLIM4_01_HARD_TAIL_TYPE_V1",
        "verdict": "ORACLE_HARD_TAIL_TYPE",
        "config": {"hard_p": HARD_P},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[TYPE] train={n} bits={table_bits}", flush=True)
        counts = np.bincount(train, minlength=int(true_codes.shape[0])).astype(np.int64)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        score = score_type(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats, counts,
        )
        row = pack_row(score)
        result["scales"][str(n)] = row
        print(
            f"[TYPE] n={n} hard_mean={row['hard_mean_count']:.1f} easy_mean={row['easy_mean_count']:.1f} "
            f"hard_lt5={row['hard_lt5']:.3f} hard_lt20={row['hard_lt20']:.3f} "
            f"hard_unseen={row['hard_unseen']:.3f}",
            flush=True,
        )
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_HARD_TAIL_TYPE", flush=True)


if __name__ == "__main__":
    main()
