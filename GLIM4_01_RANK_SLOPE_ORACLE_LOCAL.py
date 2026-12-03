#!/usr/bin/env python3
"""Oracle: 4-01 rank among the locked cache vocab at 1M/10M/30M.

NEIGHBOR_GEOMETRY: T64 30M mean rank 25.5 / w2-novel 23.1.
LONGHIT: novels already use last-64. This asks whether 4-01's *rank*
of the true next token among the same 1817 IDs improves 1→10, or only
its BPC does. Same trie projection, no new body.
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
from GLIM4_01_COPY_NOVEL_BPC_ORACLE_LOCAL import echo_label, word_index
from GLIM4_01_NEIGHBOR_GEOMETRY_ORACLE_LOCAL import pack_ranks
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_RANK_SLOPE_ORACLE.json"


@njit
def log2_mass_of(node_log2, legal_terminals):
    maximum = -1.0e300
    for terminal in legal_terminals:
        value = node_log2[int(terminal)]
        if value > maximum:
            maximum = value
    scaled = 0.0
    for terminal in legal_terminals:
        scaled += 2.0 ** (node_log2[int(terminal)] - maximum)
    return maximum + math.log2(scaled)


@njit
def rank_true(node_log2, token_terminals, true_id, mass):
    true_nll = -node_log2[int(token_terminals[true_id])] + mass
    better = 0
    ties = 0
    for index in range(len(token_terminals)):
        nll = -node_log2[int(token_terminals[index])] + mass
        if nll < true_nll:
            better += 1
        elif nll == true_nll:
            ties += 1
    return 1.0 + float(better) + 0.5 * float(ties - 1 if ties > 1 else 0)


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
    ranks = np.empty(len(selected_positions), dtype=np.float64)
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
            mass = log2_mass_of(node_log2, legal_terminals)
            ranks[cursor] = rank_true(node_log2, token_terminals, token, mass)
            cursor += 1
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return ranks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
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
        np.linspace(1, len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    kind = np.array(
        [int(parse_fields(true_codes[i], int(true_lengths[i]))[0]) for i in range(len(chars))],
        dtype=np.int64,
    )
    labels = np.zeros(len(selected), dtype=np.int8)
    word_idx = np.zeros(len(selected), dtype=np.int8)
    for index, pos in enumerate(selected.tolist()):
        i = int(pos)
        labels[index] = echo_label(val, space_mask, kind, i)
        wi = word_index(val, space_mask, i)
        word_idx[index] = 4 if wi > 4 else wi
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    parents, edge_bits, depths, legal_terminals = g714.build_trie(legal_codes, legal_lengths)
    terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    result = {
        "schema": "GLIM4_01_RANK_SLOPE_V1",
        "verdict": "ORACLE_RANK_SLOPE",
        "t64_30m_ref": {"mean_rank": 25.53564453125, "w2_novel_mean_rank": 23.136942675159236},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000, 30_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[RK] train={n} bits={table_bits}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        ranks = score_ranks(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats,
        )
        row = pack_ranks(ranks, labels, word_idx)
        result["scales"][str(n)] = row
        print(
            f"[RK] n={n} mean={row['mean_rank']:.1f} mrr={row['mrr']:.3f} "
            f"top10={row['top10']:.3f} w2_novel={row.get('w2_novel_mean_rank')}",
            flush=True,
        )
        del train
    s1 = result["scales"]["1000000"]
    s10 = result["scales"]["10000000"]
    s30 = result["scales"]["30000000"]
    result["drop_rank_1_10"] = {
        "mean_rank": s1["mean_rank"] - s10["mean_rank"],
        "w2_novel_mean_rank": s1.get("w2_novel_mean_rank", 0.0) - s10.get("w2_novel_mean_rank", 0.0),
    }
    result["drop_rank_10_30"] = {
        "mean_rank": s10["mean_rank"] - s30["mean_rank"],
        "w2_novel_mean_rank": s10.get("w2_novel_mean_rank", 0.0) - s30.get("w2_novel_mean_rank", 0.0),
    }
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[RK] 1→10 rank-drop {result['drop_rank_1_10']}", flush=True)
    print("[VERDICT] ORACLE_RANK_SLOPE", flush=True)


if __name__ == "__main__":
    main()
