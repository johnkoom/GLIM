#!/usr/bin/env python3
"""Oracle: is the p401-hard tail after space / special / hangul?"""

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
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import TABLE_BITS_BY_TRAIN
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_HARD_BOUNDARY_ORACLE_1M10M.json"
HARD_P = 0.05


@njit
def score_bound(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    kind, space_mask,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    n = 0
    n_hard = 0
    prev_space = 0
    prev_spec = 0
    prev_hang = 0
    hard_space = 0
    hard_spec = 0
    hard_hang = 0
    easy_space = 0
    easy_spec = 0
    easy_hang = 0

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
            prev = int(ids[position - 1]) if position > 0 else -1
            is_space = 1 if prev >= 0 and int(space_mask[prev]) == 1 else 0
            is_spec = 1 if prev >= 0 and int(kind[position - 1]) == 0 else 0
            is_hang = 1 if prev >= 0 and int(kind[position - 1]) == 1 else 0
            n += 1
            prev_space += is_space
            prev_spec += is_spec
            prev_hang += is_hang
            if p401 < HARD_P:
                n_hard += 1
                hard_space += is_space
                hard_spec += is_spec
                hard_hang += is_hang
            else:
                easy_space += is_space
                easy_spec += is_spec
                easy_hang += is_hang
            cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    nf = float(n) if n else 1.0
    nh = float(n_hard) if n_hard else 1.0
    ne = float(n - n_hard) if n > n_hard else 1.0
    return np.asarray(
        [
            nf, nh,
            float(prev_space) / nf, float(prev_spec) / nf, float(prev_hang) / nf,
            float(hard_space) / nh, float(hard_spec) / nh, float(hard_hang) / nh,
            float(easy_space) / ne, float(easy_spec) / ne, float(easy_hang) / ne,
        ],
        dtype=np.float64,
    )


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
    val_kind, _c, _j, _g = encode_fields(val, true_codes, true_lengths)
    result = {
        "schema": "GLIM4_01_HARD_BOUNDARY_V1",
        "verdict": "ORACLE_HARD_BOUNDARY",
        "config": {
            "hard_p": HARD_P,
            "space_token_ids": [int(i) for i, v in enumerate(space_mask.tolist()) if v],
            "space_chars": [chars[i] for i, v in enumerate(space_mask.tolist()) if v],
        },
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    print(f"[BND] space_chars={result['config']['space_chars']}", flush=True)
    for n in (1_000_000, 10_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[BND] train={n}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        score = score_bound(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats, val_kind, space_mask,
        )
        keys = [
            "n", "n_hard",
            "prev_space", "prev_special", "prev_hangul",
            "hard_prev_space", "hard_prev_special", "hard_prev_hangul",
            "easy_prev_space", "easy_prev_special", "easy_prev_hangul",
        ]
        row = {key: float(score[i]) for i, key in enumerate(keys)}
        result["scales"][str(n)] = row
        print(
            f"[BND] n={n} hard_space={row['hard_prev_space']:.3f} "
            f"easy_space={row['easy_prev_space']:.3f} "
            f"hard_hang={row['hard_prev_hangul']:.3f} easy_hang={row['easy_prev_hangul']:.3f}",
            flush=True,
        )
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_HARD_BOUNDARY", flush=True)


if __name__ == "__main__":
    main()
