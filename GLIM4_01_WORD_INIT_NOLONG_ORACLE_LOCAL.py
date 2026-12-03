#!/usr/bin/env python3
"""Oracle: on word-initial chars (prev space/newline), ignore last-64 long.

Hard tail is 44%→51% after space vs easy 9.6%. Last-64 still holds the
previous word, so rare word-pairs can overfit at 10M. This keeps 4-01
tables, but after space reads short20/global only. Not LSWB n/(n+1),
not key-width growth.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import TABLE_BITS_BY_TRAIN
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_WORD_INIT_NOLONG_ORACLE_1M10M.json"
HARD_P = 0.05


@njit
def probability_one_gated(
    rolling, bits_seen, keys, used, long_zero, long_one, short_zero, short_one, train_stats, allow_long,
):
    global_zero = float(train_stats[3])
    global_one = float(train_stats[4])
    result = (global_one + 0.5) / (global_zero + global_one + 1.0)
    selected = 0
    if allow_long == 1 and bits_seen >= g712.LONG_ORDER:
        slot, found = g712.locate_slot(keys, used, rolling, len(keys) - 1)
        if found:
            zero = float(long_zero[slot])
            one = float(long_one[slot])
            total = zero + one
            if total >= 2.0:
                result = (one + 0.5) / (total + 1.0)
                selected = 1
    if selected == 0 and bits_seen >= g712.SHORT_ORDER:
        short = int(rolling & np.uint64(len(short_zero) - 1))
        zero = float(short_zero[short])
        one = float(short_one[short])
        total = zero + one
        if total >= 1.0:
            result = (one + 0.5) / (total + 1.0)
    if result < g712.PROBABILITY_FLOOR:
        result = g712.PROBABILITY_FLOOR
    elif result > 1.0 - g712.PROBABILITY_FLOOR:
        result = 1.0 - g712.PROBABILITY_FLOOR
    return result


@njit
def score_gated(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    space_mask,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_gate = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    n = 0
    n_hard = 0
    n_space = 0
    n_hard_space = 0
    local_sum = 0.0
    gate_sum = 0.0
    hard_local = 0.0
    hard_gate = 0.0
    space_local = 0.0
    space_gate = 0.0
    hard_space_local = 0.0
    hard_space_gate = 0.0

    for position in range(len(ids)):
        token = int(ids[position])
        word_init = 1 if position > 0 and int(space_mask[int(ids[position - 1])]) == 1 else 0
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
            node_log2[0] = 0.0
            node_gate[0] = 0.0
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
                one_g = probability_one_gated(
                    parent_rolling,
                    bits_seen + int(depths[parent]),
                    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
                    0 if word_init == 1 else 1,
                )
                probability = one if bit == 1 else 1.0 - one
                probability_g = one_g if bit == 1 else 1.0 - one_g
                node_log2[node] = node_log2[parent] + math.log2(probability)
                node_gate[node] = node_gate[parent] + math.log2(probability_g)
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)

            target_node = int(token_terminals[token])
            _r, nll401, log2_mass = projected_nll_from_logs(node_log2, legal_terminals, target_node)
            _rg, nll_g, _mg = projected_nll_from_logs(node_gate, legal_terminals, target_node)
            p401 = 2.0 ** (node_log2[target_node] - log2_mass)
            n += 1
            local_sum += nll401
            gate_sum += nll_g
            if word_init == 1:
                n_space += 1
                space_local += nll401
                space_gate += nll_g
            if p401 < HARD_P:
                n_hard += 1
                hard_local += nll401
                hard_gate += nll_g
                if word_init == 1:
                    n_hard_space += 1
                    hard_space_local += nll401
                    hard_space_gate += nll_g
            cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    nf = float(n) if n else 1.0
    nh = float(n_hard) if n_hard else 1.0
    ns = float(n_space) if n_space else 1.0
    nhs = float(n_hard_space) if n_hard_space else 1.0
    return np.asarray(
        [
            nf, nh, ns, nhs,
            local_sum / nf, gate_sum / nf,
            hard_local / nh, hard_gate / nh,
            space_local / ns, space_gate / ns,
            hard_space_local / nhs, hard_space_gate / nhs,
        ],
        dtype=np.float64,
    )


def pack_row(score):
    keys = [
        "n", "n_hard", "n_space", "n_hard_space",
        "bpc_401", "bpc_nolong",
        "hard_bpc_401", "hard_bpc_nolong",
        "space_bpc_401", "space_bpc_nolong",
        "hard_space_bpc_401", "hard_space_bpc_nolong",
    ]
    row = {key: float(score[i]) for i, key in enumerate(keys)}
    row["gain"] = row["bpc_401"] - row["bpc_nolong"]
    row["hard_gain"] = row["hard_bpc_401"] - row["hard_bpc_nolong"]
    row["space_gain"] = row["space_bpc_401"] - row["space_bpc_nolong"]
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
        "schema": "GLIM4_01_WORD_INIT_NOLONG_V1",
        "verdict": "ORACLE_WORD_INIT_NOLONG",
        "config": {"hard_p": HARD_P},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[WINL] train={n}", flush=True)
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model, stats = tables
        score = score_gated(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats, space_mask,
        )
        row = pack_row(score)
        result["scales"][str(n)] = row
        print(
            f"[WINL] n={n} 401={row['bpc_401']:.4f} nolong={row['bpc_nolong']:.4f} "
            f"({row['gain']:+.4f}) space_gain={row['space_gain']:+.4f} "
            f"hard_gain={row['hard_gain']:+.4f}",
            flush=True,
        )
        del train
    s1 = result["scales"]["1000000"]
    s10 = result["scales"]["10000000"]
    result["drop_401"] = s1["bpc_401"] - s10["bpc_401"]
    result["drop_nolong"] = s1["bpc_nolong"] - s10["bpc_nolong"]
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[WINL] 1→10 401={result['drop_401']:.4f} nolong={result['drop_nolong']:.4f} T64=1.3009",
        flush=True,
    )
    print("[VERDICT] ORACLE_WORD_INIT_NOLONG", flush=True)


if __name__ == "__main__":
    main()
