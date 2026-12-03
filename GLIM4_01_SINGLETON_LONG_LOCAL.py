#!/usr/bin/env python3
"""GLIM4-01 S1L: use last-64 even when the context was seen only once.

Vanilla 4-01 requires long count >= 2 and otherwise backoffs to short20.
Singletons are exact Hangul-bit contexts that become more likely to reappear
in val as n grows 1M→10M. Not a 128-bit ledger, not a sidecar n-gram mix.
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
DEFAULT_OUTPUT = ROOT / "GLIM4_01_S1L_FAR_1M.json"
SCHEMA = "GLIM4_01_S1L_V1"
SEED = 40_105_951
T64_PROJECTED = {
    1_000_000: 5.2907,
    10_000_000: 3.9898,
    30_000_000: 3.6492,
}


@njit
def p_one_min(rolling, bits_seen, min_long, keys, used, long_zero, long_one, short_zero, short_one, train_stats):
    global_zero = float(train_stats[3])
    global_one = float(train_stats[4])
    result = (global_one + 0.5) / (global_zero + global_one + 1.0)
    selected = 0
    source = 0
    total = 0.0
    if bits_seen >= g712.LONG_ORDER:
        slot, found = g712.locate_slot(keys, used, rolling, len(keys) - 1)
        if found:
            zero = float(long_zero[slot])
            one = float(long_one[slot])
            total = zero + one
            if total >= min_long:
                result = (one + 0.5) / (total + 1.0)
                selected = 1
                source = 2 if total >= 2.0 else 3
    if selected == 0 and bits_seen >= g712.SHORT_ORDER:
        short = int(rolling & np.uint64(len(short_zero) - 1))
        zero = float(short_zero[short])
        one = float(short_one[short])
        st = zero + one
        if st >= 1.0:
            result = (one + 0.5) / (st + 1.0)
            source = 1
    if result < g712.PROBABILITY_FLOOR:
        result = g712.PROBABILITY_FLOOR
    elif result > 1.0 - g712.PROBABILITY_FLOOR:
        result = 1.0 - g712.PROBABILITY_FLOOR
    return result, source, total


@njit
def score_s1l(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_log2_v = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_proj = 0.0
    s1l_proj = 0.0
    trie_bits = 0
    long2 = 0
    long1 = 0
    short_n = 0

    for position in range(len(ids)):
        token = int(ids[position])
        if selection_cursor < len(selected_positions) and position == int(selected_positions[selection_cursor]):
            node_log2[0] = 0.0
            node_log2_v[0] = 0.0
            node_rolling[0] = rolling
            for node in range(1, len(parents)):
                parent = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent]
                bits_here = bits_seen + int(depths[parent])
                one_v, _s_v, _t_v = p_one_min(
                    parent_rolling, bits_here, 2.0,
                    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
                )
                one_s, source, _t = p_one_min(
                    parent_rolling, bits_here, 1.0,
                    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
                )
                trie_bits += 1
                if source == 2:
                    long2 += 1
                elif source == 3:
                    long1 += 1
                elif source == 1:
                    short_n += 1
                p_v = one_v if bit == 1 else 1.0 - one_v
                p_s = one_s if bit == 1 else 1.0 - one_s
                node_log2_v[node] = node_log2_v[parent] + math.log2(p_v)
                node_log2[node] = node_log2[parent] + math.log2(p_s)
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)

            target_node = int(token_terminals[token])
            _raw, proj_v, _m = projected_nll_from_logs(node_log2_v, legal_terminals, target_node)
            _raw2, proj_s, _m2 = projected_nll_from_logs(node_log2, legal_terminals, target_node)
            local_proj += proj_v
            s1l_proj += proj_s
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
            local_proj, s1l_proj, count_sel, float(trie_bits),
            float(long2), float(long1), float(short_n),
        ],
        dtype=np.float64,
    )


def run_arm(name, train, val, codes, lengths, selected, trie, legal_codes, legal_lengths, table_bits):
    started = time.perf_counter()
    print(f"[{name}] S1L singleton long backoff", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model, stats = tables
    score = score_s1l(
        val, codes, lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats,
    )
    count = float(score[2])
    trie_bits = float(score[3])
    result = {
        "arm": name,
        "local_projected_bpc": float(score[0] / count),
        "mix_projected_bpc": float(score[1] / count),
        "sa_gain_projected_bpc": float((score[0] - score[1]) / count),
        "long2_bit_rate": float(score[4] / trie_bits) if trie_bits else 0.0,
        "singleton_bit_rate": float(score[5] / trie_bits) if trie_bits else 0.0,
        "short_bit_rate": float(score[6] / trie_bits) if trie_bits else 0.0,
        "sample_count": int(count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"s1l={result['mix_projected_bpc']:.4f} d={result['sa_gain_projected_bpc']:+.4f} "
        f"long2={result['long2_bit_rate']:.3f} s1={result['singleton_bit_rate']:.3f} "
        f"short={result['short_bit_rate']:.3f}",
        flush=True,
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=1_000_000)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    parser.add_argument("--local-bits", type=int, default=0)
    parser.add_argument("--linspace-start", type=int, default=1)
    parser.add_argument("--true-only", action="store_true")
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
    frequency = np.bincount(train, minlength=len(chars))
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    named = [("TRUE", true_codes, true_lengths)]
    if not args.true_only:
        shuffle_codes, shuffle_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, SEED + 100, True,
        )
        token_codes, token_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, SEED + 200, False,
        )
        named.extend(
            (
                ("SHUFFLE", shuffle_codes, shuffle_lengths),
                ("TOKEN", token_codes, token_lengths),
            )
        )
    arms = {}
    for name, codes, lengths in named:
        arms[name] = run_arm(
            name, train, val, codes, lengths, selected, trie,
            legal_codes, legal_lengths, table_bits,
        )
    true = arms["TRUE"]
    gates = {
        "s1l_helps_true": true["sa_gain_projected_bpc"] >= 0.02,
        "not_exploded": true["mix_projected_bpc"] < true["local_projected_bpc"] + 0.50,
        "singleton_fires": true["singleton_bit_rate"] >= 0.005,
        "not_tanking": true["sa_gain_projected_bpc"] >= -0.010,
    }
    if "SHUFFLE" in arms:
        gates["mix_beats_shuffle"] = true["mix_projected_bpc"] < arms["SHUFFLE"]["mix_projected_bpc"]
    if "TOKEN" in arms:
        gates["mix_beats_token"] = true["mix_projected_bpc"] < arms["TOKEN"]["mix_projected_bpc"]
    ownership = gates.get("mix_beats_shuffle", True) and gates.get("mix_beats_token", True)
    if gates["s1l_helps_true"] and ownership and gates["not_tanking"]:
        verdict = "PASS_S1L_SMOKE_GATES"
    elif gates["not_exploded"] and true["sa_gain_projected_bpc"] > 0.0:
        verdict = "HOLD_S1L_SCALE"
    elif gates["not_exploded"]:
        verdict = "HOLD_S1L_SILENT_OR_TAX"
    else:
        verdict = "HOLD_S1L_DEAD"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "glim_singleton_long_backoff",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "sample_positions": args.sample_positions,
            "local_bits": table_bits,
            "linspace_start": start,
            "true_only": args.true_only,
        },
        "t64_projected_hint": T64_PROJECTED.get(args.train_chars),
        "arms": arms,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
