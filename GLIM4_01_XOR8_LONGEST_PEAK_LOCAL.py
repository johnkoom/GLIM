#!/usr/bin/env python3
"""GLIM4-01 X8LP: longest peaked xor8 suffix (order 8 then 6) over 4-01.

4-01 last-64 stays exact. Independent short 2-grams (X2OV) and next-bit
order-8 miss backoff (CSS8) are closed. This reads a next-character mode
from the longest GLIM xor8 suffix that is at least as long as 4-01's ~5-char
bit window, then mixes only when that row is peaked.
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
from GLIM4_01_CONTEXT_REFINE_DROPPED_XOR8_LOCAL import (
    LAMBDA,
    TABLE_BITS_BY_TRAIN,
    T64_PROJECTED,
    bump_next_char,
    count_peaked_rows,
    peaked_winner,
)
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs, xor8_code
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_X8LP_SMOKE_400K.json"
SCHEMA = "GLIM4_01_X8LP_V1"
SEED = 40_105_101
ORDER_LONG = 8
ORDER_MID = 6
MASK6 = np.uint64((1 << 48) - 1)


@njit
def train_orders(ids, codes, lengths, table_bits):
    size = 1 << table_bits
    mask = size - 1
    keys8 = np.zeros(size, dtype=np.uint64)
    used8 = np.zeros(size, dtype=np.uint8)
    ids8 = np.full((size, 8), -1, dtype=np.int32)
    n8 = np.zeros((size, 8), dtype=np.int32)
    tot8 = np.zeros(size, dtype=np.int32)
    keys6 = np.zeros(size, dtype=np.uint64)
    used6 = np.zeros(size, dtype=np.uint8)
    ids6 = np.full((size, 8), -1, dtype=np.int32)
    n6 = np.zeros((size, 8), dtype=np.int32)
    tot6 = np.zeros(size, dtype=np.int32)
    packed = np.uint64(0)
    seen = 0
    ins8 = 0
    mat8 = 0
    drop8 = 0
    ins6 = 0
    mat6 = 0
    drop6 = 0
    for token in ids:
        nxt = int(token)
        if seen >= ORDER_LONG:
            slot, found = g712.locate_slot(keys8, used8, packed, mask)
            if slot >= 0:
                if not found:
                    used8[slot] = 1
                    keys8[slot] = packed
                    ins8 += 1
                else:
                    mat8 += 1
                bump_next_char(ids8, n8, tot8, slot, nxt)
            else:
                drop8 += 1
        if seen >= ORDER_MID:
            key6 = packed & MASK6
            slot, found = g712.locate_slot(keys6, used6, key6, mask)
            if slot >= 0:
                if not found:
                    used6[slot] = 1
                    keys6[slot] = key6
                    ins6 += 1
                else:
                    mat6 += 1
                bump_next_char(ids6, n6, tot6, slot, nxt)
            else:
                drop6 += 1
        packed = (packed << np.uint64(8)) | np.uint64(
            xor8_code(codes[nxt], int(lengths[nxt]))
        )
        seen += 1
    return (
        keys8, used8, ids8, n8, tot8,
        keys6, used6, ids6, n6, tot6,
        np.asarray([ins8, mat8, drop8, ins6, mat6, drop6], dtype=np.int64),
    )


@njit
def score_longest(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    keys8, used8, ids8, n8, tot8,
    keys6, used6, ids6, n6, tot6,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_proj = 0.0
    mix_proj = 0.0
    applied8 = 0
    applied6 = 0
    packed = np.uint64(0)
    seen = 0
    mask = len(keys8) - 1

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
            pmix = p401
            winner = -1
            used_order = 0
            if seen >= ORDER_LONG:
                slot, found = g712.locate_slot(keys8, used8, packed, mask)
                if found:
                    winner, _best, _total = peaked_winner(ids8, n8, tot8, slot)
                    if winner >= 0:
                        used_order = 8
            if winner < 0 and seen >= ORDER_MID:
                key6 = packed & MASK6
                slot, found = g712.locate_slot(keys6, used6, key6, mask)
                if found:
                    winner, _best, _total = peaked_winner(ids6, n6, tot6, slot)
                    if winner >= 0:
                        used_order = 6
            if winner >= 0:
                p_mode = 1.0 if token == winner else 0.0
                pmix = (1.0 - LAMBDA) * p401 + LAMBDA * p_mode
                if used_order == 8:
                    applied8 += 1
                else:
                    applied6 += 1
            if pmix < 1.0e-12:
                pmix = 1.0e-12
            mix_proj += -math.log2(pmix)
            selection_cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
        packed = (packed << np.uint64(8)) | np.uint64(xor8_code(code, length))
        seen += 1

    count_sel = float(selection_cursor)
    return np.asarray(
        [local_proj, mix_proj, count_sel, float(applied8), float(applied6)],
        dtype=np.float64,
    )


def run_arm(name, train, val, codes, lengths, selected, trie, legal_codes, legal_lengths, table_bits):
    started = time.perf_counter()
    print(f"[{name}] X8LP longest peaked xor8 suffix 8 then 6", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model, stats = tables
    keys8, used8, ids8, n8, tot8, keys6, used6, ids6, n6, tot6, ord_stats = train_orders(
        train, codes, lengths, table_bits,
    )
    pop8, peak8 = count_peaked_rows(used8, ids8, n8, tot8)
    pop6, peak6 = count_peaked_rows(used6, ids6, n6, tot6)
    score = score_longest(
        val, codes, lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats,
        keys8, used8, ids8, n8, tot8,
        keys6, used6, ids6, n6, tot6,
    )
    count = float(score[2])
    result = {
        "arm": name,
        "local_projected_bpc": float(score[0] / count),
        "mix_projected_bpc": float(score[1] / count),
        "longest_gain_projected_bpc": float((score[0] - score[1]) / count),
        "apply_rate": float((score[3] + score[4]) / count),
        "apply_order8": float(score[3] / count),
        "apply_order6": float(score[4] / count),
        "order8_inserted": int(ord_stats[0]),
        "order8_matched": int(ord_stats[1]),
        "order8_dropped": int(ord_stats[2]),
        "order6_inserted": int(ord_stats[3]),
        "order6_matched": int(ord_stats[4]),
        "order6_dropped": int(ord_stats[5]),
        "order8_populated": pop8,
        "order8_peaked": peak8,
        "order6_populated": pop6,
        "order6_peaked": peak6,
        "sample_count": int(count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"mix={result['mix_projected_bpc']:.4f} d={result['longest_gain_projected_bpc']:+.4f} "
        f"apply={result['apply_rate']:.3f} o8={result['apply_order8']:.3f} "
        f"o6={result['apply_order6']:.3f}",
        flush=True,
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=400_000)
    parser.add_argument("--val-chars", type=int, default=20_000)
    parser.add_argument("--sample-positions", type=int, default=128)
    parser.add_argument("--local-bits", type=int, default=0)
    parser.add_argument("--linspace-start", type=int, default=8)
    parser.add_argument("--true-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    table_bits = args.local_bits or TABLE_BITS_BY_TRAIN.get(args.train_chars, 22)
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
        "longest_helps_true": true["longest_gain_projected_bpc"] >= 0.02,
        "not_exploded": true["mix_projected_bpc"] < true["local_projected_bpc"] + 0.50,
        "sometimes_applies": true["apply_rate"] >= 0.01,
        "order8_not_dead": true["apply_order8"] >= 0.002 or true["order8_matched"] > 0,
    }
    if "SHUFFLE" in arms:
        gates["mix_beats_shuffle"] = true["mix_projected_bpc"] < arms["SHUFFLE"]["mix_projected_bpc"]
        gates["true_gain_beats_shuffle_gain"] = (
            true["longest_gain_projected_bpc"] > arms["SHUFFLE"]["longest_gain_projected_bpc"] + 0.005
        )
    if "TOKEN" in arms:
        gates["mix_beats_token"] = true["mix_projected_bpc"] < arms["TOKEN"]["mix_projected_bpc"]
    ownership = gates.get("mix_beats_shuffle", True) and gates.get("mix_beats_token", True)
    if gates["longest_helps_true"] and ownership and gates["sometimes_applies"]:
        verdict = "PASS_X8LP_SMOKE_GATES"
    elif gates["not_exploded"] and true["longest_gain_projected_bpc"] > 0.0:
        verdict = "HOLD_X8LP_SCALE"
    elif gates["not_exploded"]:
        verdict = "HOLD_X8LP_SILENT_OR_FLAT"
    else:
        verdict = "HOLD_X8LP_DEAD"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "xor8_longest_peaked_suffix_8_then_6",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "sample_positions": args.sample_positions,
            "local_bits": table_bits,
            "order_long": ORDER_LONG,
            "order_mid": ORDER_MID,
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
