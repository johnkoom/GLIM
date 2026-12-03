#!/usr/bin/env python3
"""GLIM4-01 CAM2: character-aligned rolling mid backoff over 4-01.

Long last-64 stays exact. On long miss, backoff uses the rolling suffix
since the start of the character two back (2 complete codewords plus the
current prefix), width 21..63. That is Hangul-aligned, still inside the
64-bit window, not a 128-bit ledger and not a path-blind 2-gram.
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
DEFAULT_OUTPUT = ROOT / "GLIM4_01_CAM2_FAR_1M.json"
SCHEMA = "GLIM4_01_CAM2_V1"
SEED = 40_105_941
T64_PROJECTED = {
    1_000_000: 5.2907,
    10_000_000: 3.9898,
    30_000_000: 3.6492,
}


@njit
def rolling_mid_key(rolling, width):
    if width <= 20 or width >= 64:
        return np.uint64(0)
    mask_w = (np.uint64(1) << np.uint64(width)) - np.uint64(1)
    return g712.mix64((rolling & mask_w) ^ (np.uint64(width) * np.uint64(0x9E3779B97F4A7C15)))


@njit
def train_cam2(ids, codes, lengths, table_bits):
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    long_zero = np.zeros(size, dtype=np.uint32)
    long_one = np.zeros(size, dtype=np.uint32)
    mid_keys = np.zeros(size, dtype=np.uint64)
    mid_used = np.zeros(size, dtype=np.uint8)
    mid_zero = np.zeros(size, dtype=np.uint32)
    mid_one = np.zeros(size, dtype=np.uint32)
    short_size = 1 << g712.SHORT_ORDER
    short_zero = np.zeros(short_size, dtype=np.uint32)
    short_one = np.zeros(short_size, dtype=np.uint32)
    rolling = np.uint64(0)
    bits_seen = 0
    inserted = 0
    matched = 0
    dropped = 0
    global_zero = 0
    global_one = 0
    short_mask = short_size - 1
    s0 = -1
    s1 = -1
    s2 = -1
    nchar = 0
    for token in ids:
        ns0 = s1
        ns1 = s2
        ns2 = bits_seen
        s0 = ns0
        s1 = ns1
        s2 = ns2
        nchar += 1
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for start_index in range(length):
            bit = int((code >> np.uint64(length - 1 - start_index)) & np.uint64(1))
            if bits_seen >= g712.LONG_ORDER:
                slot, found = g712.locate_slot(keys, used, rolling, mask)
                if slot >= 0:
                    if not found:
                        used[slot] = 1
                        keys[slot] = rolling
                        inserted += 1
                    else:
                        matched += 1
                    if bit == 0:
                        long_zero[slot] += 1
                    else:
                        long_one[slot] += 1
                else:
                    dropped += 1
            if nchar >= 3 and s0 >= 0:
                width = bits_seen - s0
                mk = rolling_mid_key(rolling, width)
                if mk != np.uint64(0):
                    mslot, mfound = g712.locate_slot(mid_keys, mid_used, mk, mask)
                    if mslot >= 0:
                        if not mfound:
                            mid_used[mslot] = 1
                            mid_keys[mslot] = mk
                        if bit == 0:
                            mid_zero[mslot] += 1
                        else:
                            mid_one[mslot] += 1
            if bits_seen >= g712.SHORT_ORDER:
                short = int(rolling & np.uint64(short_mask))
                if bit == 0:
                    short_zero[short] += 1
                else:
                    short_one[short] += 1
            if bit == 0:
                global_zero += 1
            else:
                global_one += 1
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
    stats = np.asarray(
        [inserted, matched, dropped, global_zero, global_one, bits_seen],
        dtype=np.int64,
    )
    return (
        keys, used, long_zero, long_one,
        mid_keys, mid_used, mid_zero, mid_one,
        short_zero, short_one, stats,
    )


@njit
def p_one_cam(
    rolling, bits_seen, s0, nchar,
    keys, used, long_zero, long_one,
    mid_keys, mid_used, mid_zero, mid_one,
    short_zero, short_one, train_stats,
):
    global_zero = float(train_stats[3])
    global_one = float(train_stats[4])
    result = (global_one + 0.5) / (global_zero + global_one + 1.0)
    selected = 0
    source = 0
    if bits_seen >= g712.LONG_ORDER:
        slot, found = g712.locate_slot(keys, used, rolling, len(keys) - 1)
        if found:
            zero = float(long_zero[slot])
            one = float(long_one[slot])
            total = zero + one
            if total >= 2.0:
                result = (one + 0.5) / (total + 1.0)
                selected = 1
                source = 2
    if selected == 0 and nchar >= 3 and s0 >= 0:
        width = bits_seen - s0
        mk = rolling_mid_key(rolling, width)
        if mk != np.uint64(0):
            mslot, mfound = g712.locate_slot(mid_keys, mid_used, mk, len(mid_keys) - 1)
            if mfound:
                zero = float(mid_zero[mslot])
                one = float(mid_one[mslot])
                total = zero + one
                if total >= 2.0:
                    result = (one + 0.5) / (total + 1.0)
                    selected = 1
                    source = 3
    if selected == 0 and bits_seen >= g712.SHORT_ORDER:
        short = int(rolling & np.uint64(len(short_zero) - 1))
        zero = float(short_zero[short])
        one = float(short_one[short])
        total = zero + one
        if total >= 1.0:
            result = (one + 0.5) / (total + 1.0)
            source = 1
    if result < g712.PROBABILITY_FLOOR:
        result = g712.PROBABILITY_FLOOR
    elif result > 1.0 - g712.PROBABILITY_FLOOR:
        result = 1.0 - g712.PROBABILITY_FLOOR
    return result, source


@njit
def score_cam2(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one,
    mid_keys, mid_used, mid_zero, mid_one,
    short_zero, short_one, train_stats,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_log2_v = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_proj = 0.0
    cam_proj = 0.0
    mid_uses = 0
    long_uses = 0
    short_uses = 0
    trie_bits = 0
    s0 = -1
    s1 = -1
    s2 = -1
    nchar = 0

    for position in range(len(ids)):
        token = int(ids[position])
        ns0 = s1
        ns1 = s2
        ns2 = bits_seen
        s0 = ns0
        s1 = ns1
        s2 = ns2
        nchar += 1
        if selection_cursor < len(selected_positions) and position == int(selected_positions[selection_cursor]):
            node_log2[0] = 0.0
            node_log2_v[0] = 0.0
            node_rolling[0] = rolling
            for node in range(1, len(parents)):
                parent = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent]
                start_index = int(depths[parent])
                bits_here = bits_seen + start_index
                one_v = g714.probability_one(
                    parent_rolling,
                    bits_here,
                    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
                )
                one_c, source = p_one_cam(
                    parent_rolling, bits_here, s0, nchar,
                    keys, used, long_zero, long_one,
                    mid_keys, mid_used, mid_zero, mid_one,
                    short_zero, short_one, train_stats,
                )
                trie_bits += 1
                if source == 3:
                    mid_uses += 1
                elif source == 2:
                    long_uses += 1
                elif source == 1:
                    short_uses += 1
                p_v = one_v if bit == 1 else 1.0 - one_v
                p_c = one_c if bit == 1 else 1.0 - one_c
                node_log2[node] = node_log2[parent] + math.log2(p_c)
                node_log2_v[node] = node_log2_v[parent] + math.log2(p_v)
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)

            target_node = int(token_terminals[token])
            _raw, proj_v, _m = projected_nll_from_logs(node_log2_v, legal_terminals, target_node)
            _raw2, proj_c, _m2 = projected_nll_from_logs(node_log2, legal_terminals, target_node)
            local_proj += proj_v
            cam_proj += proj_c
            selection_cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for start_index in range(length):
            bit = int((code >> np.uint64(length - 1 - start_index)) & np.uint64(1))
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1

    count_sel = float(selection_cursor)
    return np.asarray(
        [
            local_proj, cam_proj, count_sel, float(mid_uses), float(long_uses),
            float(short_uses), float(trie_bits),
        ],
        dtype=np.float64,
    )


def run_arm(name, train, val, codes, lengths, selected, trie, legal_codes, legal_lengths, table_bits):
    started = time.perf_counter()
    print(f"[{name}] CAM2 char-aligned rolling mid backoff", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    packed = train_cam2(train, codes, lengths, table_bits)
    score = score_cam2(
        val, codes, lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *packed,
    )
    count = float(score[2])
    trie_bits = float(score[6])
    result = {
        "arm": name,
        "local_projected_bpc": float(score[0] / count),
        "mix_projected_bpc": float(score[1] / count),
        "sa_gain_projected_bpc": float((score[0] - score[1]) / count),
        "mid_bit_rate": float(score[3] / trie_bits) if trie_bits else 0.0,
        "long_bit_rate": float(score[4] / trie_bits) if trie_bits else 0.0,
        "short_bit_rate": float(score[5] / trie_bits) if trie_bits else 0.0,
        "sample_count": int(count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"cam={result['mix_projected_bpc']:.4f} d={result['sa_gain_projected_bpc']:+.4f} "
        f"mid={result['mid_bit_rate']:.3f} long={result['long_bit_rate']:.3f} "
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
        "cam_helps_true": true["sa_gain_projected_bpc"] >= 0.02,
        "not_exploded": true["mix_projected_bpc"] < true["local_projected_bpc"] + 0.50,
        "mid_sometimes": true["mid_bit_rate"] >= 0.02,
        "not_tanking": true["sa_gain_projected_bpc"] >= -0.010,
    }
    if "SHUFFLE" in arms:
        gates["mix_beats_shuffle"] = true["mix_projected_bpc"] < arms["SHUFFLE"]["mix_projected_bpc"]
    if "TOKEN" in arms:
        gates["mix_beats_token"] = true["mix_projected_bpc"] < arms["TOKEN"]["mix_projected_bpc"]
    ownership = gates.get("mix_beats_shuffle", True) and gates.get("mix_beats_token", True)
    if gates["cam_helps_true"] and ownership and gates["not_tanking"]:
        verdict = "PASS_CAM2_SMOKE_GATES"
    elif gates["not_exploded"] and true["sa_gain_projected_bpc"] > 0.0:
        verdict = "HOLD_CAM2_SCALE"
    elif gates["not_exploded"]:
        verdict = "HOLD_CAM2_SILENT_OR_TAX"
    else:
        verdict = "HOLD_CAM2_DEAD"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "glim_char_aligned_mid2_backoff",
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
