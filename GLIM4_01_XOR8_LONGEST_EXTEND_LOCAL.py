#!/usr/bin/env python3
"""GLIM4-01 X8LE: variable-length longest xor8 extend copy over 4-01.

4-01 last-64 stays exact. A 4-character GLIM xor8 seed indexes a few train
positions. Each hit is extended left while xor8s match, up to 64 characters.
Mix the next character only when the longest matches agree and are longer
than 4-01's ~5-character bit window.

Not a fixed order-8 count table (X8LP), not a 2-gram override (X2OV), not
growing the 4-01 bit suffix, not a 64-window Hamming mix (W64HS).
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
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs, xor8_code
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_X8LE_SMOKE_400K.json"
SCHEMA = "GLIM4_01_X8LE_V1"
SEED = 40_105_201
SEED_K = 4
SLOTS = 8
MIN_USE = 6
MAX_L = 64
PEAK_FRAC = 0.50
LAMBDA = 0.20
T64_PROJECTED = {
    400_000: 6.099937,
    2_000_000: 4.924108,
    4_000_000: 4.357859,
    10_000_000: 3.991713,
    40_000_000: 3.540328,
}
TABLE_BITS_BY_TRAIN = {
    400_000: 22,
    4_000_000: 24,
    10_000_000: 25,
    40_000_000: 26,
    100_000_000: 27,
}


@njit
def encode_xor8(ids, codes, lengths):
    out = np.zeros(len(ids), dtype=np.uint8)
    for index in range(len(ids)):
        token = int(ids[index])
        out[index] = xor8_code(codes[token], int(lengths[token]))
    return out


@njit
def pack_seed(stream, end_index):
    key = np.uint64(0)
    for step in range(SEED_K):
        key = (key << np.uint64(8)) | np.uint64(stream[end_index - SEED_K + step])
    return key


@njit
def train_index(train_ids, train_xor, table_bits):
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    pos = np.full((size, SLOTS), -1, dtype=np.int32)
    npos = np.zeros(size, dtype=np.uint8)
    circ = np.zeros(size, dtype=np.uint8)
    inserted = 0
    matched = 0
    dropped = 0
    wrote = 0
    for index in range(SEED_K, len(train_ids)):
        key = pack_seed(train_xor, index)
        slot, found = g712.locate_slot(keys, used, key, mask)
        if slot < 0:
            dropped += 1
            continue
        if not found:
            used[slot] = 1
            keys[slot] = key
            inserted += 1
        else:
            matched += 1
        dest = int(circ[slot])
        pos[slot, dest] = index
        circ[slot] = (circ[slot] + 1) % SLOTS
        if npos[slot] < SLOTS:
            npos[slot] += 1
        wrote += 1
    return keys, used, pos, npos, circ, np.asarray(
        [inserted, matched, dropped, wrote], dtype=np.int64,
    )


@njit
def extend_len(train_xor, val_xor, train_target, val_target):
    # train_target / val_target are the character being predicted.
    # seed already matched train[target-SEED_K:target] == val[target-SEED_K:target].
    length = SEED_K
    while length < MAX_L:
        train_i = train_target - 1 - length
        val_i = val_target - 1 - length
        if train_i < 0 or val_i < 0:
            break
        if train_xor[train_i] != val_xor[val_i]:
            break
        length += 1
    return length


@njit
def peaked_copy(train_ids, train_xor, val_xor, pos_row, n_row, circ_row, val_target):
    total_w = 0.0
    best_w = -1.0
    winner = -1
    best_l = 0
    sum_l = 0.0
    n_ok = 0
    id_seen = np.full(SLOTS, -1, dtype=np.int32)
    id_w = np.zeros(SLOTS, dtype=np.float64)
    n_unique = 0
    filled = int(n_row)
    if filled <= 0:
        return -1, 0, 0.0, 0
    start = int(circ_row) - 1
    for step in range(filled):
        idx = start - step
        if idx < 0:
            idx += SLOTS
        train_target = int(pos_row[idx])
        if train_target < SEED_K:
            continue
        length = extend_len(train_xor, val_xor, train_target, val_target)
        if length > best_l:
            best_l = length
        if length < MIN_USE:
            continue
        nxt = int(train_ids[train_target])
        weight = float(length - MIN_USE + 1)
        found = -1
        for u in range(n_unique):
            if int(id_seen[u]) == nxt:
                found = u
                break
        if found < 0:
            found = n_unique
            id_seen[found] = nxt
            n_unique += 1
        id_w[found] += weight
        total_w += weight
        sum_l += float(length)
        n_ok += 1
    if n_ok <= 0 or total_w <= 0.0:
        return -1, best_l, 0.0, 0
    for u in range(n_unique):
        if id_w[u] > best_w:
            best_w = id_w[u]
            winner = int(id_seen[u])
    if winner >= 0 and best_w / total_w >= PEAK_FRAC:
        return winner, best_l, sum_l / float(n_ok), n_ok
    return -1, best_l, sum_l / float(n_ok), n_ok


@njit
def score_extend(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    train_ids, train_xor, val_xor,
    idx_keys, idx_used, pos, npos, circ,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_proj = 0.0
    mix_proj = 0.0
    applied = 0
    found_hits = 0
    sum_best_l = 0.0
    sum_apply_l = 0.0
    max_l = 0
    mask = len(idx_keys) - 1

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
            if position >= SEED_K:
                key = pack_seed(val_xor, position)
                slot, found = g712.locate_slot(idx_keys, idx_used, key, mask)
                if found:
                    found_hits += 1
                    winner, best_l, _mean_l, _n_ok = peaked_copy(
                        train_ids, train_xor, val_xor,
                        pos[slot], npos[slot], circ[slot], position,
                    )
                    if best_l > max_l:
                        max_l = best_l
                    sum_best_l += float(best_l)
                    if winner >= 0:
                        p_mode = 1.0 if token == winner else 0.0
                        pmix = (1.0 - LAMBDA) * p401 + LAMBDA * p_mode
                        applied += 1
                        sum_apply_l += float(best_l)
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

    count_sel = float(selection_cursor)
    return np.asarray(
        [
            local_proj, mix_proj, count_sel, float(applied), float(found_hits),
            sum_best_l, sum_apply_l, float(max_l),
        ],
        dtype=np.float64,
    )


def run_arm(name, train, val, codes, lengths, selected, trie, legal_codes, legal_lengths, table_bits):
    started = time.perf_counter()
    print(f"[{name}] X8LE xor8 longest extend copy", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model, stats = tables
    train_xor = encode_xor8(train, codes, lengths)
    val_xor = encode_xor8(val, codes, lengths)
    idx_keys, idx_used, pos, npos, circ, idx_stats = train_index(train, train_xor, table_bits)
    score = score_extend(
        val, codes, lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats,
        train, train_xor, val_xor,
        idx_keys, idx_used, pos, npos, circ,
    )
    count = float(score[2])
    applied = float(score[3])
    found = float(score[4])
    result = {
        "arm": name,
        "local_projected_bpc": float(score[0] / count),
        "mix_projected_bpc": float(score[1] / count),
        "extend_gain_projected_bpc": float((score[0] - score[1]) / count),
        "apply_rate": applied / count,
        "found_rate": found / count,
        "mean_best_l_found": float(score[5] / found) if found > 0 else 0.0,
        "mean_best_l_applied": float(score[6] / applied) if applied > 0 else 0.0,
        "max_l": int(score[7]),
        "index_inserted": int(idx_stats[0]),
        "index_matched": int(idx_stats[1]),
        "index_dropped": int(idx_stats[2]),
        "index_wrote": int(idx_stats[3]),
        "sample_count": int(count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"mix={result['mix_projected_bpc']:.4f} d={result['extend_gain_projected_bpc']:+.4f} "
        f"apply={result['apply_rate']:.3f} found={result['found_rate']:.3f} "
        f"Lapp={result['mean_best_l_applied']:.2f} Lmax={result['max_l']}",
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
        "extend_helps_true": true["extend_gain_projected_bpc"] >= 0.02,
        "not_exploded": true["mix_projected_bpc"] < true["local_projected_bpc"] + 0.50,
        "sometimes_applies": true["apply_rate"] >= 0.01,
        "uses_longer_than_seed": true["mean_best_l_applied"] >= float(MIN_USE) or true["apply_rate"] < 0.01,
    }
    if "SHUFFLE" in arms:
        gates["mix_beats_shuffle"] = true["mix_projected_bpc"] < arms["SHUFFLE"]["mix_projected_bpc"]
        gates["true_gain_beats_shuffle_gain"] = (
            true["extend_gain_projected_bpc"] > arms["SHUFFLE"]["extend_gain_projected_bpc"] + 0.005
        )
    if "TOKEN" in arms:
        gates["mix_beats_token"] = true["mix_projected_bpc"] < arms["TOKEN"]["mix_projected_bpc"]
    ownership = gates.get("mix_beats_shuffle", True) and gates.get("mix_beats_token", True)
    if gates["extend_helps_true"] and ownership and gates["sometimes_applies"]:
        verdict = "PASS_X8LE_SMOKE_GATES"
    elif gates["not_exploded"] and true["extend_gain_projected_bpc"] > 0.0:
        verdict = "HOLD_X8LE_SCALE"
    elif gates["not_exploded"]:
        verdict = "HOLD_X8LE_SILENT_OR_FLAT"
    else:
        verdict = "HOLD_X8LE_DEAD"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "xor8_longest_extend_copy",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "sample_positions": args.sample_positions,
            "local_bits": table_bits,
            "seed_k": SEED_K,
            "min_use": MIN_USE,
            "max_l": MAX_L,
            "peak_frac": PEAK_FRAC,
            "lambda": LAMBDA,
            "slots": SLOTS,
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
