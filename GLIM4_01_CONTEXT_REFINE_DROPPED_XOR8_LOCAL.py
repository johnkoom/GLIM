#!/usr/bin/env python3
"""GLIM4-01 CRDX: refine 4-01 long-hit collisions with the dropped character.

4-01 last-64 stream tables stay exact. The rolling 64 bits already cover the
newest ~5 characters; the next older finished character has fallen out of that
window. Mix that dropped character's GLIM xor8 into a *side* next-char table so
the same 64-bit suffix can split by the character 4-01 just forgot.

Not growing the 4-01 ledger, not replacing the key (CBS64/FNK/SCS), not an
independent short xor8 n-gram (X2OV), not a frozen 64-window (W64HS).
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
DEFAULT_OUTPUT = ROOT / "GLIM4_01_CRDX_SMOKE_400K.json"
SCHEMA = "GLIM4_01_CRDX_V1"
SEED = 40_105_001
RING = 80
SLOTS = 8
MIN_TOTAL = 8
PEAK_FRAC = 0.50
LAMBDA = 0.20
WINDOW_BITS = 64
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
def refine_key(rolling: np.uint64, dropped: int) -> np.uint64:
    return rolling ^ g712.mix64(np.uint64(dropped) + np.uint64(1))


@njit
def dropped_xor8(xor_ring, len_ring, head, count, window_bits):
    stored = count if count < RING else RING
    acc = 0
    for step in range(stored):
        idx = head - 1 - step
        if idx < 0:
            idx += RING
        acc += int(len_ring[idx])
        if acc >= window_bits:
            if step + 1 >= stored:
                return 0, 0
            older = idx - 1
            if older < 0:
                older += RING
            return int(xor_ring[older]), 1
    return 0, 0


@njit
def bump_next_char(slot_ids, slot_n, totals, slot, nxt):
    totals[slot] += 1
    found = -1
    empty = -1
    weakest = 0
    for cam in range(SLOTS):
        if slot_ids[slot, cam] == nxt:
            found = cam
            break
        if empty < 0 and slot_ids[slot, cam] < 0:
            empty = cam
        if slot_n[slot, cam] < slot_n[slot, weakest]:
            weakest = cam
    if found >= 0:
        slot_n[slot, found] += 1
    elif empty >= 0:
        slot_ids[slot, empty] = nxt
        slot_n[slot, empty] = 1
    elif slot_n[slot, weakest] <= 1:
        slot_ids[slot, weakest] = nxt
        slot_n[slot, weakest] = 1
    else:
        slot_n[slot, weakest] -= 1


@njit
def train_refine(ids, codes, lengths, table_bits):
    size = 1 << table_bits
    mask = size - 1
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    slot_ids = np.full((size, SLOTS), -1, dtype=np.int32)
    slot_n = np.zeros((size, SLOTS), dtype=np.int32)
    totals = np.zeros(size, dtype=np.int32)
    xor_ring = np.zeros(RING, dtype=np.int32)
    len_ring = np.zeros(RING, dtype=np.int32)
    head = 0
    count = 0
    rolling = np.uint64(0)
    bits_seen = 0
    inserted = 0
    matched = 0
    dropped = 0
    wrote = 0
    for token in ids:
        nxt = int(token)
        outer, ok = dropped_xor8(xor_ring, len_ring, head, count, WINDOW_BITS)
        if ok == 1 and bits_seen >= WINDOW_BITS:
            key = refine_key(rolling, outer)
            slot, found = g712.locate_slot(keys, used, key, mask)
            if slot >= 0:
                if not found:
                    used[slot] = 1
                    keys[slot] = key
                    inserted += 1
                else:
                    matched += 1
                bump_next_char(slot_ids, slot_n, totals, slot, nxt)
                wrote += 1
            else:
                dropped += 1
        code = codes[nxt]
        length = int(lengths[nxt])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
        xor_ring[head] = xor8_code(code, length)
        len_ring[head] = length
        head += 1
        if head >= RING:
            head = 0
        if count < RING:
            count += 1
    return keys, used, slot_ids, slot_n, totals, np.asarray(
        [inserted, matched, dropped, wrote], dtype=np.int64,
    )


@njit
def peaked_winner(slot_ids, slot_n, totals, slot):
    total = int(totals[slot])
    if total < MIN_TOTAL:
        return -1, 0, total
    best_n = -1
    winner = -1
    for cam in range(SLOTS):
        n = int(slot_n[slot, cam])
        if n > best_n:
            best_n = n
            winner = int(slot_ids[slot, cam])
    if winner >= 0 and best_n / float(total) >= PEAK_FRAC:
        return winner, best_n, total
    return -1, best_n, total


@njit
def score_refine(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    ref_keys, ref_used, slot_ids, slot_n, totals,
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
    xor_ring = np.zeros(RING, dtype=np.int32)
    len_ring = np.zeros(RING, dtype=np.int32)
    head = 0
    count = 0
    mask = len(ref_keys) - 1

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
            outer, ok = dropped_xor8(xor_ring, len_ring, head, count, WINDOW_BITS)
            if ok == 1 and bits_seen >= WINDOW_BITS:
                key = refine_key(rolling, outer)
                slot, found = g712.locate_slot(ref_keys, ref_used, key, mask)
                if found:
                    found_hits += 1
                    winner, _best_n, _total = peaked_winner(slot_ids, slot_n, totals, slot)
                    if winner >= 0:
                        p_mode = 1.0 if token == winner else 0.0
                        pmix = (1.0 - LAMBDA) * p401 + LAMBDA * p_mode
                        applied += 1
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
        xor_ring[head] = xor8_code(code, length)
        len_ring[head] = length
        head += 1
        if head >= RING:
            head = 0
        if count < RING:
            count += 1

    count_sel = float(selection_cursor)
    return np.asarray(
        [local_proj, mix_proj, count_sel, float(applied), float(found_hits)],
        dtype=np.float64,
    )


@njit
def count_peaked_rows(used, slot_ids, slot_n, totals):
    peaked = 0
    populated = 0
    for slot in range(len(used)):
        if used[slot] == 0:
            continue
        populated += 1
        winner, _best, _total = peaked_winner(slot_ids, slot_n, totals, slot)
        if winner >= 0:
            peaked += 1
    return populated, peaked


def run_arm(name, train, val, codes, lengths, selected, trie, legal_codes, legal_lengths, table_bits):
    started = time.perf_counter()
    print(f"[{name}] CRDX dropped-xor8 refine of 4-01 rolling", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model, stats = tables
    ref_keys, ref_used, slot_ids, slot_n, totals, ref_stats = train_refine(
        train, codes, lengths, table_bits,
    )
    populated, peaked_rows = count_peaked_rows(ref_used, slot_ids, slot_n, totals)
    score = score_refine(
        val, codes, lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats, ref_keys, ref_used, slot_ids, slot_n, totals,
    )
    count = float(score[2])
    result = {
        "arm": name,
        "local_projected_bpc": float(score[0] / count),
        "mix_projected_bpc": float(score[1] / count),
        "refine_gain_projected_bpc": float((score[0] - score[1]) / count),
        "apply_rate": float(score[3] / count),
        "found_rate": float(score[4] / count),
        "refine_inserted": int(ref_stats[0]),
        "refine_matched": int(ref_stats[1]),
        "refine_dropped": int(ref_stats[2]),
        "refine_wrote": int(ref_stats[3]),
        "populated_rows": populated,
        "peaked_rows": peaked_rows,
        "sample_count": int(count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"mix={result['mix_projected_bpc']:.4f} d={result['refine_gain_projected_bpc']:+.4f} "
        f"apply={result['apply_rate']:.3f} found={result['found_rate']:.3f} "
        f"matched={result['refine_matched']}",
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
    parser.add_argument("--linspace-start", type=int, default=16)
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
        "refine_helps_true": true["refine_gain_projected_bpc"] >= 0.02,
        "not_exploded": true["mix_projected_bpc"] < true["local_projected_bpc"] + 0.50,
        "sometimes_applies": true["apply_rate"] >= 0.01,
    }
    if "SHUFFLE" in arms:
        gates["mix_beats_shuffle"] = true["mix_projected_bpc"] < arms["SHUFFLE"]["mix_projected_bpc"]
        gates["true_gain_beats_shuffle_gain"] = (
            true["refine_gain_projected_bpc"] > arms["SHUFFLE"]["refine_gain_projected_bpc"] + 0.005
        )
    if "TOKEN" in arms:
        gates["mix_beats_token"] = true["mix_projected_bpc"] < arms["TOKEN"]["mix_projected_bpc"]
        gates["true_gain_beats_token_gain"] = (
            true["refine_gain_projected_bpc"] > arms["TOKEN"]["refine_gain_projected_bpc"] + 0.005
        )
    ownership = gates.get("mix_beats_shuffle", True) and gates.get("mix_beats_token", True)
    if gates["refine_helps_true"] and ownership and gates["sometimes_applies"]:
        verdict = "PASS_CRDX_SMOKE_GATES"
    elif gates["not_exploded"] and true["refine_gain_projected_bpc"] > 0.0:
        verdict = "HOLD_CRDX_SCALE"
    elif gates["not_exploded"]:
        verdict = "HOLD_CRDX_SILENT_OR_FLAT"
    else:
        verdict = "HOLD_CRDX_DEAD"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "context_refine_dropped_xor8",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "sample_positions": args.sample_positions,
            "local_bits": table_bits,
            "min_total": MIN_TOTAL,
            "peak_frac": PEAK_FRAC,
            "lambda": LAMBDA,
            "ring": RING,
            "window_bits": WINDOW_BITS,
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
