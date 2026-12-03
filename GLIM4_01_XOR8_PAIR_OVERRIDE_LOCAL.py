#!/usr/bin/env python3
"""GLIM4-01 X2OV: peaked last-2 xor8 next-char override of 4-01 projection.

4-01 keys stay last-64 stream bits. A fixed 16-bit table counts next characters
after the previous two GLIM xor8 fingerprints. When that row is populous and
peaked, mix its mode into the 4-01 terminal simplex. Apply should grow with
corpus because the pair table fills; not a 64-window Hamming knob.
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
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs, xor8_code


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_X2OV_SMOKE_400K.json"
SCHEMA = "GLIM4_01_X2OV_V1"
SEED = 40_104_901
N_ADDR = 65536
SLOTS = 8
MIN_TOTAL = 32
PEAK_FRAC = 0.40
LAMBDA = 0.25
T64_PROJECTED = {400_000: 6.099937, 2_000_000: 4.924108, 4_000_000: 4.357859}


@njit
def pair_addr(xor_a: int, xor_b: int) -> int:
    return ((xor_a & 255) << 8) | (xor_b & 255)


@njit
def train_pairs(ids, codes, lengths):
    slot_ids = np.full((N_ADDR, SLOTS), -1, dtype=np.int32)
    slot_n = np.zeros((N_ADDR, SLOTS), dtype=np.int32)
    totals = np.zeros(N_ADDR, dtype=np.int32)
    for index in range(2, len(ids)):
        a = int(ids[index - 2])
        b = int(ids[index - 1])
        nxt = int(ids[index])
        addr = pair_addr(xor8_code(codes[a], int(lengths[a])), xor8_code(codes[b], int(lengths[b])))
        totals[addr] += 1
        found = -1
        empty = -1
        weakest = 0
        for slot in range(SLOTS):
            if slot_ids[addr, slot] == nxt:
                found = slot
                break
            if empty < 0 and slot_ids[addr, slot] < 0:
                empty = slot
            if slot_n[addr, slot] < slot_n[addr, weakest]:
                weakest = slot
        if found >= 0:
            slot_n[addr, found] += 1
        elif empty >= 0:
            slot_ids[addr, empty] = nxt
            slot_n[addr, empty] = 1
        elif slot_n[addr, weakest] <= 1:
            slot_ids[addr, weakest] = nxt
            slot_n[addr, weakest] = 1
        else:
            slot_n[addr, weakest] -= 1
    return slot_ids, slot_n, totals


@njit
def score_override(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    slot_ids, slot_n, totals,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_proj = 0.0
    mix_proj = 0.0
    applied = 0
    prev2 = -1
    prev1 = -1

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
            if prev2 >= 0 and prev1 >= 0:
                addr = pair_addr(
                    xor8_code(codes[prev2], int(lengths[prev2])),
                    xor8_code(codes[prev1], int(lengths[prev1])),
                )
                total = int(totals[addr])
                if total >= MIN_TOTAL:
                    best_n = -1
                    winner = -1
                    for slot in range(SLOTS):
                        if slot_n[addr, slot] > best_n:
                            best_n = int(slot_n[addr, slot])
                            winner = int(slot_ids[addr, slot])
                    if winner >= 0 and best_n / float(total) >= PEAK_FRAC:
                        p_mode = 1.0 if token == winner else 0.0
                        pmix = (1.0 - LAMBDA) * p401 + LAMBDA * p_mode
                        applied += 1
            if pmix < 1.0e-12:
                pmix = 1.0e-12
            mix_proj += -math.log2(pmix)
            selection_cursor += 1

        prev2 = prev1
        prev1 = token
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    count = float(selection_cursor)
    return np.asarray([local_proj, mix_proj, count, float(applied)], dtype=np.float64)


def run_arm(name, train, val, codes, lengths, selected, trie, legal_codes, legal_lengths, table_bits):
    started = time.perf_counter()
    print(f"[{name}] X2OV xor8-pair peaked override", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model, stats = tables
    slot_ids, slot_n, totals = train_pairs(train, codes, lengths)
    score = score_override(
        val, codes, lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats, slot_ids, slot_n, totals,
    )
    count = float(score[2])
    peaked_rows = 0
    for addr in range(N_ADDR):
        total = int(totals[addr])
        if total < MIN_TOTAL:
            continue
        best = 0
        for slot in range(SLOTS):
            if int(slot_n[addr, slot]) > best:
                best = int(slot_n[addr, slot])
        if best / float(total) >= PEAK_FRAC:
            peaked_rows += 1
    result = {
        "arm": name,
        "local_projected_bpc": float(score[0] / count),
        "mix_projected_bpc": float(score[1] / count),
        "override_gain_projected_bpc": float((score[0] - score[1]) / count),
        "apply_rate": float(score[3] / count),
        "peaked_rows": peaked_rows,
        "pair_row_mass": int(totals.sum()),
        "sample_count": int(count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"mix={result['mix_projected_bpc']:.4f} d={result['override_gain_projected_bpc']:+.4f} "
        f"apply={result['apply_rate']:.3f} peaked_rows={peaked_rows}",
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
    parser.add_argument("--local-bits", type=int, default=22)
    parser.add_argument("--linspace-start", type=int, default=1)
    parser.add_argument("--true-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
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
            legal_codes, legal_lengths, args.local_bits,
        )
    true = arms["TRUE"]
    gates = {
        "override_helps_true": true["override_gain_projected_bpc"] >= 0.02,
        "not_exploded": true["mix_projected_bpc"] < true["local_projected_bpc"] + 0.50,
        "sometimes_applies": true["apply_rate"] >= 0.01,
    }
    if "SHUFFLE" in arms:
        gates["mix_beats_shuffle"] = true["mix_projected_bpc"] < arms["SHUFFLE"]["mix_projected_bpc"]
    if "TOKEN" in arms:
        gates["mix_beats_token"] = true["mix_projected_bpc"] < arms["TOKEN"]["mix_projected_bpc"]
    ownership = gates.get("mix_beats_shuffle", True) and gates.get("mix_beats_token", True)
    if gates["override_helps_true"] and ownership and gates["sometimes_applies"]:
        verdict = "PASS_X2OV_SMOKE_GATES"
    elif gates["not_exploded"] and ownership:
        verdict = "HOLD_X2OV_OWNERSHIP_SCALE"
    else:
        verdict = "HOLD_X2OV_DEAD"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "xor8_pair_peaked_nextchar_override",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "sample_positions": args.sample_positions,
            "local_bits": args.local_bits,
            "min_total": MIN_TOTAL,
            "peak_frac": PEAK_FRAC,
            "lambda": LAMBDA,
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
