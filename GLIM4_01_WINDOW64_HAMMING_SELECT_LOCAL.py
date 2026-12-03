#!/usr/bin/env python3
"""GLIM4-01 W64HS: query-selected Hamming read inside a 64-char 4-01-key window.

4-01 tables are unchanged. At each next-character projection the query is the
current last-64 rolling key. The last 64 (rolling, token) pairs vote with
weight 2^(8-hamming) for hamming<=8. Mix with 4-01 only when the winner is
peaked, so an unfocused window cannot tax a confident local model.

Not identity recency (W64CI), not next-bit sidecar, not 초중종 ids.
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
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_W64HS_SMOKE_400K.json"
SCHEMA = "GLIM4_01_W64HS_V1"
SEED = 40_104_801
WINDOW = 64
LAMBDA = 0.15
HAMM_CUT = 8
PEAK_FRAC = 0.35
T64_PROJECTED = {400_000: 6.099937, 2_000_000: 4.924108, 4_000_000: 4.357859}


@njit
def hamming64(left: np.uint64, right: np.uint64) -> int:
    xor = left ^ right
    count = 0
    while xor != np.uint64(0):
        count += 1
        xor &= xor - np.uint64(1)
    return count


@njit
def score_hamming_select(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_proj = 0.0
    mix_proj = 0.0
    applied = 0
    win_keys = np.zeros(WINDOW, dtype=np.uint64)
    win_ids = np.full(WINDOW, -1, dtype=np.int32)
    filled = 0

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

            wlen = filled if filled < WINDOW else WINDOW
            pmix = p401
            if wlen > 0:
                total_w = 0.0
                target_w = 0.0
                best_w = -1.0
                best_id = -1
                best_hamm = 64
                id_w = np.zeros(wlen, dtype=np.float64)
                id_seen = np.full(wlen, -1, dtype=np.int32)
                n_unique = 0
                for slot in range(wlen):
                    hamm = hamming64(rolling, win_keys[slot])
                    if hamm > HAMM_CUT:
                        continue
                    weight = float(1 << (HAMM_CUT - hamm))
                    sid = int(win_ids[slot])
                    found = -1
                    for u in range(n_unique):
                        if int(id_seen[u]) == sid:
                            found = u
                            break
                    if found < 0:
                        found = n_unique
                        id_seen[found] = sid
                        n_unique += 1
                    id_w[found] += weight
                    total_w += weight
                    if sid == token:
                        target_w += weight
                    if weight > best_w or (weight == best_w and hamm < best_hamm):
                        best_w = weight
                        best_id = sid
                        best_hamm = hamm
                if total_w > 0.0 and n_unique > 0:
                    top_w = 0.0
                    winner = int(id_seen[0])
                    for u in range(n_unique):
                        if id_w[u] > top_w:
                            top_w = id_w[u]
                            winner = int(id_seen[u])
                    peak = top_w / total_w
                    if peak >= PEAK_FRAC and best_hamm <= 4:
                        p_attn = 1.0 if token == winner else 0.0
                        pmix = (1.0 - LAMBDA) * p401 + LAMBDA * p_attn
                        applied += 1

            if pmix < 1.0e-12:
                pmix = 1.0e-12
            mix_proj += -math.log2(pmix)
            selection_cursor += 1

        if filled < WINDOW:
            win_keys[filled] = rolling
            win_ids[filled] = token
            filled += 1
        else:
            for shift in range(WINDOW - 1):
                win_keys[shift] = win_keys[shift + 1]
                win_ids[shift] = win_ids[shift + 1]
            win_keys[WINDOW - 1] = rolling
            win_ids[WINDOW - 1] = token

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
    print(f"[{name}] W64HS peaked Hamming select", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model, stats = tables
    score = score_hamming_select(
        val, codes, lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats,
    )
    count = float(score[2])
    result = {
        "arm": name,
        "local_projected_bpc": float(score[0] / count),
        "mix_projected_bpc": float(score[1] / count),
        "select_gain_projected_bpc": float((score[0] - score[1]) / count),
        "apply_rate": float(score[3] / count),
        "sample_count": int(count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"mix={result['mix_projected_bpc']:.4f} d={result['select_gain_projected_bpc']:+.4f} "
        f"apply={result['apply_rate']:.3f}",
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
    parser.add_argument("--linspace-start", type=int, default=64)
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
        "select_helps_true": true["select_gain_projected_bpc"] >= 0.02,
        "not_exploded": true["mix_projected_bpc"] < true["local_projected_bpc"] + 0.50,
        "sometimes_applies": true["apply_rate"] >= 0.02,
    }
    if "SHUFFLE" in arms:
        gates["mix_beats_shuffle"] = true["mix_projected_bpc"] < arms["SHUFFLE"]["mix_projected_bpc"]
        gates["true_gain_beats_shuffle_gain"] = (
            true["select_gain_projected_bpc"] > arms["SHUFFLE"]["select_gain_projected_bpc"] + 0.005
        )
    if "TOKEN" in arms:
        gates["mix_beats_token"] = true["mix_projected_bpc"] < arms["TOKEN"]["mix_projected_bpc"]
    ownership = gates.get("mix_beats_shuffle", True) and gates.get("mix_beats_token", True)
    if gates["select_helps_true"] and ownership and gates["sometimes_applies"]:
        verdict = "PASS_W64HS_SMOKE_GATES"
    elif gates["not_exploded"] and ownership:
        verdict = "HOLD_W64HS_OWNERSHIP_SCALE"
    else:
        verdict = "HOLD_W64HS_DEAD"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "window64_hamming_select_peaked_mix",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "sample_positions": args.sample_positions,
            "local_bits": args.local_bits,
            "window": WINDOW,
            "lambda": LAMBDA,
            "hamm_cut": HAMM_CUT,
            "peak_frac": PEAK_FRAC,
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
