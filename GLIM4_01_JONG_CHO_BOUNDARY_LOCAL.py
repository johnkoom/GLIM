#!/usr/bin/env python3
"""GLIM4-01 JCBN: next-cho from previous jong payload, mixed into 4-01.

CDSA/CJSA copy-mix does not grow 1→10: match neighborhoods stay frequent
short n-grams. This is the Hangul syllable boundary, parsed from the
executable codeword — P(next cho | prev jong). Not an identity table,
not 4-01 key growth, not suffix-array retune.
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
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import encode_fields, parse_fields
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import LAMBDA, TABLE_BITS_BY_TRAIN
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_JCBN_FAR_1M.json"
SCHEMA = "GLIM4_01_JCBN_V1"
SEED = 40_105_921
PEAK_FRAC = 0.50
T64_PROJECTED = {
    1_000_000: 5.2907,
    10_000_000: 3.9898,
    30_000_000: 3.6492,
}


@njit
def train_jong_cho(ids, kind, cho, jong):
    n = len(ids)
    keys = np.empty(n, dtype=np.int64)
    next_cho = np.empty(n, dtype=np.int64)
    count = 0
    for index in range(1, n):
        if int(kind[index - 1]) != 1 or int(kind[index]) != 1:
            continue
        keys[count] = int(jong[index - 1])
        next_cho[count] = int(cho[index])
        count += 1
    return keys[:count], next_cho[:count]


def build_table(keys: np.ndarray, next_cho: np.ndarray):
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    cho_s = next_cho[order]
    cuts = [0]
    for i in range(1, len(keys_s)):
        if keys_s[i] != keys_s[i - 1]:
            cuts.append(i)
    cuts.append(len(keys_s))
    table = {}
    for left, right in zip(cuts, cuts[1:]):
        vals = cho_s[left:right]
        uniq, counts = np.unique(vals, return_counts=True)
        total = float(right - left)
        best = int(uniq[int(np.argmax(counts))])
        peak = float(counts.max()) / total
        mass = {int(u): float(c) / total for u, c in zip(uniq.tolist(), counts.tolist())}
        table[int(keys_s[left])] = (best, peak, mass, total)
    return table


@njit
def score_jcbn(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    val_kind, val_cho, val_jong, jong_keys, cho_winners, cho_peaks, cho_mass_keys,
    cho_mass_vals, mass_offsets, mass_counts,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_proj = 0.0
    mix_proj = 0.0
    applied = 0
    found = 0
    hits = 0
    prev_token = -1
    prev_kind = 0
    prev_jong = 0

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
            t_kind = int(val_kind[position])
            t_cho = int(val_cho[position])
            if prev_token >= 0 and prev_kind == 1 and t_kind == 1:
                found += 1
                lo = 0
                hi = len(jong_keys)
                key = int(prev_jong)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if int(jong_keys[mid]) < key:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo < len(jong_keys) and int(jong_keys[lo]) == key:
                    if float(cho_peaks[lo]) >= PEAK_FRAC:
                        applied += 1
                        p_sa = 1.0 if int(cho_winners[lo]) == t_cho else 0.0
                        if p_sa >= 1.0:
                            hits += 1
                        pmix = (1.0 - LAMBDA) * p401 + LAMBDA * p_sa
            if pmix < 1.0e-12:
                pmix = 1.0e-12
            mix_proj += -math.log2(pmix)
            selection_cursor += 1

        prev_token = token
        prev_kind = int(val_kind[position])
        prev_jong = int(val_jong[position])
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    count_sel = float(selection_cursor)
    return np.asarray(
        [
            local_proj, mix_proj, count_sel, float(applied), float(found), float(hits),
        ],
        dtype=np.float64,
    )


def pack_table(table: dict):
    jong_keys = np.array(sorted(table.keys()), dtype=np.int64)
    cho_winners = np.empty(len(jong_keys), dtype=np.int64)
    cho_peaks = np.empty(len(jong_keys), dtype=np.float64)
    mass_keys = []
    mass_vals = []
    mass_offsets = np.empty(len(jong_keys), dtype=np.int64)
    mass_counts = np.empty(len(jong_keys), dtype=np.int64)
    cursor = 0
    for i, key in enumerate(jong_keys.tolist()):
        best, peak, mass, _total = table[key]
        cho_winners[i] = best
        cho_peaks[i] = peak
        mass_offsets[i] = cursor
        mass_counts[i] = len(mass)
        for cho_id, p in mass.items():
            mass_keys.append(cho_id)
            mass_vals.append(p)
        cursor += len(mass)
    return (
        jong_keys,
        cho_winners,
        cho_peaks,
        np.array(mass_keys, dtype=np.int64),
        np.array(mass_vals, dtype=np.float64),
        mass_offsets,
        mass_counts,
    )


def run_arm(name, train, val, codes, lengths, selected, trie, legal_codes, legal_lengths, table_bits):
    started = time.perf_counter()
    print(f"[{name}] JCBN prev-jong → next-cho mix", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model, stats = tables
    train_kind, train_cho, _train_jung, train_jong = encode_fields(train, codes, lengths)
    val_kind, val_cho, _val_jung, val_jong = encode_fields(val, codes, lengths)
    keys, next_cho = train_jong_cho(train, train_kind, train_cho, train_jong)
    table = build_table(keys, next_cho)
    packed = pack_table(table)
    score = score_jcbn(
        val, codes, lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats,
        val_kind, val_cho, val_jong, *packed,
    )
    count = float(score[2])
    applied = float(score[3])
    found = float(score[4])
    hits = float(score[5])
    result = {
        "arm": name,
        "local_projected_bpc": float(score[0] / count),
        "mix_projected_bpc": float(score[1] / count),
        "sa_gain_projected_bpc": float((score[0] - score[1]) / count),
        "apply_rate": applied / count,
        "found_rate": found / count,
        "cho_acc_when_peaked": hits / applied if applied else 0.0,
        "n_jong_keys": int(len(table)),
        "sample_count": int(count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"mix={result['mix_projected_bpc']:.4f} d={result['sa_gain_projected_bpc']:+.4f} "
        f"apply={result['apply_rate']:.3f} found={result['found_rate']:.3f} "
        f"acc={result['cho_acc_when_peaked']:.3f} keys={result['n_jong_keys']}",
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
        "boundary_helps_true": true["sa_gain_projected_bpc"] >= 0.02,
        "not_exploded": true["mix_projected_bpc"] < true["local_projected_bpc"] + 0.50,
        "sometimes_applies": true["apply_rate"] >= 0.01,
    }
    if "SHUFFLE" in arms:
        gates["mix_beats_shuffle"] = true["mix_projected_bpc"] < arms["SHUFFLE"]["mix_projected_bpc"]
        gates["true_gain_beats_shuffle_gain"] = (
            true["sa_gain_projected_bpc"] > arms["SHUFFLE"]["sa_gain_projected_bpc"] + 0.005
        )
    if "TOKEN" in arms:
        gates["mix_beats_token"] = true["mix_projected_bpc"] < arms["TOKEN"]["mix_projected_bpc"]
    ownership = gates.get("mix_beats_shuffle", True) and gates.get("mix_beats_token", True)
    if gates["boundary_helps_true"] and ownership:
        verdict = "PASS_JCBN_SMOKE_GATES"
    elif gates["not_exploded"] and true["sa_gain_projected_bpc"] > 0.0:
        verdict = "HOLD_JCBN_SCALE"
    elif gates["not_exploded"]:
        verdict = "HOLD_JCBN_SILENT_OR_FLAT"
    else:
        verdict = "HOLD_JCBN_DEAD"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "glim_jong_cho_boundary_mix",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "sample_positions": args.sample_positions,
            "local_bits": table_bits,
            "peak_frac": PEAK_FRAC,
            "lambda": LAMBDA,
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
