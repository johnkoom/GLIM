#!/usr/bin/env python3
"""GLIM4-01 W64CI: 64-character identity cache mixed into unchanged 4-01 projection.

4-01 last-64 bit keys and path masses are untouched. At each next-character
projection the last 64 token ids form a recency cache, the same horizon as T64.
Mixture is at the legal-terminal simplex: (1-λ) p_401 + λ p_cache.
Not a next-bit sidecar, not xor8 Dirichlet, not 초중종 ids, not key growth.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE_LOCAL import projected_nll_from_logs


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_W64CI_SMOKE_400K.json"
SCHEMA = "GLIM4_01_W64CI_V1"
SEED = 40_104_701
WINDOW = 64
LAMBDA = 0.10
CACHE_EPS = 0.5
T64_PROJECTED = {400_000: 6.099937, 2_000_000: 4.924108, 4_000_000: 4.357859}


@njit
def score_cache_mix(
    ids, codes, lengths, token_terminals, selected_positions,
    parents, edge_bits, depths, legal_terminals,
    keys, used, long_zero, long_one, short_zero, short_one, train_stats,
    node_to_vocab, vocab,
):
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_proj = 0.0
    mix_proj = 0.0
    window = np.full(WINDOW, -1, dtype=np.int32)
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

            wlen = filled if filled < WINDOW else WINDOW
            n_target = 0.0
            if wlen > 0:
                for slot in range(wlen):
                    if int(window[slot]) == token:
                        n_target += 1.0
            p401 = 2.0 ** (node_log2[target_node] - log2_mass)
            pcache = n_target / float(wlen) if wlen > 0 else 0.0
            pmix = (1.0 - LAMBDA) * p401 + LAMBDA * pcache
            if pmix < 1.0e-12:
                pmix = 1.0e-12
            mix_proj += -math.log2(pmix)
            selection_cursor += 1

        if filled < WINDOW:
            window[filled] = token
            filled += 1
        else:
            for shift in range(WINDOW - 1):
                window[shift] = window[shift + 1]
            window[WINDOW - 1] = token

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    count = float(selection_cursor)
    return np.asarray([local_proj, mix_proj, count], dtype=np.float64)


def node_vocab_map(n_nodes: int, token_terminals: np.ndarray) -> np.ndarray:
    mapping = np.full(n_nodes, -1, dtype=np.int32)
    for vocab_id, node in enumerate(token_terminals.tolist()):
        mapping[int(node)] = int(vocab_id)
    return mapping


def run_arm(
    name, train, val, codes, lengths, selected, trie,
    legal_codes, legal_lengths, table_bits, vocab,
):
    started = time.perf_counter()
    print(f"[{name}] W64CI lambda={LAMBDA} window={WINDOW}", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model, stats = tables
    mapping = node_vocab_map(len(parents), terminals)
    score = score_cache_mix(
        val, codes, lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats, mapping, vocab,
    )
    count = float(score[2])
    result = {
        "arm": name,
        "local_projected_bpc": float(score[0] / count),
        "mix_projected_bpc": float(score[1] / count),
        "cache_gain_projected_bpc": float((score[0] - score[1]) / count),
        "sample_count": int(count),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"mix={result['mix_projected_bpc']:.4f} d={result['cache_gain_projected_bpc']:+.4f}",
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
    vocab = len(chars)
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
            legal_codes, legal_lengths, args.local_bits, vocab,
        )
    true = arms["TRUE"]
    gates = {
        "cache_helps_true": true["cache_gain_projected_bpc"] >= 0.02,
        "not_exploded": true["mix_projected_bpc"] < true["local_projected_bpc"] + 0.50,
    }
    if "SHUFFLE" in arms:
        gates["mix_beats_shuffle"] = true["mix_projected_bpc"] < arms["SHUFFLE"]["mix_projected_bpc"]
    if "TOKEN" in arms:
        gates["mix_beats_token"] = true["mix_projected_bpc"] < arms["TOKEN"]["mix_projected_bpc"]
    ownership = gates.get("mix_beats_shuffle", True) and gates.get("mix_beats_token", True)
    if gates["cache_helps_true"] and ownership:
        verdict = "PASS_W64CI_SMOKE_GATES"
    elif gates["not_exploded"] and ownership:
        verdict = "HOLD_W64CI_OWNERSHIP_SCALE"
    else:
        verdict = "HOLD_W64CI_DEAD"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "window64_identity_cache_mix_lambda01",
        "config": {
            "cache": str(args.cache),
            "output": str(args.output),
            "train_chars": args.train_chars,
            "val_chars": args.val_chars,
            "sample_positions": args.sample_positions,
            "local_bits": args.local_bits,
            "window": WINDOW,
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
