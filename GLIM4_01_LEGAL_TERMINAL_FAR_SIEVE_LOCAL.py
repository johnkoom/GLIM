#!/usr/bin/env python3
"""GLIM4-01 LTFS: legal-terminal far sieve on top of unchanged 4-01 bitflow.

Bit-level p_one is never mixed with a skip frame. After grammar projection,
the completed character at t-LAG contributes a GLIM executable xor8 address
that log-adds next-character counts onto legal terminals, then renormalizes.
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

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import bit_at, pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_LEGAL_TERMINAL_FAR_SIEVE.json"
SCHEMA = "GLIM4_01_LTFS_V1"
SEED = 40_104_001
N_ADDR = 256
DEFAULT_LAG = 8
ALPHA = 0.5


@njit
def xor8_code(code: np.uint64, length: int) -> int:
    acc = 0
    for start_index in range(length):
        acc ^= bit_at(code, length, start_index) << (start_index % 8)
    return acc & 255


@njit
def train_far_char(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    lag: int,
    vocab: int,
) -> np.ndarray:
    table = np.zeros((N_ADDR, vocab), dtype=np.int64)
    for index in range(lag, len(ids)):
        prev = int(ids[index - lag])
        addr = xor8_code(codes[prev], int(lengths[prev]))
        table[addr, int(ids[index])] += 1
    return table


@njit
def projected_nll_from_logs(
    node_log2: np.ndarray,
    legal_terminals: np.ndarray,
    target_node: int,
) -> tuple:
    maximum = -1.0e300
    for terminal in legal_terminals:
        value = node_log2[int(terminal)]
        if value > maximum:
            maximum = value
    scaled_sum = 0.0
    for terminal in legal_terminals:
        scaled_sum += 2.0 ** (node_log2[int(terminal)] - maximum)
    log2_mass = maximum + math.log2(scaled_sum)
    target_log2 = node_log2[target_node]
    return -target_log2, -target_log2 + log2_mass, log2_mass


@njit
def score_sieve(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    token_terminals: np.ndarray,
    selected_positions: np.ndarray,
    parents: np.ndarray,
    edge_bits: np.ndarray,
    depths: np.ndarray,
    legal_terminals: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    train_stats: np.ndarray,
    far_table: np.ndarray,
    node_to_vocab: np.ndarray,
    lag: int,
    vocab: int,
) -> np.ndarray:
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    rolling = np.uint64(0)
    bits_seen = 0
    selection_cursor = 0
    local_raw = 0.0
    local_proj = 0.0
    mix_raw = 0.0
    mix_proj = 0.0
    far_row_mass = far_table.sum(axis=1).astype(np.float64)
    alpha_v = ALPHA * float(vocab)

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
            raw_l, proj_l, _mass_l = projected_nll_from_logs(node_log2, legal_terminals, target_node)
            local_raw += raw_l
            local_proj += proj_l

            if position >= lag:
                prev = int(ids[position - lag])
                addr = xor8_code(codes[prev], int(lengths[prev]))
                row_mass = far_row_mass[addr] + alpha_v
                for terminal in legal_terminals:
                    node = int(terminal)
                    vid = int(node_to_vocab[node])
                    count = ALPHA
                    if vid >= 0:
                        count += float(far_table[addr, vid])
                    node_log2[node] += math.log2(count) - math.log2(row_mass)
            raw_m, proj_m, _mass_m = projected_nll_from_logs(node_log2, legal_terminals, target_node)
            mix_raw += raw_m
            mix_proj += proj_m
            selection_cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1

    count = float(selection_cursor)
    return np.asarray(
        [local_raw, local_proj, mix_raw, mix_proj, count],
        dtype=np.float64,
    )


def node_vocab_map(n_nodes: int, token_terminals: np.ndarray) -> np.ndarray:
    mapping = np.full(n_nodes, -1, dtype=np.int32)
    for vocab_id, node in enumerate(token_terminals.tolist()):
        mapping[int(node)] = int(vocab_id)
    return mapping


def run_arm(
    name: str,
    train: np.ndarray,
    val: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    selected_positions: np.ndarray,
    trie: tuple[np.ndarray, ...],
    legal_codes: np.ndarray,
    legal_lengths: np.ndarray,
    table_bits: int,
    vocab: int,
    lag: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[{name}] LTFS lag={lag} local {table_bits}b", flush=True)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, legal_terminals)
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model_tables, stats = tables
    far_table = train_far_char(train, codes, lengths, lag, vocab)
    mapping = node_vocab_map(len(parents), terminals)
    score = score_sieve(
        val, codes, lengths, terminals, selected_positions,
        parents, edge_bits, depths, legal_terminals,
        *model_tables, stats, far_table, mapping, lag, vocab,
    )
    count = float(score[4])
    result = {
        "arm": name,
        "local_projected_bpc": float(score[1] / count),
        "mix_projected_bpc": float(score[3] / count),
        "local_raw_bpc": float(score[0] / count),
        "mix_raw_bpc": float(score[2] / count),
        "far_gain_projected_bpc": float((score[1] - score[3]) / count),
        "sample_count": int(count),
        "far_nonzero": int(np.count_nonzero(far_table)),
        "far_bytes": int(far_table.nbytes),
        "elapsed_seconds": time.perf_counter() - started,
    }
    print(
        f"[HYP-END] {name} local={result['local_projected_bpc']:.4f} "
        f"mix={result['mix_projected_bpc']:.4f} dFar={result['far_gain_projected_bpc']:+.4f}",
        flush=True,
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=400_000)
    parser.add_argument("--val-chars", type=int, default=20_000)
    parser.add_argument("--sample-positions", type=int, default=128)
    parser.add_argument("--local-bits", type=int, default=22)
    parser.add_argument("--lag", type=int, default=DEFAULT_LAG)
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
    selected = np.unique(np.linspace(max(args.lag, 1), len(val) - 1, sample_count, dtype=np.int64))
    frequency = np.bincount(train, minlength=len(chars))
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    token_codes, token_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 200, False,
    )
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    vocab = len(chars)
    arms = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    ):
        arms[name] = run_arm(
            name, train, val, codes, lengths, selected, trie,
            legal_codes, legal_lengths, args.local_bits, vocab, args.lag,
        )
    true = arms["TRUE"]
    gates = {
        "far_helps_true": true["far_gain_projected_bpc"] >= 0.02,
        "mix_beats_shuffle": true["mix_projected_bpc"] < arms["SHUFFLE"]["mix_projected_bpc"],
        "mix_beats_token": true["mix_projected_bpc"] < arms["TOKEN"]["mix_projected_bpc"],
        "does_not_hurt_local": true["far_gain_projected_bpc"] >= -0.005,
    }
    passed = all(gates.values())
    verdict = "PASS_LTFS_SMOKE_GATES" if passed else "HOLD_LTFS_NO_FAR_HELP"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "hypothesis": "legal_terminal_far_sieve_lag8_xor8",
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output), "lag": args.lag},
        "arms": arms,
        "gates": gates,
        "passed_smoke_gates": passed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
