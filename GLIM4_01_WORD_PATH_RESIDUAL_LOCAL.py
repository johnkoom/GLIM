#!/usr/bin/env python3
"""Exact-grammar audit of a word-prefix GLIM bit-trie residual over order64."""

from __future__ import annotations

import argparse
import gc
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
import GLIM4_01_WORD_BIT_PATH_LENGTH_MATCHED_AUDIT as matched
import GLIM4_01_WORD_BIT_PATH_SHARING_AUDIT as path_audit
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_WORD_PATH_RESIDUAL_100K.json"
SCHEMA = "GLIM4_01_WORD_PATH_RESIDUAL_V1"
SEED = 40_101_606
TABLE_BITS = 24
TRIE_K = 8.0
ALPHA_GRID = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)


@njit
def trie_probability(
    state: int, count_zero: np.ndarray, count_one: np.ndarray,
) -> tuple[float, float]:
    if state < 0:
        return 0.5, 0.0
    zero = float(count_zero[state])
    one = float(count_one[state])
    total = zero + one
    if total < 2.0:
        return 0.5, 0.0
    return (one + 0.5) / (total + 1.0), total / (total + TRIE_K)


@njit
def score_raw_mixture(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    boundary: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    base_stats: np.ndarray,
    child_zero: np.ndarray,
    child_one: np.ndarray,
    trie_zero: np.ndarray,
    trie_one: np.ndarray,
    alpha: float,
) -> np.ndarray:
    rolling = np.uint64(0)
    bits_seen = 0
    state = 0
    loss = 0.0
    base_loss = 0.0
    trie_reads = 0
    bits = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            base_one = g714.probability_one(
                rolling, bits_seen, keys, used, long_zero, long_one,
                short_zero, short_one, base_stats,
            )
            path_one, confidence = trie_probability(state, trie_zero, trie_one)
            weight = alpha * confidence
            mixed_one = (1.0 - weight) * base_one + weight * path_one
            mixed_p = mixed_one if bit == 1 else 1.0 - mixed_one
            base_p = base_one if bit == 1 else 1.0 - base_one
            loss -= math.log2(max(mixed_p, 1e-30))
            base_loss -= math.log2(max(base_p, 1e-30))
            if confidence > 0.0:
                trie_reads += 1
            if state >= 0:
                state = int(child_one[state] if bit == 1 else child_zero[state])
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            bits += 1
        if boundary[index]:
            state = 0
    return np.asarray([loss, base_loss, trie_reads, bits], dtype=np.float64)


@njit
def score_exact_dual(
    ids: np.ndarray,
    oov: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    token_terminals: np.ndarray,
    boundary: np.ndarray,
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
    base_stats: np.ndarray,
    child_zero: np.ndarray,
    child_one: np.ndarray,
    trie_zero: np.ndarray,
    trie_one: np.ndarray,
    alpha: float,
) -> np.ndarray:
    node_base_log2 = np.empty(len(parents), dtype=np.float64)
    node_mixed_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    node_state = np.empty(len(parents), dtype=np.int32)
    rolling = np.uint64(0)
    bits_seen = 0
    state = 0
    cursor = 0
    base_loss = 0.0
    mixed_loss = 0.0
    base_oov_loss = 0.0
    mixed_oov_loss = 0.0
    oov_count = 0
    base_error_max = 0.0
    mixed_error_max = 0.0

    for position in range(len(ids)):
        token = int(ids[position])
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
            node_base_log2[0] = 0.0
            node_mixed_log2[0] = 0.0
            node_rolling[0] = rolling
            node_state[0] = state
            for node in range(1, len(parents)):
                parent = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent]
                parent_state = int(node_state[parent])
                base_one = g714.probability_one(
                    parent_rolling, bits_seen + int(depths[parent]),
                    keys, used, long_zero, long_one, short_zero, short_one, base_stats,
                )
                path_one, confidence = trie_probability(parent_state, trie_zero, trie_one)
                weight = alpha * confidence
                mixed_one = (1.0 - weight) * base_one + weight * path_one
                base_p = base_one if bit == 1 else 1.0 - base_one
                mixed_p = mixed_one if bit == 1 else 1.0 - mixed_one
                node_base_log2[node] = node_base_log2[parent] + math.log2(max(base_p, 1e-30))
                node_mixed_log2[node] = node_mixed_log2[parent] + math.log2(max(mixed_p, 1e-30))
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)
                if parent_state >= 0:
                    node_state[node] = int(child_one[parent_state] if bit == 1 else child_zero[parent_state])
                else:
                    node_state[node] = -1

            base_max = -1.0e300
            mixed_max = -1.0e300
            for terminal in legal_terminals:
                terminal_index = int(terminal)
                base_max = max(base_max, node_base_log2[terminal_index])
                mixed_max = max(mixed_max, node_mixed_log2[terminal_index])
            base_sum = 0.0
            mixed_sum = 0.0
            for terminal in legal_terminals:
                terminal_index = int(terminal)
                base_sum += 2.0 ** (node_base_log2[terminal_index] - base_max)
                mixed_sum += 2.0 ** (node_mixed_log2[terminal_index] - mixed_max)
            base_mass = base_max + math.log2(base_sum)
            mixed_mass = mixed_max + math.log2(mixed_sum)
            base_norm = 0.0
            mixed_norm = 0.0
            for terminal in legal_terminals:
                terminal_index = int(terminal)
                base_norm += 2.0 ** (node_base_log2[terminal_index] - base_mass)
                mixed_norm += 2.0 ** (node_mixed_log2[terminal_index] - mixed_mass)
            base_error_max = max(base_error_max, abs(base_norm - 1.0))
            mixed_error_max = max(mixed_error_max, abs(mixed_norm - 1.0))
            target_terminal = int(token_terminals[token])
            current_base = -node_base_log2[target_terminal] + base_mass
            current_mixed = -node_mixed_log2[target_terminal] + mixed_mass
            base_loss += current_base
            mixed_loss += current_mixed
            if oov[position]:
                base_oov_loss += current_base
                mixed_oov_loss += current_mixed
                oov_count += 1
            cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if state >= 0:
                state = int(child_one[state] if bit == 1 else child_zero[state])
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
        if boundary[token]:
            state = 0
    return np.asarray(
        [base_loss, mixed_loss, cursor, base_oov_loss, mixed_oov_loss, oov_count,
         base_error_max, mixed_error_max], dtype=np.float64,
    )


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    oov: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    boundary: np.ndarray,
    legal: tuple,
    selected_positions: np.ndarray,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[WPR-{name}] train order64", flush=True)
    base_tables = g713.train_tables_variable(train, codes, lengths, TABLE_BITS)
    *base_arrays, base_stats = base_tables
    print(f"[WPR-{name}] train word path", flush=True)
    trie_tables = path_audit.train_trie(train, codes, lengths, boundary)
    *trie_arrays, trie_stats = trie_tables
    grid: dict[str, float] = {}
    for alpha in ALPHA_GRID:
        score = score_raw_mixture(
            calibration, codes, lengths, boundary,
            *base_arrays, base_stats, *trie_arrays, alpha,
        )
        grid[str(alpha)] = float(score[0] / len(calibration))
    selected_alpha = min(ALPHA_GRID, key=lambda alpha: (grid[str(alpha)], alpha))
    legal_codes, legal_lengths, parents, edge_bits, depths, legal_terminals = legal
    token_terminals = g714.token_terminal_nodes(
        codes, lengths, legal_codes, legal_lengths, legal_terminals,
    )
    exact = score_exact_dual(
        test, oov, codes, lengths, token_terminals, boundary, selected_positions,
        parents, edge_bits, depths, legal_terminals,
        *base_arrays, base_stats, *trie_arrays, selected_alpha,
    )
    count = int(exact[2])
    oov_count = int(exact[5])
    result = {
        "arm": name,
        "selected_alpha": selected_alpha,
        "calibration_raw_bpc_by_alpha": grid,
        "base_projected_bpc": float(exact[0] / count),
        "combined_projected_bpc": float(exact[1] / count),
        "gain_over_base_projected_bpc": float((exact[0] - exact[1]) / count),
        "base_oov_projected_bpc": float(exact[3] / max(oov_count, 1)),
        "combined_oov_projected_bpc": float(exact[4] / max(oov_count, 1)),
        "oov_gain_over_base_projected_bpc": float((exact[3] - exact[4]) / max(oov_count, 1)),
        "sample_count": count,
        "oov_sample_count": oov_count,
        "base_normalization_error_max": float(exact[6]),
        "combined_normalization_error_max": float(exact[7]),
        "base_table_bytes": int(sum(array.nbytes for array in base_arrays)),
        "word_path_incremental_bytes": int(sum(array.nbytes for array in trie_arrays)),
        "word_path_nodes": int(trie_stats[0]),
        "hash_load": float(base_stats[0] / (1 << TABLE_BITS)),
        "finite": bool(np.isfinite(exact).all()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del base_tables, base_arrays, base_stats, trie_tables, trie_arrays, trie_stats, exact
    gc.collect()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--calibration-chars", type=int, default=25_000)
    parser.add_argument("--test-chars", type=int, default=25_000)
    parser.add_argument("--sample-positions", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    cache = np.load(args.cache, allow_pickle=True)
    all_train = cache["train"].astype(np.int64, copy=False)
    all_val = cache["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in cache["chars"].tolist()]
    train = all_train[:args.train_chars]
    calibration = all_train[args.train_chars:args.train_chars + args.calibration_chars]
    test = all_val[:args.test_chars]
    boundary = np.asarray([not g712.is_hangul(char) for char in chars], dtype=np.uint8)
    oov, word_audit = path_audit.word_oov_mask(train, test, boundary)
    selected_positions = np.unique(np.linspace(1, len(test) - 1, args.sample_positions, dtype=np.int64))
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    matched_codes, matched_lengths, matched_audit = matched.length_matched_permutation(
        true_codes, true_lengths, chars, SEED,
    )
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    parents, edge_bits, depths, legal_terminals = g714.build_trie(legal_codes, legal_lengths)
    legal = (legal_codes, legal_lengths, parents, edge_bits, depths, legal_terminals)
    arms = {
        "TRUE": run_arm(
            "TRUE", train, calibration, test, oov, true_codes, true_lengths,
            boundary, legal, selected_positions,
        ),
        "LENGTH_MATCHED": run_arm(
            "LENGTH_MATCHED", train, calibration, test, oov, matched_codes, matched_lengths,
            boundary, legal, selected_positions,
        ),
    }
    comparison = {
        "matched_minus_true_combined_bpc": (
            arms["LENGTH_MATCHED"]["combined_projected_bpc"]
            - arms["TRUE"]["combined_projected_bpc"]
        ),
        "matched_minus_true_combined_oov_bpc": (
            arms["LENGTH_MATCHED"]["combined_oov_projected_bpc"]
            - arms["TRUE"]["combined_oov_projected_bpc"]
        ),
    }
    gates = {
        "true_gain_ge_0_10": arms["TRUE"]["gain_over_base_projected_bpc"] >= 0.10,
        "true_oov_gain_ge_0_10": arms["TRUE"]["oov_gain_over_base_projected_bpc"] >= 0.10,
        "ownership_ge_0_10": comparison["matched_minus_true_combined_bpc"] >= 0.10,
        "oov_ownership_ge_0_10": comparison["matched_minus_true_combined_oov_bpc"] >= 0.10,
        "normalization_errors_le_1e_9": max(
            row["base_normalization_error_max"] for row in arms.values()
        ) <= 1e-9 and max(
            row["combined_normalization_error_max"] for row in arms.values()
        ) <= 1e-9,
        "matched_lengths_identical": bool(matched_audit["per_character_lengths_identical"]),
        "matched_pair_multiset_equal": bool(matched_audit["pair_multiset_equal"]),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_WORD_PATH_RESIDUAL_SCALE" if all(gates.values()) else "KILL_WORD_PATH_RESIDUAL"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "configuration": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "table_bits": TABLE_BITS, "trie_k": TRIE_K, "alpha_grid": ALPHA_GRID,
        },
        "word_audit": word_audit,
        "legal_audit": legal_audit,
        "arms": arms,
        "comparison": comparison,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(ROOT / "GLIM4_01_WORD_PATH_RESIDUAL_사전설계.md"),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "sample_positions_sha256": provenance.array_sha256(selected_positions),
            "true_code_audit": true_audit,
            "matched_audit": matched_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[WPR] base={arms['TRUE']['base_projected_bpc']:.6f} "
        f"true={arms['TRUE']['combined_projected_bpc']:.6f} "
        f"gain={arms['TRUE']['gain_over_base_projected_bpc']:+.6f} "
        f"ownership={comparison['matched_minus_true_combined_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
