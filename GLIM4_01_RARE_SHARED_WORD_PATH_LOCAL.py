#!/usr/bin/env python3
"""Rare multi-type GLIM word-path evidence at exact legal joint logits."""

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
import GLIM4_01_WORD_PATH_RESIDUAL_LOCAL as parent
import GLIM4_01_WORD_TYPE_PATH_JOINT_LOCAL as type_path
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
THRESHOLDS = np.asarray([4, 16, 64, 256], dtype=np.int64)
WEIGHTS = np.asarray([0.25, 0.5, 1.0], dtype=np.float64)
MODEL_THRESHOLDS = np.concatenate((np.asarray([0], dtype=np.int64), np.repeat(THRESHOLDS, len(WEIGHTS))))
MODEL_WEIGHTS = np.concatenate((np.asarray([0.0], dtype=np.float64), np.tile(WEIGHTS, len(THRESHOLDS))))
MAX_INCREMENTAL_TRIE_BYTES = 512 * 1024 * 1024


@njit
def score_rare_shared_grid(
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
    type_zero: np.ndarray,
    type_one: np.ndarray,
    thresholds: np.ndarray,
    model_thresholds: np.ndarray,
    model_weights: np.ndarray,
) -> tuple:
    node_base = np.empty(len(parents), dtype=np.float64)
    node_residuals = np.empty((len(thresholds), len(parents)), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    node_state = np.empty(len(parents), dtype=np.int32)
    losses = np.zeros(len(model_weights), dtype=np.float64)
    oov_losses = np.zeros(len(model_weights), dtype=np.float64)
    errors = np.zeros(len(model_weights), dtype=np.float64)
    rolling = np.uint64(0)
    bits_seen = 0
    state = 0
    cursor = 0
    oov_count = 0

    for position in range(len(ids)):
        token = int(ids[position])
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
            node_base[0] = 0.0
            node_rolling[0] = rolling
            node_state[0] = state
            for threshold_index in range(len(thresholds)):
                node_residuals[threshold_index, 0] = 0.0
            for node in range(1, len(parents)):
                parent_node = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent_node]
                parent_state = int(node_state[parent_node])
                base_one = g714.probability_one(
                    parent_rolling, bits_seen + int(depths[parent_node]),
                    keys, used, long_zero, long_one, short_zero, short_one, base_stats,
                )
                path_one, confidence = parent.trie_probability(
                    parent_state, type_zero, type_one,
                )
                total = 0
                if parent_state >= 0:
                    total = int(type_zero[parent_state]) + int(type_one[parent_state])
                base_p = base_one if bit == 1 else 1.0 - base_one
                path_p = path_one if bit == 1 else 1.0 - path_one
                base_log = math.log2(max(base_p, 1e-30))
                residual = confidence * (math.log2(max(path_p, 1e-30)) - base_log)
                node_base[node] = node_base[parent_node] + base_log
                for threshold_index in range(len(thresholds)):
                    node_residuals[threshold_index, node] = node_residuals[threshold_index, parent_node]
                    if total >= 2 and total <= int(thresholds[threshold_index]):
                        node_residuals[threshold_index, node] += residual
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)
                if parent_state >= 0:
                    node_state[node] = int(
                        child_one[parent_state] if bit == 1 else child_zero[parent_state]
                    )
                else:
                    node_state[node] = -1

            target_terminal = int(token_terminals[token])
            for model_index in range(len(model_weights)):
                threshold = int(model_thresholds[model_index])
                weight = model_weights[model_index]
                threshold_index = 0
                if threshold > 0:
                    for candidate_index in range(len(thresholds)):
                        if int(thresholds[candidate_index]) == threshold:
                            threshold_index = candidate_index
                            break
                maximum = -1.0e300
                for terminal in legal_terminals:
                    terminal_index = int(terminal)
                    value = node_base[terminal_index]
                    if threshold > 0:
                        value += weight * node_residuals[threshold_index, terminal_index]
                    maximum = max(maximum, value)
                total_mass = 0.0
                for terminal in legal_terminals:
                    terminal_index = int(terminal)
                    value = node_base[terminal_index]
                    if threshold > 0:
                        value += weight * node_residuals[threshold_index, terminal_index]
                    total_mass += 2.0 ** (value - maximum)
                mass = maximum + math.log2(total_mass)
                target = node_base[target_terminal]
                if threshold > 0:
                    target += weight * node_residuals[threshold_index, target_terminal]
                current_loss = -target + mass
                losses[model_index] += current_loss
                if oov[position]:
                    oov_losses[model_index] += current_loss
                normalized = 0.0
                for terminal in legal_terminals:
                    terminal_index = int(terminal)
                    value = node_base[terminal_index]
                    if threshold > 0:
                        value += weight * node_residuals[threshold_index, terminal_index]
                    normalized += 2.0 ** (value - mass)
                errors[model_index] = max(errors[model_index], abs(normalized - 1.0))
            if oov[position]:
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
    return losses, oov_losses, cursor, oov_count, errors


def run_arm(
    name: str,
    train: np.ndarray,
    flat_segments: np.ndarray,
    segment_offsets: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    test_oov: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    boundary: np.ndarray,
    legal: tuple,
    calibration_positions: np.ndarray,
    test_positions: np.ndarray,
    table_bits: int,
    maximum_nodes: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[RSWP-{name}] train order64 table=2^{table_bits}", flush=True)
    base_tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *base_arrays, base_stats = base_tables
    print(f"[RSWP-{name}] train type trie nodes<={maximum_nodes:,}", flush=True)
    trie_tables = type_path.train_type_trie(
        flat_segments, segment_offsets, codes, lengths, maximum_nodes,
    )
    *trie_arrays, trie_stats = trie_tables
    legal_codes, legal_lengths, parents, edge_bits, depths, legal_terminals = legal
    token_terminals = g714.token_terminal_nodes(
        codes, lengths, legal_codes, legal_lengths, legal_terminals,
    )
    calibration_oov = np.zeros(len(calibration), dtype=np.uint8)
    calibration_scores = score_rare_shared_grid(
        calibration, calibration_oov, codes, lengths, token_terminals, boundary,
        calibration_positions, parents, edge_bits, depths, legal_terminals,
        *base_arrays, base_stats, *trie_arrays, THRESHOLDS, MODEL_THRESHOLDS, MODEL_WEIGHTS,
    )
    calibration_losses = calibration_scores[0]
    selected_index = min(
        range(len(MODEL_WEIGHTS)),
        key=lambda index: (calibration_losses[index], MODEL_WEIGHTS[index], MODEL_THRESHOLDS[index]),
    )
    test_scores = score_rare_shared_grid(
        test, test_oov, codes, lengths, token_terminals, boundary,
        test_positions, parents, edge_bits, depths, legal_terminals,
        *base_arrays, base_stats, *trie_arrays, THRESHOLDS, MODEL_THRESHOLDS, MODEL_WEIGHTS,
    )
    losses, oov_losses, count, oov_count, errors = test_scores
    labels = [
        "base" if MODEL_THRESHOLDS[index] == 0 else
        f"threshold={int(MODEL_THRESHOLDS[index])},weight={float(MODEL_WEIGHTS[index])}"
        for index in range(len(MODEL_WEIGHTS))
    ]
    actual_nodes = int(trie_stats[0])
    result = {
        "arm": name,
        "selected_threshold": int(MODEL_THRESHOLDS[selected_index]),
        "selected_weight": float(MODEL_WEIGHTS[selected_index]),
        "calibration_projected_bpc_by_model": {
            labels[index]: float(calibration_losses[index] / calibration_scores[2])
            for index in range(len(labels))
        },
        "test_projected_bpc_by_model": {
            labels[index]: float(losses[index] / count) for index in range(len(labels))
        },
        "base_projected_bpc": float(losses[0] / count),
        "combined_projected_bpc": float(losses[selected_index] / count),
        "gain_over_base_projected_bpc": float((losses[0] - losses[selected_index]) / count),
        "base_oov_projected_bpc": float(oov_losses[0] / max(oov_count, 1)),
        "combined_oov_projected_bpc": float(oov_losses[selected_index] / max(oov_count, 1)),
        "oov_gain_over_base_projected_bpc": float(
            (oov_losses[0] - oov_losses[selected_index]) / max(oov_count, 1)
        ),
        "sample_count": int(count),
        "oov_sample_count": int(oov_count),
        "normalization_error_max": float(errors.max()),
        "base_table_bytes": int(sum(array.nbytes for array in base_arrays)),
        "word_path_actual_bytes": actual_nodes * 16,
        "word_path_allocated_bytes": int(sum(array.nbytes for array in trie_arrays)),
        "word_path_nodes": actual_nodes,
        "word_path_overflow": int(trie_stats[1]),
        "hash_load": float(base_stats[0] / (1 << table_bits)),
        "hash_drop_rate": float(
            base_stats[2] / max(int(base_stats[0] + base_stats[1] + base_stats[2]), 1)
        ),
        "finite": bool(
            np.isfinite(calibration_losses).all() and np.isfinite(losses).all()
            and np.isfinite(oov_losses).all() and np.isfinite(errors).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del base_tables, base_arrays, base_stats, trie_tables
    gc.collect()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--table-bits", type=int, required=True)
    parser.add_argument("--calibration-chars", type=int, default=100_000)
    parser.add_argument("--test-chars", type=int, default=200_000)
    parser.add_argument("--calibration-positions", type=int, default=512)
    parser.add_argument("--test-positions", type=int, default=1_024)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    cache = np.load(args.cache, allow_pickle=True)
    all_train = np.asarray(cache["train"])
    validation = np.asarray(cache["val"])
    chars = [str(value) for value in cache["chars"].tolist()]
    if args.train_chars > len(all_train) or args.calibration_chars + args.test_chars > len(validation):
        raise ValueError("requested split exceeds cache")
    train = all_train[:args.train_chars]
    calibration = validation[:args.calibration_chars]
    test = validation[args.calibration_chars:args.calibration_chars + args.test_chars]
    boundary = np.asarray([not g712.is_hangul(char) for char in chars], dtype=np.uint8)
    test_oov, word_audit = path_audit.word_oov_mask(train, test, boundary)
    flat_segments, segment_offsets, segment_audit = type_path.unique_segments(train, boundary)
    calibration_positions = np.unique(np.linspace(
        1, len(calibration) - 1, args.calibration_positions, dtype=np.int64,
    ))
    test_positions = np.unique(np.linspace(
        1, len(test) - 1, args.test_positions, dtype=np.int64,
    ))
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    control_codes, control_lengths, control_audit = matched.length_matched_permutation(
        true_codes, true_lengths, chars, parent.SEED,
    )
    total_segment_bits = int(np.sum(true_lengths[flat_segments], dtype=np.int64))
    control_segment_bits = int(np.sum(control_lengths[flat_segments], dtype=np.int64))
    if total_segment_bits != control_segment_bits:
        raise RuntimeError("length-matched control changed segment bit capacity")
    maximum_nodes = total_segment_bits + 1
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    parents, edge_bits, depths, terminals = g714.build_trie(legal_codes, legal_lengths)
    legal = (legal_codes, legal_lengths, parents, edge_bits, depths, terminals)
    arms = {
        "TRUE": run_arm(
            "TRUE", train, flat_segments, segment_offsets, calibration, test, test_oov,
            true_codes, true_lengths, boundary, legal, calibration_positions,
            test_positions, args.table_bits, maximum_nodes,
        ),
        "LENGTH_MATCHED": run_arm(
            "LENGTH_MATCHED", train, flat_segments, segment_offsets, calibration, test,
            test_oov, control_codes, control_lengths, boundary, legal,
            calibration_positions, test_positions, args.table_bits, maximum_nodes,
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
    enough_oov = arms["TRUE"]["oov_sample_count"] >= 64
    gates = {
        "true_gain_ge_0_10": arms["TRUE"]["gain_over_base_projected_bpc"] >= 0.10,
        "ownership_ge_0_10": comparison["matched_minus_true_combined_bpc"] >= 0.10,
        "oov_ownership_if_enough_samples": (
            not enough_oov or comparison["matched_minus_true_combined_oov_bpc"] >= 0.10
        ),
        "normalization_error_le_1e_9": max(
            row["normalization_error_max"] for row in arms.values()
        ) <= 1e-9,
        "word_path_overflow_zero": all(row["word_path_overflow"] == 0 for row in arms.values()),
        "true_incremental_trie_le_512MiB": arms["TRUE"]["word_path_actual_bytes"] <= MAX_INCREMENTAL_TRIE_BYTES,
        "hash_load_lt_0_85": all(row["hash_load"] < 0.85 for row in arms.values()),
        "hash_drop_rate_lt_0_10": all(row["hash_drop_rate"] < 0.10 for row in arms.values()),
        "segment_bit_capacity_identical": total_segment_bits == control_segment_bits,
        "matched_lengths_identical": bool(control_audit["per_character_lengths_identical"]),
        "matched_pair_multiset_equal": bool(control_audit["pair_multiset_equal"]),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_RARE_SHARED_WORD_PATH_NEXT_SCALE" if all(gates.values()) else "FAIL_RARE_SHARED_WORD_PATH"
    result = {
        "schema": "GLIM4_01_RARE_SHARED_WORD_PATH_V1",
        "verdict": verdict,
        "configuration": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "thresholds": THRESHOLDS.tolist(), "weights": WEIGHTS.tolist(),
            "trie_k": parent.TRIE_K, "maximum_nodes": maximum_nodes,
        },
        "word_audit": word_audit,
        "segment_audit": segment_audit | {"total_segment_bits": total_segment_bits},
        "legal_audit": legal_audit,
        "arms": arms,
        "comparison": comparison,
        "oov_gate_active": enough_oov,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(ROOT / "GLIM4_01_RARE_SHARED_WORD_PATH_사전설계.md"),
            "type_code_sha256": provenance.sha256_file(ROOT / "GLIM4_01_WORD_TYPE_PATH_JOINT_LOCAL.py"),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "matched_audit": control_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[RSWP] train={args.train_chars:,} base={arms['TRUE']['base_projected_bpc']:.6f} "
        f"rare={arms['TRUE']['combined_projected_bpc']:.6f} "
        f"gain={arms['TRUE']['gain_over_base_projected_bpc']:+.6f} "
        f"ownership={comparison['matched_minus_true_combined_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
