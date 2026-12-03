#!/usr/bin/env python3
"""Type-normalized word-path joint residual over direct GLIM bitflow."""

from __future__ import annotations

import argparse
import gc
import json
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
import GLIM4_01_WORD_PATH_JOINT_LOGIT_LOCAL as joint
import GLIM4_01_WORD_PATH_RESIDUAL_LOCAL as parent
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
MAX_INCREMENTAL_TRIE_BYTES = 512 * 1024 * 1024


def unique_segments(ids: np.ndarray, boundary: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    segments: set[tuple[int, ...]] = set()
    current: list[int] = []
    for raw in ids:
        token = int(raw)
        current.append(token)
        if boundary[token]:
            segments.add(tuple(current))
            current = []
    if current:
        segments.add(tuple(current))
    ordered = sorted(segments)
    offsets = np.zeros(len(ordered) + 1, dtype=np.int64)
    total = 0
    for index, segment in enumerate(ordered):
        total += len(segment)
        offsets[index + 1] = total
    flat = np.empty(total, dtype=ids.dtype)
    cursor = 0
    for segment in ordered:
        width = len(segment)
        flat[cursor:cursor + width] = segment
        cursor += width
    return flat, offsets, {
        "unique_segments": len(ordered),
        "flat_characters": int(len(flat)),
        "mean_characters_per_segment": float(len(flat) / max(len(ordered), 1)),
        "flat_sha256": provenance.array_sha256(flat),
        "offsets_sha256": provenance.array_sha256(offsets),
    }


@njit
def train_type_trie(
    flat: np.ndarray,
    offsets: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    maximum_nodes: int,
) -> tuple:
    child_zero = np.full(maximum_nodes, -1, dtype=np.int32)
    child_one = np.full(maximum_nodes, -1, dtype=np.int32)
    count_zero = np.zeros(maximum_nodes, dtype=np.uint32)
    count_one = np.zeros(maximum_nodes, dtype=np.uint32)
    nodes = 1
    overflow = 0
    for segment_index in range(len(offsets) - 1):
        state = 0
        start = int(offsets[segment_index])
        stop = int(offsets[segment_index + 1])
        for position in range(start, stop):
            token = int(flat[position])
            code = codes[token]
            length = int(lengths[token])
            for shift in range(length - 1, -1, -1):
                bit = int((code >> np.uint64(shift)) & np.uint64(1))
                if bit == 0:
                    count_zero[state] += 1
                    child = int(child_zero[state])
                    if child < 0:
                        if nodes >= maximum_nodes:
                            overflow += 1
                            state = 0
                            continue
                        child = nodes
                        nodes += 1
                        child_zero[state] = child
                else:
                    count_one[state] += 1
                    child = int(child_one[state])
                    if child < 0:
                        if nodes >= maximum_nodes:
                            overflow += 1
                            state = 0
                            continue
                        child = nodes
                        nodes += 1
                        child_one[state] = child
                state = child
    stats = np.asarray([nodes, overflow, maximum_nodes], dtype=np.int64)
    return child_zero, child_one, count_zero, count_one, stats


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
    print(f"[WTPJ-{name}] train order64 table=2^{table_bits}", flush=True)
    base_tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *base_arrays, base_stats = base_tables
    print(f"[WTPJ-{name}] train unique-segment trie nodes<={maximum_nodes:,}", flush=True)
    trie_tables = train_type_trie(flat_segments, segment_offsets, codes, lengths, maximum_nodes)
    *trie_arrays, trie_stats = trie_tables
    legal_codes, legal_lengths, parents, edge_bits, depths, legal_terminals = legal
    token_terminals = g714.token_terminal_nodes(
        codes, lengths, legal_codes, legal_lengths, legal_terminals,
    )
    calibration_oov = np.zeros(len(calibration), dtype=np.uint8)
    calibration_scores = joint.score_joint_grid(
        calibration, calibration_oov, codes, lengths, token_terminals, boundary,
        calibration_positions, parents, edge_bits, depths, legal_terminals,
        *base_arrays, base_stats, *trie_arrays, joint.ALPHAS,
    )
    calibration_losses = calibration_scores[0]
    selected_index = min(
        range(len(joint.ALPHAS)),
        key=lambda index: (calibration_losses[index], joint.ALPHAS[index]),
    )
    test_scores = joint.score_joint_grid(
        test, test_oov, codes, lengths, token_terminals, boundary,
        test_positions, parents, edge_bits, depths, legal_terminals,
        *base_arrays, base_stats, *trie_arrays, joint.ALPHAS,
    )
    losses, oov_losses, count, oov_count, errors = test_scores
    actual_trie_bytes = int(int(trie_stats[0]) * 16)
    result = {
        "arm": name,
        "selected_alpha": float(joint.ALPHAS[selected_index]),
        "calibration_projected_bpc_by_alpha": {
            str(float(alpha)): float(calibration_losses[index] / calibration_scores[2])
            for index, alpha in enumerate(joint.ALPHAS)
        },
        "test_projected_bpc_by_alpha": {
            str(float(alpha)): float(losses[index] / count)
            for index, alpha in enumerate(joint.ALPHAS)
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
        "word_path_actual_bytes": actual_trie_bytes,
        "word_path_allocated_bytes": int(sum(array.nbytes for array in trie_arrays)),
        "word_path_nodes": int(trie_stats[0]),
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
    del base_tables, base_arrays, base_stats, trie_tables, trie_arrays, trie_stats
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
    flat_segments, segment_offsets, segment_audit = unique_segments(train, boundary)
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
    verdict = "PASS_WORD_TYPE_PATH_JOINT_NEXT_SCALE" if all(gates.values()) else "FAIL_WORD_TYPE_PATH_JOINT"
    result = {
        "schema": "GLIM4_01_WORD_TYPE_PATH_JOINT_V1",
        "verdict": verdict,
        "configuration": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "alphas": joint.ALPHAS.tolist(), "trie_k": parent.TRIE_K,
            "maximum_nodes": maximum_nodes,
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
            "design_sha256": provenance.sha256_file(ROOT / "GLIM4_01_WORD_TYPE_PATH_JOINT_사전설계.md"),
            "joint_code_sha256": provenance.sha256_file(ROOT / "GLIM4_01_WORD_PATH_JOINT_LOGIT_LOCAL.py"),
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
        f"[WTPJ] train={args.train_chars:,} base={arms['TRUE']['base_projected_bpc']:.6f} "
        f"type_joint={arms['TRUE']['combined_projected_bpc']:.6f} "
        f"gain={arms['TRUE']['gain_over_base_projected_bpc']:+.6f} "
        f"ownership={comparison['matched_minus_true_combined_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
