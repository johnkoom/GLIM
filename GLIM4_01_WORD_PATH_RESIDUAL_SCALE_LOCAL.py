#!/usr/bin/env python3
"""Memory-capped far-held-out scaling of GLIM4-01 word-path residual."""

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
import GLIM4_01_WORD_PATH_RESIDUAL_LOCAL as parent
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
SEED = parent.SEED
NODE_CAP_PER_TRAIN_CHAR = 5
MAX_INCREMENTAL_TRIE_BYTES = 512 * 1024 * 1024


@njit
def train_trie_capped(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    boundary: np.ndarray,
    maximum_nodes: int,
) -> tuple:
    child_zero = np.full(maximum_nodes, -1, dtype=np.int32)
    child_one = np.full(maximum_nodes, -1, dtype=np.int32)
    count_zero = np.zeros(maximum_nodes, dtype=np.uint32)
    count_one = np.zeros(maximum_nodes, dtype=np.uint32)
    nodes = 1
    state = 0
    global_zero = 0
    global_one = 0
    overflow = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if bit == 0:
                count_zero[state] += 1
                global_zero += 1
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
                global_one += 1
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
        if boundary[index]:
            state = 0
    stats = np.asarray([nodes, global_zero, global_one, overflow, maximum_nodes], dtype=np.int64)
    return child_zero, child_one, count_zero, count_one, stats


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
    table_bits: int,
    node_cap: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[WPRS-{name}] train order64 table=2^{table_bits}", flush=True)
    base_tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *base_arrays, base_stats = base_tables
    print(f"[WPRS-{name}] train capped word path nodes<={node_cap:,}", flush=True)
    trie_tables = train_trie_capped(train, codes, lengths, boundary, node_cap)
    *trie_arrays, trie_stats = trie_tables
    grid: dict[str, float] = {}
    for alpha in parent.ALPHA_GRID:
        score = parent.score_raw_mixture(
            calibration, codes, lengths, boundary,
            *base_arrays, base_stats, *trie_arrays, alpha,
        )
        grid[str(alpha)] = float(score[0] / len(calibration))
    selected_alpha = min(parent.ALPHA_GRID, key=lambda alpha: (grid[str(alpha)], alpha))
    legal_codes, legal_lengths, parents, edge_bits, depths, legal_terminals = legal
    token_terminals = g714.token_terminal_nodes(
        codes, lengths, legal_codes, legal_lengths, legal_terminals,
    )
    exact = parent.score_exact_dual(
        test, oov, codes, lengths, token_terminals, boundary, selected_positions,
        parents, edge_bits, depths, legal_terminals,
        *base_arrays, base_stats, *trie_arrays, selected_alpha,
    )
    count = int(exact[2])
    oov_count = int(exact[5])
    actual_trie_bytes = int(int(trie_stats[0]) * 16)
    allocated_trie_bytes = int(sum(array.nbytes for array in trie_arrays))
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
        "word_path_actual_bytes": actual_trie_bytes,
        "word_path_allocated_bytes": allocated_trie_bytes,
        "word_path_nodes": int(trie_stats[0]),
        "word_path_node_cap": int(trie_stats[4]),
        "word_path_overflow": int(trie_stats[3]),
        "hash_load": float(base_stats[0] / (1 << table_bits)),
        "hash_drop_rate": float(base_stats[2] / max(int(base_stats[0] + base_stats[1] + base_stats[2]), 1)),
        "finite": bool(np.isfinite(exact).all()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del base_tables, base_arrays, base_stats, trie_tables, trie_arrays, trie_stats, exact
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
    parser.add_argument("--sample-positions", type=int, default=1_024)
    parser.add_argument("--node-cap-per-train-char", type=int, default=NODE_CAP_PER_TRAIN_CHAR)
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
    oov, word_audit = path_audit.word_oov_mask(train, test, boundary)
    selected_positions = np.unique(np.linspace(1, len(test) - 1, args.sample_positions, dtype=np.int64))
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    control_codes, control_lengths, control_audit = matched.length_matched_permutation(
        true_codes, true_lengths, chars, SEED,
    )
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    parents, edge_bits, depths, terminals = g714.build_trie(legal_codes, legal_lengths)
    legal = (legal_codes, legal_lengths, parents, edge_bits, depths, terminals)
    node_cap = args.node_cap_per_train_char * args.train_chars + 1
    arms = {
        "TRUE": run_arm(
            "TRUE", train, calibration, test, oov, true_codes, true_lengths,
            boundary, legal, selected_positions, args.table_bits, node_cap,
        ),
        "LENGTH_MATCHED": run_arm(
            "LENGTH_MATCHED", train, calibration, test, oov, control_codes, control_lengths,
            boundary, legal, selected_positions, args.table_bits, node_cap,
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
        "normalization_errors_le_1e_9": max(
            row["base_normalization_error_max"] for row in arms.values()
        ) <= 1e-9 and max(
            row["combined_normalization_error_max"] for row in arms.values()
        ) <= 1e-9,
        "word_path_overflow_zero": all(row["word_path_overflow"] == 0 for row in arms.values()),
        "true_incremental_trie_le_512MiB": arms["TRUE"]["word_path_actual_bytes"] <= MAX_INCREMENTAL_TRIE_BYTES,
        "hash_load_lt_0_85": all(row["hash_load"] < 0.85 for row in arms.values()),
        "hash_drop_rate_lt_0_10": all(row["hash_drop_rate"] < 0.10 for row in arms.values()),
        "matched_lengths_identical": bool(control_audit["per_character_lengths_identical"]),
        "matched_pair_multiset_equal": bool(control_audit["pair_multiset_equal"]),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_WORD_PATH_RESIDUAL_NEXT_SCALE" if all(gates.values()) else "FAIL_WORD_PATH_RESIDUAL_SCALE"
    result = {
        "schema": "GLIM4_01_WORD_PATH_RESIDUAL_SCALE_V1",
        "verdict": verdict,
        "configuration": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "trie_k": parent.TRIE_K, "alpha_grid": parent.ALPHA_GRID,
            "calibration_source": "far-held-out validation prefix",
            "test_source": "far-held-out validation after calibration prefix",
        },
        "word_audit": word_audit,
        "legal_audit": legal_audit,
        "arms": arms,
        "comparison": comparison,
        "oov_gate_active": enough_oov,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(ROOT / "GLIM4_01_WORD_PATH_RESIDUAL_SCALE_사전설계.md"),
            "parent_code_sha256": provenance.sha256_file(ROOT / "GLIM4_01_WORD_PATH_RESIDUAL_LOCAL.py"),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "sample_positions_sha256": provenance.array_sha256(selected_positions),
            "true_code_audit": true_audit,
            "matched_audit": control_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[WPRS] train={args.train_chars:,} base={arms['TRUE']['base_projected_bpc']:.6f} "
        f"combined={arms['TRUE']['combined_projected_bpc']:.6f} "
        f"gain={arms['TRUE']['gain_over_base_projected_bpc']:+.6f} "
        f"ownership={comparison['matched_minus_true_combined_bpc']:+.6f} "
        f"nodes={arms['TRUE']['word_path_nodes']:,}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
