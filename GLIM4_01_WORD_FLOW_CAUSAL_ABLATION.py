#!/usr/bin/env python3
"""Causal audit for long raw-bit lags in the sealed GLIM4-01 1M forest."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_SCALE_1M.json"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_WORD_FLOW_CAUSAL_ABLATION_1M.json"
SCHEMA = "GLIM4_01_WORD_FLOW_CAUSAL_ABLATION_V1"
SEED = 40_101_419


def restore_model(serialized: dict[str, Any], minimum_support: int) -> dict[str, Any]:
    trees: dict[int, dict[str, Any]] = {}
    for raw_tree in serialized["trees"]:
        row = dict(raw_tree)
        grammar_node = int(row.pop("grammar_node"))
        trees[grammar_node] = row
    node_counts = {
        int(row["grammar_node"]): [int(row["zero"]), int(row["one"])]
        for row in serialized["node_counts"]
    }
    leaf_counts = {
        (int(row["grammar_node"]), int(row["leaf"])): [
            int(row["zero"]), int(row["one"]),
        ]
        for row in serialized["leaf_counts"]
    }
    return {
        "history_width": int(serialized["history_width"]),
        "trees": trees,
        "calibration": {
            "node": node_counts,
            "leaf": leaf_counts,
            "global": [int(value) for value in serialized["global_counts"]],
        },
        "minimum_calibration_support": minimum_support,
    }


def node_conditional_permutation(nodes: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    permutation = np.arange(len(nodes), dtype=np.int64)
    for raw_node in np.unique(nodes).tolist():
        indices = np.flatnonzero(nodes == raw_node)
        permutation[indices] = indices[rng.permutation(len(indices))]
    return permutation


def predict(
    matrix: np.ndarray,
    nodes: np.ndarray,
    targets: np.ndarray,
    model: dict[str, Any],
) -> tuple[np.ndarray, float]:
    probabilities, _, coverage = forest.predict_forest(
        matrix,
        nodes,
        model["trees"],
        model["calibration"],
        model["minimum_calibration_support"],
    )
    probability = np.where(targets == 1, probabilities, 1.0 - probabilities)
    losses = -np.log2(np.clip(probability, 1e-12, 1.0))
    return losses, coverage


def block_ci(delta: np.ndarray, block: int = 256) -> dict[str, float | int]:
    blocks = []
    for start in range(0, len(delta), block):
        chunk = delta[start : start + block]
        if len(chunk):
            blocks.append(float(np.mean(chunk)))
    values = np.asarray(blocks, dtype=np.float64)
    mean = float(np.mean(delta))
    standard_error = float(np.std(values, ddof=1) / math.sqrt(len(values)))
    return {
        "delta_bpc": mean,
        "ci95_low": mean - 1.96 * standard_error,
        "ci95_high": mean + 1.96 * standard_error,
        "blocks": len(values),
        "block_examples": block,
    }


def arm_audit(
    name: str,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    test_ids: np.ndarray,
    source_arm: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    bits, choices, nodes, anchors = base.encode_stream(test_ids, codes, lengths, grammar)
    positions = base.sample_positions(
        choices,
        anchors,
        int(config["history_width"]),
        int(config["test_examples"]),
    )
    matrix = forest.history_matrix(
        bits, anchors, positions, int(config["history_width"])
    )
    selected_nodes = nodes[positions]
    targets = bits[positions]
    model = restore_model(
        source_arm["model"], int(config["minimum_calibration_support"])
    )
    clean_loss, clean_coverage = predict(matrix, selected_nodes, targets, model)
    permutation = node_conditional_permutation(selected_nodes, SEED + (0 if name == "TRUE" else 1))

    long_shuffled = matrix.copy()
    long_shuffled[:, 64:] = matrix[permutation, 64:]
    long_loss, long_coverage = predict(long_shuffled, selected_nodes, targets, model)

    short_shuffled = matrix.copy()
    short_shuffled[:, :64] = matrix[permutation, :64]
    short_loss, short_coverage = predict(short_shuffled, selected_nodes, targets, model)

    all_shuffled = matrix[permutation].copy()
    all_loss, all_coverage = predict(all_shuffled, selected_nodes, targets, model)

    long_zero = matrix.copy()
    long_zero[:, 64:] = 0
    zero_loss, zero_coverage = predict(long_zero, selected_nodes, targets, model)

    stored = float(source_arm["learned_choice_bit_bpc"])
    clean = float(np.mean(clean_loss))
    return {
        "arm": name,
        "examples": len(targets),
        "stored_clean_choice_bit_bpc": stored,
        "replayed_clean_choice_bit_bpc": clean,
        "clean_replay_absolute_error": abs(clean - stored),
        "clean_leaf_coverage": clean_coverage,
        "long_lag_definition": "lags 65..256",
        "short_lag_definition": "lags 1..64",
        "shuffle_contract": "permute history blocks within each grammar node; keep target/order/model fixed",
        "long_shuffle": block_ci(long_loss - clean_loss) | {
            "ablated_bpc": float(np.mean(long_loss)),
            "leaf_coverage": long_coverage,
        },
        "short_shuffle": block_ci(short_loss - clean_loss) | {
            "ablated_bpc": float(np.mean(short_loss)),
            "leaf_coverage": short_coverage,
        },
        "all_history_shuffle": block_ci(all_loss - clean_loss) | {
            "ablated_bpc": float(np.mean(all_loss)),
            "leaf_coverage": all_coverage,
        },
        "long_zero": block_ci(zero_loss - clean_loss) | {
            "ablated_bpc": float(np.mean(zero_loss)),
            "leaf_coverage": zero_coverage,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    source = json.loads(args.source.read_text(encoding="utf-8"))
    config = source["config"]
    cache = Path(config["cache"])
    payload = np.load(cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    frequency = np.bincount(
        all_train[: int(config["word_audit_chars"])], minlength=len(chars)
    )
    shuffle_codes, shuffle_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED, True
    )
    specials = [character for character in chars if not g712.is_hangul(character)]
    grammar = base.LegalGrammar(specials)
    test_ids = all_val[: int(config["test_chars"])]

    arms = {
        "TRUE": arm_audit(
            "TRUE", true_codes, true_lengths, grammar,
            test_ids, source["arms"]["TRUE"], config,
        ),
        "SHUFFLE": arm_audit(
            "SHUFFLE", shuffle_codes, shuffle_lengths, grammar,
            test_ids, source["arms"]["SHUFFLE"], config,
        ),
    }
    gates = {
        "clean_replay_exact": all(
            row["clean_replay_absolute_error"] < 1e-12 for row in arms.values()
        ),
        "true_long_shuffle_hurts": arms["TRUE"]["long_shuffle"]["delta_bpc"] > 0.0,
        "true_long_shuffle_ci_positive": arms["TRUE"]["long_shuffle"]["ci95_low"] > 0.0,
        "short_shuffle_positive_control": arms["TRUE"]["short_shuffle"]["ci95_low"] > 0.0,
        "all_shuffle_positive_control": arms["TRUE"]["all_history_shuffle"]["ci95_low"] > 0.0,
    }
    verdict = (
        "PASS_CAUSAL_WORD_SCALE_BIT_FLOW"
        if all(gates.values())
        else "HOLD_WORD_SCALE_BIT_FLOW_CAUSAL_GATE"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "source": str(args.source.resolve()),
        "provenance": {
            "code_sha256": base.sha256_file(Path(__file__)),
            "source_sha256": base.sha256_file(args.source),
            "cache_sha256": base.sha256_file(cache),
            "test_ids_sha256": base.array_sha256(test_ids),
        },
        "arms": arms,
        "true_minus_shuffle_long_shuffle_delta_bpc": (
            arms["TRUE"]["long_shuffle"]["delta_bpc"]
            - arms["SHUFFLE"]["long_shuffle"]["delta_bpc"]
        ),
        "gates": gates,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, row in arms.items():
        print(
            f"[{name}] clean={row['replayed_clean_choice_bit_bpc']:.6f} "
            f"long_shuffle={row['long_shuffle']['delta_bpc']:+.6f} "
            f"CI=[{row['long_shuffle']['ci95_low']:+.6f},"
            f"{row['long_shuffle']['ci95_high']:+.6f}] "
            f"short={row['short_shuffle']['delta_bpc']:+.6f} "
            f"all={row['all_history_shuffle']['delta_bpc']:+.6f}",
            flush=True,
        )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
