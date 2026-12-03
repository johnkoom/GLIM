#!/usr/bin/env python3
"""Audit whether C5X State-512 causally uses newly added char_back 9..16 bits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_LOCAL as composer
import GLIM4_01_RESIDUAL_WORD_BIT_LAW_LOCAL as residual
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "GLIM4_01_C5X_STATE512_100K.json"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_C5X_STATE512_EXTRA_STATE_ABLATION.json"
SCHEMA = "GLIM4_01_C5X_EXTRA_STATE_CAUSAL_ABLATION_V1"
SEED = 40_101_429


def restore_calibration(serialized: dict[str, Any]) -> dict[str, Any]:
    return {
        "node": {
            int(row["grammar_node"]): [int(row["zero"]), int(row["one"])]
            for row in serialized["node_counts"]
        },
        "leaf": {
            (int(row["grammar_node"]), int(row["leaf"])): [
                int(row["zero"]), int(row["one"]),
            ]
            for row in serialized["leaf_counts"]
        },
        "global": [int(value) for value in serialized["global_counts"]],
    }


def restore_trees(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    result = {}
    for raw in rows:
        row = dict(raw)
        grammar_node = int(row.pop("grammar_node"))
        result[grammar_node] = row
    return result


def restore_model(serialized: dict[str, Any], minimum_support: int) -> dict[str, Any]:
    columns = {}
    base_trees = {}
    base_calibrations = {}
    for name in residual.BASE_LANES:
        lane = serialized["base_lanes"][name]
        columns[name] = np.asarray(lane["columns"], dtype=np.int64)
        base_trees[name] = restore_trees(lane["trees"])
        base_calibrations[name] = restore_calibration(lane["calibration"])
    residual_trees = {}
    for name in residual.RESIDUAL_LANES:
        lane = serialized["residual_lanes"][name]
        columns[name] = np.asarray(lane["columns"], dtype=np.int64)
        residual_trees[name] = restore_trees(lane["trees"])
    return {
        "history_width": int(serialized["history_width"]),
        "max_back": int(serialized["max_back"]),
        "slot_bits": int(serialized["slot_bits"]),
        "descriptors": serialized["feature_descriptors"],
        "columns": columns,
        "base_trees": base_trees,
        "base_calibrations": base_calibrations,
        "base_weights": np.asarray(
            [serialized["base_weights"][name] for name in residual.BASE_LANES],
            dtype=np.float64,
        ),
        "residual_trees": residual_trees,
        "residual_weights": np.asarray(
            [serialized["residual_weights"][name] for name in residual.RESIDUAL_LANES],
            dtype=np.float64,
        ),
        "minimum_support": minimum_support,
    }


def predict_losses(
    matrix: np.ndarray,
    nodes: np.ndarray,
    targets: np.ndarray,
    model: dict[str, Any],
) -> np.ndarray:
    base_logits, _ = residual.base_model_logits(
        matrix, nodes, model["columns"], model["base_trees"],
        model["base_calibrations"], model["base_weights"], model["minimum_support"],
    )
    residual_values, _ = residual.residual_evidence(
        matrix, nodes, model["columns"], model["residual_trees"]
    )
    return composer.loss_vector(
        targets, base_logits + residual_values @ model["residual_weights"]
    )


def audit_arm(
    name: str,
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    source_arm: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    bits, choices, nodes, anchors = base.encode_stream(ids, codes, lengths, grammar)
    positions = base.sample_positions(
        choices, anchors, int(config["history_width"]), int(config["test_examples"])
    )
    matrix = aligned.aligned_history_matrix(
        ids, codes, lengths, anchors, positions,
        int(config["history_width"]), int(config["max_back"]), int(config["slot_bits"]),
    )
    selected_nodes = nodes[positions]
    targets = bits[positions]
    model = restore_model(
        source_arm["model"], int(config["minimum_calibration_support"])
    )
    clean = predict_losses(matrix, selected_nodes, targets, model)
    permutation = causal.node_conditional_permutation(
        selected_nodes, SEED + (0 if name == "TRUE" else 1)
    )
    extra_columns = np.asarray(
        [
            index for index, row in enumerate(model["descriptors"])
            if int(row["char_back"]) >= 9
        ],
        dtype=np.int64,
    )
    shuffled = matrix.copy()
    shuffled[:, extra_columns] = matrix[permutation][:, extra_columns]
    ablated = predict_losses(shuffled, selected_nodes, targets, model)
    stored = float(source_arm["learned_choice_bit_bpc"])
    replayed = float(np.mean(clean))
    split_uses = 0
    for tree in model["base_trees"]["JOINT"].values():
        for node in tree["nodes"]:
            feature = int(node["split_lag"]) - 1
            if feature >= 0:
                global_column = int(model["columns"]["JOINT"][feature])
                if int(model["descriptors"][global_column]["char_back"]) >= 9:
                    split_uses += 1
    return {
        "arm": name,
        "examples": len(targets),
        "stored_choice_bit_bpc": stored,
        "replayed_choice_bit_bpc": replayed,
        "clean_replay_absolute_error": abs(stored - replayed),
        "extra_state_definition": "boundary-aligned char_back 9..16 content+valid",
        "joint_split_count_using_extra_state": split_uses,
        "extra_state_shuffle": causal.block_ci(ablated - clean) | {
            "ablated_bpc": float(np.mean(ablated)),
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
    payload = np.load(config["cache"], allow_pickle=True)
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
    grammar = base.LegalGrammar(
        [character for character in chars if not g712.is_hangul(character)]
    )
    ids = all_val[: int(config["test_chars"])]
    arms = {
        "TRUE": audit_arm(
            "TRUE", ids, true_codes, true_lengths, grammar, source["arms"]["TRUE"], config
        ),
        "SHUFFLE": audit_arm(
            "SHUFFLE", ids, shuffle_codes, shuffle_lengths, grammar,
            source["arms"]["SHUFFLE"], config,
        ),
    }
    gates = {
        "clean_replay_exact": all(
            row["clean_replay_absolute_error"] < 1e-12 for row in arms.values()
        ),
        "true_extra_state_split_exists": arms["TRUE"]["joint_split_count_using_extra_state"] > 0,
        "true_extra_state_shuffle_hurts": arms["TRUE"]["extra_state_shuffle"]["delta_bpc"] > 0.0,
        "true_extra_state_shuffle_ci_positive": arms["TRUE"]["extra_state_shuffle"]["ci95_low"] > 0.0,
    }
    verdict = (
        "PASS_STATE512_EXTRA_CONTEXT_CAUSAL"
        if all(gates.values()) else "HOLD_STATE512_EXTRA_CONTEXT_CAUSAL"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "source": str(args.source.resolve()),
        "provenance": {
            "code_sha256": base.sha256_file(Path(__file__)),
            "source_sha256": base.sha256_file(args.source),
            "cache_sha256": base.sha256_file(Path(config["cache"])),
            "test_ids_sha256": base.array_sha256(ids),
        },
        "arms": arms,
        "gates": gates,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, row in arms.items():
        audit = row["extra_state_shuffle"]
        print(
            f"[{name}] extra_splits={row['joint_split_count_using_extra_state']} "
            f"delta={audit['delta_bpc']:+.6f} "
            f"CI=[{audit['ci95_low']:+.6f},{audit['ci95_high']:+.6f}]",
            flush=True,
        )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
