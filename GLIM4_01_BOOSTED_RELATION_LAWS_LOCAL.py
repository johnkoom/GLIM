#!/usr/bin/env python3
"""GLIM4-01: four sequential Newton law rounds on isolated adjacent relations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import GLIM4_01_ISOLATED_RELATION_RESIDUAL_LOCAL as isolated
import GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_LOCAL as composer
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_RESIDUAL_WORD_BIT_LAW_LOCAL as residual
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_BOOSTED_RELATION_LAWS_SMALL.json"
SCHEMA = "GLIM4_01_BOOSTED_RELATION_LAWS_V1"
SEED = 40_101_410
ROUNDS = 4
LEARNING_RATE = 0.5

ORIGINAL_BUILD = isolated.build_relation_trees
ORIGINAL_EVIDENCE = isolated.relation_evidence


def build_boosted_relation_trees(
    matrix: np.ndarray,
    gradients: np.ndarray,
    hessians: np.ndarray,
    grammar_nodes: np.ndarray,
    args,
) -> dict[int, dict[str, Any]]:
    targets = (gradients > 0.0).astype(np.uint8)
    probability = targets.astype(np.float64) - gradients
    logits = np.log(
        np.clip(probability, 1e-8, 1.0 - 1e-8)
        / np.clip(1.0 - probability, 1e-8, 1.0 - 1e-8)
    )
    round_forests = []
    for round_index in range(ROUNDS):
        probability = composer.sigmoid(logits)
        round_gradients = targets.astype(np.float64) - probability
        round_hessians = np.maximum(probability * (1.0 - probability), 1e-4)
        trees = ORIGINAL_BUILD(
            matrix, round_gradients, round_hessians, grammar_nodes, args
        )
        values, _ = ORIGINAL_EVIDENCE(matrix, grammar_nodes, trees)
        logits += LEARNING_RATE * values
        round_forests.append(trees)

    combined: dict[int, dict[str, Any]] = {}
    for round_index, trees in enumerate(round_forests):
        for grammar_node, tree in trees.items():
            wrapper = combined.setdefault(
                grammar_node,
                {"rounds": [], "split_count": 0, "learning_rate": LEARNING_RATE},
            )
            wrapper["rounds"].append({"round": round_index, "tree": tree})
            wrapper["split_count"] += int(tree["split_count"])
    return combined


def boosted_relation_evidence(
    matrix: np.ndarray,
    grammar_nodes: np.ndarray,
    trees: dict[int, dict[str, Any]],
) -> tuple[np.ndarray, float]:
    values = np.zeros(len(grammar_nodes), dtype=np.float64)
    used = 0
    for index, raw_node in enumerate(grammar_nodes.tolist()):
        wrapper = trees.get(int(raw_node))
        if wrapper is None:
            continue
        total = 0.0
        for row in wrapper["rounds"]:
            tree = row["tree"]
            leaf = forest.route_row(matrix[index], tree)
            total += float(wrapper["learning_rate"]) * float(
                tree["nodes"][leaf]["leaf_value"]
            )
        values[index] = total
        used += 1
    return values, used / max(len(grammar_nodes), 1)


def serializable_boosted_trees(trees, descriptors):
    rows = []
    for grammar_node, wrapper in sorted(trees.items()):
        rows.append({
            "grammar_node": grammar_node,
            "learning_rate": wrapper["learning_rate"],
            "split_count": wrapper["split_count"],
            "rounds": [
                {"round": row["round"]} | row["tree"]
                for row in wrapper["rounds"]
            ],
        })
    return {
        "feature_descriptors": descriptors,
        "rounds": ROUNDS,
        "learning_rate": LEARNING_RATE,
        "trees": rows,
    }


def boosted_query_probability(raw_features, relation_features, grammar_node, model):
    raw_runtime = {
        "columns": model["columns"],
        "base_trees": model["base_trees"],
        "base_calibrations": model["base_calibrations"],
        "base_weights": model["base_weights"],
        "residual_trees": model["raw_residual_trees"],
        "residual_weights": model["residual_weights"][:2],
        "minimum_calibration_support": model["minimum_calibration_support"],
    }
    probability = residual.query_probability(raw_features, grammar_node, raw_runtime)
    value = float(np.log(
        np.clip(probability, 1e-12, 1.0)
        / np.clip(1.0 - probability, 1e-12, 1.0)
    ))
    wrapper = model["relation_trees"].get(grammar_node)
    if wrapper is not None and float(model["residual_weights"][2]) != 0.0:
        correction = 0.0
        for row in wrapper["rounds"]:
            tree = row["tree"]
            leaf = forest.route_row(relation_features, tree)
            correction += float(wrapper["learning_rate"]) * float(
                tree["nodes"][leaf]["leaf_value"]
            )
        value += float(model["residual_weights"][2]) * correction
    return float(composer.sigmoid(np.asarray([value]))[0])


def main() -> None:
    isolated.DEFAULT_OUTPUT = DEFAULT_OUTPUT
    isolated.SCHEMA = SCHEMA
    isolated.SEED = SEED
    isolated.build_relation_trees = build_boosted_relation_trees
    isolated.relation_evidence = boosted_relation_evidence
    isolated.serializable_relation_trees = serializable_boosted_trees
    isolated.query_probability = boosted_query_probability
    isolated.__file__ = __file__

    args = isolated.parse_args()
    isolated.main()
    payload = json.loads(args.output.read_text(encoding="utf-8"))
    payload["schema"] = SCHEMA
    payload["algorithm"]["relation_learner"] = (
        "four sequential Newton relation-law rounds at fixed learning rate 1/2"
    )
    payload["algorithm"]["relation_rounds"] = ROUNDS
    payload["algorithm"]["relation_learning_rate"] = LEARNING_RATE
    payload["provenance"]["code_sha256"] = base.sha256_file(Path(__file__))
    payload["config"]["relation_rounds"] = ROUNDS
    payload["config"]["relation_learning_rate"] = LEARNING_RATE
    payload["verdict"] = (
        "PASS_GLIM4_01_BOOSTED_RELATION_LAWS"
        if all(payload["gates"].values())
        else "HOLD_GLIM4_01_BOOSTED_RELATION_LAWS"
    )
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[BOOSTED-VERDICT] {payload['verdict']}", flush=True)


if __name__ == "__main__":
    main()
