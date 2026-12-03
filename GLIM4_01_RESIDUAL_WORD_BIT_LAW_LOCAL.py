#!/usr/bin/env python3
"""GLIM4-01C5: word/far Boolean laws fitted only to residual legal-bit error."""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BITFLOW_RULE_LEARNING_GATE as g401a
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_LOCAL as composer
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_RESIDUAL_WORD_BIT_LAW_SMALL.json"
MATCHED_C4 = ROOT / "GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_SMALL.json"
SCHEMA = "GLIM4_01_RESIDUAL_WORD_BIT_LAW_V1"
SEED = 40_101_405
BASE_LANES = ("JOINT", "NEAR")
RESIDUAL_LANES = ("WORD", "FAR")
WEIGHT_GRID = composer.WEIGHT_GRID


def calibrate_selected(
    matrix: np.ndarray,
    nodes: np.ndarray,
    targets: np.ndarray,
    columns: dict[str, np.ndarray],
    trees: dict[str, dict[int, dict[str, Any]]],
    lane_names: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    result = {}
    for name in lane_names:
        lane_matrix = (
            matrix if len(columns[name]) == matrix.shape[1] else matrix[:, columns[name]]
        )
        result[name] = forest.calibrate_forest(
            lane_matrix, nodes, targets, trees[name]
        )
    return result


def selected_evidence(
    matrix: np.ndarray,
    nodes: np.ndarray,
    columns: dict[str, np.ndarray],
    trees: dict[str, dict[int, dict[str, Any]]],
    calibrations: dict[str, dict[str, Any]],
    lane_names: tuple[str, ...],
    minimum_support: int,
) -> tuple[np.ndarray, dict[str, float]]:
    values = np.empty((len(nodes), len(lane_names)), dtype=np.float64)
    coverage = {}
    for lane_index, name in enumerate(lane_names):
        lane_matrix = (
            matrix if len(columns[name]) == matrix.shape[1] else matrix[:, columns[name]]
        )
        values[:, lane_index], coverage[name] = composer.lane_evidence(
            lane_matrix, nodes, trees[name], calibrations[name], minimum_support
        )
    return values, coverage


def tune_any_weights(
    targets: np.ndarray,
    base_logits: np.ndarray,
    evidence: np.ndarray,
) -> tuple[np.ndarray, float]:
    best_weights = None
    best_bpc = float("inf")
    for raw_weights in itertools.product(WEIGHT_GRID, repeat=evidence.shape[1]):
        weights = np.asarray(raw_weights, dtype=np.float64)
        score = composer.bpc_from_logits(targets, base_logits + evidence @ weights)
        if (
            score < best_bpc - 1e-12
            or (
                abs(score - best_bpc) <= 1e-12
                and best_weights is not None
                and (float(np.sum(weights)), tuple(weights.tolist()))
                < (float(np.sum(best_weights)), tuple(best_weights.tolist()))
            )
        ):
            best_bpc = score
            best_weights = weights
    if best_weights is None:
        raise RuntimeError("empty residual weight grid")
    return best_weights, best_bpc


def newton_gain(gradient: float, hessian: float, regularization: float) -> float:
    return (gradient * gradient) / (hessian + regularization)


def rank_residual_features(
    matrix: np.ndarray,
    gradients: np.ndarray,
    hessians: np.ndarray,
    indices: np.ndarray,
    limit: int,
    minimum_leaf: int,
    regularization: float,
) -> list[int]:
    parent_g = float(np.sum(gradients[indices]))
    parent_h = float(np.sum(hessians[indices]))
    parent = newton_gain(parent_g, parent_h, regularization)
    scores = []
    for column in range(matrix.shape[1]):
        values = matrix[indices, column]
        left = indices[values == 0]
        right = indices[values == 1]
        if len(left) < minimum_leaf or len(right) < minimum_leaf:
            continue
        gain = (
            newton_gain(
                float(np.sum(gradients[left])), float(np.sum(hessians[left])), regularization
            )
            + newton_gain(
                float(np.sum(gradients[right])), float(np.sum(hessians[right])), regularization
            )
            - parent
        )
        scores.append((gain, column + 1))
    scores.sort(key=lambda row: (-row[0], row[1]))
    return [feature for _, feature in scores[:limit]]


def build_residual_tree(
    matrix: np.ndarray,
    gradients: np.ndarray,
    hessians: np.ndarray,
    root_indices: np.ndarray,
    candidate_features: list[int],
    max_depth: int,
    minimum_leaf: int,
    minimum_gain: float,
    regularization: float,
    maximum_leaf_value: float,
) -> dict[str, Any]:
    nodes: list[dict[str, int | float]] = []

    def grow(indices: np.ndarray, depth: int, used: frozenset[int]) -> int:
        gradient = float(np.sum(gradients[indices]))
        hessian = float(np.sum(hessians[indices]))
        value = float(np.clip(
            gradient / (hessian + regularization), -maximum_leaf_value, maximum_leaf_value
        ))
        node_index = len(nodes)
        nodes.append({
            "split_lag": 0,
            "left": -1,
            "right": -1,
            "examples": len(indices),
            "gradient": gradient,
            "hessian": hessian,
            "leaf_value": value,
        })
        if depth >= max_depth or len(indices) < 2 * minimum_leaf:
            return node_index
        parent = newton_gain(gradient, hessian, regularization)
        best = None
        for feature in candidate_features:
            if feature in used:
                continue
            values = matrix[indices, feature - 1]
            left = indices[values == 0]
            right = indices[values == 1]
            if len(left) < minimum_leaf or len(right) < minimum_leaf:
                continue
            gain = (
                newton_gain(
                    float(np.sum(gradients[left])),
                    float(np.sum(hessians[left])), regularization,
                )
                + newton_gain(
                    float(np.sum(gradients[right])),
                    float(np.sum(hessians[right])), regularization,
                )
                - parent
            )
            if best is None or gain > best[0] or (gain == best[0] and feature < best[1]):
                best = (gain, feature, left, right)
        if best is None or best[0] < minimum_gain:
            return node_index
        _, feature, left_indices, right_indices = best
        next_used = used | {feature}
        left_node = grow(left_indices, depth + 1, next_used)
        right_node = grow(right_indices, depth + 1, next_used)
        nodes[node_index]["split_lag"] = feature
        nodes[node_index]["left"] = left_node
        nodes[node_index]["right"] = right_node
        nodes[node_index]["leaf_value"] = 0.0
        return node_index

    grow(root_indices, 0, frozenset())
    return {
        "nodes": nodes,
        "split_count": sum(int(node["split_lag"]) > 0 for node in nodes),
        "leaf_count": sum(int(node["split_lag"]) == 0 for node in nodes),
        "candidate_features": candidate_features,
    }


def build_residual_lane_trees(
    matrix: np.ndarray,
    gradients: np.ndarray,
    hessians: np.ndarray,
    grammar_nodes: np.ndarray,
    columns: np.ndarray,
    args: argparse.Namespace,
) -> dict[int, dict[str, Any]]:
    lane_matrix = matrix[:, columns]
    trees = {}
    for raw_node in np.unique(grammar_nodes).tolist():
        grammar_node = int(raw_node)
        indices = np.flatnonzero(grammar_nodes == grammar_node)
        if len(indices) < args.minimum_node_examples:
            continue
        candidates = rank_residual_features(
            lane_matrix, gradients, hessians, indices,
            min(args.candidate_features, lane_matrix.shape[1]),
            args.minimum_leaf, args.residual_regularization,
        )
        if not candidates:
            continue
        tree = build_residual_tree(
            lane_matrix, gradients, hessians, indices, candidates,
            args.max_depth, args.minimum_leaf, args.residual_minimum_gain,
            args.residual_regularization, args.maximum_leaf_value,
        )
        if tree["split_count"]:
            trees[grammar_node] = tree
    return trees


def residual_evidence(
    matrix: np.ndarray,
    grammar_nodes: np.ndarray,
    columns: dict[str, np.ndarray],
    trees: dict[str, dict[int, dict[str, Any]]],
) -> tuple[np.ndarray, dict[str, float]]:
    values = np.zeros((len(grammar_nodes), len(RESIDUAL_LANES)), dtype=np.float64)
    coverage = {}
    for lane_index, name in enumerate(RESIDUAL_LANES):
        lane_matrix = matrix[:, columns[name]]
        used = 0
        for index, raw_node in enumerate(grammar_nodes.tolist()):
            tree = trees[name].get(int(raw_node))
            if tree is None:
                continue
            leaf = forest.route_row(lane_matrix[index], tree)
            values[index, lane_index] = float(tree["nodes"][leaf]["leaf_value"])
            used += 1
        coverage[name] = used / max(len(grammar_nodes), 1)
    return values, coverage


def base_model_logits(
    matrix: np.ndarray,
    grammar_nodes: np.ndarray,
    columns: dict[str, np.ndarray],
    trees: dict[str, dict[int, dict[str, Any]]],
    calibrations: dict[str, dict[str, Any]],
    weights: np.ndarray,
    minimum_support: int,
) -> tuple[np.ndarray, dict[str, float]]:
    node_logits = composer.base_logits(grammar_nodes, calibrations["JOINT"])
    evidence, coverage = selected_evidence(
        matrix, grammar_nodes, columns, trees, calibrations,
        BASE_LANES, minimum_support,
    )
    return node_logits + evidence @ weights, coverage


def causal_residual_audit(
    matrix: np.ndarray,
    grammar_nodes: np.ndarray,
    targets: np.ndarray,
    columns: dict[str, np.ndarray],
    base_trees: dict[str, dict[int, dict[str, Any]]],
    base_calibrations: dict[str, dict[str, Any]],
    base_weights: np.ndarray,
    residual_trees: dict[str, dict[int, dict[str, Any]]],
    residual_weights: np.ndarray,
    minimum_support: int,
    descriptors: list[dict[str, int | str]],
    arm_seed: int,
) -> dict[str, Any]:
    base_logits, base_coverage = base_model_logits(
        matrix, grammar_nodes, columns, base_trees,
        base_calibrations, base_weights, minimum_support,
    )
    residual, residual_coverage = residual_evidence(
        matrix, grammar_nodes, columns, residual_trees
    )
    clean_logits = base_logits + residual @ residual_weights
    clean_loss = composer.loss_vector(targets, clean_logits)
    removed_loss = composer.loss_vector(targets, base_logits)

    permutation = causal.node_conditional_permutation(grammar_nodes, arm_seed)
    far_columns = np.asarray(
        [index for index, row in enumerate(descriptors) if int(row["char_back"]) >= 4],
        dtype=np.int64,
    )
    shuffled = matrix.copy()
    shuffled[:, far_columns] = matrix[permutation][:, far_columns]
    shuffled_base, shuffled_base_coverage = base_model_logits(
        shuffled, grammar_nodes, columns, base_trees,
        base_calibrations, base_weights, minimum_support,
    )
    shuffled_residual, shuffled_residual_coverage = residual_evidence(
        shuffled, grammar_nodes, columns, residual_trees
    )
    del shuffled
    shuffled_loss = composer.loss_vector(
        targets, shuffled_base + shuffled_residual @ residual_weights
    )
    return {
        "clean_choice_bit_bpc": float(np.mean(clean_loss)),
        "base_lane_coverage": base_coverage,
        "residual_lane_coverage": residual_coverage,
        "remove_residual_word_far": causal.block_ci(removed_loss - clean_loss) | {
            "ablated_bpc": float(np.mean(removed_loss)),
        },
        "shuffle_all_char_back_ge_4": causal.block_ci(shuffled_loss - clean_loss) | {
            "ablated_bpc": float(np.mean(shuffled_loss)),
            "base_lane_coverage": shuffled_base_coverage,
            "residual_lane_coverage": shuffled_residual_coverage,
        },
    }


def serializable_base_calibration(calibration: dict[str, Any]) -> dict[str, Any]:
    return composer.serializable_calibration(calibration)


def serializable_model(
    columns: dict[str, np.ndarray],
    base_trees: dict[str, dict[int, dict[str, Any]]],
    base_calibrations: dict[str, dict[str, Any]],
    base_weights: np.ndarray,
    residual_trees: dict[str, dict[int, dict[str, Any]]],
    residual_weights: np.ndarray,
    descriptors: list[dict[str, int | str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "history_width": args.history_width,
        "max_back": args.max_back,
        "slot_bits": args.slot_bits,
        "feature_descriptors": descriptors,
        "base_weights": {
            name: float(base_weights[index]) for index, name in enumerate(BASE_LANES)
        },
        "residual_weights": {
            name: float(residual_weights[index])
            for index, name in enumerate(RESIDUAL_LANES)
        },
        "base_lanes": {
            name: {
                "columns": columns[name].tolist(),
                "trees": [
                    {"grammar_node": node} | tree
                    for node, tree in sorted(base_trees[name].items())
                ],
                "calibration": serializable_base_calibration(base_calibrations[name]),
            }
            for name in BASE_LANES
        },
        "residual_lanes": {
            name: {
                "columns": columns[name].tolist(),
                "trees": [
                    {"grammar_node": node} | tree
                    for node, tree in sorted(residual_trees[name].items())
                ],
            }
            for name in RESIDUAL_LANES
        },
    }


def fit_arm(
    name: str,
    train_ids: np.ndarray,
    calibration_ids: np.ndarray,
    test_ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    descriptors: list[dict[str, int | str]],
    columns: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    print(f"[GLIM4-01C5-{name}] encode and align", flush=True)
    train_bits, train_choice, train_nodes, train_anchors = base.encode_stream(
        train_ids, codes, lengths, grammar
    )
    cal_bits, cal_choice, cal_nodes, cal_anchors = base.encode_stream(
        calibration_ids, codes, lengths, grammar
    )
    test_bits, test_choice, test_nodes, test_anchors = base.encode_stream(
        test_ids, codes, lengths, grammar
    )
    train_pos = base.sample_positions(
        train_choice, train_anchors, args.history_width, args.train_examples
    )
    cal_pos = base.sample_positions(
        cal_choice, cal_anchors, args.history_width, args.calibration_examples
    )
    test_pos = base.sample_positions(
        test_choice, test_anchors, args.history_width, args.test_examples
    )
    train_x = aligned.aligned_history_matrix(
        train_ids, codes, lengths, train_anchors, train_pos,
        args.history_width, args.max_back, args.slot_bits,
    )
    cal_x = aligned.aligned_history_matrix(
        calibration_ids, codes, lengths, cal_anchors, cal_pos,
        args.history_width, args.max_back, args.slot_bits,
    )
    test_x = aligned.aligned_history_matrix(
        test_ids, codes, lengths, test_anchors, test_pos,
        args.history_width, args.max_back, args.slot_bits,
    )
    train_y, cal_y, test_y = train_bits[train_pos], cal_bits[cal_pos], test_bits[test_pos]
    train_node_values = train_nodes[train_pos]
    cal_node_values = cal_nodes[cal_pos]
    test_node_values = test_nodes[test_pos]

    structure_split = max(1, min(
        len(train_y) - 1, int(len(train_y) * args.base_structure_fraction)
    ))
    cal_a = max(1, int(len(cal_y) * args.calibration_a_fraction))
    cal_b = max(cal_a + 1, int(len(cal_y) * args.calibration_b_fraction))
    cal_b = min(cal_b, len(cal_y) - 1)

    print(f"[GLIM4-01C5-{name}] learn base then residual laws", flush=True)
    base_trees = {
        lane: composer.build_lane_trees(
            train_x[:structure_split], train_y[:structure_split],
            train_node_values[:structure_split], columns[lane], args,
        )
        for lane in BASE_LANES
    }
    provisional = calibrate_selected(
        cal_x[:cal_a], cal_node_values[:cal_a], cal_y[:cal_a],
        columns, base_trees, BASE_LANES,
    )
    tune_base_evidence, _ = selected_evidence(
        cal_x[cal_a:cal_b], cal_node_values[cal_a:cal_b],
        columns, base_trees, provisional, BASE_LANES,
        args.minimum_calibration_support,
    )
    tune_base_logits = composer.base_logits(
        cal_node_values[cal_a:cal_b], provisional["JOINT"]
    )
    base_weights, base_tune_bpc = tune_any_weights(
        cal_y[cal_a:cal_b], tune_base_logits, tune_base_evidence
    )
    base_calibrations = calibrate_selected(
        cal_x[:cal_b], cal_node_values[:cal_b], cal_y[:cal_b],
        columns, base_trees, BASE_LANES,
    )

    residual_base_logits, _ = base_model_logits(
        train_x[structure_split:], train_node_values[structure_split:],
        columns, base_trees, base_calibrations, base_weights,
        args.minimum_calibration_support,
    )
    residual_probability = composer.sigmoid(residual_base_logits)
    gradients = train_y[structure_split:].astype(np.float64) - residual_probability
    hessians = np.maximum(
        residual_probability * (1.0 - residual_probability), 1e-4
    )
    residual_trees = {
        lane: build_residual_lane_trees(
            train_x[structure_split:], gradients, hessians,
            train_node_values[structure_split:], columns[lane], args,
        )
        for lane in RESIDUAL_LANES
    }
    residual_cal_evidence, residual_cal_coverage = residual_evidence(
        cal_x[cal_b:], cal_node_values[cal_b:], columns, residual_trees
    )
    residual_cal_base, _ = base_model_logits(
        cal_x[cal_b:], cal_node_values[cal_b:], columns,
        base_trees, base_calibrations, base_weights,
        args.minimum_calibration_support,
    )
    residual_weights, residual_tune_bpc = tune_any_weights(
        cal_y[cal_b:], residual_cal_base, residual_cal_evidence
    )

    test_base_logits, base_test_coverage = base_model_logits(
        test_x, test_node_values, columns, base_trees,
        base_calibrations, base_weights, args.minimum_calibration_support,
    )
    test_residual, residual_test_coverage = residual_evidence(
        test_x, test_node_values, columns, residual_trees
    )
    learned_logits = test_base_logits + test_residual @ residual_weights
    learned_probability = composer.sigmoid(learned_logits)
    learned_bpc = g401a.bpc(test_y, learned_probability)
    node_logits = composer.base_logits(test_node_values, base_calibrations["JOINT"])
    node_bpc = g401a.bpc(test_y, composer.sigmoid(node_logits))
    choice_bits_per_character = float(test_choice.sum() / len(test_ids))
    audit = causal_residual_audit(
        test_x, test_node_values, test_y, columns,
        base_trees, base_calibrations, base_weights,
        residual_trees, residual_weights,
        args.minimum_calibration_support, descriptors,
        SEED + (0 if name == "TRUE" else 1),
    )
    metrics = {
        "arm": name,
        "choice_bits_per_character": choice_bits_per_character,
        "train_examples": len(train_y),
        "base_structure_examples": structure_split,
        "residual_structure_examples": len(train_y) - structure_split,
        "calibration_examples": len(cal_y),
        "calibration_a_end": cal_a,
        "calibration_b_end": cal_b,
        "test_examples": len(test_y),
        "selected_base_weights": {
            lane: float(base_weights[index]) for index, lane in enumerate(BASE_LANES)
        },
        "selected_residual_weights": {
            lane: float(residual_weights[index])
            for index, lane in enumerate(RESIDUAL_LANES)
        },
        "base_tune_choice_bit_bpc": base_tune_bpc,
        "residual_tune_choice_bit_bpc": residual_tune_bpc,
        "residual_calibration_coverage": residual_cal_coverage,
        "base_test_coverage": base_test_coverage,
        "residual_test_coverage": residual_test_coverage,
        "base_split_counts": {
            lane: sum(tree["split_count"] for tree in base_trees[lane].values())
            for lane in BASE_LANES
        },
        "residual_split_counts": {
            lane: sum(tree["split_count"] for tree in residual_trees[lane].values())
            for lane in RESIDUAL_LANES
        },
        "learned_choice_bit_bpc": learned_bpc,
        "grammar_node_choice_bit_bpc": node_bpc,
        "context_choice_bit_bpc_gain": node_bpc - learned_bpc,
        "estimated_character_bpc": learned_bpc * choice_bits_per_character,
        "estimated_grammar_node_character_bpc": node_bpc * choice_bits_per_character,
        "accuracy": float(np.mean((learned_probability >= 0.5) == test_y)),
        "causal_residual": audit,
        "model": serializable_model(
            columns, base_trees, base_calibrations, base_weights,
            residual_trees, residual_weights, descriptors, args,
        ),
    }
    runtime = {
        "history_width": args.history_width,
        "max_back": args.max_back,
        "slot_bits": args.slot_bits,
        "columns": columns,
        "base_trees": base_trees,
        "base_calibrations": base_calibrations,
        "base_weights": base_weights,
        "residual_trees": residual_trees,
        "residual_weights": residual_weights,
        "minimum_calibration_support": args.minimum_calibration_support,
    }
    return metrics, runtime


def query_probability(
    features: np.ndarray, grammar_node: int, model: dict[str, Any],
) -> float:
    calibration = model["base_calibrations"]["JOINT"]
    node_counts = calibration["node"].get(grammar_node, calibration["global"])
    value = composer.counts_logit(node_counts)
    for lane_index, name in enumerate(BASE_LANES):
        weight = float(model["base_weights"][lane_index])
        if weight == 0.0:
            continue
        lane_calibration = model["base_calibrations"][name]
        lane_node_counts = lane_calibration["node"].get(
            grammar_node, lane_calibration["global"]
        )
        tree = model["base_trees"][name].get(grammar_node)
        if tree is None:
            continue
        leaf = forest.route_row(features[model["columns"][name]], tree)
        counts = lane_calibration["leaf"].get((grammar_node, leaf))
        if counts is None or sum(counts) < model["minimum_calibration_support"]:
            continue
        value += weight * (
            composer.counts_logit(counts) - composer.counts_logit(lane_node_counts)
        )
    for lane_index, name in enumerate(RESIDUAL_LANES):
        weight = float(model["residual_weights"][lane_index])
        if weight == 0.0:
            continue
        tree = model["residual_trees"][name].get(grammar_node)
        if tree is None:
            continue
        leaf = forest.route_row(features[model["columns"][name]], tree)
        value += weight * float(tree["nodes"][leaf]["leaf_value"])
    return float(composer.sigmoid(np.asarray([value]))[0])


def generate(
    prompt: str,
    characters: int,
    chars: list[str],
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    model: dict[str, Any],
) -> dict[str, Any]:
    previous = aligned.prompt_codewords(prompt, chars, codes, lengths)
    output: list[str] = []
    node = 0
    current_code = 0
    current_length = 0
    emitted_bits = 0
    features = aligned.feature_vector_from_codewords(
        previous, model["history_width"], model["max_back"], model["slot_bits"]
    )
    rng = np.random.default_rng(SEED + 77)
    while len(output) < characters and emitted_bits < characters * 64:
        child0, child1 = grammar.child0[node], grammar.child1[node]
        if child0 < 0 and child1 < 0:
            legal_index = grammar.terminal[node]
            if legal_index < 0:
                raise RuntimeError("grammar reached dead nonterminal")
            output.append(grammar.character(legal_index))
            previous.append((current_code, current_length))
            node = 0
            current_code = 0
            current_length = 0
            features = aligned.feature_vector_from_codewords(
                previous, model["history_width"], model["max_back"], model["slot_bits"]
            )
            continue
        if child0 < 0:
            bit = 1
        elif child1 < 0:
            bit = 0
        else:
            bit = int(rng.random() < query_probability(features, node, model))
        node = grammar.child1[node] if bit else grammar.child0[node]
        if node < 0:
            raise RuntimeError("generator left legal grammar")
        current_code = (current_code << 1) | bit
        current_length += 1
        emitted_bits += 1
    continuation = "".join(output)
    special_count = sum(not g712.is_hangul(character) for character in output)
    return {
        "prompt": prompt,
        "continuation": continuation,
        "characters": len(output),
        "emitted_bits": emitted_bits,
        "legal_complete": len(output) == characters,
        "special_fraction": special_count / max(len(output), 1),
        "unique_character_fraction": len(set(output)) / max(len(output), 1),
        "mode": "seeded sampling from base plus residual boundary-aligned bit laws",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--calibration-chars", type=int, default=25_000)
    parser.add_argument("--test-chars", type=int, default=25_000)
    parser.add_argument("--history-width", type=int, default=256)
    parser.add_argument("--max-back", type=int, default=8)
    parser.add_argument("--slot-bits", type=int, default=49)
    parser.add_argument("--train-examples", type=int, default=120_000)
    parser.add_argument("--calibration-examples", type=int, default=40_000)
    parser.add_argument("--test-examples", type=int, default=60_000)
    parser.add_argument("--candidate-features", type=int, default=64)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--minimum-node-examples", type=int, default=256)
    parser.add_argument("--minimum-leaf", type=int, default=64)
    parser.add_argument("--minimum-gain", type=float, default=1.0)
    parser.add_argument("--minimum-calibration-support", type=int, default=16)
    parser.add_argument("--base-structure-fraction", type=float, default=0.75)
    parser.add_argument("--calibration-a-fraction", type=float, default=0.50)
    parser.add_argument("--calibration-b-fraction", type=float, default=0.75)
    parser.add_argument("--residual-minimum-gain", type=float, default=0.10)
    parser.add_argument("--residual-regularization", type=float, default=4.0)
    parser.add_argument("--maximum-leaf-value", type=float, default=4.0)
    parser.add_argument("--word-audit-chars", type=int, default=1_000_000)
    parser.add_argument("--word-types", type=int, default=5_000)
    parser.add_argument("--generation-characters", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if args.slot_bits < 49 or args.max_back < 8:
        raise ValueError("registered residual law requires 8 complete aligned slots")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[: args.word_audit_chars], minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED, True
    )
    specials = [character for character in chars if not g712.is_hangul(character)]
    grammar = base.LegalGrammar(specials)
    train_ids = all_train[: args.train_chars]
    calibration_ids = all_train[
        args.train_chars : args.train_chars + args.calibration_chars
    ]
    test_ids = all_val[: args.test_chars]
    words = base.extract_words(all_train[: args.word_audit_chars], chars)
    descriptors = aligned.feature_descriptors(args.max_back, args.slot_bits)
    columns = composer.lane_columns(descriptors)

    arms = {}
    runtime_models = {}
    word_audits = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
    ):
        word_audits[name] = base.word_state_audit(
            words, codes, lengths, args.history_width, args.word_types
        )
        arms[name], runtime_models[name] = fit_arm(
            name, train_ids, calibration_ids, test_ids,
            codes, lengths, grammar, descriptors, columns, args,
        )
    generation = generate(
        "나는 ", args.generation_characters, chars,
        true_codes, true_lengths, grammar, runtime_models["TRUE"],
    )
    matched_c4_bpc = None
    if MATCHED_C4.exists() and args.train_chars == 100_000:
        matched = json.loads(MATCHED_C4.read_text(encoding="utf-8"))
        matched_c4_bpc = float(matched["arms"]["TRUE"]["estimated_character_bpc"])
    true_weights = arms["TRUE"]["selected_residual_weights"]
    removal = arms["TRUE"]["causal_residual"]["remove_residual_word_far"]
    shuffled = arms["TRUE"]["causal_residual"]["shuffle_all_char_back_ge_4"]
    gates = {
        "true_exact_word_collision_zero": word_audits["TRUE"]["exact_signature_collisions"] == 0,
        "true_model_word_collision_zero": word_audits["TRUE"]["model_state_collisions"] == 0,
        "true_beats_grammar_node_prior": arms["TRUE"]["context_choice_bit_bpc_gain"] > 0.0,
        "true_beats_shuffle_character_bpc": (
            arms["TRUE"]["estimated_character_bpc"]
            < arms["SHUFFLE"]["estimated_character_bpc"]
        ),
        "residual_word_or_far_selected": true_weights["WORD"] > 0.0 or true_weights["FAR"] > 0.0,
        "residual_removal_hurts": removal["delta_bpc"] > 0.0,
        "residual_removal_ci_positive": removal["ci95_low"] > 0.0,
        "all_char_back_ge_4_shuffle_hurts": shuffled["delta_bpc"] > 0.0,
        "all_char_back_ge_4_shuffle_ci_positive": shuffled["ci95_low"] > 0.0,
        "legal_generation": generation["legal_complete"],
        "generation_special_fraction_le_0_30": generation["special_fraction"] <= 0.30,
        "generation_unique_fraction_gt_0_10": generation["unique_character_fraction"] > 0.10,
        "prefix_free_legal_grammar": bool(grammar.audit["prefix_free"]),
    }
    if matched_c4_bpc is not None:
        gates["beats_matched_c4"] = (
            arms["TRUE"]["estimated_character_bpc"] < matched_c4_bpc
        )
    verdict = (
        "PASS_GLIM4_01C5_RESIDUAL_WORD_BIT_LAW"
        if all(gates.values())
        else "HOLD_GLIM4_01C5_RESIDUAL_WORD_BIT_LAW"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "algorithm": {
            "state": "same last-256 raw GLIM bits with grammar boundaries",
            "base": "JOINT+NEAR count-calibrated Boolean laws",
            "residual": "WORD+FAR Newton residual Boolean laws",
            "split_contract": "base structure train 75%; residual structure disjoint train 25%",
            "forbidden_shortcut": "no token/context ID state, embedding, future sketch, or successor ledger",
        },
        "provenance": {
            "code_sha256": base.sha256_file(Path(__file__)),
            "cache_sha256": base.sha256_file(args.cache),
            "matched_c4": str(MATCHED_C4),
            "matched_c4_sha256": base.sha256_file(MATCHED_C4) if MATCHED_C4.exists() else None,
            "train_ids_sha256": base.array_sha256(train_ids),
            "calibration_ids_sha256": base.array_sha256(calibration_ids),
            "test_ids_sha256": base.array_sha256(test_ids),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "legal_grammar_audit": grammar.audit,
        },
        "word_state_audits": word_audits,
        "arms": arms,
        "matched_c4_true_character_bpc": matched_c4_bpc,
        "true_minus_shuffle_character_bpc": (
            arms["SHUFFLE"]["estimated_character_bpc"]
            - arms["TRUE"]["estimated_character_bpc"]
        ),
        "generation": generation,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, row in arms.items():
        removal_row = row["causal_residual"]["remove_residual_word_far"]
        print(
            f"[{name}] char_bpc={row['estimated_character_bpc']:.6f} "
            f"base={row['selected_base_weights']} "
            f"residual={row['selected_residual_weights']} "
            f"remove={removal_row['delta_bpc']:+.6f} "
            f"CI=[{removal_row['ci95_low']:+.6f},{removal_row['ci95_high']:+.6f}]",
            flush=True,
        )
    print(f"[GEN] {generation['continuation']!r}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
