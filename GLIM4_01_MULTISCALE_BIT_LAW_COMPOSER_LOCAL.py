#!/usr/bin/env python3
"""GLIM4-01C4: independent multiscale raw-bit laws composed at legal-bit logits."""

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
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_SMALL.json"
MATCHED_C3 = ROOT / "GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_SMALL.json"
SCHEMA = "GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_V1"
SEED = 40_101_404
LANE_NAMES = ("JOINT", "NEAR", "WORD", "FAR")
WEIGHT_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)


def lane_columns(
    descriptors: list[dict[str, int | str]],
) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for name in LANE_NAMES:
        columns = []
        for index, row in enumerate(descriptors):
            back = int(row["char_back"])
            keep = (
                name == "JOINT"
                or (name == "NEAR" and back <= 3)
                or (name == "WORD" and 4 <= back <= 5)
                or (name == "FAR" and back >= 6)
            )
            if keep:
                columns.append(index)
        result[name] = np.asarray(columns, dtype=np.int64)
    return result


def counts_logit(counts: list[int]) -> float:
    return float(np.log((counts[1] + 1.0) / (counts[0] + 1.0)))


def sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -30.0, 30.0)))


def build_lane_trees(
    matrix: np.ndarray,
    targets: np.ndarray,
    grammar_nodes: np.ndarray,
    columns: np.ndarray,
    args: argparse.Namespace,
) -> dict[int, dict[str, Any]]:
    lane_matrix = matrix if len(columns) == matrix.shape[1] else matrix[:, columns]
    trees: dict[int, dict[str, Any]] = {}
    for raw_node in np.unique(grammar_nodes).tolist():
        grammar_node = int(raw_node)
        indices = np.flatnonzero(grammar_nodes == grammar_node)
        if len(indices) < args.minimum_node_examples:
            continue
        candidates = forest.ranked_lags(
            lane_matrix, targets, indices,
            min(args.candidate_features, lane_matrix.shape[1]),
        )
        tree = forest.build_tree(
            lane_matrix, targets, indices, candidates, args.max_depth,
            args.minimum_leaf, args.minimum_gain,
        )
        if tree["split_count"]:
            trees[grammar_node] = tree
    return trees


def calibrate_lanes(
    matrix: np.ndarray,
    grammar_nodes: np.ndarray,
    targets: np.ndarray,
    columns: dict[str, np.ndarray],
    trees: dict[str, dict[int, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for name in LANE_NAMES:
        lane_matrix = (
            matrix if len(columns[name]) == matrix.shape[1] else matrix[:, columns[name]]
        )
        result[name] = forest.calibrate_forest(
            lane_matrix, grammar_nodes, targets, trees[name]
        )
    return result


def base_logits(
    grammar_nodes: np.ndarray, calibration: dict[str, Any],
) -> np.ndarray:
    values = []
    for raw_node in grammar_nodes.tolist():
        counts = calibration["node"].get(int(raw_node), calibration["global"])
        values.append(counts_logit(counts))
    return np.asarray(values, dtype=np.float64)


def lane_evidence(
    matrix: np.ndarray,
    grammar_nodes: np.ndarray,
    trees: dict[int, dict[str, Any]],
    calibration: dict[str, Any],
    minimum_support: int,
) -> tuple[np.ndarray, float]:
    evidence = np.zeros(len(grammar_nodes), dtype=np.float64)
    used = 0
    for index, raw_node in enumerate(grammar_nodes.tolist()):
        grammar_node = int(raw_node)
        node_counts = calibration["node"].get(grammar_node, calibration["global"])
        tree = trees.get(grammar_node)
        if tree is None:
            continue
        leaf = forest.route_row(matrix[index], tree)
        counts = calibration["leaf"].get((grammar_node, leaf))
        if counts is None or sum(counts) < minimum_support:
            continue
        evidence[index] = counts_logit(counts) - counts_logit(node_counts)
        used += 1
    return evidence, used / max(len(grammar_nodes), 1)


def evidence_matrix(
    matrix: np.ndarray,
    grammar_nodes: np.ndarray,
    columns: dict[str, np.ndarray],
    trees: dict[str, dict[int, dict[str, Any]]],
    calibrations: dict[str, dict[str, Any]],
    minimum_support: int,
) -> tuple[np.ndarray, dict[str, float]]:
    values = np.empty((len(grammar_nodes), len(LANE_NAMES)), dtype=np.float64)
    coverage: dict[str, float] = {}
    for lane_index, name in enumerate(LANE_NAMES):
        lane_matrix = (
            matrix if len(columns[name]) == matrix.shape[1] else matrix[:, columns[name]]
        )
        values[:, lane_index], coverage[name] = lane_evidence(
            lane_matrix, grammar_nodes, trees[name], calibrations[name], minimum_support
        )
    return values, coverage


def bpc_from_logits(
    targets: np.ndarray, logits: np.ndarray,
) -> float:
    return g401a.bpc(targets, sigmoid(logits))


def tune_weights(
    targets: np.ndarray,
    node_logits: np.ndarray,
    evidence: np.ndarray,
) -> tuple[np.ndarray, float]:
    best_weights: np.ndarray | None = None
    best_bpc = float("inf")
    for raw_weights in itertools.product(WEIGHT_GRID, repeat=len(LANE_NAMES)):
        if not any(raw_weights):
            continue
        weights = np.asarray(raw_weights, dtype=np.float64)
        score = bpc_from_logits(targets, node_logits + evidence @ weights)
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
        raise RuntimeError("weight grid produced no candidate")
    return best_weights, best_bpc


def loss_vector(targets: np.ndarray, logits: np.ndarray) -> np.ndarray:
    probability = sigmoid(logits)
    selected = np.where(targets == 1, probability, 1.0 - probability)
    return -np.log2(np.clip(selected, 1e-12, 1.0))


def causal_composition_audit(
    matrix: np.ndarray,
    grammar_nodes: np.ndarray,
    targets: np.ndarray,
    columns: dict[str, np.ndarray],
    trees: dict[str, dict[int, dict[str, Any]]],
    calibrations: dict[str, dict[str, Any]],
    weights: np.ndarray,
    minimum_support: int,
    descriptors: list[dict[str, int | str]],
    arm_seed: int,
) -> dict[str, Any]:
    node_logits = base_logits(grammar_nodes, calibrations["JOINT"])
    clean_evidence, clean_coverage = evidence_matrix(
        matrix, grammar_nodes, columns, trees, calibrations, minimum_support
    )
    clean_logits = node_logits + clean_evidence @ weights
    clean_loss = loss_vector(targets, clean_logits)

    removed_weights = weights.copy()
    removed_weights[LANE_NAMES.index("WORD")] = 0.0
    removed_weights[LANE_NAMES.index("FAR")] = 0.0
    removed_loss = loss_vector(targets, node_logits + clean_evidence @ removed_weights)

    permutation = causal.node_conditional_permutation(grammar_nodes, arm_seed)
    far_columns = np.asarray(
        [index for index, row in enumerate(descriptors) if int(row["char_back"]) >= 4],
        dtype=np.int64,
    )
    shuffled = matrix.copy()
    shuffled[:, far_columns] = matrix[permutation][:, far_columns]
    shuffled_evidence, shuffled_coverage = evidence_matrix(
        shuffled, grammar_nodes, columns, trees, calibrations, minimum_support
    )
    del shuffled
    shuffled_loss = loss_vector(targets, node_logits + shuffled_evidence @ weights)
    return {
        "clean_choice_bit_bpc": float(np.mean(clean_loss)),
        "lane_coverage": clean_coverage,
        "remove_explicit_word_far_evidence": causal.block_ci(removed_loss - clean_loss) | {
            "ablated_bpc": float(np.mean(removed_loss)),
        },
        "shuffle_all_char_back_ge_4": causal.block_ci(shuffled_loss - clean_loss) | {
            "ablated_bpc": float(np.mean(shuffled_loss)),
            "lane_coverage": shuffled_coverage,
        },
    }


def serializable_calibration(calibration: dict[str, Any]) -> dict[str, Any]:
    return {
        "node_counts": [
            {"grammar_node": node, "zero": counts[0], "one": counts[1]}
            for node, counts in sorted(calibration["node"].items())
        ],
        "leaf_counts": [
            {
                "grammar_node": key[0], "leaf": key[1],
                "zero": counts[0], "one": counts[1],
            }
            for key, counts in sorted(calibration["leaf"].items())
        ],
        "global_counts": calibration["global"],
    }


def serializable_model(
    columns: dict[str, np.ndarray],
    trees: dict[str, dict[int, dict[str, Any]]],
    calibrations: dict[str, dict[str, Any]],
    weights: np.ndarray,
    descriptors: list[dict[str, int | str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    lanes = {}
    for name in LANE_NAMES:
        lanes[name] = {
            "columns": columns[name].tolist(),
            "trees": [
                {"grammar_node": node} | tree
                for node, tree in sorted(trees[name].items())
            ],
            "calibration": serializable_calibration(calibrations[name]),
        }
    return {
        "history_width": args.history_width,
        "max_back": args.max_back,
        "slot_bits": args.slot_bits,
        "feature_descriptors": descriptors,
        "lane_weights": {
            name: float(weights[index]) for index, name in enumerate(LANE_NAMES)
        },
        "lanes": lanes,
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
    print(f"[GLIM4-01C4-{name}] encode and align", flush=True)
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

    print(f"[GLIM4-01C4-{name}] learn independent laws", flush=True)
    trees = {
        lane: build_lane_trees(
            train_x, train_y, train_node_values, columns[lane], args
        )
        for lane in LANE_NAMES
    }
    split = max(1, min(len(cal_y) - 1, int(len(cal_y) * args.calibration_fit_fraction)))
    provisional = calibrate_lanes(
        cal_x[:split], cal_node_values[:split], cal_y[:split], columns, trees
    )
    tune_evidence, tune_coverage = evidence_matrix(
        cal_x[split:], cal_node_values[split:], columns, trees,
        provisional, args.minimum_calibration_support,
    )
    tune_node_logits = base_logits(cal_node_values[split:], provisional["JOINT"])
    weights, tune_bpc = tune_weights(cal_y[split:], tune_node_logits, tune_evidence)

    calibrations = calibrate_lanes(cal_x, cal_node_values, cal_y, columns, trees)
    test_evidence, test_coverage = evidence_matrix(
        test_x, test_node_values, columns, trees,
        calibrations, args.minimum_calibration_support,
    )
    node_logits = base_logits(test_node_values, calibrations["JOINT"])
    learned_logits = node_logits + test_evidence @ weights
    learned_probability = sigmoid(learned_logits)
    learned_bpc = g401a.bpc(test_y, learned_probability)
    node_bpc = g401a.bpc(test_y, sigmoid(node_logits))
    choice_bits_per_character = float(test_choice.sum() / len(test_ids))
    audit = causal_composition_audit(
        test_x, test_node_values, test_y, columns, trees, calibrations,
        weights, args.minimum_calibration_support, descriptors,
        SEED + (0 if name == "TRUE" else 1),
    )
    lane_splits = {
        lane: sum(tree["split_count"] for tree in trees[lane].values())
        for lane in LANE_NAMES
    }
    metrics = {
        "arm": name,
        "choice_bits_per_character": choice_bits_per_character,
        "train_examples": len(train_y),
        "calibration_examples": len(cal_y),
        "test_examples": len(test_y),
        "calibration_fit_examples": split,
        "calibration_tune_examples": len(cal_y) - split,
        "selected_lane_weights": {
            lane: float(weights[index]) for index, lane in enumerate(LANE_NAMES)
        },
        "tune_choice_bit_bpc": tune_bpc,
        "tune_lane_coverage": tune_coverage,
        "test_lane_coverage": test_coverage,
        "lane_split_counts": lane_splits,
        "learned_choice_bit_bpc": learned_bpc,
        "grammar_node_choice_bit_bpc": node_bpc,
        "context_choice_bit_bpc_gain": node_bpc - learned_bpc,
        "estimated_character_bpc": learned_bpc * choice_bits_per_character,
        "estimated_grammar_node_character_bpc": node_bpc * choice_bits_per_character,
        "accuracy": float(np.mean((learned_probability >= 0.5) == test_y)),
        "causal_composition": audit,
        "model": serializable_model(
            columns, trees, calibrations, weights, descriptors, args
        ),
    }
    runtime = {
        "history_width": args.history_width,
        "max_back": args.max_back,
        "slot_bits": args.slot_bits,
        "columns": columns,
        "trees": trees,
        "calibrations": calibrations,
        "weights": weights,
        "minimum_calibration_support": args.minimum_calibration_support,
    }
    return metrics, runtime


def query_probability(
    features: np.ndarray, grammar_node: int, model: dict[str, Any],
) -> float:
    base_counts = model["calibrations"]["JOINT"]["node"].get(
        grammar_node, model["calibrations"]["JOINT"]["global"]
    )
    value = counts_logit(base_counts)
    for lane_index, name in enumerate(LANE_NAMES):
        weight = float(model["weights"][lane_index])
        if weight == 0.0:
            continue
        calibration = model["calibrations"][name]
        node_counts = calibration["node"].get(grammar_node, calibration["global"])
        tree = model["trees"][name].get(grammar_node)
        if tree is None:
            continue
        lane_features = features[model["columns"][name]]
        leaf = forest.route_row(lane_features, tree)
        counts = calibration["leaf"].get((grammar_node, leaf))
        if counts is None or sum(counts) < model["minimum_calibration_support"]:
            continue
        value += weight * (counts_logit(counts) - counts_logit(node_counts))
    return float(sigmoid(np.asarray([value]))[0])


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
        "mode": "seeded sampling from joint-logit multiscale raw-bit laws",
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
    parser.add_argument("--calibration-fit-fraction", type=float, default=0.75)
    parser.add_argument("--word-audit-chars", type=int, default=1_000_000)
    parser.add_argument("--word-types", type=int, default=5_000)
    parser.add_argument("--generation-characters", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if args.slot_bits < 49 or args.max_back < 8:
        raise ValueError("registered composer requires 8 complete boundary-aligned slots")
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
    columns = lane_columns(descriptors)

    arms: dict[str, Any] = {}
    runtime_models: dict[str, Any] = {}
    word_audits: dict[str, Any] = {}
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
    matched_c3_bpc = None
    if MATCHED_C3.exists() and args.train_chars == 100_000:
        matched = json.loads(MATCHED_C3.read_text(encoding="utf-8"))
        matched_c3_bpc = float(matched["arms"]["TRUE"]["estimated_character_bpc"])
    true_weights = arms["TRUE"]["selected_lane_weights"]
    removal = arms["TRUE"]["causal_composition"]["remove_explicit_word_far_evidence"]
    shuffled = arms["TRUE"]["causal_composition"]["shuffle_all_char_back_ge_4"]
    gates = {
        "true_exact_word_collision_zero": word_audits["TRUE"]["exact_signature_collisions"] == 0,
        "true_model_word_collision_zero": word_audits["TRUE"]["model_state_collisions"] == 0,
        "true_beats_grammar_node_prior": arms["TRUE"]["context_choice_bit_bpc_gain"] > 0.0,
        "true_beats_shuffle_character_bpc": (
            arms["TRUE"]["estimated_character_bpc"]
            < arms["SHUFFLE"]["estimated_character_bpc"]
        ),
        "word_or_far_lane_selected": true_weights["WORD"] > 0.0 or true_weights["FAR"] > 0.0,
        "explicit_word_far_removal_hurts": removal["delta_bpc"] > 0.0,
        "explicit_word_far_removal_ci_positive": removal["ci95_low"] > 0.0,
        "all_char_back_ge_4_shuffle_hurts": shuffled["delta_bpc"] > 0.0,
        "all_char_back_ge_4_shuffle_ci_positive": shuffled["ci95_low"] > 0.0,
        "legal_generation": generation["legal_complete"],
        "generation_special_fraction_le_0_30": generation["special_fraction"] <= 0.30,
        "generation_unique_fraction_gt_0_10": generation["unique_character_fraction"] > 0.10,
        "prefix_free_legal_grammar": bool(grammar.audit["prefix_free"]),
    }
    if matched_c3_bpc is not None:
        gates["beats_matched_c3"] = (
            arms["TRUE"]["estimated_character_bpc"] < matched_c3_bpc
        )
    verdict = (
        "PASS_GLIM4_01C4_MULTISCALE_BIT_LAW_COMPOSER"
        if all(gates.values())
        else "HOLD_GLIM4_01C4_MULTISCALE_BIT_LAW_COMPOSER"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "algorithm": {
            "state": "same last-256 raw GLIM bits with grammar boundaries",
            "lanes": {"JOINT": "1..8", "NEAR": "1..3", "WORD": "4..5", "FAR": "6..8"},
            "composition": "node prior plus calibrated lane leaf log-odds evidence",
            "weights": "sealed quarter-step calibration grid",
            "forbidden_shortcut": "no token/context ID state, embedding, future sketch, or successor ledger",
        },
        "provenance": {
            "code_sha256": base.sha256_file(Path(__file__)),
            "cache_sha256": base.sha256_file(args.cache),
            "matched_c3": str(MATCHED_C3),
            "matched_c3_sha256": base.sha256_file(MATCHED_C3) if MATCHED_C3.exists() else None,
            "train_ids_sha256": base.array_sha256(train_ids),
            "calibration_ids_sha256": base.array_sha256(calibration_ids),
            "test_ids_sha256": base.array_sha256(test_ids),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "legal_grammar_audit": grammar.audit,
        },
        "word_state_audits": word_audits,
        "arms": arms,
        "matched_c3_true_character_bpc": matched_c3_bpc,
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
        removal_row = row["causal_composition"]["remove_explicit_word_far_evidence"]
        print(
            f"[{name}] char_bpc={row['estimated_character_bpc']:.6f} "
            f"weights={row['selected_lane_weights']} "
            f"remove_word_far={removal_row['delta_bpc']:+.6f} "
            f"CI=[{removal_row['ci95_low']:+.6f},{removal_row['ci95_high']:+.6f}]",
            flush=True,
        )
    print(f"[GEN] {generation['continuation']!r}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
