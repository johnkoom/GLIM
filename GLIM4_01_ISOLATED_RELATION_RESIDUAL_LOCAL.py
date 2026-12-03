#!/usr/bin/env python3
"""GLIM4-01: preserve raw C5X and isolate adjacent XOR as a residual lane."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BITFLOW_RULE_LEARNING_GATE as g401a
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_LOCAL as crossfit
import GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_LOCAL as composer
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_RELATIONAL_XOR_BIT_FLOW_LOCAL as relation
import GLIM4_01_RESIDUAL_WORD_BIT_LAW_LOCAL as residual
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_ISOLATED_RELATION_RESIDUAL_SMALL.json"
MATCHED_C5X = ROOT / "GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_SMALL.json"
SCHEMA = "GLIM4_01_ISOLATED_RELATION_RESIDUAL_V1"
SEED = 40_101_408
ALL_RESIDUAL_LANES = ("WORD", "FAR", "RELATION")


def relation_only_matrix(raw: np.ndarray, max_back: int, slot_bits: int) -> np.ndarray:
    blocks = []
    for older in range(2, max_back + 1):
        newer = older - 1
        newer_start = (newer - 1) * slot_bits * 2
        older_start = (older - 1) * slot_bits * 2
        values = np.zeros((len(raw), slot_bits * 2), dtype=np.uint8)
        newer_content = raw[:, newer_start : newer_start + slot_bits * 2 : 2]
        newer_valid = raw[:, newer_start + 1 : newer_start + slot_bits * 2 : 2]
        older_content = raw[:, older_start : older_start + slot_bits * 2 : 2]
        older_valid = raw[:, older_start + 1 : older_start + slot_bits * 2 : 2]
        both = newer_valid & older_valid
        values[:, 0::2] = (newer_content ^ older_content) & both
        values[:, 1::2] = both
        blocks.append(values)
    return np.concatenate(blocks, axis=1)


def relation_descriptors(max_back: int, slot_bits: int) -> list[dict[str, int | str]]:
    rows = relation.relational_descriptors(max_back, slot_bits)
    return rows[max_back * slot_bits * 2 :]


def build_relation_trees(
    matrix: np.ndarray,
    gradients: np.ndarray,
    hessians: np.ndarray,
    grammar_nodes: np.ndarray,
    args: argparse.Namespace,
) -> dict[int, dict[str, Any]]:
    return residual.build_residual_lane_trees(
        matrix, gradients, hessians, grammar_nodes,
        np.arange(matrix.shape[1], dtype=np.int64), args,
    )


def relation_evidence(
    matrix: np.ndarray,
    grammar_nodes: np.ndarray,
    trees: dict[int, dict[str, Any]],
) -> tuple[np.ndarray, float]:
    values = np.zeros(len(grammar_nodes), dtype=np.float64)
    used = 0
    for index, raw_node in enumerate(grammar_nodes.tolist()):
        tree = trees.get(int(raw_node))
        if tree is None:
            continue
        leaf = forest.route_row(matrix[index], tree)
        values[index] = float(tree["nodes"][leaf]["leaf_value"])
        used += 1
    return values, used / max(len(grammar_nodes), 1)


def combined_residual_evidence(
    raw_matrix: np.ndarray,
    relation_matrix: np.ndarray,
    grammar_nodes: np.ndarray,
    columns: dict[str, np.ndarray],
    raw_trees: dict[str, dict[int, dict[str, Any]]],
    relation_trees: dict[int, dict[str, Any]],
) -> tuple[np.ndarray, dict[str, float]]:
    raw_values, raw_coverage = residual.residual_evidence(
        raw_matrix, grammar_nodes, columns, raw_trees
    )
    relation_values, relation_coverage = relation_evidence(
        relation_matrix, grammar_nodes, relation_trees
    )
    values = np.column_stack((raw_values, relation_values))
    return values, raw_coverage | {"RELATION": relation_coverage}


def causal_relation_audit(
    raw_matrix: np.ndarray,
    relation_matrix: np.ndarray,
    grammar_nodes: np.ndarray,
    targets: np.ndarray,
    columns: dict[str, np.ndarray],
    base_trees: dict[str, dict[int, dict[str, Any]]],
    base_calibrations: dict[str, dict[str, Any]],
    base_weights: np.ndarray,
    raw_residual_trees: dict[str, dict[int, dict[str, Any]]],
    relation_trees: dict[int, dict[str, Any]],
    residual_weights: np.ndarray,
    minimum_support: int,
    arm_seed: int,
) -> dict[str, Any]:
    base_logits, base_coverage = residual.base_model_logits(
        raw_matrix, grammar_nodes, columns, base_trees,
        base_calibrations, base_weights, minimum_support,
    )
    evidence, evidence_coverage = combined_residual_evidence(
        raw_matrix, relation_matrix, grammar_nodes,
        columns, raw_residual_trees, relation_trees,
    )
    clean_logits = base_logits + evidence @ residual_weights
    clean_loss = composer.loss_vector(targets, clean_logits)

    removed_weights = residual_weights.copy()
    removed_weights[2] = 0.0
    removed_loss = composer.loss_vector(
        targets, base_logits + evidence @ removed_weights
    )

    permutation = causal.node_conditional_permutation(grammar_nodes, arm_seed)
    shuffled_relation = relation_matrix[permutation].copy()
    shuffled_evidence, shuffled_coverage = combined_residual_evidence(
        raw_matrix, shuffled_relation, grammar_nodes,
        columns, raw_residual_trees, relation_trees,
    )
    shuffled_loss = composer.loss_vector(
        targets, base_logits + shuffled_evidence @ residual_weights
    )
    return {
        "clean_choice_bit_bpc": float(np.mean(clean_loss)),
        "base_coverage": base_coverage,
        "residual_coverage": evidence_coverage,
        "remove_relation_lane": causal.block_ci(removed_loss - clean_loss) | {
            "ablated_bpc": float(np.mean(removed_loss)),
        },
        "shuffle_relation_lane": causal.block_ci(shuffled_loss - clean_loss) | {
            "ablated_bpc": float(np.mean(shuffled_loss)),
            "residual_coverage": shuffled_coverage,
        },
    }


def serializable_relation_trees(
    trees: dict[int, dict[str, Any]], descriptors: list[dict[str, int | str]],
) -> dict[str, Any]:
    return {
        "feature_descriptors": descriptors,
        "trees": [
            {"grammar_node": node} | tree for node, tree in sorted(trees.items())
        ],
    }


def fit_arm(
    name: str,
    train_ids: np.ndarray,
    calibration_ids: np.ndarray,
    test_ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    raw_descriptors: list[dict[str, int | str]],
    relation_feature_descriptors: list[dict[str, int | str]],
    columns: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    print(f"[GLIM4-01-RELRES-{name}] encode raw and relation lanes", flush=True)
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
    train_rel = relation_only_matrix(train_x, args.max_back, args.slot_bits)
    cal_rel = relation_only_matrix(cal_x, args.max_back, args.slot_bits)
    test_rel = relation_only_matrix(test_x, args.max_back, args.slot_bits)
    train_y, cal_y, test_y = train_bits[train_pos], cal_bits[cal_pos], test_bits[test_pos]
    train_node_values = train_nodes[train_pos]
    cal_node_values = cal_nodes[cal_pos]
    test_node_values = test_nodes[test_pos]

    print(f"[GLIM4-01-RELRES-{name}] learn raw C5X plus isolated relation residual", flush=True)
    final_base_trees = crossfit.train_base_trees(
        train_x, train_y, train_node_values, columns, args
    )
    cal_split = max(1, min(
        len(cal_y) - 1, int(len(cal_y) * args.base_weight_fit_fraction)
    ))
    provisional = residual.calibrate_selected(
        cal_x[:cal_split], cal_node_values[:cal_split], cal_y[:cal_split],
        columns, final_base_trees, residual.BASE_LANES,
    )
    tune_evidence, _ = residual.selected_evidence(
        cal_x[cal_split:], cal_node_values[cal_split:], columns,
        final_base_trees, provisional, residual.BASE_LANES,
        args.minimum_calibration_support,
    )
    tune_node_logits = composer.base_logits(
        cal_node_values[cal_split:], provisional["JOINT"]
    )
    base_weights, base_tune_bpc = residual.tune_any_weights(
        cal_y[cal_split:], tune_node_logits, tune_evidence
    )
    final_base_calibrations = residual.calibrate_selected(
        cal_x, cal_node_values, cal_y, columns,
        final_base_trees, residual.BASE_LANES,
    )

    fold = len(train_y) // 2
    first_trees = crossfit.train_base_trees(
        train_x[:fold], train_y[:fold], train_node_values[:fold], columns, args
    )
    second_trees = crossfit.train_base_trees(
        train_x[fold:], train_y[fold:], train_node_values[fold:], columns, args
    )
    first_cal = residual.calibrate_selected(
        cal_x, cal_node_values, cal_y, columns,
        first_trees, residual.BASE_LANES,
    )
    second_cal = residual.calibrate_selected(
        cal_x, cal_node_values, cal_y, columns,
        second_trees, residual.BASE_LANES,
    )
    oof_logits = np.empty(len(train_y), dtype=np.float64)
    oof_logits[:fold], _ = residual.base_model_logits(
        train_x[:fold], train_node_values[:fold], columns,
        second_trees, second_cal, base_weights, args.minimum_calibration_support,
    )
    oof_logits[fold:], _ = residual.base_model_logits(
        train_x[fold:], train_node_values[fold:], columns,
        first_trees, first_cal, base_weights, args.minimum_calibration_support,
    )
    oof_probability = composer.sigmoid(oof_logits)
    gradients = train_y.astype(np.float64) - oof_probability
    hessians = np.maximum(oof_probability * (1.0 - oof_probability), 1e-4)
    raw_residual_trees = {
        lane: residual.build_residual_lane_trees(
            train_x, gradients, hessians, train_node_values,
            columns[lane], args,
        )
        for lane in residual.RESIDUAL_LANES
    }
    relation_trees = build_relation_trees(
        train_rel, gradients, hessians, train_node_values, args
    )

    tune_residual, tune_residual_coverage = combined_residual_evidence(
        cal_x[cal_split:], cal_rel[cal_split:], cal_node_values[cal_split:],
        columns, raw_residual_trees, relation_trees,
    )
    tune_base, _ = residual.base_model_logits(
        cal_x[cal_split:], cal_node_values[cal_split:], columns,
        final_base_trees, final_base_calibrations, base_weights,
        args.minimum_calibration_support,
    )
    residual_weights, residual_tune_bpc = residual.tune_any_weights(
        cal_y[cal_split:], tune_base, tune_residual
    )

    test_base, base_test_coverage = residual.base_model_logits(
        test_x, test_node_values, columns,
        final_base_trees, final_base_calibrations, base_weights,
        args.minimum_calibration_support,
    )
    test_residual, test_residual_coverage = combined_residual_evidence(
        test_x, test_rel, test_node_values,
        columns, raw_residual_trees, relation_trees,
    )
    logits = test_base + test_residual @ residual_weights
    probability = composer.sigmoid(logits)
    learned_bpc = g401a.bpc(test_y, probability)
    node_logits = composer.base_logits(
        test_node_values, final_base_calibrations["JOINT"]
    )
    node_bpc = g401a.bpc(test_y, composer.sigmoid(node_logits))
    choice_bits_per_character = float(test_choice.sum() / len(test_ids))
    audit = causal_relation_audit(
        test_x, test_rel, test_node_values, test_y,
        columns, final_base_trees, final_base_calibrations, base_weights,
        raw_residual_trees, relation_trees, residual_weights,
        args.minimum_calibration_support,
        SEED + (0 if name == "TRUE" else 1),
    )
    raw_model = residual.serializable_model(
        columns, final_base_trees, final_base_calibrations, base_weights,
        raw_residual_trees, residual_weights[:2], raw_descriptors, args,
    )
    raw_model["relation_residual"] = serializable_relation_trees(
        relation_trees, relation_feature_descriptors
    )
    raw_model["relation_weight"] = float(residual_weights[2])
    metrics = {
        "arm": name,
        "choice_bits_per_character": choice_bits_per_character,
        "train_examples": len(train_y),
        "calibration_examples": len(cal_y),
        "test_examples": len(test_y),
        "selected_base_weights": {
            lane: float(base_weights[index])
            for index, lane in enumerate(residual.BASE_LANES)
        },
        "selected_residual_weights": {
            lane: float(residual_weights[index])
            for index, lane in enumerate(ALL_RESIDUAL_LANES)
        },
        "base_tune_choice_bit_bpc": base_tune_bpc,
        "residual_tune_choice_bit_bpc": residual_tune_bpc,
        "residual_tune_coverage": tune_residual_coverage,
        "base_test_coverage": base_test_coverage,
        "residual_test_coverage": test_residual_coverage,
        "raw_residual_split_counts": {
            lane: sum(tree["split_count"] for tree in raw_residual_trees[lane].values())
            for lane in residual.RESIDUAL_LANES
        },
        "relation_residual_split_count": sum(
            tree["split_count"] for tree in relation_trees.values()
        ),
        "learned_choice_bit_bpc": learned_bpc,
        "grammar_node_choice_bit_bpc": node_bpc,
        "context_choice_bit_bpc_gain": node_bpc - learned_bpc,
        "estimated_character_bpc": learned_bpc * choice_bits_per_character,
        "estimated_grammar_node_character_bpc": node_bpc * choice_bits_per_character,
        "accuracy": float(np.mean((probability >= 0.5) == test_y)),
        "causal_relation_residual": audit,
        "model": raw_model,
    }
    runtime = {
        "history_width": args.history_width,
        "max_back": args.max_back,
        "slot_bits": args.slot_bits,
        "columns": columns,
        "base_trees": final_base_trees,
        "base_calibrations": final_base_calibrations,
        "base_weights": base_weights,
        "raw_residual_trees": raw_residual_trees,
        "relation_trees": relation_trees,
        "residual_weights": residual_weights,
        "minimum_calibration_support": args.minimum_calibration_support,
    }
    return metrics, runtime


def query_probability(
    raw_features: np.ndarray,
    relation_features: np.ndarray,
    grammar_node: int,
    model: dict[str, Any],
) -> float:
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
    value = float(np.log(np.clip(probability, 1e-12, 1.0) / np.clip(1.0 - probability, 1e-12, 1.0)))
    tree = model["relation_trees"].get(grammar_node)
    if tree is not None and float(model["residual_weights"][2]) != 0.0:
        leaf = forest.route_row(relation_features, tree)
        value += float(model["residual_weights"][2]) * float(tree["nodes"][leaf]["leaf_value"])
    return float(composer.sigmoid(np.asarray([value]))[0])


def generate(prompt, characters, chars, codes, lengths, grammar, model):
    previous = aligned.prompt_codewords(prompt, chars, codes, lengths)
    output = []
    node = 0
    current_code = 0
    current_length = 0
    emitted_bits = 0
    raw_features = aligned.feature_vector_from_codewords(
        previous, model["history_width"], model["max_back"], model["slot_bits"]
    )
    relation_features = relation_only_matrix(
        raw_features.reshape(1, -1), model["max_back"], model["slot_bits"]
    )[0]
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
            raw_features = aligned.feature_vector_from_codewords(
                previous, model["history_width"], model["max_back"], model["slot_bits"]
            )
            relation_features = relation_only_matrix(
                raw_features.reshape(1, -1), model["max_back"], model["slot_bits"]
            )[0]
            continue
        if child0 < 0:
            bit = 1
        elif child1 < 0:
            bit = 0
        else:
            bit = int(rng.random() < query_probability(
                raw_features, relation_features, node, model
            ))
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
        "mode": "raw C5X plus isolated adjacent-XOR residual lane",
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
    parser.add_argument("--base-weight-fit-fraction", type=float, default=0.75)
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
    if args.history_width != 256 or args.max_back != 8 or args.slot_bits < 49:
        raise ValueError("registered isolated-relation model fixes state256/back8/full49")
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
    grammar = base.LegalGrammar(
        [character for character in chars if not g712.is_hangul(character)]
    )
    train_ids = all_train[: args.train_chars]
    calibration_ids = all_train[
        args.train_chars : args.train_chars + args.calibration_chars
    ]
    test_ids = all_val[: args.test_chars]
    words = base.extract_words(all_train[: args.word_audit_chars], chars)
    raw_descriptors = aligned.feature_descriptors(args.max_back, args.slot_bits)
    rel_descriptors = relation_descriptors(args.max_back, args.slot_bits)
    columns = composer.lane_columns(raw_descriptors)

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
            codes, lengths, grammar, raw_descriptors, rel_descriptors,
            columns, args,
        )
    generation = generate(
        "나는 ", args.generation_characters, chars,
        true_codes, true_lengths, grammar, runtime_models["TRUE"],
    )
    matched = json.loads(MATCHED_C5X.read_text(encoding="utf-8"))
    matched_bpc = float(matched["arms"]["TRUE"]["estimated_character_bpc"])
    true_weight = arms["TRUE"]["selected_residual_weights"]["RELATION"]
    removal = arms["TRUE"]["causal_relation_residual"]["remove_relation_lane"]
    shuffled = arms["TRUE"]["causal_relation_residual"]["shuffle_relation_lane"]
    gates = {
        "true_exact_word_collision_zero": word_audits["TRUE"]["exact_signature_collisions"] == 0,
        "true_model_word_collision_zero": word_audits["TRUE"]["model_state_collisions"] == 0,
        "true_beats_matched_c5x": arms["TRUE"]["estimated_character_bpc"] < matched_bpc,
        "true_relation_weight_positive": true_weight > 0.0,
        "true_relation_removal_hurts": removal["delta_bpc"] > 0.0,
        "true_relation_removal_ci_positive": removal["ci95_low"] > 0.0,
        "true_relation_shuffle_hurts": shuffled["delta_bpc"] > 0.0,
        "true_relation_shuffle_ci_positive": shuffled["ci95_low"] > 0.0,
        "true_beats_shuffle_character_bpc": (
            arms["TRUE"]["estimated_character_bpc"]
            < arms["SHUFFLE"]["estimated_character_bpc"]
        ),
        "legal_generation": generation["legal_complete"],
        "generation_special_fraction_le_0_30": generation["special_fraction"] <= 0.30,
        "generation_unique_fraction_gt_0_10": generation["unique_character_fraction"] > 0.10,
        "prefix_free_legal_grammar": bool(grammar.audit["prefix_free"]),
    }
    verdict = (
        "PASS_GLIM4_01_ISOLATED_RELATION_RESIDUAL"
        if all(gates.values()) else "HOLD_GLIM4_01_ISOLATED_RELATION_RESIDUAL"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "algorithm": {
            "state": "same C5X state256/back8 raw GLIM flow",
            "raw_learner": "unchanged C5X base and WORD/FAR residual",
            "relation_learner": "isolated adjacent-XOR/both-valid Newton residual tree",
            "composition": "three residual weights selected jointly at legal-bit logit",
        },
        "provenance": {
            "code_sha256": base.sha256_file(Path(__file__)),
            "cache_sha256": base.sha256_file(args.cache),
            "matched_c5x_sha256": base.sha256_file(MATCHED_C5X),
            "train_ids_sha256": base.array_sha256(train_ids),
            "calibration_ids_sha256": base.array_sha256(calibration_ids),
            "test_ids_sha256": base.array_sha256(test_ids),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "legal_grammar_audit": grammar.audit,
        },
        "word_state_audits": word_audits,
        "arms": arms,
        "matched_c5x_true_character_bpc": matched_bpc,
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
        removal_row = row["causal_relation_residual"]["remove_relation_lane"]
        print(
            f"[{name}] char_bpc={row['estimated_character_bpc']:.6f} "
            f"weights={row['selected_residual_weights']} "
            f"remove_relation={removal_row['delta_bpc']:+.6f} "
            f"CI=[{removal_row['ci95_low']:+.6f},{removal_row['ci95_high']:+.6f}]",
            flush=True,
        )
    print(f"[GEN] {generation['continuation']!r}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
