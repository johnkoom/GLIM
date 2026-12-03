#!/usr/bin/env python3
"""GLIM4-01C5X: cross-fitted residual word/far raw-bit laws."""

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
import GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_LOCAL as composer
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_RESIDUAL_WORD_BIT_LAW_LOCAL as residual
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_SMALL.json"
MATCHED_C4 = ROOT / "GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_SMALL.json"
SCHEMA = "GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_V1"
SEED = 40_101_406


def train_base_trees(
    matrix: np.ndarray,
    targets: np.ndarray,
    nodes: np.ndarray,
    columns: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> dict[str, dict[int, dict[str, Any]]]:
    return {
        lane: composer.build_lane_trees(
            matrix, targets, nodes, columns[lane], args
        )
        for lane in residual.BASE_LANES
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
    print(f"[GLIM4-01C5X-{name}] encode and align", flush=True)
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

    print(f"[GLIM4-01C5X-{name}] full base and two-fold OOF residual", flush=True)
    final_base_trees = train_base_trees(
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
    if fold < args.minimum_node_examples:
        raise RuntimeError("too few examples for registered two-fold residual")
    first_trees = train_base_trees(
        train_x[:fold], train_y[:fold], train_node_values[:fold], columns, args
    )
    second_trees = train_base_trees(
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
        second_trees, second_cal, base_weights,
        args.minimum_calibration_support,
    )
    oof_logits[fold:], _ = residual.base_model_logits(
        train_x[fold:], train_node_values[fold:], columns,
        first_trees, first_cal, base_weights,
        args.minimum_calibration_support,
    )
    oof_probability = composer.sigmoid(oof_logits)
    gradients = train_y.astype(np.float64) - oof_probability
    hessians = np.maximum(oof_probability * (1.0 - oof_probability), 1e-4)
    residual_trees = {
        lane: residual.build_residual_lane_trees(
            train_x, gradients, hessians, train_node_values,
            columns[lane], args,
        )
        for lane in residual.RESIDUAL_LANES
    }

    residual_tune_evidence, residual_tune_coverage = residual.residual_evidence(
        cal_x[cal_split:], cal_node_values[cal_split:], columns, residual_trees
    )
    residual_tune_base, _ = residual.base_model_logits(
        cal_x[cal_split:], cal_node_values[cal_split:], columns,
        final_base_trees, final_base_calibrations, base_weights,
        args.minimum_calibration_support,
    )
    residual_weights, residual_tune_bpc = residual.tune_any_weights(
        cal_y[cal_split:], residual_tune_base, residual_tune_evidence
    )

    test_base_logits, base_test_coverage = residual.base_model_logits(
        test_x, test_node_values, columns,
        final_base_trees, final_base_calibrations, base_weights,
        args.minimum_calibration_support,
    )
    test_residual, residual_test_coverage = residual.residual_evidence(
        test_x, test_node_values, columns, residual_trees
    )
    learned_logits = test_base_logits + test_residual @ residual_weights
    probability = composer.sigmoid(learned_logits)
    learned_bpc = g401a.bpc(test_y, probability)
    node_logits = composer.base_logits(
        test_node_values, final_base_calibrations["JOINT"]
    )
    node_bpc = g401a.bpc(test_y, composer.sigmoid(node_logits))
    choice_bits_per_character = float(test_choice.sum() / len(test_ids))
    audit = residual.causal_residual_audit(
        test_x, test_node_values, test_y, columns,
        final_base_trees, final_base_calibrations, base_weights,
        residual_trees, residual_weights,
        args.minimum_calibration_support, descriptors,
        SEED + (0 if name == "TRUE" else 1),
    )
    metrics = {
        "arm": name,
        "choice_bits_per_character": choice_bits_per_character,
        "train_examples": len(train_y),
        "oof_fold_examples": [fold, len(train_y) - fold],
        "calibration_examples": len(cal_y),
        "base_weight_fit_examples": cal_split,
        "base_weight_tune_examples": len(cal_y) - cal_split,
        "test_examples": len(test_y),
        "selected_base_weights": {
            lane: float(base_weights[index])
            for index, lane in enumerate(residual.BASE_LANES)
        },
        "selected_residual_weights": {
            lane: float(residual_weights[index])
            for index, lane in enumerate(residual.RESIDUAL_LANES)
        },
        "base_tune_choice_bit_bpc": base_tune_bpc,
        "residual_tune_choice_bit_bpc": residual_tune_bpc,
        "residual_tune_coverage": residual_tune_coverage,
        "base_test_coverage": base_test_coverage,
        "residual_test_coverage": residual_test_coverage,
        "base_split_counts": {
            lane: sum(tree["split_count"] for tree in final_base_trees[lane].values())
            for lane in residual.BASE_LANES
        },
        "residual_split_counts": {
            lane: sum(tree["split_count"] for tree in residual_trees[lane].values())
            for lane in residual.RESIDUAL_LANES
        },
        "learned_choice_bit_bpc": learned_bpc,
        "grammar_node_choice_bit_bpc": node_bpc,
        "context_choice_bit_bpc_gain": node_bpc - learned_bpc,
        "estimated_character_bpc": learned_bpc * choice_bits_per_character,
        "estimated_grammar_node_character_bpc": node_bpc * choice_bits_per_character,
        "accuracy": float(np.mean((probability >= 0.5) == test_y)),
        "causal_residual": audit,
        "model": residual.serializable_model(
            columns, final_base_trees, final_base_calibrations, base_weights,
            residual_trees, residual_weights, descriptors, args,
        ),
    }
    runtime = {
        "history_width": args.history_width,
        "max_back": args.max_back,
        "slot_bits": args.slot_bits,
        "columns": columns,
        "base_trees": final_base_trees,
        "base_calibrations": final_base_calibrations,
        "base_weights": base_weights,
        "residual_trees": residual_trees,
        "residual_weights": residual_weights,
        "minimum_calibration_support": args.minimum_calibration_support,
    }
    return metrics, runtime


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
    if args.slot_bits < 49 or args.max_back < 8:
        raise ValueError("registered cross-fit residual requires 8 complete aligned slots")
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
    generation = residual.generate(
        "나는 ", args.generation_characters, chars,
        true_codes, true_lengths, grammar, runtime_models["TRUE"],
    )
    matched_c4_bpc = None
    if MATCHED_C4.exists() and args.train_chars == 100_000:
        matched = json.loads(MATCHED_C4.read_text(encoding="utf-8"))
        matched_c4_bpc = float(matched["arms"]["TRUE"]["estimated_character_bpc"])
    weights = arms["TRUE"]["selected_residual_weights"]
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
        "residual_word_or_far_selected": weights["WORD"] > 0.0 or weights["FAR"] > 0.0,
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
        "PASS_GLIM4_01C5X_CROSSFIT_RESIDUAL_WORD_BIT_LAW"
        if all(gates.values())
        else "HOLD_GLIM4_01C5X_CROSSFIT_RESIDUAL_WORD_BIT_LAW"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "algorithm": {
            "state": "same last-256 raw GLIM bits with grammar boundaries",
            "base": "full-train JOINT+NEAR Boolean laws",
            "residual": "two-fold out-of-fold WORD+FAR Newton Boolean laws",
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
