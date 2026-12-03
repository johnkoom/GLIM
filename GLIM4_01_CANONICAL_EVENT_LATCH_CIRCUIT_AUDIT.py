"""One preregistered GLIM4-01 canonical event-latch falsification audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

import glim_encoder
import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_01_BITFLOW_RULE_LEARNING_GATE as g401a
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_CROSSFIT_RESIDUAL_WORD_BIT_LAW_LOCAL as c5x
import GLIM4_01_MULTISCALE_BIT_LAW_COMPOSER_LOCAL as composer
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_RESIDUAL_WORD_BIT_LAW_LOCAL as residual
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_CANONICAL_EVENT_LATCH_CIRCUIT_100K.json"
DESIGN = ROOT / "GLIM4_01_CANONICAL_EVENT_LATCH_CIRCUIT_사전설계.md"
SCHEMA = "GLIM4_01_CANONICAL_EVENT_LATCH_CIRCUIT_V1"
TOKEN_SEED = forest.SEED + 200
FRAME_BITS = glim_encoder.TOTAL_BITS
LATCH_LANE = "LATCH"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def frame_multiset_sha256(frames: np.ndarray, valid: np.ndarray) -> str:
    rows = []
    packed = np.packbits(frames, axis=1, bitorder="big")
    for index in range(len(frames)):
        rows.append(bytes([int(valid[index])]) + packed[index].tobytes())
    digest = hashlib.sha256()
    for row in sorted(rows):
        digest.update(row)
    return digest.hexdigest()


def frames_for_codewords(
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pair_to_legal = {
        (int(code), int(length)): index
        for index, (code, length) in enumerate(grammar.words)
    }
    legal_frames = np.zeros((len(grammar.words), FRAME_BITS), dtype=np.uint8)
    legal_valid = np.zeros(len(grammar.words), dtype=np.bool_)
    for index in range(g714.LEGAL_HANGUL):
        encoded = glim_encoder.encode_syllable(chr(0xAC00 + index))
        if encoded is None or len(encoded) != FRAME_BITS:
            raise RuntimeError("canonical GLIM58 encoding failed")
        legal_frames[index] = np.fromiter(
            (1 if bit == "1" else 0 for bit in encoded),
            dtype=np.uint8,
            count=FRAME_BITS,
        )
        legal_valid[index] = True

    mapped = np.empty(len(codes), dtype=np.int32)
    for index, (raw_code, raw_length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        key = (int(raw_code), int(raw_length))
        if key not in pair_to_legal:
            raise RuntimeError(f"codeword missing from legal grammar: {key}")
        mapped[index] = pair_to_legal[key]
    return legal_frames[mapped], legal_valid[mapped], mapped


def target_character_indices(
    ids: np.ndarray,
    lengths: np.ndarray,
    anchors: np.ndarray,
    positions: np.ndarray,
) -> np.ndarray:
    starts, _ = aligned.character_starts(ids, lengths)
    target_starts = anchors[positions]
    indices = np.searchsorted(starts, target_starts, side="left")
    if np.any(indices >= len(starts)) or not np.array_equal(starts[indices], target_starts):
        raise RuntimeError("sample position did not map to a character boundary")
    return indices.astype(np.int64, copy=False)


def source_for_trigger(
    frames: np.ndarray,
    valid_rows: np.ndarray,
    target_indices: np.ndarray,
    trigger: int,
) -> tuple[np.ndarray, np.ndarray]:
    events = np.zeros(len(frames), dtype=np.bool_)
    if len(frames) > 1:
        events[1:] = (
            valid_rows[1:]
            & valid_rows[:-1]
            & (frames[1:, trigger] != frames[:-1, trigger])
        )
    event_indices = np.where(events, np.arange(len(frames), dtype=np.int64), -1)
    last = np.maximum.accumulate(event_indices)
    source = np.full(len(target_indices), -1, dtype=np.int64)
    has_previous = target_indices > 0
    source[has_previous] = last[target_indices[has_previous] - 1]
    gap = np.where(source >= 0, target_indices - source, 0)
    return source, gap


def center_gradients_by_node(
    gradients: np.ndarray, nodes: np.ndarray,
) -> np.ndarray:
    _, inverse = np.unique(nodes, return_inverse=True)
    sums = np.bincount(inverse, weights=gradients)
    counts = np.bincount(inverse)
    means = sums / np.maximum(counts, 1)
    return gradients - means[inverse]


def newton_score(gradient: np.ndarray, hessian: np.ndarray, regularization: float) -> np.ndarray:
    return gradient * gradient / (hessian + regularization)


def select_latches(
    ids: np.ndarray,
    token_frames: np.ndarray,
    token_valid: np.ndarray,
    target_indices: np.ndarray,
    gradients: np.ndarray,
    hessians: np.ndarray,
    nodes: np.ndarray,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    frames = token_frames[ids]
    valid_rows = token_valid[ids]
    centered = center_gradients_by_node(gradients, nodes)
    total_g = float(np.sum(centered))
    total_h = float(np.sum(hessians))
    parent = float(newton_score(
        np.asarray(total_g), np.asarray(total_h), args.residual_regularization
    ))
    minimum_reads = max(
        args.latch_minimum_reads,
        int(math.ceil(args.latch_minimum_coverage * len(target_indices))),
    )
    candidates: list[dict[str, Any]] = []
    trigger_audits = []

    for trigger in range(FRAME_BITS):
        source, gap = source_for_trigger(
            frames, valid_rows, target_indices, trigger
        )
        readable = (source >= 0) & (gap >= args.latch_minimum_gap)
        read_count = int(np.sum(readable))
        far64_count = int(np.sum((source >= 0) & (gap >= args.latch_far_gap)))
        trigger_audits.append({
            "trigger": trigger,
            "read_count": read_count,
            "read_rate": read_count / max(len(target_indices), 1),
            "far64_rate": far64_count / max(len(target_indices), 1),
        })
        if read_count < minimum_reads:
            continue
        selected_sources = source[readable]
        values = frames[selected_sources].astype(np.float64, copy=False)
        selected_g = centered[readable]
        selected_h = hessians[readable]
        g_one = values.T @ selected_g
        h_one = values.T @ selected_h
        valid_g = float(np.sum(selected_g))
        valid_h = float(np.sum(selected_h))
        g_zero = valid_g - g_one
        h_zero = valid_h - h_one
        invalid_g = total_g - valid_g
        invalid_h = total_h - valid_h
        scores = (
            newton_score(g_one, h_one, args.residual_regularization)
            + newton_score(g_zero, h_zero, args.residual_regularization)
            + float(newton_score(
                np.asarray(invalid_g), np.asarray(invalid_h),
                args.residual_regularization,
            ))
            - parent
            - args.latch_mdl_penalty
        )
        for value_bit in range(FRAME_BITS):
            if value_bit == trigger:
                continue
            candidates.append({
                "trigger": trigger,
                "value_bit": value_bit,
                "score": float(scores[value_bit]),
                "read_rate": read_count / max(len(target_indices), 1),
                "far64_rate": far64_count / max(len(target_indices), 1),
            })

    candidates.sort(key=lambda row: (-float(row["score"]), int(row["trigger"]), int(row["value_bit"])))
    selected = []
    trigger_counts = np.zeros(FRAME_BITS, dtype=np.int32)
    value_counts = np.zeros(FRAME_BITS, dtype=np.int32)
    for row in candidates:
        trigger = int(row["trigger"])
        value_bit = int(row["value_bit"])
        if trigger_counts[trigger] >= args.latch_max_per_trigger:
            continue
        if value_counts[value_bit] >= args.latch_max_per_value:
            continue
        selected.append(row)
        trigger_counts[trigger] += 1
        value_counts[value_bit] += 1
        if len(selected) == args.latches:
            break
    if len(selected) != args.latches:
        raise RuntimeError(
            f"could not fill registered latch budget: {len(selected)} != {args.latches}"
        )
    return selected, {
        "candidate_count": len(candidates),
        "minimum_reads": minimum_reads,
        "selected_count": len(selected),
        "selected_score_minimum": float(min(row["score"] for row in selected)),
        "selected_score_maximum": float(max(row["score"] for row in selected)),
        "trigger_audits": trigger_audits,
    }


def latch_matrix(
    ids: np.ndarray,
    token_frames: np.ndarray,
    token_valid: np.ndarray,
    target_indices: np.ndarray,
    selected: list[dict[str, Any]],
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    frames = token_frames[ids]
    valid_rows = token_valid[ids]
    matrix = np.zeros((len(target_indices), 2 * len(selected)), dtype=np.uint8)
    cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    far64_union = np.zeros(len(target_indices), dtype=np.bool_)
    read_union = np.zeros(len(target_indices), dtype=np.bool_)
    per_latch = []
    for latch_index, row in enumerate(selected):
        trigger = int(row["trigger"])
        value_bit = int(row["value_bit"])
        if trigger not in cache:
            cache[trigger] = source_for_trigger(
                frames, valid_rows, target_indices, trigger
            )
        source, gap = cache[trigger]
        readable = (source >= 0) & (gap >= args.latch_minimum_gap)
        far64 = (source >= 0) & (gap >= args.latch_far_gap)
        matrix[:, 2 * latch_index] = readable.astype(np.uint8)
        active = np.flatnonzero(readable)
        if len(active):
            matrix[active, 2 * latch_index + 1] = frames[
                source[active], value_bit
            ]
        read_union |= readable
        far64_union |= far64
        per_latch.append({
            "trigger": trigger,
            "value_bit": value_bit,
            "read_rate": float(np.mean(readable)),
            "far64_rate": float(np.mean(far64)),
        })
    return matrix, {
        "read_union_rate": float(np.mean(read_union)),
        "far64_union_rate": float(np.mean(far64_union)),
        "per_latch": per_latch,
        "matrix_sha256": array_sha256(matrix),
    }


def latch_tree_evidence(
    matrix: np.ndarray,
    nodes: np.ndarray,
    trees: dict[int, dict[str, Any]],
) -> tuple[np.ndarray, float]:
    values = np.zeros(len(nodes), dtype=np.float64)
    used = 0
    for index, raw_node in enumerate(nodes.tolist()):
        tree = trees.get(int(raw_node))
        if tree is None:
            continue
        leaf = forest.route_row(matrix[index], tree)
        values[index] = float(tree["nodes"][leaf]["leaf_value"])
        used += 1
    return values, used / max(len(nodes), 1)


def bit_losses(targets: np.ndarray, logits: np.ndarray) -> np.ndarray:
    probability = composer.sigmoid(logits)
    selected = np.where(targets == 1, probability, 1.0 - probability)
    return -np.log2(np.clip(selected, 1e-12, 1.0))


def latch_invariant_self_test(seed: int = 40_101_801) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, 2, size=(4096, FRAME_BITS), dtype=np.uint8)
    valid_rows = np.ones(len(frames), dtype=np.bool_)
    pairs = [(0, 7), (3, 41), (21, 5), (40, 27)]
    mismatch = 0
    for trigger, value_bit in pairs:
        value = 0
        valid = False
        age = 0
        event_positions: list[int] = []
        for clock in range(len(frames)):
            if valid:
                age = min(age + 1, 64)
            if event_positions:
                source = event_positions[-1]
                expected_value = int(frames[source, value_bit])
                expected_valid = True
                expected_age = min(clock - source, 64)
            else:
                expected_value = 0
                expected_valid = False
                expected_age = 0
            mismatch += int(value != expected_value)
            mismatch += int(valid != expected_valid)
            mismatch += int(age != expected_age)
            event = (
                clock > 0
                and valid_rows[clock]
                and valid_rows[clock - 1]
                and frames[clock, trigger] != frames[clock - 1, trigger]
            )
            if event:
                value = int(frames[clock, value_bit])
                valid = True
                age = 0
                event_positions.append(clock)
    return {
        "steps": len(frames),
        "pairs": len(pairs),
        "mismatches": mismatch,
        "pass": mismatch == 0,
    }


def fit_arm(
    name: str,
    train_ids: np.ndarray,
    calibration_ids: np.ndarray,
    test_ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    token_frames: np.ndarray,
    token_valid: np.ndarray,
    grammar: base.LegalGrammar,
    descriptors: list[dict[str, int | str]],
    columns: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> dict[str, Any]:
    print(f"[CELC-{name}] encode", flush=True)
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
    train_char = target_character_indices(train_ids, lengths, train_anchors, train_pos)
    cal_char = target_character_indices(calibration_ids, lengths, cal_anchors, cal_pos)
    test_char = target_character_indices(test_ids, lengths, test_anchors, test_pos)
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
    train_y = train_bits[train_pos]
    cal_y = cal_bits[cal_pos]
    test_y = test_bits[test_pos]
    train_node_values = train_nodes[train_pos]
    cal_node_values = cal_nodes[cal_pos]
    test_node_values = test_nodes[test_pos]

    print(f"[CELC-{name}] base and OOF", flush=True)
    final_base_trees = c5x.train_base_trees(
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
    first_trees = c5x.train_base_trees(
        train_x[:fold], train_y[:fold], train_node_values[:fold], columns, args
    )
    second_trees = c5x.train_base_trees(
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

    print(f"[CELC-{name}] select exact latches", flush=True)
    selected, selection_audit = select_latches(
        train_ids, token_frames, token_valid, train_char,
        gradients, hessians, train_node_values, args,
    )
    train_latch, train_latch_audit = latch_matrix(
        train_ids, token_frames, token_valid, train_char, selected, args
    )
    cal_latch, cal_latch_audit = latch_matrix(
        calibration_ids, token_frames, token_valid, cal_char, selected, args
    )
    test_latch, test_latch_audit = latch_matrix(
        test_ids, token_frames, token_valid, test_char, selected, args
    )

    existing_trees = {
        lane: residual.build_residual_lane_trees(
            train_x, gradients, hessians, train_node_values,
            columns[lane], args,
        )
        for lane in residual.RESIDUAL_LANES
    }
    latch_trees = residual.build_residual_lane_trees(
        train_latch, gradients, hessians, train_node_values,
        np.arange(train_latch.shape[1], dtype=np.int64), args,
    )

    existing_tune, existing_tune_coverage = residual.residual_evidence(
        cal_x[cal_split:], cal_node_values[cal_split:], columns, existing_trees
    )
    latch_tune, latch_tune_coverage = latch_tree_evidence(
        cal_latch[cal_split:], cal_node_values[cal_split:], latch_trees
    )
    residual_tune_base, _ = residual.base_model_logits(
        cal_x[cal_split:], cal_node_values[cal_split:], columns,
        final_base_trees, final_base_calibrations, base_weights,
        args.minimum_calibration_support,
    )
    parent_weights, parent_tune_bpc = residual.tune_any_weights(
        cal_y[cal_split:], residual_tune_base, existing_tune
    )
    full_tune = np.column_stack((existing_tune, latch_tune))
    full_weights, full_tune_bpc = residual.tune_any_weights(
        cal_y[cal_split:], residual_tune_base, full_tune
    )

    test_base, base_test_coverage = residual.base_model_logits(
        test_x, test_node_values, columns,
        final_base_trees, final_base_calibrations, base_weights,
        args.minimum_calibration_support,
    )
    existing_test, existing_test_coverage = residual.residual_evidence(
        test_x, test_node_values, columns, existing_trees
    )
    latch_test, latch_test_coverage = latch_tree_evidence(
        test_latch, test_node_values, latch_trees
    )
    parent_logits = test_base + existing_test @ parent_weights
    full_test = np.column_stack((existing_test, latch_test))
    full_logits = test_base + full_test @ full_weights
    held_full_without_latch = test_base + existing_test @ full_weights[:2]
    parent_loss = bit_losses(test_y, parent_logits)
    full_loss = bit_losses(test_y, full_logits)
    held_without_loss = bit_losses(test_y, held_full_without_latch)

    permutation = causal.node_conditional_permutation(
        test_node_values, c5x.SEED + {"TRUE": 0, "SHUFFLE": 1, "TOKEN": 2}[name]
    )
    shuffled_latch = test_latch[permutation]
    shuffled_evidence, shuffled_coverage = latch_tree_evidence(
        shuffled_latch, test_node_values, latch_trees
    )
    shuffled_logits = test_base + existing_test @ full_weights[:2] + shuffled_evidence * full_weights[2]
    shuffled_loss = bit_losses(test_y, shuffled_logits)

    choice_bits_per_character = float(test_choice.sum() / len(test_ids))
    parent_choice_bpc = float(np.mean(parent_loss))
    full_choice_bpc = float(np.mean(full_loss))
    latch_gain_choice = parent_choice_bpc - full_choice_bpc
    latch_gain_character = latch_gain_choice * choice_bits_per_character
    probability = composer.sigmoid(full_logits)
    node_logits = composer.base_logits(
        test_node_values, final_base_calibrations["JOINT"]
    )
    node_bpc = g401a.bpc(test_y, composer.sigmoid(node_logits))
    selected_public = [
        {
            "trigger": int(row["trigger"]),
            "value_bit": int(row["value_bit"]),
            "score": float(row["score"]),
            "train_read_rate": float(row["read_rate"]),
            "train_far64_rate": float(row["far64_rate"]),
        }
        for row in selected
    ]
    return {
        "arm": name,
        "choice_bits_per_character": choice_bits_per_character,
        "train_examples": len(train_y),
        "calibration_examples": len(cal_y),
        "test_examples": len(test_y),
        "selected_base_weights": {
            lane: float(base_weights[index])
            for index, lane in enumerate(residual.BASE_LANES)
        },
        "selected_parent_weights": {
            lane: float(parent_weights[index])
            for index, lane in enumerate(residual.RESIDUAL_LANES)
        },
        "selected_full_weights": {
            "WORD": float(full_weights[0]),
            "FAR": float(full_weights[1]),
            "LATCH": float(full_weights[2]),
        },
        "base_tune_choice_bit_bpc": base_tune_bpc,
        "parent_tune_choice_bit_bpc": parent_tune_bpc,
        "full_tune_choice_bit_bpc": full_tune_bpc,
        "parent_choice_bit_bpc": parent_choice_bpc,
        "full_choice_bit_bpc": full_choice_bpc,
        "parent_character_bpc": parent_choice_bpc * choice_bits_per_character,
        "full_character_bpc": full_choice_bpc * choice_bits_per_character,
        "latch_gain_choice_bit_bpc": latch_gain_choice,
        "latch_gain_character_bpc": latch_gain_character,
        "held_full_weights_without_latch_gain_choice_bit_bpc": float(
            np.mean(held_without_loss - full_loss)
        ),
        "accuracy": float(np.mean((probability >= 0.5) == test_y)),
        "grammar_node_choice_bit_bpc": node_bpc,
        "base_test_coverage": base_test_coverage,
        "parent_test_coverage": existing_test_coverage,
        "latch_tree_coverage": latch_test_coverage,
        "latch_tune_coverage": latch_tune_coverage,
        "existing_tune_coverage": existing_tune_coverage,
        "base_split_counts": {
            lane: sum(tree["split_count"] for tree in final_base_trees[lane].values())
            for lane in residual.BASE_LANES
        },
        "parent_split_counts": {
            lane: sum(tree["split_count"] for tree in existing_trees[lane].values())
            for lane in residual.RESIDUAL_LANES
        },
        "latch_split_count": sum(tree["split_count"] for tree in latch_trees.values()),
        "selected_latches": selected_public,
        "selection_audit": selection_audit,
        "latch_state_audits": {
            "train": train_latch_audit,
            "calibration": cal_latch_audit,
            "test": test_latch_audit,
        },
        "causal_latch_audit": {
            "parent_minus_full": causal.block_ci(parent_loss - full_loss),
            "held_full_weights_without_latch_minus_full": causal.block_ci(
                held_without_loss - full_loss
            ),
            "node_conditional_shuffle_minus_full": causal.block_ci(
                shuffled_loss - full_loss
            ),
            "shuffled_latch_tree_coverage": shuffled_coverage,
        },
        "finite": bool(
            np.isfinite(parent_loss).all()
            and np.isfinite(full_loss).all()
            and np.isfinite(shuffled_loss).all()
        ),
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
    parser.add_argument("--latches", type=int, default=64)
    parser.add_argument("--latch-minimum-gap", type=int, default=9)
    parser.add_argument("--latch-far-gap", type=int, default=64)
    parser.add_argument("--latch-minimum-coverage", type=float, default=0.01)
    parser.add_argument("--latch-minimum-reads", type=int, default=512)
    parser.add_argument("--latch-mdl-penalty", type=float, default=4.0)
    parser.add_argument("--latch-max-per-trigger", type=int, default=4)
    parser.add_argument("--latch-max-per-value", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if not DESIGN.exists():
        raise FileNotFoundError(DESIGN)
    if args.latches != 64 or args.latch_minimum_gap != 9 or args.latch_far_gap != 64:
        raise ValueError("registered latch contract changed")
    started = time.perf_counter()
    invariant = latch_invariant_self_test()
    if not invariant["pass"]:
        raise RuntimeError(f"latch invariant failed: {invariant}")

    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[:1_000_000], minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED, True
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, TOKEN_SEED, False
    )
    specials = [character for character in chars if not g712.is_hangul(character)]
    grammar = base.LegalGrammar(specials)
    mappings = {
        "TRUE": (true_codes, true_lengths, true_audit),
        "SHUFFLE": (shuffle_codes, shuffle_lengths, shuffle_audit),
        "TOKEN": (token_codes, token_lengths, token_audit),
    }
    frame_tables = {}
    frame_audits = {}
    for name, (codes, lengths, _) in mappings.items():
        frames, valid, mapped = frames_for_codewords(codes, lengths, grammar)
        frame_tables[name] = (frames, valid)
        frame_audits[name] = {
            "multiset_sha256": frame_multiset_sha256(frames, valid),
            "frame_sha256": array_sha256(frames),
            "valid_sha256": array_sha256(valid),
            "mapped_legal_sha256": array_sha256(mapped),
            "valid_rows": int(np.sum(valid)),
        }
    frame_multiset_equal = len({
        row["multiset_sha256"] for row in frame_audits.values()
    }) == 1
    hangul_rows = np.asarray(
        [g712.is_hangul(character) for character in chars], dtype=np.bool_
    )
    control_moved = {
        name: float(np.mean(np.any(
            frame_tables[name][0][hangul_rows]
            != frame_tables["TRUE"][0][hangul_rows], axis=1
        )))
        for name in ("SHUFFLE", "TOKEN")
    }

    train_ids = all_train[: args.train_chars]
    calibration_ids = all_train[
        args.train_chars : args.train_chars + args.calibration_chars
    ]
    test_ids = all_val[: args.test_chars]
    descriptors = aligned.feature_descriptors(args.max_back, args.slot_bits)
    columns = composer.lane_columns(descriptors)

    arms = {}
    for name, (codes, lengths, _) in mappings.items():
        frames, valid = frame_tables[name]
        arms[name] = fit_arm(
            name, train_ids, calibration_ids, test_ids,
            codes, lengths, frames, valid, grammar,
            descriptors, columns, args,
        )

    true_gain = float(arms["TRUE"]["latch_gain_character_bpc"])
    shuffle_gain = float(arms["SHUFFLE"]["latch_gain_character_bpc"])
    token_gain = float(arms["TOKEN"]["latch_gain_character_bpc"])
    gates = {
        "true_latch_gain_ge_0_10_bpc": true_gain >= 0.10,
        "true_minus_shuffle_latch_gain_ge_0_02_bpc": true_gain - shuffle_gain >= 0.02,
        "true_minus_token_latch_gain_ge_0_02_bpc": true_gain - token_gain >= 0.02,
        "true_latch_weight_positive": arms["TRUE"]["selected_full_weights"]["LATCH"] > 0.0,
        "true_node_shuffle_ci95_low_positive": (
            arms["TRUE"]["causal_latch_audit"]["node_conditional_shuffle_minus_full"]["ci95_low"] > 0.0
        ),
        "true_far64_union_rate_ge_0_01": (
            arms["TRUE"]["latch_state_audits"]["test"]["far64_union_rate"] >= 0.01
        ),
        "latch_invariant_exact": invariant["mismatches"] == 0,
        "frame_multiset_equal": frame_multiset_equal,
        "controls_fully_moved": all(value == 1.0 for value in control_moved.values()),
        "all_finite": all(bool(row["finite"]) for row in arms.values()),
    }
    verdict = (
        "PASS_CANONICAL_EVENT_LATCH_CIRCUIT__OPEN_1M"
        if all(gates.values())
        else "KILL_CANONICAL_EVENT_LATCH_CIRCUIT"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "configuration": {
            key: value for key, value in vars(args).items()
            if key not in {"cache", "output"}
        } | {
            "cache": str(args.cache.resolve()),
            "output": str(args.output.resolve()),
            "frame_bits": FRAME_BITS,
            "latch_state_bits": args.latches * 9,
            "external_pretrained_model_weight_embedding_teacher": False,
            "device": "cpu_integer_boolean_and_float_leaf_scores",
        },
        "algorithm": {
            "state": "raw256 plus 64 exact canonical change-triggered last-value latches",
            "write": "fixed XOR event and exact HOLD/WRITE MUX",
            "learning": "grammar-node-centered OOF Newton gain selects 64 of 3306 latch circuits",
            "output": "C5X legal GLIM grammar bit-law plus calibrated latch residual",
            "forbidden": "no ledger pointer ring attention embedding dense hidden STE",
        },
        "invariant": invariant,
        "frame_audits": frame_audits,
        "frame_multiset_equal": frame_multiset_equal,
        "control_moved_rate": control_moved,
        "arms": arms,
        "comparisons": {
            "true_latch_gain_character_bpc": true_gain,
            "shuffle_latch_gain_character_bpc": shuffle_gain,
            "token_latch_gain_character_bpc": token_gain,
            "true_minus_shuffle_latch_gain_bpc": true_gain - shuffle_gain,
            "true_minus_token_latch_gain_bpc": true_gain - token_gain,
            "shuffle_final_minus_true_final_bpc": (
                arms["SHUFFLE"]["full_character_bpc"] - arms["TRUE"]["full_character_bpc"]
            ),
            "token_final_minus_true_final_bpc": (
                arms["TOKEN"]["full_character_bpc"] - arms["TRUE"]["full_character_bpc"]
            ),
        },
        "gates": gates,
        "claim_boundary": (
            "single 100K mechanism falsification; not a complete model, scaling result, "
            "Transformer comparison, or GLIM4-02"
        ),
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "design_sha256": sha256_file(DESIGN),
            "cache_sha256": sha256_file(args.cache),
            "train_ids_sha256": array_sha256(train_ids),
            "calibration_ids_sha256": array_sha256(calibration_ids),
            "test_ids_sha256": array_sha256(test_ids),
            "true_code_audit": true_audit,
            "shuffle_code_audit": shuffle_audit,
            "token_code_audit": token_audit,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json(args.output, result)
    print(json.dumps({
        "verdict": verdict,
        "comparisons": result["comparisons"],
        "gates": gates,
        "elapsed_seconds": result["elapsed_seconds"],
        "output": str(args.output.resolve()),
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
