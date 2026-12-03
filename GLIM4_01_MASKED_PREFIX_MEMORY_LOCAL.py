#!/usr/bin/env python3
"""GLIM masked word-prefix association at exact legal joint logits."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_01_COMPONENT_TAPE_ASSOCIATION_LOCAL as component
import GLIM4_01_RELATION_JOINT_PRIOR_LOCAL as relation
import GLIM4_01_WORD_BIT_PATH_LENGTH_MATCHED_AUDIT as matched
import GLIM4_01_WORD_BIT_PATH_SHARING_AUDIT as path_audit
import GLIM4_01_WORD_PATH_RESIDUAL_LOCAL as parent
import GLIM4_01_WORD_TYPE_PATH_JOINT_LOCAL as type_path
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
WEIGHT_GRID = np.asarray([0.25, 0.5, 1.0], dtype=np.float64)
MODEL_MODES = np.concatenate((
    np.asarray([0], dtype=np.int64),
    np.repeat(np.asarray([1, 2, 3, 4], dtype=np.int64), len(WEIGHT_GRID)),
))
MODEL_WEIGHTS = np.concatenate((np.asarray([0.0]), np.tile(WEIGHT_GRID, 4))).astype(np.float64)
LANE_MASK = np.uint64((1 << 62) - 1)
MAX_PREFIX_TABLE_BYTES = 512 * 1024 * 1024


@njit
def update_prefix(state: np.uint64, chunk: np.uint64, salt: np.uint64) -> np.uint64:
    return g712.mix64(state ^ g712.mix64(chunk ^ salt))


@njit
def tagged_context(state: np.uint64, lane: int) -> np.uint64:
    return (np.uint64(lane) << np.uint64(62)) | (state & LANE_MASK)


@njit
def train_masked_prefix_tables(
    flat: np.ndarray,
    offsets: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    cho: np.ndarray,
    jung: np.ndarray,
    jong: np.ndarray,
    valid: np.ndarray,
    pair_bits: int,
    context_bits: int,
) -> tuple:
    pair_size = 1 << pair_bits
    context_size = 1 << context_bits
    pair_context = np.zeros(pair_size, dtype=np.uint64)
    pair_output = np.zeros(pair_size, dtype=np.uint64)
    pair_used = np.zeros(pair_size, dtype=np.uint8)
    pair_count = np.zeros(pair_size, dtype=np.uint32)
    context_keys = np.zeros(context_size, dtype=np.uint64)
    context_used = np.zeros(context_size, dtype=np.uint8)
    context_count = np.zeros(context_size, dtype=np.uint32)
    stats = np.zeros(6, dtype=np.int64)
    salts = (
        np.uint64(0x243F6A8885A308D3),
        np.uint64(0x13198A2E03707344),
        np.uint64(0xA4093822299F31D0),
    )
    seeds = (
        np.uint64(0x082EFA98EC4E6C89),
        np.uint64(0x452821E638D01377),
        np.uint64(0xBE5466CF34E90C6C),
    )
    for segment_index in range(len(offsets) - 1):
        states = [seeds[0], seeds[1], seeds[2]]
        depth = 0
        start = int(offsets[segment_index])
        stop = int(offsets[segment_index + 1])
        for position in range(start, stop):
            token = int(flat[position])
            packed_output = component.output_pack(codes[token], int(lengths[token]))
            if depth >= 1:
                for lane_index in range(3):
                    delta = component.increment_lane(
                        tagged_context(states[lane_index], lane_index + 1), packed_output,
                        pair_context, pair_output, pair_used, pair_count,
                        context_keys, context_used, context_count,
                    )
                    for stat_index in range(6):
                        stats[stat_index] += delta[stat_index]
            if valid[token] != 0:
                chunks = (
                    (np.uint64(cho[token]) << np.uint64(14)) | np.uint64(jung[token]),
                    (np.uint64(jung[token]) << np.uint64(23)) | np.uint64(jong[token]),
                    (np.uint64(cho[token]) << np.uint64(23)) | np.uint64(jong[token]),
                )
                for lane_index in range(3):
                    states[lane_index] = update_prefix(states[lane_index], chunks[lane_index], salts[lane_index])
                depth += 1
    return (
        pair_context, pair_output, pair_used, pair_count,
        context_keys, context_used, context_count, stats,
    )


@njit
def conditional_residual(
    context_key: np.uint64,
    packed_output: np.uint64,
    base_probability: float,
    pair_context: np.ndarray,
    pair_output: np.ndarray,
    pair_used: np.ndarray,
    pair_count: np.ndarray,
    context_keys: np.ndarray,
    context_used: np.ndarray,
    context_count: np.ndarray,
) -> float:
    context_slot, context_found = g712.locate_slot(
        context_keys, context_used, context_key, len(context_keys) - 1,
    )
    if not context_found:
        return 0.0
    pair_slot, pair_found = component.locate_pair(
        pair_context, pair_output, pair_used, context_key, packed_output, len(pair_context) - 1,
    )
    if not pair_found:
        return 0.0
    count = int(pair_count[pair_slot])
    total = int(context_count[context_slot])
    if count < 2 or total <= 0:
        return 0.0
    conditional = float(count) / float(total)
    ratio = conditional / max(base_probability, 1e-30)
    if ratio <= 1.0:
        return 0.0
    return (float(count) / (float(count) + 4.0)) * math.log2(ratio)


@njit
def score_masked_prefix_grid(
    ids: np.ndarray,
    oov: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    token_terminals: np.ndarray,
    terminal_outputs: np.ndarray,
    boundary: np.ndarray,
    cho: np.ndarray,
    jung: np.ndarray,
    jong: np.ndarray,
    valid: np.ndarray,
    selected_positions: np.ndarray,
    parents: np.ndarray,
    edge_bits: np.ndarray,
    depths: np.ndarray,
    legal_terminals: np.ndarray,
    base_keys: np.ndarray,
    base_used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    base_stats: np.ndarray,
    pair_context: np.ndarray,
    pair_output: np.ndarray,
    pair_used: np.ndarray,
    pair_count: np.ndarray,
    context_keys: np.ndarray,
    context_used: np.ndarray,
    context_count: np.ndarray,
    model_modes: np.ndarray,
    model_weights: np.ndarray,
) -> tuple:
    node_base = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    terminal_residuals = np.zeros((3, len(parents)), dtype=np.float64)
    losses = np.zeros(len(model_modes), dtype=np.float64)
    oov_losses = np.zeros(len(model_modes), dtype=np.float64)
    errors = np.zeros(len(model_modes), dtype=np.float64)
    rolling = np.uint64(0)
    bits_seen = 0
    salts = (
        np.uint64(0x243F6A8885A308D3),
        np.uint64(0x13198A2E03707344),
        np.uint64(0xA4093822299F31D0),
    )
    states = [
        np.uint64(0x082EFA98EC4E6C89),
        np.uint64(0x452821E638D01377),
        np.uint64(0xBE5466CF34E90C6C),
    ]
    word_depth = 0
    cursor = 0
    oov_count = 0

    for position in range(len(ids)):
        token = int(ids[position])
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
            node_base[0] = 0.0
            node_rolling[0] = rolling
            for node in range(1, len(parents)):
                parent_node = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent_node]
                one = g714.probability_one(
                    parent_rolling, bits_seen + int(depths[parent_node]),
                    base_keys, base_used, long_zero, long_one,
                    short_zero, short_one, base_stats,
                )
                probability = one if bit == 1 else 1.0 - one
                node_base[node] = node_base[parent_node] + math.log2(max(probability, 1e-30))
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)
            base_maximum = -1.0e300
            for terminal in legal_terminals:
                base_maximum = max(base_maximum, node_base[int(terminal)])
            base_sum = 0.0
            for terminal in legal_terminals:
                base_sum += 2.0 ** (node_base[int(terminal)] - base_maximum)
            base_mass = base_maximum + math.log2(base_sum)

            for terminal in legal_terminals:
                terminal_index = int(terminal)
                base_probability = 2.0 ** (node_base[terminal_index] - base_mass)
                packed_output = terminal_outputs[terminal_index]
                for lane_index in range(3):
                    value = 0.0
                    if word_depth >= 1:
                        value = conditional_residual(
                            tagged_context(states[lane_index], lane_index + 1), packed_output,
                            base_probability, pair_context, pair_output, pair_used, pair_count,
                            context_keys, context_used, context_count,
                        )
                    terminal_residuals[lane_index, terminal_index] = value

            target_terminal = int(token_terminals[token])
            for model_index in range(len(model_modes)):
                mode = int(model_modes[model_index])
                weight = model_weights[model_index]
                maximum = -1.0e300
                for terminal in legal_terminals:
                    terminal_index = int(terminal)
                    residual = 0.0
                    if mode >= 1 and mode <= 3:
                        residual = terminal_residuals[mode - 1, terminal_index]
                    elif mode == 4:
                        residual = (
                            terminal_residuals[0, terminal_index]
                            + terminal_residuals[1, terminal_index]
                            + terminal_residuals[2, terminal_index]
                        )
                    value = node_base[terminal_index] + weight * residual
                    maximum = max(maximum, value)
                total_mass = 0.0
                for terminal in legal_terminals:
                    terminal_index = int(terminal)
                    residual = 0.0
                    if mode >= 1 and mode <= 3:
                        residual = terminal_residuals[mode - 1, terminal_index]
                    elif mode == 4:
                        residual = (
                            terminal_residuals[0, terminal_index]
                            + terminal_residuals[1, terminal_index]
                            + terminal_residuals[2, terminal_index]
                        )
                    value = node_base[terminal_index] + weight * residual
                    total_mass += 2.0 ** (value - maximum)
                mass = maximum + math.log2(total_mass)
                target_residual = 0.0
                if mode >= 1 and mode <= 3:
                    target_residual = terminal_residuals[mode - 1, target_terminal]
                elif mode == 4:
                    target_residual = (
                        terminal_residuals[0, target_terminal]
                        + terminal_residuals[1, target_terminal]
                        + terminal_residuals[2, target_terminal]
                    )
                target_value = node_base[target_terminal] + weight * target_residual
                current_loss = -target_value + mass
                losses[model_index] += current_loss
                if oov[position]:
                    oov_losses[model_index] += current_loss
                normalized = 0.0
                for terminal in legal_terminals:
                    terminal_index = int(terminal)
                    residual = 0.0
                    if mode >= 1 and mode <= 3:
                        residual = terminal_residuals[mode - 1, terminal_index]
                    elif mode == 4:
                        residual = (
                            terminal_residuals[0, terminal_index]
                            + terminal_residuals[1, terminal_index]
                            + terminal_residuals[2, terminal_index]
                        )
                    value = node_base[terminal_index] + weight * residual
                    normalized += 2.0 ** (value - mass)
                errors[model_index] = max(errors[model_index], abs(normalized - 1.0))
            if oov[position]:
                oov_count += 1
            cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
        if valid[token] == 0:
            states[0] = np.uint64(0x082EFA98EC4E6C89)
            states[1] = np.uint64(0x452821E638D01377)
            states[2] = np.uint64(0xBE5466CF34E90C6C)
            word_depth = 0
        else:
            chunks = (
                (np.uint64(cho[token]) << np.uint64(14)) | np.uint64(jung[token]),
                (np.uint64(jung[token]) << np.uint64(23)) | np.uint64(jong[token]),
                (np.uint64(cho[token]) << np.uint64(23)) | np.uint64(jong[token]),
            )
            for lane_index in range(3):
                states[lane_index] = update_prefix(states[lane_index], chunks[lane_index], salts[lane_index])
            word_depth += 1
    return losses, oov_losses, cursor, oov_count, errors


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
    fields: tuple,
    legal: tuple,
    calibration_positions: np.ndarray,
    test_positions: np.ndarray,
    base_table_bits: int,
    pair_bits: int,
    context_bits: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    cho, jung, jong, fixed, valid = fields
    print(f"[MPM-{name}] train order64 table=2^{base_table_bits}", flush=True)
    base_tables = g713.train_tables_variable(train, codes, lengths, base_table_bits)
    *base_arrays, base_stats = base_tables
    print(f"[MPM-{name}] train type-normalized masked prefixes", flush=True)
    prefix_tables = train_masked_prefix_tables(
        flat_segments, segment_offsets, codes, lengths, cho, jung, jong, valid,
        pair_bits, context_bits,
    )
    pair_context, pair_output, pair_used, pair_count, context_keys, context_used, context_count, prefix_stats = prefix_tables
    legal_codes, legal_lengths, parents, edge_bits, depths, legal_terminals = legal
    token_terminals, terminal_outputs, _ = component.terminal_metadata(
        train, codes, lengths, legal_codes, legal_lengths, legal_terminals, parents,
    )
    calibration_oov = np.zeros(len(calibration), dtype=np.uint8)
    common_args = (
        codes, lengths, token_terminals, terminal_outputs, boundary, cho, jung, jong, valid,
        parents, edge_bits, depths, legal_terminals, *base_arrays, base_stats,
        pair_context, pair_output, pair_used, pair_count,
        context_keys, context_used, context_count, MODEL_MODES, MODEL_WEIGHTS,
    )
    calibration_scores = score_masked_prefix_grid(
        calibration, calibration_oov, *common_args[:9], calibration_positions, *common_args[9:],
    )
    calibration_losses = calibration_scores[0]
    selected_index = min(
        range(len(MODEL_MODES)),
        key=lambda index: (calibration_losses[index], MODEL_WEIGHTS[index], MODEL_MODES[index]),
    )
    test_scores = score_masked_prefix_grid(
        test, test_oov, *common_args[:9], test_positions, *common_args[9:],
    )
    losses, oov_losses, count, oov_count, errors = test_scores
    labels = [
        "base" if MODEL_MODES[index] == 0 else
        f"{'CJ' if MODEL_MODES[index] == 1 else 'JJ' if MODEL_MODES[index] == 2 else 'CO' if MODEL_MODES[index] == 3 else 'ALL'}@{float(MODEL_WEIGHTS[index])}"
        for index in range(len(MODEL_MODES))
    ]
    prefix_bytes = int(
        pair_context.nbytes + pair_output.nbytes + pair_used.nbytes + pair_count.nbytes
        + context_keys.nbytes + context_used.nbytes + context_count.nbytes
    )
    result = {
        "arm": name,
        "selected_mode": labels[selected_index],
        "calibration_projected_bpc_by_model": {
            labels[index]: float(calibration_losses[index] / calibration_scores[2])
            for index in range(len(labels))
        },
        "test_projected_bpc_by_model": {
            labels[index]: float(losses[index] / count) for index in range(len(labels))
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
        "prefix_table_bytes": prefix_bytes,
        "prefix_events": int(prefix_stats[0]),
        "context_load": float(np.count_nonzero(context_used) / len(context_used)),
        "pair_load": float(np.count_nonzero(pair_used) / len(pair_used)),
        "context_drop_rate": float(prefix_stats[3] / max(prefix_stats[0], 1)),
        "pair_drop_rate": float(prefix_stats[5] / max(prefix_stats[0], 1)),
        "hash_load": float(base_stats[0] / (1 << base_table_bits)),
        "hash_drop_rate": float(
            base_stats[2] / max(int(base_stats[0] + base_stats[1] + base_stats[2]), 1)
        ),
        "finite": bool(
            np.isfinite(calibration_losses).all() and np.isfinite(losses).all()
            and np.isfinite(oov_losses).all() and np.isfinite(errors).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del base_tables, base_arrays, base_stats, prefix_tables
    gc.collect()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--base-table-bits", type=int, required=True)
    parser.add_argument("--pair-bits", type=int, default=23)
    parser.add_argument("--context-bits", type=int, default=21)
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
    flat_segments, segment_offsets, segment_audit = type_path.unique_segments(train, boundary)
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
    true_fields_all = relation.fixed_fields(true_codes, true_lengths)
    control_fields_all = relation.fixed_fields(control_codes, control_lengths)
    true_fields = true_fields_all[:5]
    control_fields = control_fields_all[:5]
    true_field_audit = true_fields_all[5]
    control_field_audit = control_fields_all[5]
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    parents, edge_bits, depths, terminals = g714.build_trie(legal_codes, legal_lengths)
    legal = (legal_codes, legal_lengths, parents, edge_bits, depths, terminals)
    arms = {
        "TRUE": run_arm(
            "TRUE", train, flat_segments, segment_offsets, calibration, test, test_oov,
            true_codes, true_lengths, boundary, true_fields, legal, calibration_positions,
            test_positions, args.base_table_bits, args.pair_bits, args.context_bits,
        ),
        "LENGTH_MATCHED": run_arm(
            "LENGTH_MATCHED", train, flat_segments, segment_offsets, calibration, test,
            test_oov, control_codes, control_lengths, boundary, control_fields, legal,
            calibration_positions, test_positions, args.base_table_bits,
            args.pair_bits, args.context_bits,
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
        "prefix_load_lt_0_85": all(max(row["context_load"], row["pair_load"]) < 0.85 for row in arms.values()),
        "prefix_drop_lt_0_10": all(max(row["context_drop_rate"], row["pair_drop_rate"]) < 0.10 for row in arms.values()),
        "prefix_table_le_512MiB": arms["TRUE"]["prefix_table_bytes"] <= MAX_PREFIX_TABLE_BYTES,
        "base_hash_load_lt_0_85": all(row["hash_load"] < 0.85 for row in arms.values()),
        "base_hash_drop_lt_0_10": all(row["hash_drop_rate"] < 0.10 for row in arms.values()),
        "field_parse_zero": true_field_audit["parse_failures"] == 0 and control_field_audit["parse_failures"] == 0,
        "fixed_multiset_equal": true_field_audit["fixed_multiset_sha256"] == control_field_audit["fixed_multiset_sha256"],
        "matched_lengths_identical": bool(control_audit["per_character_lengths_identical"]),
        "matched_pair_multiset_equal": bool(control_audit["pair_multiset_equal"]),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_MASKED_PREFIX_MEMORY_NEXT_SCALE" if all(gates.values()) else "FAIL_MASKED_PREFIX_MEMORY"
    result = {
        "schema": "GLIM4_01_MASKED_PREFIX_MEMORY_V1",
        "verdict": verdict,
        "configuration": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "weights": WEIGHT_GRID.tolist(),
        },
        "word_audit": word_audit,
        "segment_audit": segment_audit,
        "legal_audit": legal_audit,
        "arms": arms,
        "comparison": comparison,
        "oov_gate_active": enough_oov,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(ROOT / "GLIM4_01_MASKED_PREFIX_MEMORY_사전설계.md"),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "matched_audit": control_audit,
            "true_field_audit": true_field_audit,
            "control_field_audit": control_field_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[MPM] train={args.train_chars:,} base={arms['TRUE']['base_projected_bpc']:.6f} "
        f"masked={arms['TRUE']['combined_projected_bpc']:.6f} "
        f"gain={arms['TRUE']['gain_over_base_projected_bpc']:+.6f} "
        f"ownership={comparison['matched_minus_true_combined_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
