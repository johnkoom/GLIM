#!/usr/bin/env python3
"""Partial GLIM component-tape association at exact legal joint logits."""

from __future__ import annotations

import argparse
import gc
import hashlib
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
import GLIM4_01_WORD_BIT_PATH_LENGTH_MATCHED_AUDIT as matched
import GLIM4_01_WORD_BIT_PATH_SHARING_AUDIT as path_audit
import GLIM4_01_WORD_PATH_RESIDUAL_LOCAL as parent
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
MODEL_MODES = np.asarray([0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.int64)
MODEL_WEIGHTS = np.asarray([0.0, 0.125, 0.25, 0.5, 0.125, 0.25, 0.5, 0.125, 0.25, 0.5], dtype=np.float64)
CHO_WIDTH = 21
JUNG_WIDTH = 14
CHO_MASK = np.uint64((1 << 63) - 1)
JUNG_MASK = np.uint64((1 << 56) - 1)
MAX_COMPONENT_TABLE_BYTES = 512 * 1024 * 1024


def component_fields(
    codes: np.ndarray, lengths: np.ndarray, boundary: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    cho = np.zeros(len(codes), dtype=np.uint32)
    jung = np.zeros(len(codes), dtype=np.uint16)
    failures = 0
    for token in range(len(codes)):
        if boundary[token]:
            continue
        length = int(lengths[token])
        bits = format(int(codes[token]), f"0{length}b")
        try:
            if not bits or bits[0] != "1":
                raise ValueError("Hangul code lacks flag")
            cursor = 1
            cho_length = int(bits[cursor:cursor + 5], 2)
            cursor += 5
            cho_payload = bits[cursor:cursor + cho_length]
            cursor += cho_length
            jung_length = int(bits[cursor:cursor + 4], 2)
            cursor += 4
            jung_payload = bits[cursor:cursor + jung_length]
            cursor += jung_length
            jong_length = int(bits[cursor:cursor + 5], 2)
            cursor += 5 + jong_length
            if cursor != len(bits):
                raise ValueError("trailing bits")
            cho_payload_value = int(cho_payload, 2) if cho_payload else 0
            jung_payload_value = int(jung_payload, 2) if jung_payload else 0
            cho[token] = np.uint32((cho_length << 16) | (cho_payload_value << (16 - cho_length)))
            jung[token] = np.uint16((jung_length << 10) | (jung_payload_value << (10 - jung_length)))
        except (ValueError, IndexError):
            failures += 1
    pairs = np.stack((cho.astype(np.uint64), jung.astype(np.uint64)), axis=1)
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    return cho, jung, {
        "parse_failures": failures,
        "field_pairs_sha256": hashlib.sha256(np.ascontiguousarray(pairs[order]).tobytes()).hexdigest(),
        "cho_sha256": provenance.array_sha256(cho),
        "jung_sha256": provenance.array_sha256(jung),
    }


@njit
def output_pack(code: np.uint64, length: int) -> np.uint64:
    return (np.uint64(length) << np.uint64(56)) | code


@njit
def locate_pair(
    context_keys: np.ndarray,
    output_keys: np.ndarray,
    used: np.ndarray,
    context: np.uint64,
    output: np.uint64,
    mask: int,
) -> tuple:
    hashed = g712.mix64(context ^ g712.mix64(output ^ np.uint64(0x9E3779B97F4A7C15)))
    slot = np.int64(hashed & np.uint64(mask))
    for _ in range(8):
        if used[slot] == 0:
            return int(slot), False
        if context_keys[slot] == context and output_keys[slot] == output:
            return int(slot), True
        slot = (slot + np.int64(1)) & np.int64(mask)
    return -1, False


@njit
def increment_lane(
    context: np.uint64,
    output: np.uint64,
    pair_context: np.ndarray,
    pair_output: np.ndarray,
    pair_used: np.ndarray,
    pair_count: np.ndarray,
    context_keys: np.ndarray,
    context_used: np.ndarray,
    context_count: np.ndarray,
) -> tuple:
    context_inserted = 0
    pair_inserted = 0
    context_dropped = 0
    pair_dropped = 0
    context_slot, context_found = g712.locate_slot(
        context_keys, context_used, context, len(context_keys) - 1,
    )
    if context_slot < 0:
        context_dropped = 1
    else:
        if not context_found:
            context_used[context_slot] = 1
            context_keys[context_slot] = context
            context_inserted = 1
        context_count[context_slot] += 1
    pair_slot, pair_found = locate_pair(
        pair_context, pair_output, pair_used, context, output, len(pair_context) - 1,
    )
    if pair_slot < 0:
        pair_dropped = 1
    else:
        if not pair_found:
            pair_used[pair_slot] = 1
            pair_context[pair_slot] = context
            pair_output[pair_slot] = output
            pair_inserted = 1
        pair_count[pair_slot] += 1
    return 1, context_inserted, pair_inserted, context_dropped, 0, pair_dropped


@njit
def train_component_tables(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    boundary: np.ndarray,
    cho_fields: np.ndarray,
    jung_fields: np.ndarray,
    pair_bits: int,
    context_bits: int,
) -> tuple:
    pair_size = 1 << pair_bits
    context_size = 1 << context_bits
    cho_pair_context = np.zeros(pair_size, dtype=np.uint64)
    cho_pair_output = np.zeros(pair_size, dtype=np.uint64)
    cho_pair_used = np.zeros(pair_size, dtype=np.uint8)
    cho_pair_count = np.zeros(pair_size, dtype=np.uint32)
    jung_pair_context = np.zeros(pair_size, dtype=np.uint64)
    jung_pair_output = np.zeros(pair_size, dtype=np.uint64)
    jung_pair_used = np.zeros(pair_size, dtype=np.uint8)
    jung_pair_count = np.zeros(pair_size, dtype=np.uint32)
    cho_context_keys = np.zeros(context_size, dtype=np.uint64)
    cho_context_used = np.zeros(context_size, dtype=np.uint8)
    cho_context_count = np.zeros(context_size, dtype=np.uint32)
    jung_context_keys = np.zeros(context_size, dtype=np.uint64)
    jung_context_used = np.zeros(context_size, dtype=np.uint8)
    jung_context_count = np.zeros(context_size, dtype=np.uint32)
    cho_stats = np.zeros(6, dtype=np.int64)
    jung_stats = np.zeros(6, dtype=np.int64)
    cho_history = np.uint64(0)
    jung_history = np.uint64(0)
    word_depth = 0

    for raw in ids:
        token = int(raw)
        packed_output = output_pack(codes[token], int(lengths[token]))
        if word_depth >= 3:
            delta = increment_lane(
                cho_history, packed_output,
                cho_pair_context, cho_pair_output, cho_pair_used, cho_pair_count,
                cho_context_keys, cho_context_used, cho_context_count,
            )
            for stat_index in range(6):
                cho_stats[stat_index] += delta[stat_index]
        if word_depth >= 4:
            delta = increment_lane(
                jung_history, packed_output,
                jung_pair_context, jung_pair_output, jung_pair_used, jung_pair_count,
                jung_context_keys, jung_context_used, jung_context_count,
            )
            for stat_index in range(6):
                jung_stats[stat_index] += delta[stat_index]
        if boundary[token]:
            cho_history = np.uint64(0)
            jung_history = np.uint64(0)
            word_depth = 0
        else:
            cho_history = ((cho_history << np.uint64(CHO_WIDTH)) | np.uint64(cho_fields[token])) & CHO_MASK
            jung_history = ((jung_history << np.uint64(JUNG_WIDTH)) | np.uint64(jung_fields[token])) & JUNG_MASK
            word_depth += 1
    return (
        cho_pair_context, cho_pair_output, cho_pair_used, cho_pair_count,
        cho_context_keys, cho_context_used, cho_context_count, cho_stats,
        jung_pair_context, jung_pair_output, jung_pair_used, jung_pair_count,
        jung_context_keys, jung_context_used, jung_context_count, jung_stats,
    )


@njit
def lookup_association(
    context: np.uint64,
    output: np.uint64,
    global_count: int,
    global_total: int,
    pair_context: np.ndarray,
    pair_output: np.ndarray,
    pair_used: np.ndarray,
    pair_count: np.ndarray,
    context_keys: np.ndarray,
    context_used: np.ndarray,
    context_count: np.ndarray,
) -> float:
    if global_count <= 0:
        return 0.0
    context_slot, context_found = g712.locate_slot(
        context_keys, context_used, context, len(context_keys) - 1,
    )
    if not context_found:
        return 0.0
    total = int(context_count[context_slot])
    pair_slot, pair_found = locate_pair(
        pair_context, pair_output, pair_used, context, output, len(pair_context) - 1,
    )
    if not pair_found:
        return 0.0
    count = int(pair_count[pair_slot])
    if count < 2 or total <= 0:
        return 0.0
    lift = math.log2((float(count) * float(global_total)) / (float(total) * float(global_count)))
    if lift <= 0.0:
        return 0.0
    return (float(count) / (float(count) + 4.0)) * lift


@njit
def score_component_grid(
    ids: np.ndarray,
    oov: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    token_terminals: np.ndarray,
    terminal_outputs: np.ndarray,
    terminal_global_counts: np.ndarray,
    global_total: int,
    boundary: np.ndarray,
    cho_fields: np.ndarray,
    jung_fields: np.ndarray,
    selected_positions: np.ndarray,
    parents: np.ndarray,
    edge_bits: np.ndarray,
    depths: np.ndarray,
    legal_terminals: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    base_stats: np.ndarray,
    cho_pair_context: np.ndarray,
    cho_pair_output: np.ndarray,
    cho_pair_used: np.ndarray,
    cho_pair_count: np.ndarray,
    cho_context_keys: np.ndarray,
    cho_context_used: np.ndarray,
    cho_context_count: np.ndarray,
    jung_pair_context: np.ndarray,
    jung_pair_output: np.ndarray,
    jung_pair_used: np.ndarray,
    jung_pair_count: np.ndarray,
    jung_context_keys: np.ndarray,
    jung_context_used: np.ndarray,
    jung_context_count: np.ndarray,
    model_modes: np.ndarray,
    model_weights: np.ndarray,
) -> tuple:
    node_base = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    terminal_cho = np.zeros(len(parents), dtype=np.float64)
    terminal_jung = np.zeros(len(parents), dtype=np.float64)
    losses = np.zeros(len(model_modes), dtype=np.float64)
    oov_losses = np.zeros(len(model_modes), dtype=np.float64)
    errors = np.zeros(len(model_modes), dtype=np.float64)
    rolling = np.uint64(0)
    bits_seen = 0
    cho_history = np.uint64(0)
    jung_history = np.uint64(0)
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
                    keys, used, long_zero, long_one, short_zero, short_one, base_stats,
                )
                probability = one if bit == 1 else 1.0 - one
                node_base[node] = node_base[parent_node] + math.log2(max(probability, 1e-30))
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)

            for terminal in legal_terminals:
                terminal_index = int(terminal)
                packed_output = terminal_outputs[terminal_index]
                global_count = int(terminal_global_counts[terminal_index])
                cho_boost = 0.0
                jung_boost = 0.0
                if word_depth >= 3:
                    cho_boost = lookup_association(
                        cho_history, packed_output, global_count, global_total,
                        cho_pair_context, cho_pair_output, cho_pair_used, cho_pair_count,
                        cho_context_keys, cho_context_used, cho_context_count,
                    )
                if word_depth >= 4:
                    jung_boost = lookup_association(
                        jung_history, packed_output, global_count, global_total,
                        jung_pair_context, jung_pair_output, jung_pair_used, jung_pair_count,
                        jung_context_keys, jung_context_used, jung_context_count,
                    )
                terminal_cho[terminal_index] = cho_boost
                terminal_jung[terminal_index] = jung_boost

            target_terminal = int(token_terminals[token])
            for model_index in range(len(model_modes)):
                mode = int(model_modes[model_index])
                weight = model_weights[model_index]
                maximum = -1.0e300
                for terminal in legal_terminals:
                    terminal_index = int(terminal)
                    boost = 0.0
                    if mode == 1 or mode == 3:
                        boost += terminal_cho[terminal_index]
                    if mode == 2 or mode == 3:
                        boost += terminal_jung[terminal_index]
                    value = node_base[terminal_index] + weight * boost
                    maximum = max(maximum, value)
                total_mass = 0.0
                for terminal in legal_terminals:
                    terminal_index = int(terminal)
                    boost = 0.0
                    if mode == 1 or mode == 3:
                        boost += terminal_cho[terminal_index]
                    if mode == 2 or mode == 3:
                        boost += terminal_jung[terminal_index]
                    value = node_base[terminal_index] + weight * boost
                    total_mass += 2.0 ** (value - maximum)
                mass = maximum + math.log2(total_mass)
                target_boost = 0.0
                if mode == 1 or mode == 3:
                    target_boost += terminal_cho[target_terminal]
                if mode == 2 or mode == 3:
                    target_boost += terminal_jung[target_terminal]
                target_value = node_base[target_terminal] + weight * target_boost
                current_loss = -target_value + mass
                losses[model_index] += current_loss
                if oov[position]:
                    oov_losses[model_index] += current_loss
                normalized = 0.0
                for terminal in legal_terminals:
                    terminal_index = int(terminal)
                    boost = 0.0
                    if mode == 1 or mode == 3:
                        boost += terminal_cho[terminal_index]
                    if mode == 2 or mode == 3:
                        boost += terminal_jung[terminal_index]
                    value = node_base[terminal_index] + weight * boost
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
        if boundary[token]:
            cho_history = np.uint64(0)
            jung_history = np.uint64(0)
            word_depth = 0
        else:
            cho_history = ((cho_history << np.uint64(CHO_WIDTH)) | np.uint64(cho_fields[token])) & CHO_MASK
            jung_history = ((jung_history << np.uint64(JUNG_WIDTH)) | np.uint64(jung_fields[token])) & JUNG_MASK
            word_depth += 1
    return losses, oov_losses, cursor, oov_count, errors


def terminal_metadata(
    train: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    legal_codes: np.ndarray,
    legal_lengths: np.ndarray,
    legal_terminals: np.ndarray,
    parents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    token_terminals = g714.token_terminal_nodes(
        codes, lengths, legal_codes, legal_lengths, legal_terminals,
    )
    outputs = np.zeros(len(parents), dtype=np.uint64)
    counts = np.zeros(len(parents), dtype=np.uint64)
    for code, length, terminal in zip(legal_codes, legal_lengths, legal_terminals):
        outputs[int(terminal)] = (np.uint64(length) << np.uint64(56)) | np.uint64(code)
    token_counts = np.bincount(train.astype(np.int64), minlength=len(codes))
    for token, count in enumerate(token_counts):
        counts[int(token_terminals[token])] = np.uint64(count)
    return token_terminals, outputs, counts


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    test_oov: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    boundary: np.ndarray,
    cho_fields: np.ndarray,
    jung_fields: np.ndarray,
    legal: tuple,
    calibration_positions: np.ndarray,
    test_positions: np.ndarray,
    table_bits: int,
    pair_bits: int,
    context_bits: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[CTA-{name}] train order64 table=2^{table_bits}", flush=True)
    base_tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *base_arrays, base_stats = base_tables
    print(f"[CTA-{name}] train CHO3/JUNG4 association tables", flush=True)
    component_tables = train_component_tables(
        train, codes, lengths, boundary, cho_fields, jung_fields, pair_bits, context_bits,
    )
    (
        cho_pair_context, cho_pair_output, cho_pair_used, cho_pair_count,
        cho_context_keys, cho_context_used, cho_context_count, cho_stats,
        jung_pair_context, jung_pair_output, jung_pair_used, jung_pair_count,
        jung_context_keys, jung_context_used, jung_context_count, jung_stats,
    ) = component_tables
    legal_codes, legal_lengths, parents, edge_bits, depths, legal_terminals = legal
    token_terminals, terminal_outputs, terminal_counts = terminal_metadata(
        train, codes, lengths, legal_codes, legal_lengths, legal_terminals, parents,
    )
    calibration_oov = np.zeros(len(calibration), dtype=np.uint8)
    score_args = (
        codes, lengths, token_terminals, terminal_outputs, terminal_counts, len(train),
        boundary, cho_fields, jung_fields, parents, edge_bits, depths, legal_terminals,
        *base_arrays, base_stats,
        cho_pair_context, cho_pair_output, cho_pair_used, cho_pair_count,
        cho_context_keys, cho_context_used, cho_context_count,
        jung_pair_context, jung_pair_output, jung_pair_used, jung_pair_count,
        jung_context_keys, jung_context_used, jung_context_count,
        MODEL_MODES, MODEL_WEIGHTS,
    )
    calibration_scores = score_component_grid(
        calibration, calibration_oov, *score_args[:9], calibration_positions, *score_args[9:],
    )
    calibration_losses = calibration_scores[0]
    selected_index = min(
        range(len(MODEL_MODES)),
        key=lambda index: (calibration_losses[index], MODEL_WEIGHTS[index], MODEL_MODES[index]),
    )
    test_scores = score_component_grid(
        test, test_oov, *score_args[:9], test_positions, *score_args[9:],
    )
    losses, oov_losses, count, oov_count, errors = test_scores
    labels = [
        "base" if MODEL_MODES[index] == 0 else
        f"{'CHO3' if MODEL_MODES[index] == 1 else 'JUNG4' if MODEL_MODES[index] == 2 else 'BOTH'}@{float(MODEL_WEIGHTS[index])}"
        for index in range(len(MODEL_MODES))
    ]
    table_arrays = [
        cho_pair_context, cho_pair_output, cho_pair_used, cho_pair_count,
        cho_context_keys, cho_context_used, cho_context_count,
        jung_pair_context, jung_pair_output, jung_pair_used, jung_pair_count,
        jung_context_keys, jung_context_used, jung_context_count,
    ]
    component_bytes = int(sum(array.nbytes for array in table_arrays))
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
        "component_table_bytes": component_bytes,
        "cho_events": int(cho_stats[0]),
        "cho_context_load": float(np.count_nonzero(cho_context_used) / len(cho_context_used)),
        "cho_pair_load": float(np.count_nonzero(cho_pair_used) / len(cho_pair_used)),
        "cho_context_drop_rate": float(cho_stats[3] / max(cho_stats[0], 1)),
        "cho_pair_drop_rate": float(cho_stats[5] / max(cho_stats[0], 1)),
        "jung_events": int(jung_stats[0]),
        "jung_context_load": float(np.count_nonzero(jung_context_used) / len(jung_context_used)),
        "jung_pair_load": float(np.count_nonzero(jung_pair_used) / len(jung_pair_used)),
        "jung_context_drop_rate": float(jung_stats[3] / max(jung_stats[0], 1)),
        "jung_pair_drop_rate": float(jung_stats[5] / max(jung_stats[0], 1)),
        "hash_load": float(base_stats[0] / (1 << table_bits)),
        "hash_drop_rate": float(
            base_stats[2] / max(int(base_stats[0] + base_stats[1] + base_stats[2]), 1)
        ),
        "finite": bool(
            np.isfinite(calibration_losses).all() and np.isfinite(losses).all()
            and np.isfinite(oov_losses).all() and np.isfinite(errors).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del base_tables, base_arrays, base_stats, component_tables
    gc.collect()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--table-bits", type=int, required=True)
    parser.add_argument("--pair-bits", type=int, default=23)
    parser.add_argument("--context-bits", type=int, default=20)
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
    true_cho, true_jung, true_field_audit = component_fields(true_codes, true_lengths, boundary)
    control_cho, control_jung, control_field_audit = component_fields(
        control_codes, control_lengths, boundary,
    )
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    parents, edge_bits, depths, terminals = g714.build_trie(legal_codes, legal_lengths)
    legal = (legal_codes, legal_lengths, parents, edge_bits, depths, terminals)
    arms = {
        "TRUE": run_arm(
            "TRUE", train, calibration, test, test_oov, true_codes, true_lengths,
            boundary, true_cho, true_jung, legal, calibration_positions,
            test_positions, args.table_bits, args.pair_bits, args.context_bits,
        ),
        "LENGTH_MATCHED": run_arm(
            "LENGTH_MATCHED", train, calibration, test, test_oov,
            control_codes, control_lengths, boundary, control_cho, control_jung,
            legal, calibration_positions, test_positions, args.table_bits,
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
    component_loads = [
        row[key] for row in arms.values()
        for key in ("cho_context_load", "cho_pair_load", "jung_context_load", "jung_pair_load")
    ]
    component_drops = [
        row[key] for row in arms.values()
        for key in ("cho_context_drop_rate", "cho_pair_drop_rate", "jung_context_drop_rate", "jung_pair_drop_rate")
    ]
    gates = {
        "true_gain_ge_0_10": arms["TRUE"]["gain_over_base_projected_bpc"] >= 0.10,
        "ownership_ge_0_10": comparison["matched_minus_true_combined_bpc"] >= 0.10,
        "oov_ownership_if_enough_samples": (
            not enough_oov or comparison["matched_minus_true_combined_oov_bpc"] >= 0.10
        ),
        "normalization_error_le_1e_9": max(
            row["normalization_error_max"] for row in arms.values()
        ) <= 1e-9,
        "component_load_lt_0_85": max(component_loads) < 0.85,
        "component_drop_lt_0_10": max(component_drops) < 0.10,
        "component_table_le_512MiB": arms["TRUE"]["component_table_bytes"] <= MAX_COMPONENT_TABLE_BYTES,
        "base_hash_load_lt_0_85": all(row["hash_load"] < 0.85 for row in arms.values()),
        "base_hash_drop_lt_0_10": all(row["hash_drop_rate"] < 0.10 for row in arms.values()),
        "field_parse_zero": true_field_audit["parse_failures"] == 0 and control_field_audit["parse_failures"] == 0,
        "field_pair_multiset_equal": true_field_audit["field_pairs_sha256"] == control_field_audit["field_pairs_sha256"],
        "matched_lengths_identical": bool(control_audit["per_character_lengths_identical"]),
        "matched_pair_multiset_equal": bool(control_audit["pair_multiset_equal"]),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_COMPONENT_TAPE_ASSOCIATION_NEXT_SCALE" if all(gates.values()) else "FAIL_COMPONENT_TAPE_ASSOCIATION"
    result = {
        "schema": "GLIM4_01_COMPONENT_TAPE_ASSOCIATION_V1",
        "verdict": verdict,
        "configuration": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "models": [int(value) for value in MODEL_MODES],
            "weights": MODEL_WEIGHTS.tolist(),
        },
        "word_audit": word_audit,
        "legal_audit": legal_audit,
        "arms": arms,
        "comparison": comparison,
        "oov_gate_active": enough_oov,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(ROOT / "GLIM4_01_COMPONENT_TAPE_ASSOCIATION_사전설계.md"),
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
        f"[CTA] train={args.train_chars:,} base={arms['TRUE']['base_projected_bpc']:.6f} "
        f"component={arms['TRUE']['combined_projected_bpc']:.6f} "
        f"gain={arms['TRUE']['gain_over_base_projected_bpc']:+.6f} "
        f"ownership={comparison['matched_minus_true_combined_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
