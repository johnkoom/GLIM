#!/usr/bin/env python3
"""Multi-source GLIM XOR relation prior at exact legal joint logits."""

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
WEIGHT_GRID = np.asarray([0.03125, 0.0625, 0.125, 0.25], dtype=np.float64)
MODEL_MODES = np.concatenate((
    np.asarray([0], dtype=np.int64),
    np.repeat(np.asarray([1, 2, 3], dtype=np.int64), len(WEIGHT_GRID)),
))
MODEL_WEIGHTS = np.concatenate((np.asarray([0.0], dtype=np.float64), np.tile(WEIGHT_GRID, 3)))
MAX_RELATION_TABLE_BYTES = 512 * 1024 * 1024


def fixed_fields(
    codes: np.ndarray, lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    cho = np.zeros(len(codes), dtype=np.uint32)
    jung = np.zeros(len(codes), dtype=np.uint16)
    jong = np.zeros(len(codes), dtype=np.uint32)
    fixed = np.zeros(len(codes), dtype=np.uint64)
    valid = np.zeros(len(codes), dtype=np.uint8)
    failures = 0
    for index in range(len(codes)):
        length = int(lengths[index])
        bits = format(int(codes[index]), f"0{length}b")
        if not bits or bits[0] == "0":
            continue
        try:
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
            cursor += 5
            jong_payload = bits[cursor:cursor + jong_length]
            cursor += jong_length
            if cursor != len(bits):
                raise ValueError("trailing bits")
            cho_payload_value = int(cho_payload, 2) if cho_payload else 0
            jung_payload_value = int(jung_payload, 2) if jung_payload else 0
            jong_payload_value = int(jong_payload, 2) if jong_payload else 0
            cho_value = (cho_length << 16) | (cho_payload_value << (16 - cho_length))
            jung_value = (jung_length << 10) | (jung_payload_value << (10 - jung_length))
            jong_value = (jong_length << 18) | (jong_payload_value << (18 - jong_length))
            cho[index] = np.uint32(cho_value)
            jung[index] = np.uint16(jung_value)
            jong[index] = np.uint32(jong_value)
            fixed[index] = (
                (np.uint64(cho_value) << np.uint64(37))
                | (np.uint64(jung_value) << np.uint64(23))
                | np.uint64(jong_value)
            )
            valid[index] = 1
        except (ValueError, IndexError):
            failures += 1
    active = np.flatnonzero(valid)
    values = np.sort(fixed[active])
    return cho, jung, jong, fixed, valid, {
        "parse_failures": failures,
        "valid_codes": int(len(active)),
        "fixed_multiset_sha256": hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest(),
        "fixed_sha256": provenance.array_sha256(fixed),
    }


@njit
def relation_key(lane: int, relation: np.uint64) -> np.uint64:
    return (np.uint64(lane) << np.uint64(60)) | relation


@njit
def increment_relation(
    key: np.uint64,
    source: np.uint64,
    keys: np.ndarray,
    first_sources: np.ndarray,
    counts: np.ndarray,
    multi_source: np.ndarray,
    used: np.ndarray,
) -> tuple:
    slot, found = g712.locate_slot(keys, used, key, len(keys) - 1)
    if slot < 0:
        return 0, 0, 1
    if not found:
        used[slot] = 1
        keys[slot] = key
        first_sources[slot] = source
        counts[slot] = 1
        return 1, 0, 0
    counts[slot] += 1
    if first_sources[slot] != source:
        multi_source[slot] = 1
    return 0, 1, 0


@njit
def train_relation_table(
    ids: np.ndarray,
    cho: np.ndarray,
    jung: np.ndarray,
    jong: np.ndarray,
    fixed: np.ndarray,
    valid: np.ndarray,
    table_bits: int,
) -> tuple:
    size = 1 << table_bits
    keys = np.zeros(size, dtype=np.uint64)
    first_sources = np.zeros(size, dtype=np.uint64)
    counts = np.zeros(size, dtype=np.uint32)
    multi_source = np.zeros(size, dtype=np.uint8)
    used = np.zeros(size, dtype=np.uint8)
    stats = np.zeros(5, dtype=np.int64)
    previous = -1
    pairs = 0
    for raw in ids:
        token = int(raw)
        if valid[token] == 0:
            previous = -1
            continue
        if previous >= 0:
            pairs += 1
            relations = (
                fixed[previous] ^ fixed[token],
                np.uint64(cho[previous] ^ cho[token]),
                np.uint64(jung[previous] ^ jung[token]),
                np.uint64(jong[previous] ^ jong[token]),
            )
            sources = (
                fixed[previous], np.uint64(cho[previous]),
                np.uint64(jung[previous]), np.uint64(jong[previous]),
            )
            for lane_index in range(4):
                inserted, matched_count, dropped = increment_relation(
                    relation_key(lane_index + 1, relations[lane_index]),
                    sources[lane_index], keys, first_sources, counts, multi_source, used,
                )
                stats[0] += 1
                stats[1] += inserted
                stats[2] += matched_count
                stats[3] += dropped
        previous = token
    stats[4] = pairs
    return keys, first_sources, counts, multi_source, used, stats


@njit
def relation_boost(
    key: np.uint64,
    keys: np.ndarray,
    counts: np.ndarray,
    multi_source: np.ndarray,
    used: np.ndarray,
) -> float:
    slot, found = g712.locate_slot(keys, used, key, len(keys) - 1)
    if not found or multi_source[slot] == 0:
        return 0.0
    count = int(counts[slot])
    if count < 2:
        return 0.0
    return (float(count) / (float(count) + 4.0)) * math.log2(float(count))


@njit
def score_relation_grid(
    ids: np.ndarray,
    oov: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    token_terminals: np.ndarray,
    terminal_cho: np.ndarray,
    terminal_jung: np.ndarray,
    terminal_jong: np.ndarray,
    terminal_fixed: np.ndarray,
    terminal_valid: np.ndarray,
    valid: np.ndarray,
    cho: np.ndarray,
    jung: np.ndarray,
    jong: np.ndarray,
    fixed: np.ndarray,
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
    relation_keys: np.ndarray,
    relation_counts: np.ndarray,
    relation_multi_source: np.ndarray,
    relation_used: np.ndarray,
    model_modes: np.ndarray,
    model_weights: np.ndarray,
) -> tuple:
    node_base = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    terminal_full_boost = np.zeros(len(parents), dtype=np.float64)
    terminal_field_boost = np.zeros(len(parents), dtype=np.float64)
    losses = np.zeros(len(model_modes), dtype=np.float64)
    oov_losses = np.zeros(len(model_modes), dtype=np.float64)
    errors = np.zeros(len(model_modes), dtype=np.float64)
    rolling = np.uint64(0)
    bits_seen = 0
    previous = -1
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

            for terminal in legal_terminals:
                terminal_index = int(terminal)
                full_value = 0.0
                field_value = 0.0
                if previous >= 0 and terminal_valid[terminal_index] != 0:
                    full_value = relation_boost(
                        relation_key(1, fixed[previous] ^ terminal_fixed[terminal_index]),
                        relation_keys, relation_counts, relation_multi_source, relation_used,
                    )
                    field_value += relation_boost(
                        relation_key(2, np.uint64(cho[previous]) ^ np.uint64(terminal_cho[terminal_index])),
                        relation_keys, relation_counts, relation_multi_source, relation_used,
                    )
                    field_value += relation_boost(
                        relation_key(3, np.uint64(jung[previous]) ^ np.uint64(terminal_jung[terminal_index])),
                        relation_keys, relation_counts, relation_multi_source, relation_used,
                    )
                    field_value += relation_boost(
                        relation_key(4, np.uint64(jong[previous]) ^ np.uint64(terminal_jong[terminal_index])),
                        relation_keys, relation_counts, relation_multi_source, relation_used,
                    )
                terminal_full_boost[terminal_index] = full_value
                terminal_field_boost[terminal_index] = field_value

            target_terminal = int(token_terminals[token])
            for model_index in range(len(model_modes)):
                mode = int(model_modes[model_index])
                weight = model_weights[model_index]
                maximum = -1.0e300
                for terminal in legal_terminals:
                    terminal_index = int(terminal)
                    boost = 0.0
                    if mode == 1 or mode == 3:
                        boost += terminal_full_boost[terminal_index]
                    if mode == 2 or mode == 3:
                        boost += terminal_field_boost[terminal_index]
                    value = node_base[terminal_index] + weight * boost
                    maximum = max(maximum, value)
                total_mass = 0.0
                for terminal in legal_terminals:
                    terminal_index = int(terminal)
                    boost = 0.0
                    if mode == 1 or mode == 3:
                        boost += terminal_full_boost[terminal_index]
                    if mode == 2 or mode == 3:
                        boost += terminal_field_boost[terminal_index]
                    value = node_base[terminal_index] + weight * boost
                    total_mass += 2.0 ** (value - maximum)
                mass = maximum + math.log2(total_mass)
                target_boost = 0.0
                if mode == 1 or mode == 3:
                    target_boost += terminal_full_boost[target_terminal]
                if mode == 2 or mode == 3:
                    target_boost += terminal_field_boost[target_terminal]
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
                        boost += terminal_full_boost[terminal_index]
                    if mode == 2 or mode == 3:
                        boost += terminal_field_boost[terminal_index]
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
        if valid[token] == 0:
            previous = -1
        else:
            previous = token
    return losses, oov_losses, cursor, oov_count, errors


def terminal_fields(
    legal_codes: np.ndarray,
    legal_lengths: np.ndarray,
    legal_terminals: np.ndarray,
    parents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cho, jung, jong, fixed, valid, _ = fixed_fields(legal_codes, legal_lengths)
    terminal_cho = np.zeros(len(parents), dtype=np.uint32)
    terminal_jung = np.zeros(len(parents), dtype=np.uint16)
    terminal_jong = np.zeros(len(parents), dtype=np.uint32)
    terminal_fixed = np.zeros(len(parents), dtype=np.uint64)
    terminal_valid = np.zeros(len(parents), dtype=np.uint8)
    for index, terminal in enumerate(legal_terminals):
        node = int(terminal)
        terminal_cho[node] = cho[index]
        terminal_jung[node] = jung[index]
        terminal_jong[node] = jong[index]
        terminal_fixed[node] = fixed[index]
        terminal_valid[node] = valid[index]
    return terminal_cho, terminal_jung, terminal_jong, terminal_fixed, terminal_valid


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    test_oov: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    fields: tuple,
    legal: tuple,
    terminal_metadata: tuple,
    calibration_positions: np.ndarray,
    test_positions: np.ndarray,
    base_table_bits: int,
    relation_table_bits: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    cho, jung, jong, fixed, valid = fields
    print(f"[RJP-{name}] train order64 table=2^{base_table_bits}", flush=True)
    base_tables = g713.train_tables_variable(train, codes, lengths, base_table_bits)
    *base_arrays, base_stats = base_tables
    print(f"[RJP-{name}] train reusable XOR relation table=2^{relation_table_bits}", flush=True)
    relation_tables = train_relation_table(
        train, cho, jung, jong, fixed, valid, relation_table_bits,
    )
    relation_keys, first_sources, relation_counts, relation_multi, relation_used, relation_stats = relation_tables
    legal_codes, legal_lengths, parents, edge_bits, depths, legal_terminals = legal
    token_terminals = g714.token_terminal_nodes(
        codes, lengths, legal_codes, legal_lengths, legal_terminals,
    )
    terminal_cho, terminal_jung, terminal_jong, terminal_fixed, terminal_valid = terminal_metadata
    calibration_oov = np.zeros(len(calibration), dtype=np.uint8)
    common_args = (
        codes, lengths, token_terminals, terminal_cho, terminal_jung, terminal_jong,
        terminal_fixed, terminal_valid, valid, cho, jung, jong, fixed,
        parents, edge_bits, depths, legal_terminals, *base_arrays, base_stats,
        relation_keys, relation_counts, relation_multi, relation_used,
        MODEL_MODES, MODEL_WEIGHTS,
    )
    calibration_scores = score_relation_grid(
        calibration, calibration_oov, *common_args[:13], calibration_positions, *common_args[13:],
    )
    calibration_losses = calibration_scores[0]
    selected_index = min(
        range(len(MODEL_MODES)),
        key=lambda index: (calibration_losses[index], MODEL_WEIGHTS[index], MODEL_MODES[index]),
    )
    test_scores = score_relation_grid(
        test, test_oov, *common_args[:13], test_positions, *common_args[13:],
    )
    losses, oov_losses, count, oov_count, errors = test_scores
    labels = [
        "base" if MODEL_MODES[index] == 0 else
        f"{'FULL' if MODEL_MODES[index] == 1 else 'FIELDS' if MODEL_MODES[index] == 2 else 'BOTH'}@{float(MODEL_WEIGHTS[index])}"
        for index in range(len(MODEL_MODES))
    ]
    relation_bytes = int(
        relation_keys.nbytes + first_sources.nbytes + relation_counts.nbytes
        + relation_multi.nbytes + relation_used.nbytes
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
        "relation_table_bytes": relation_bytes,
        "relation_events": int(relation_stats[0]),
        "relation_inserted": int(relation_stats[1]),
        "relation_multi_source_keys": int(np.count_nonzero(relation_multi)),
        "relation_load": float(np.count_nonzero(relation_used) / len(relation_used)),
        "relation_drop_rate": float(relation_stats[3] / max(relation_stats[0], 1)),
        "within_word_pairs": int(relation_stats[4]),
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
    del base_tables, base_arrays, base_stats, relation_tables
    gc.collect()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--base-table-bits", type=int, required=True)
    parser.add_argument("--relation-table-bits", type=int, default=23)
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
    true_fields_all = fixed_fields(true_codes, true_lengths)
    control_fields_all = fixed_fields(control_codes, control_lengths)
    true_fields = true_fields_all[:5]
    control_fields = control_fields_all[:5]
    true_field_audit = true_fields_all[5]
    control_field_audit = control_fields_all[5]
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    parents, edge_bits, depths, terminals = g714.build_trie(legal_codes, legal_lengths)
    legal = (legal_codes, legal_lengths, parents, edge_bits, depths, terminals)
    legal_terminal_fields = terminal_fields(
        legal_codes, legal_lengths, terminals, parents,
    )
    arms = {
        "TRUE": run_arm(
            "TRUE", train, calibration, test, test_oov, true_codes, true_lengths,
            true_fields, legal, legal_terminal_fields, calibration_positions,
            test_positions, args.base_table_bits, args.relation_table_bits,
        ),
        "LENGTH_MATCHED": run_arm(
            "LENGTH_MATCHED", train, calibration, test, test_oov,
            control_codes, control_lengths, control_fields, legal,
            legal_terminal_fields, calibration_positions, test_positions,
            args.base_table_bits, args.relation_table_bits,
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
        "relation_load_lt_0_85": all(row["relation_load"] < 0.85 for row in arms.values()),
        "relation_drop_lt_0_10": all(row["relation_drop_rate"] < 0.10 for row in arms.values()),
        "relation_table_le_512MiB": arms["TRUE"]["relation_table_bytes"] <= MAX_RELATION_TABLE_BYTES,
        "base_hash_load_lt_0_85": all(row["hash_load"] < 0.85 for row in arms.values()),
        "base_hash_drop_lt_0_10": all(row["hash_drop_rate"] < 0.10 for row in arms.values()),
        "field_parse_zero": true_field_audit["parse_failures"] == 0 and control_field_audit["parse_failures"] == 0,
        "fixed_multiset_equal": true_field_audit["fixed_multiset_sha256"] == control_field_audit["fixed_multiset_sha256"],
        "matched_lengths_identical": bool(control_audit["per_character_lengths_identical"]),
        "matched_pair_multiset_equal": bool(control_audit["pair_multiset_equal"]),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_RELATION_JOINT_PRIOR_NEXT_SCALE" if all(gates.values()) else "FAIL_RELATION_JOINT_PRIOR"
    result = {
        "schema": "GLIM4_01_RELATION_JOINT_PRIOR_V1",
        "verdict": verdict,
        "configuration": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "weights": WEIGHT_GRID.tolist(),
        },
        "word_audit": word_audit,
        "legal_audit": legal_audit,
        "arms": arms,
        "comparison": comparison,
        "oov_gate_active": enough_oov,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(ROOT / "GLIM4_01_RELATION_JOINT_PRIOR_사전설계.md"),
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
        f"[RJP] train={args.train_chars:,} base={arms['TRUE']['base_projected_bpc']:.6f} "
        f"relation={arms['TRUE']['combined_projected_bpc']:.6f} "
        f"gain={arms['TRUE']['gain_over_base_projected_bpc']:+.6f} "
        f"ownership={comparison['matched_minus_true_combined_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
