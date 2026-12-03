#!/usr/bin/env python3
"""Sparse indexed GLIM partial-address memory over 65..4096 prior characters."""

from __future__ import annotations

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
import GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_AUDIT as local
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as fixed
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SEALED = local.SEALED
PARENT = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_REPLICATION_1M_50K.json"
DESIGN = ROOT / "GLIM4_01_SPARSE_MULTIHORIZON_ADDRESS_MEMORY_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_SPARSE_MULTIHORIZON_ADDRESS_MEMORY_1M.json"
FAMILIES = 7
KEYS = 4096
BANDS = 3
BAND_LOW = (65, 256, 1024)
BAND_HIGH = (256, 1024, 4097)
CANDIDATES_PER_ADDRESS = 4
FEATURES_PER_CELL = 5
EXTENDED_FEATURES = FAMILIES * BANDS * FEATURES_PER_CELL
TRAIN_EXAMPLES = 200_000
SEED = 40_101_652
WEIGHTS = fixed.WEIGHTS


def address_keys(ids: np.ndarray, signatures: np.ndarray) -> np.ndarray:
    values = signatures[ids]
    previous = np.empty_like(values)
    previous[0] = values[0]
    previous[1:] = values[:-1]
    keys = np.empty((FAMILIES, len(ids)), dtype=np.int32)
    keys[0] = values[:, 0]
    keys[1] = values[:, 1]
    keys[2] = values[:, 2]
    keys[3] = (previous[:, 2].astype(np.int32) << 6) | values[:, 0]
    keys[4] = (previous[:, 1].astype(np.int32) << 6) | values[:, 1]
    keys[5] = (values[:, 0].astype(np.int32) << 6) | values[:, 1]
    keys[6] = (values[:, 1].astype(np.int32) << 6) | values[:, 2]
    return keys


@njit
def build_csr(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    length = keys.shape[1]
    offsets = np.zeros((FAMILIES, KEYS + 1), dtype=np.int64)
    for family in range(FAMILIES):
        for position in range(length):
            offsets[family, int(keys[family, position]) + 1] += 1
        for key in range(KEYS):
            offsets[family, key + 1] += offsets[family, key]
    positions = np.empty((FAMILIES, length), dtype=np.int32)
    cursor = offsets[:, :-1].copy()
    for family in range(FAMILIES):
        for position in range(length):
            key = int(keys[family, position])
            slot = cursor[family, key]
            positions[family, slot] = position
            cursor[family, key] += 1
    return offsets, positions


@njit
def lower_bound(row: np.ndarray, left: int, right: int, value: int) -> int:
    lo = left
    hi = right
    while lo < hi:
        mid = (lo + hi) // 2
        if int(row[mid]) < value:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit
def extended_features(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    keys: np.ndarray,
    offsets: np.ndarray,
    positions_by_key: np.ndarray,
    starts: np.ndarray,
    widths: np.ndarray,
    character_indices: np.ndarray,
    prefix_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    output = np.zeros((len(character_indices), EXTENDED_FEATURES), dtype=np.float32)
    audit = np.zeros(9, dtype=np.int64)
    audit[7] = 1 << 60
    for row in range(len(character_indices)):
        current = int(character_indices[row])
        if current < 2:
            continue
        query0 = int(ids[current - 2])
        query1 = int(ids[current - 1])
        current_token = int(ids[current])
        current_length = int(lengths[current_token])
        prefix_length = int(prefix_lengths[row])
        current_prefix = np.uint64(0)
        if prefix_length > 0:
            current_prefix = codes[current_token] >> np.uint64(current_length - prefix_length)
        any_total = 0
        any_live = 0
        for family in range(FAMILIES):
            key = int(keys[family, current - 1])
            start = int(offsets[family, key])
            end = int(offsets[family, key + 1])
            source_row = positions_by_key[family]
            for band in range(BANDS):
                minimum_position = current - BAND_HIGH[band]
                if minimum_position < 1:
                    minimum_position = 1
                maximum_exclusive = current - BAND_LOW[band]
                if maximum_exclusive <= minimum_position:
                    continue
                left = lower_bound(source_row, start, end, minimum_position)
                right = lower_bound(source_row, left, end, maximum_exclusive)
                total = 0
                live = 0
                ones = 0
                distance_sum = 0
                nearest = BAND_HIGH[band]
                cursor = right - 1
                examined = 0
                while cursor >= left and examined < CANDIDATES_PER_ADDRESS:
                    memory1 = int(source_row[cursor])
                    cursor -= 1
                    examined += 1
                    if memory1 < 1:
                        continue
                    memory0_token = int(ids[memory1 - 1])
                    memory1_token = int(ids[memory1])
                    if (
                        codes[query0] == codes[memory0_token]
                        and lengths[query0] == lengths[memory0_token]
                        and codes[query1] == codes[memory1_token]
                        and lengths[query1] == lengths[memory1_token]
                    ):
                        audit[3] += 1
                        continue
                    successor = memory1 + 1
                    if successor >= current:
                        continue
                    total += 1
                    gap = current - successor
                    distance_sum += gap
                    if gap < nearest:
                        nearest = gap
                    successor_token = int(ids[successor])
                    successor_length = int(lengths[successor_token])
                    prefix_ok = successor_length > prefix_length
                    if prefix_ok and prefix_length > 0:
                        candidate_prefix = codes[successor_token] >> np.uint64(successor_length - prefix_length)
                        prefix_ok = candidate_prefix == current_prefix
                    if prefix_ok:
                        shift = successor_length - 1 - prefix_length
                        next_bit = int((codes[successor_token] >> np.uint64(shift)) & np.uint64(1))
                        live += 1
                        ones += next_bit
                        bit_gap = int(starts[current] - (starts[successor] + widths[successor]))
                        if bit_gap > audit[8]:
                            audit[8] = bit_gap
                column = (family * BANDS + band) * FEATURES_PER_CELL
                if total > 0:
                    any_total += 1
                    output[row, column] = math.log1p(total) / math.log1p(CANDIDATES_PER_ADDRESS)
                    output[row, column + 1] = live / total
                    output[row, column + 3] = 1.0 / math.sqrt(max(nearest, 1))
                    output[row, column + 4] = (distance_sum / total) / BAND_HIGH[band]
                    audit[4] += total
                    audit[6] += distance_sum
                    if nearest < audit[7]:
                        audit[7] = nearest
                if live > 0:
                    any_live += 1
                    probability = (ones + 0.5) / (live + 1.0)
                    output[row, column + 2] = math.log(probability / (1.0 - probability))
                    audit[5] += live
        if any_total > 0:
            audit[0] += 1
            audit[1] += any_total
        if any_live > 0:
            audit[2] += 1
    if audit[7] == 1 << 60:
        audit[7] = 0
    return output, audit


def examples(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    signatures: np.ndarray,
    phases_by_token: np.ndarray,
    grammar: base.LegalGrammar,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
    near_columns: np.ndarray,
    limit: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    bits, choices, _nodes, anchors = base.encode_stream(ids, codes, lengths, grammar)
    starts, widths = fixed.character_starts(ids, lengths)
    all_positions = np.flatnonzero(choices)
    all_characters = np.searchsorted(starts, anchors[all_positions], side="left")
    keep = all_characters >= BAND_HIGH[-1] + 2
    all_positions = all_positions[keep]
    all_characters = all_characters[keep]
    if limit is not None and len(all_positions) > limit:
        selected = np.linspace(0, len(all_positions) - 1, limit, dtype=np.int64)
        positions = all_positions[selected]
        character_indices = all_characters[selected]
    else:
        positions = all_positions
        character_indices = all_characters
    prefix_lengths = positions - anchors[positions]
    all_base = local.fusion.base_choice_probabilities(bits, choices, *base_arrays, base_stats)
    all_choice_positions = np.flatnonzero(choices)
    probability = all_base[np.searchsorted(all_choice_positions, positions)]
    local_values, local_audit = local.labeled_address_features(
        ids, codes, lengths, signatures, starts, widths,
        character_indices.astype(np.int64), prefix_lengths.astype(np.int64),
    )
    keys = address_keys(ids, signatures)
    offsets, positions_by_key = build_csr(keys)
    extended, extended_audit = extended_features(
        ids, codes, lengths, keys, offsets, positions_by_key, starts, widths,
        character_indices.astype(np.int64), prefix_lengths.astype(np.int64),
    )
    near_full = local.aligned.aligned_history_matrix(
        ids, codes, lengths, anchors, positions, 256, 8, 49,
    )
    local_width = local.QUERY_BITS + local.FAR_FEATURES
    extended_start = 1 + local.NEAR_FEATURES + local_width
    matrix = np.empty((len(positions), extended_start + EXTENDED_FEATURES), dtype=np.float32)
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    matrix[:, 0] = np.log(clipped / (1.0 - clipped)).astype(np.float32)
    matrix[:, 1:1 + local.NEAR_FEATURES] = near_full[:, near_columns]
    matrix[:, 1 + local.NEAR_FEATURES:extended_start] = local_values
    matrix[:, extended_start:] = extended
    target_tokens = ids[character_indices]
    phase_ids = phases_by_token[target_tokens, prefix_lengths].astype(np.int16)
    targets = bits[positions].astype(np.uint8, copy=True)
    rows = max(len(positions), 1)
    audit = {
        "examples": int(len(positions)),
        "local_address_coverage": float(local_audit[0] / rows),
        "extended_address_coverage": float(extended_audit[0] / rows),
        "extended_prefix_survival_coverage": float(extended_audit[2] / rows),
        "mean_active_extended_cells": float(extended_audit[1] / rows),
        "exact_pair_candidates_excluded": int(extended_audit[3]),
        "mean_extended_candidates": float(extended_audit[4] / rows),
        "mean_extended_prefix_survivors": float(extended_audit[5] / rows),
        "minimum_source_character_gap": int(extended_audit[7]),
        "maximum_source_bit_gap": int(extended_audit[8]),
        "active_phase_count": int(len(np.unique(phase_ids))),
        "csr_position_bytes": int(positions_by_key.nbytes),
        "fixed_maximum_candidate_lookups": FAMILIES * BANDS * CANDIDATES_PER_ADDRESS,
    }
    del bits, choices, anchors, starts, widths, all_positions, all_characters
    del all_base, all_choice_positions, local_values, extended, near_full, target_tokens
    del keys, offsets, positions_by_key
    return matrix, phase_ids, targets, probability, audit


def run_arm(
    name: str,
    base_train: np.ndarray,
    residual_train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    near_columns: np.ndarray,
    seed_offset: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    payloads, payload_widths = local.hcpi.component_parts(codes, lengths)
    signatures = local.coarse_signatures(payloads, payload_widths)
    phases_by_token = local.phase.phase_lookup(codes, lengths)
    comparator_end = 1 + local.NEAR_FEATURES + local.QUERY_BITS + local.FAR_FEATURES
    print(f"[SMAM-{name}] sparse 65..4096 character address memory", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_x, train_phases, train_y, _, train_audit = examples(
        residual_train, codes, lengths, signatures, phases_by_token,
        grammar, base_arrays, base_stats, near_columns, TRAIN_EXAMPLES,
    )
    phases = local.phase.selected_phases(train_phases)
    full_models = local.phase.train_models(train_x, train_phases, train_y, slice(None), phases)
    comparator_models = local.phase.train_models(
        train_x, train_phases, train_y, slice(0, comparator_end), phases,
    )
    del train_x, train_phases, train_y
    gc.collect()
    cal_x, cal_phases, cal_y, cal_base, cal_audit = examples(
        calibration, codes, lengths, signatures, phases_by_token,
        grammar, base_arrays, base_stats, near_columns, None,
    )
    cal_full, cal_coverage = local.phase.predict_models(
        cal_x, cal_phases, cal_base, full_models, slice(None),
    )
    cal_comparator, _ = local.phase.predict_models(
        cal_x, cal_phases, cal_base, comparator_models, slice(0, comparator_end),
    )
    cal_full_grid = fixed.bpc_grid(cal_y, cal_base, cal_full, len(calibration))
    cal_comparator_grid = fixed.bpc_grid(cal_y, cal_base, cal_comparator, len(calibration))
    full_index = min(range(len(WEIGHTS)), key=lambda i: (cal_full_grid[i], WEIGHTS[i]))
    comparator_index = min(range(len(WEIGHTS)), key=lambda i: (cal_comparator_grid[i], WEIGHTS[i]))
    del cal_x, cal_phases, cal_y, cal_base, cal_full, cal_comparator
    gc.collect()
    test_x, test_phases, test_y, test_base, test_audit = examples(
        test, codes, lengths, signatures, phases_by_token,
        grammar, base_arrays, base_stats, near_columns, None,
    )
    test_full, test_coverage = local.phase.predict_models(
        test_x, test_phases, test_base, full_models, slice(None),
    )
    test_comparator, _ = local.phase.predict_models(
        test_x, test_phases, test_base, comparator_models, slice(0, comparator_end),
    )
    test_full_grid = fixed.bpc_grid(test_y, test_base, test_full, len(test))
    test_comparator_grid = fixed.bpc_grid(test_y, test_base, test_comparator, len(test))
    permutation = causal.node_permutation(test_phases, SEED + seed_offset)
    shuffled = test_x.copy()
    shuffled[:, comparator_end:] = test_x[permutation, comparator_end:]
    shuffled_full, _ = local.phase.predict_models(
        shuffled, test_phases, test_base, full_models, slice(None),
    )
    clean_loss = fixed.selected_loss(test_y, test_base, test_full, float(WEIGHTS[full_index]))
    shuffled_loss = fixed.selected_loss(
        test_y, test_base, shuffled_full, float(WEIGHTS[full_index]),
    )
    choice_rate = len(test_y) / len(test)
    result = {
        "arm": name,
        "selected_full_weight": float(WEIGHTS[full_index]),
        "selected_comparator_weight": float(WEIGHTS[comparator_index]),
        "base_bpc": float(test_full_grid[0]),
        "comparator_bpc": float(test_comparator_grid[comparator_index]),
        "full_bpc": float(test_full_grid[full_index]),
        "gain_over_base_bpc": float(test_full_grid[0] - test_full_grid[full_index]),
        "extended_gain_over_comparator_bpc": float(
            test_comparator_grid[comparator_index] - test_full_grid[full_index]
        ),
        "extended_shuffle": causal.block_ci(shuffled_loss - clean_loss, choice_rate),
        "calibration_full_bpc_by_weight": {
            str(float(weight)): float(cal_full_grid[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "test_full_bpc_by_weight": {
            str(float(weight)): float(test_full_grid[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "train_audit": train_audit,
        "calibration_audit": cal_audit,
        "test_audit": test_audit,
        "trained_phase_models": len(full_models),
        "calibration_coverage": float(cal_coverage),
        "test_coverage": float(test_coverage),
        "finite": bool(
            np.isfinite(cal_full_grid).all() and np.isfinite(cal_comparator_grid).all()
            and np.isfinite(test_full_grid).all() and np.isfinite(test_comparator_grid).all()
            and np.isfinite(clean_loss).all() and np.isfinite(shuffled_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, full_models, comparator_models
    del test_x, test_phases, test_y, test_base, test_full, test_comparator, shuffled, shuffled_full
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    if parent["verdict"] != "PASS_CANONICAL_LABELED_ADDRESS_REPLICATION":
        raise RuntimeError("replicated local circuit unavailable")
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    near_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:500_000]
    residual_train = all_train[500_000:1_000_000]
    calibration = all_train[1_000_000:1_012_500]
    test = all_train[1_012_500:1_062_500]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[:1_000_000], minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED + 1, False,
    )
    grammar = base.LegalGrammar([char for char in chars if not g712.is_hangul(char)])
    arms: dict[str, Any] = {}
    for offset, (name, codes, lengths) in enumerate((
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    )):
        arms[name] = run_arm(
            name, base_train, residual_train, calibration, test,
            codes, lengths, grammar, near_columns, offset,
        )
    margins = {
        name: arms[name]["full_bpc"] - arms["TRUE"]["full_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_15": true["gain_over_base_bpc"] >= 0.15,
        "extended_gain_ge_0_02": true["extended_gain_over_comparator_bpc"] >= 0.02,
        "extended_shuffle_ci_positive": true["extended_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "minimum_source_gap_ge_65": true["test_audit"]["minimum_source_character_gap"] >= 65,
        "exact_pairs_excluded": true["test_audit"]["exact_pair_candidates_excluded"] > 0,
        "fixed_lookup_cap": true["test_audit"]["fixed_maximum_candidate_lookups"] == 84,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_SPARSE_MULTIHORIZON_ADDRESS_MEMORY_TO_SCALE"
        if all(gates.values()) else "KILL_SPARSE_MULTIHORIZON_ADDRESS_MEMORY"
    )
    result = {
        "schema": "GLIM4_01_SPARSE_MULTIHORIZON_ADDRESS_MEMORY_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "base_table_bits": 23,
            "phase_train_examples": TRAIN_EXAMPLES,
            "bands_characters": [[65, 256], [256, 1024], [1024, 4097]],
            "families": FAMILIES,
            "candidates_per_address_band": CANDIDATES_PER_ADDRESS,
            "maximum_candidate_lookups": 84,
            "extended_features": EXTENDED_FEATURES,
            "weights": WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "1M sparse-memory audit; no scale/executable/4-02 claim",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_sha256": provenance.sha256_file(PARENT),
            "cache_sha256": provenance.sha256_file(CACHE),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[SMAM] gain={true['gain_over_base_bpc']:+.6f} "
        f"extended={true['extended_gain_over_comparator_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
