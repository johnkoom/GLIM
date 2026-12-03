#!/usr/bin/env python3
"""Phase-tied causal routing with explicit canonical coarse GLIM address labels."""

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
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_AUDIT as hcpi
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_AUDIT as fusion
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_PHASE_TIED_PREFIX_RESIDUAL_CIRCUIT_AUDIT as phase
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as fixed
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SEALED = ROOT / "GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_SCALE_1M.json"
PARENT = ROOT / "GLIM4_01_PHASE_TIED_MULTISCALE_REPLICATION_1M_50K.json"
DESIGN = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_1M.json"
NEAR_FEATURES = 128
FAMILIES = 7
SIGNATURE_BITS = 6
QUERY_SIGNATURES = 6
QUERY_BITS = SIGNATURE_BITS * QUERY_SIGNATURES
FAR_FEATURES_PER_FAMILY = 5
FAR_FEATURES = FAMILIES * FAR_FEATURES_PER_FAMILY
TRAIN_EXAMPLES = 200_000
SEED = 40_101_650
WEIGHTS = fixed.WEIGHTS


def coarse_signatures(payloads: np.ndarray, widths: np.ndarray) -> np.ndarray:
    signatures = np.zeros_like(widths, dtype=np.uint8)
    for token in range(len(payloads)):
        for role in range(3):
            width = int(widths[token, role])
            take = min(width, 3)
            if take:
                prefix_value = int(payloads[token, role]) >> (width - take)
                prefix_value <<= 3 - take
            else:
                prefix_value = 0
            signatures[token, role] = np.uint8(
                (take << 4) | ((1 if width > 3 else 0) << 3) | prefix_value
            )
    return signatures


@njit
def labeled_address_features(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    signatures: np.ndarray,
    starts: np.ndarray,
    stream_widths: np.ndarray,
    character_indices: np.ndarray,
    prefix_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rows = len(character_indices)
    output = np.zeros((rows, QUERY_BITS + FAR_FEATURES), dtype=np.float32)
    audit = np.zeros(9, dtype=np.int64)
    for row in range(rows):
        current = int(character_indices[row])
        prefix_length = int(prefix_lengths[row])
        if current < 3:
            continue
        query0 = int(ids[current - 2])
        query1 = int(ids[current - 1])
        signature_slot = 0
        for token in (query0, query1):
            for role in range(3):
                value = int(signatures[token, role])
                for bit in range(SIGNATURE_BITS):
                    output[row, signature_slot * SIGNATURE_BITS + bit] = (
                        value >> (SIGNATURE_BITS - 1 - bit)
                    ) & 1
                signature_slot += 1
        current_token = int(ids[current])
        current_code = codes[current_token]
        current_length = int(lengths[current_token])
        total = np.zeros(FAMILIES, dtype=np.int64)
        live = np.zeros(FAMILIES, dtype=np.int64)
        ones = np.zeros(FAMILIES, dtype=np.int64)
        distance_sum = np.zeros(FAMILIES, dtype=np.int64)
        nearest = np.full(FAMILIES, hcpi.WINDOW + 1, dtype=np.int64)
        left = max(1, current - hcpi.WINDOW - 1)
        for memory1 in range(left, current - 1):
            successor = memory1 + 1
            bit_gap = starts[current] - (starts[successor] + stream_widths[successor])
            if bit_gap < 64:
                continue
            memory0 = memory1 - 1
            memory_token0 = int(ids[memory0])
            memory_token1 = int(ids[memory1])
            if (
                codes[query0] == codes[memory_token0]
                and lengths[query0] == lengths[memory_token0]
                and codes[query1] == codes[memory_token1]
                and lengths[query1] == lengths[memory_token1]
            ):
                audit[3] += 1
                continue
            flags = np.zeros(FAMILIES, dtype=np.uint8)
            flags[0] = signatures[query1, 0] == signatures[memory_token1, 0]
            flags[1] = signatures[query1, 1] == signatures[memory_token1, 1]
            flags[2] = signatures[query1, 2] == signatures[memory_token1, 2]
            flags[3] = (
                signatures[query0, 2] == signatures[memory_token0, 2]
                and signatures[query1, 0] == signatures[memory_token1, 0]
            )
            flags[4] = (
                signatures[query0, 1] == signatures[memory_token0, 1]
                and signatures[query1, 1] == signatures[memory_token1, 1]
            )
            flags[5] = (
                signatures[query1, 0] == signatures[memory_token1, 0]
                and signatures[query1, 1] == signatures[memory_token1, 1]
            )
            flags[6] = (
                signatures[query1, 1] == signatures[memory_token1, 1]
                and signatures[query1, 2] == signatures[memory_token1, 2]
            )
            if flags.sum() == 0:
                continue
            candidate_token = int(ids[successor])
            candidate_length = int(lengths[candidate_token])
            prefix_ok = candidate_length > prefix_length
            if prefix_ok and prefix_length > 0:
                current_prefix = current_code >> np.uint64(current_length - prefix_length)
                candidate_prefix = codes[candidate_token] >> np.uint64(candidate_length - prefix_length)
                prefix_ok = current_prefix == candidate_prefix
            candidate_bit = 0
            if prefix_ok:
                shift = candidate_length - 1 - prefix_length
                candidate_bit = int((codes[candidate_token] >> np.uint64(shift)) & np.uint64(1))
            distance = current - successor
            for family in range(FAMILIES):
                if flags[family] == 0:
                    continue
                total[family] += 1
                if prefix_ok:
                    live[family] += 1
                    ones[family] += candidate_bit
                    distance_sum[family] += distance
                    if distance < nearest[family]:
                        nearest[family] = distance
            audit[4] += 1
            if bit_gap > audit[8]:
                audit[8] = bit_gap
        active = 0
        surviving = 0
        for family in range(FAMILIES):
            column = QUERY_BITS + family * FAR_FEATURES_PER_FAMILY
            count = int(total[family])
            compatible = int(live[family])
            if count > 0:
                active += 1
                output[row, column] = math.log2(1.0 + count)
                output[row, column + 1] = compatible / count
            if compatible > 0:
                surviving += 1
                one = int(ones[family])
                zero = compatible - one
                output[row, column + 2] = math.log((one + 0.5) / (zero + 0.5))
                output[row, column + 3] = 1.0 / math.sqrt(float(nearest[family]))
                output[row, column + 4] = distance_sum[family] / (compatible * hcpi.WINDOW)
        if active > 0:
            audit[0] += 1
        if surviving > 0:
            audit[1] += 1
        audit[2] += active
        audit[5] += surviving
        audit[6] += total.sum()
        audit[7] += live.sum()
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
    starts, stream_widths = fixed.character_starts(ids, lengths)
    all_positions = np.flatnonzero(choices)
    all_characters = np.searchsorted(starts, anchors[all_positions], side="left")
    keep = all_characters >= hcpi.WINDOW + 2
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
    all_base = fusion.base_choice_probabilities(bits, choices, *base_arrays, base_stats)
    all_choice_positions = np.flatnonzero(choices)
    probability = all_base[np.searchsorted(all_choice_positions, positions)]
    labeled, raw_audit = labeled_address_features(
        ids, codes, lengths, signatures, starts, stream_widths,
        character_indices.astype(np.int64), prefix_lengths.astype(np.int64),
    )
    near_full = aligned.aligned_history_matrix(
        ids, codes, lengths, anchors, positions, 256, 8, 49,
    )
    matrix = np.empty(
        (len(positions), 1 + NEAR_FEATURES + QUERY_BITS + FAR_FEATURES), dtype=np.float32,
    )
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    matrix[:, 0] = np.log(clipped / (1.0 - clipped)).astype(np.float32)
    matrix[:, 1:1 + NEAR_FEATURES] = near_full[:, near_columns]
    matrix[:, 1 + NEAR_FEATURES:] = labeled
    target_tokens = ids[character_indices]
    phase_ids = phases_by_token[target_tokens, prefix_lengths].astype(np.int16)
    if np.any(phase_ids < 0):
        raise RuntimeError("choice event lacks semantic phase")
    targets = bits[positions].astype(np.uint8, copy=True)
    rows = max(len(positions), 1)
    audit = {
        "examples": int(len(positions)),
        "address_coverage": float(raw_audit[0] / rows),
        "prefix_survival_coverage": float(raw_audit[1] / rows),
        "mean_active_families": float(raw_audit[2] / rows),
        "exact_pair_candidates_excluded": int(raw_audit[3]),
        "mean_structural_candidates": float(raw_audit[4] / rows),
        "mean_surviving_families": float(raw_audit[5] / rows),
        "mean_family_updates": float(raw_audit[6] / rows),
        "mean_prefix_survivors": float(raw_audit[7] / rows),
        "maximum_source_bit_gap": int(raw_audit[8]),
        "active_phase_count": int(len(np.unique(phase_ids))),
    }
    del bits, choices, anchors, starts, stream_widths, all_positions, all_characters
    del all_base, all_choice_positions, labeled, near_full, target_tokens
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
    payloads, payload_widths = hcpi.component_parts(codes, lengths)
    signatures = coarse_signatures(payloads, payload_widths)
    phases_by_token = phase.phase_lookup(codes, lengths)
    far_start = 1 + NEAR_FEATURES + QUERY_BITS
    print(f"[CLAP-{name}] canonical labeled partial addresses", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_x, train_phases, train_y, _, train_audit = examples(
        residual_train, codes, lengths, signatures, phases_by_token,
        grammar, base_arrays, base_stats, near_columns, TRAIN_EXAMPLES,
    )
    phases = phase.selected_phases(train_phases)
    full_models = phase.train_models(
        train_x, train_phases, train_y, slice(None), phases,
    )
    near_label_models = phase.train_models(
        train_x, train_phases, train_y, slice(0, far_start), phases,
    )
    del train_x, train_phases, train_y
    gc.collect()
    cal_x, cal_phases, cal_y, cal_base, cal_audit = examples(
        calibration, codes, lengths, signatures, phases_by_token,
        grammar, base_arrays, base_stats, near_columns, None,
    )
    cal_full, cal_coverage = phase.predict_models(
        cal_x, cal_phases, cal_base, full_models, slice(None),
    )
    cal_near, _ = phase.predict_models(
        cal_x, cal_phases, cal_base, near_label_models, slice(0, far_start),
    )
    cal_full_grid = fixed.bpc_grid(cal_y, cal_base, cal_full, len(calibration))
    cal_near_grid = fixed.bpc_grid(cal_y, cal_base, cal_near, len(calibration))
    full_index = min(range(len(WEIGHTS)), key=lambda i: (cal_full_grid[i], WEIGHTS[i]))
    near_index = min(range(len(WEIGHTS)), key=lambda i: (cal_near_grid[i], WEIGHTS[i]))
    del cal_x, cal_phases, cal_y, cal_base, cal_full, cal_near
    gc.collect()
    test_x, test_phases, test_y, test_base, test_audit = examples(
        test, codes, lengths, signatures, phases_by_token,
        grammar, base_arrays, base_stats, near_columns, None,
    )
    test_full, test_coverage = phase.predict_models(
        test_x, test_phases, test_base, full_models, slice(None),
    )
    test_near, _ = phase.predict_models(
        test_x, test_phases, test_base, near_label_models, slice(0, far_start),
    )
    test_full_grid = fixed.bpc_grid(test_y, test_base, test_full, len(test))
    test_near_grid = fixed.bpc_grid(test_y, test_base, test_near, len(test))
    permutation = causal.node_permutation(test_phases, SEED + seed_offset)
    shuffled = test_x.copy()
    shuffled[:, far_start:] = test_x[permutation, far_start:]
    shuffled_full, _ = phase.predict_models(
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
        "selected_near_label_weight": float(WEIGHTS[near_index]),
        "base_choice_bpc": float(test_full_grid[0]),
        "full_choice_bpc": float(test_full_grid[full_index]),
        "near_label_choice_bpc": float(test_near_grid[near_index]),
        "gain_over_base_bpc": float(test_full_grid[0] - test_full_grid[full_index]),
        "far_gain_over_near_label_bpc": float(test_near_grid[near_index] - test_full_grid[full_index]),
        "far_value_shuffle": causal.block_ci(shuffled_loss - clean_loss, choice_rate),
        "calibration_full_bpc_by_weight": {
            str(float(weight)): float(cal_full_grid[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "test_full_bpc_by_weight": {
            str(float(weight)): float(test_full_grid[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "test_near_label_bpc_by_weight": {
            str(float(weight)): float(test_near_grid[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "train_audit": train_audit,
        "calibration_audit": cal_audit,
        "test_audit": test_audit,
        "trained_phase_models": len(full_models),
        "calibration_coverage": float(cal_coverage),
        "test_coverage": float(test_coverage),
        "finite": bool(
            np.isfinite(cal_full_grid).all() and np.isfinite(cal_near_grid).all()
            and np.isfinite(test_full_grid).all() and np.isfinite(test_near_grid).all()
            and np.isfinite(clean_loss).all() and np.isfinite(shuffled_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, full_models, near_label_models
    del test_x, test_phases, test_y, test_base, test_full, test_near, shuffled, shuffled_full
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    near_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:500_000]
    residual_train = all_train[500_000:1_000_000]
    calibration = all_val[:12_500]
    test = all_val[12_500:25_000]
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
        name: arms[name]["full_choice_bpc"] - arms["TRUE"]["full_choice_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_10": true["gain_over_base_bpc"] >= 0.10,
        "far_over_near_label_ge_0_01": true["far_gain_over_near_label_bpc"] >= 0.01,
        "far_shuffle_ci_positive": true["far_value_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "sources_outside_order64": true["test_audit"]["maximum_source_bit_gap"] >= 64,
        "exact_pairs_excluded": true["test_audit"]["exact_pair_candidates_excluded"] > 0,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_CANONICAL_LABELED_ADDRESS_TO_BOOLEAN"
        if all(gates.values()) else "KILL_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT"
    )
    result = {
        "schema": "GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "base_table_bits": 23,
            "semantic_phases": phase.PHASES,
            "near_raw_features": NEAR_FEATURES,
            "query_label_bits": QUERY_BITS,
            "far_labeled_features": FAR_FEATURES,
            "joint_features_including_base": 1 + NEAR_FEATURES + QUERY_BITS + FAR_FEATURES,
            "history_window_characters": hcpi.WINDOW,
            "train_examples": TRAIN_EXAMPLES,
            "weights": WEIGHTS.tolist(),
            "near_columns_sha256": provenance.array_sha256(near_columns),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "labeled-address phase diagnostic; no integer model, scaling, or 4-02 promotion",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "sealed_sha256": provenance.sha256_file(SEALED),
            "parent_audit_sha256": provenance.sha256_file(PARENT),
            "cache_sha256": provenance.sha256_file(CACHE),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[CLAP] gain={true['gain_over_base_bpc']:+.6f} "
        f"far={true['far_gain_over_near_label_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
