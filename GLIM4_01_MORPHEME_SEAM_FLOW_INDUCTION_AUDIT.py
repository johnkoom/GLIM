#!/usr/bin/env python3
"""Canonical multi-seam GLIM-flow induction without token-address lookup."""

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
DESIGN = ROOT / "GLIM4_01_MORPHEME_SEAM_FLOW_INDUCTION_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_MORPHEME_SEAM_FLOW_INDUCTION_1M.json"
WINDOW = 64
FLOW_BITS = 12
FLOW_ORDERS = 4
QUERY_FLOW_BITS = FLOW_BITS * FLOW_ORDERS
FLOW_FEATURES_PER_ORDER = 5
FLOW_FEATURES = FLOW_ORDERS * FLOW_FEATURES_PER_ORDER
TRAIN_EXAMPLES = 200_000
SEED = 40_101_653
WEIGHTS = fixed.WEIGHTS


@njit
def common_prefix3(a: np.uint64, aw: int, b: np.uint64, bw: int) -> int:
    limit = min(3, aw, bw)
    depth = 0
    for index in range(limit):
        abit = int((a >> np.uint64(aw - 1 - index)) & np.uint64(1))
        bbit = int((b >> np.uint64(bw - 1 - index)) & np.uint64(1))
        if abit != bbit:
            break
        depth += 1
    return depth


@njit
def build_flow_codes(
    ids: np.ndarray,
    payloads: np.ndarray,
    widths: np.ndarray,
    signatures: np.ndarray,
) -> np.ndarray:
    flows = np.zeros(len(ids), dtype=np.uint16)
    for position in range(1, len(ids)):
        previous = int(ids[position - 1])
        current = int(ids[position])
        depth = common_prefix3(
            payloads[previous, 2], int(widths[previous, 2]),
            payloads[current, 0], int(widths[current, 0]),
        )
        jong_valid = 1 if int(widths[previous, 2]) > 0 else 0
        jung_signature = int(signatures[current, 1])
        cho_prefix = int(signatures[current, 0]) & 7
        flows[position] = np.uint16(
            jung_signature | (depth << 6) | (jong_valid << 8) | (cho_prefix << 9)
        )
    return flows


@njit
def flow_query_bits(
    flows: np.ndarray,
    character_indices: np.ndarray,
) -> np.ndarray:
    output = np.zeros((len(character_indices), QUERY_FLOW_BITS), dtype=np.uint8)
    for row in range(len(character_indices)):
        current = int(character_indices[row])
        for back in range(FLOW_ORDERS):
            position = current - 1 - back
            if position < 1:
                continue
            value = int(flows[position])
            block = back * FLOW_BITS
            for bit in range(FLOW_BITS):
                output[row, block + bit] = (value >> bit) & 1
    return output


@njit
def flow_induction_features(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    flows: np.ndarray,
    starts: np.ndarray,
    widths: np.ndarray,
    character_indices: np.ndarray,
    prefix_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    output = np.zeros((len(character_indices), FLOW_FEATURES), dtype=np.float32)
    audit = np.zeros(10, dtype=np.int64)
    audit[8] = 1 << 60
    for row in range(len(character_indices)):
        current = int(character_indices[row])
        if current < FLOW_ORDERS + 2:
            continue
        query0 = int(ids[current - 2])
        query1 = int(ids[current - 1])
        current_token = int(ids[current])
        current_length = int(lengths[current_token])
        prefix_length = int(prefix_lengths[row])
        current_prefix = np.uint64(0)
        if prefix_length > 0:
            current_prefix = codes[current_token] >> np.uint64(current_length - prefix_length)
        totals = np.zeros(FLOW_ORDERS, dtype=np.int64)
        live = np.zeros(FLOW_ORDERS, dtype=np.int64)
        ones = np.zeros(FLOW_ORDERS, dtype=np.int64)
        distance_sum = np.zeros(FLOW_ORDERS, dtype=np.int64)
        nearest = np.full(FLOW_ORDERS, WINDOW + 1, dtype=np.int64)
        lower = max(FLOW_ORDERS, current - WINDOW - 1)
        for memory1 in range(current - 2, lower - 1, -1):
            successor = memory1 + 1
            bit_gap = int(starts[current] - (starts[successor] + widths[successor]))
            if bit_gap < 64:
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
            matched = True
            for order_index in range(FLOW_ORDERS):
                if flows[current - 1 - order_index] != flows[memory1 - order_index]:
                    matched = False
                if not matched:
                    continue
                totals[order_index] += 1
                gap = current - successor
                distance_sum[order_index] += gap
                if gap < nearest[order_index]:
                    nearest[order_index] = gap
                successor_token = int(ids[successor])
                successor_length = int(lengths[successor_token])
                prefix_ok = successor_length > prefix_length
                if prefix_ok and prefix_length > 0:
                    candidate_prefix = codes[successor_token] >> np.uint64(successor_length - prefix_length)
                    prefix_ok = candidate_prefix == current_prefix
                if prefix_ok:
                    shift = successor_length - 1 - prefix_length
                    next_bit = int((codes[successor_token] >> np.uint64(shift)) & np.uint64(1))
                    live[order_index] += 1
                    ones[order_index] += next_bit
                    if bit_gap > audit[9]:
                        audit[9] = bit_gap
        active = 0
        surviving = 0
        for order_index in range(FLOW_ORDERS):
            column = order_index * FLOW_FEATURES_PER_ORDER
            total = int(totals[order_index])
            count = int(live[order_index])
            if total > 0:
                active += 1
                output[row, column] = math.log1p(total) / math.log1p(WINDOW)
                output[row, column + 1] = count / total
                output[row, column + 3] = 1.0 / math.sqrt(max(int(nearest[order_index]), 1))
                output[row, column + 4] = (distance_sum[order_index] / total) / WINDOW
                audit[4] += total
                audit[6] += distance_sum[order_index]
                if nearest[order_index] < audit[8]:
                    audit[8] = nearest[order_index]
            if count > 0:
                surviving += 1
                probability = (ones[order_index] + 0.5) / (count + 1.0)
                output[row, column + 2] = math.log(probability / (1.0 - probability))
                audit[5] += count
        if active > 0:
            audit[0] += 1
            audit[1] += active
        if surviving > 0:
            audit[2] += 1
            audit[7] += surviving
    if audit[8] == 1 << 60:
        audit[8] = 0
    return output, audit


def examples(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    payloads: np.ndarray,
    payload_widths: np.ndarray,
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
    keep = all_characters >= WINDOW + FLOW_ORDERS + 2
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
        ids, codes, lengths, signatures, starts, stream_widths,
        character_indices.astype(np.int64), prefix_lengths.astype(np.int64),
    )
    flows = build_flow_codes(ids, payloads, payload_widths, signatures)
    query_bits = flow_query_bits(flows, character_indices.astype(np.int64))
    induction, induction_audit = flow_induction_features(
        ids, codes, lengths, flows, starts, stream_widths,
        character_indices.astype(np.int64), prefix_lengths.astype(np.int64),
    )
    near_full = local.aligned.aligned_history_matrix(
        ids, codes, lengths, anchors, positions, 256, 8, 49,
    )
    comparator_end = 1 + local.NEAR_FEATURES + local.QUERY_BITS + local.FAR_FEATURES + QUERY_FLOW_BITS
    matrix = np.empty((len(positions), comparator_end + FLOW_FEATURES), dtype=np.float32)
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    matrix[:, 0] = np.log(clipped / (1.0 - clipped)).astype(np.float32)
    matrix[:, 1:1 + local.NEAR_FEATURES] = near_full[:, near_columns]
    local_start = 1 + local.NEAR_FEATURES
    matrix[:, local_start:local_start + local.QUERY_BITS + local.FAR_FEATURES] = local_values
    matrix[:, comparator_end - QUERY_FLOW_BITS:comparator_end] = query_bits
    matrix[:, comparator_end:] = induction
    target_tokens = ids[character_indices]
    phase_ids = phases_by_token[target_tokens, prefix_lengths].astype(np.int16)
    targets = bits[positions].astype(np.uint8, copy=True)
    rows = max(len(positions), 1)
    audit = {
        "examples": int(len(positions)),
        "local_address_coverage": float(local_audit[0] / rows),
        "flow_address_coverage": float(induction_audit[0] / rows),
        "flow_prefix_survival_coverage": float(induction_audit[2] / rows),
        "mean_active_flow_orders": float(induction_audit[1] / rows),
        "exact_pair_candidates_excluded": int(induction_audit[3]),
        "mean_flow_candidates": float(induction_audit[4] / rows),
        "mean_flow_prefix_survivors": float(induction_audit[5] / rows),
        "minimum_source_character_gap": int(induction_audit[8]),
        "maximum_source_bit_gap": int(induction_audit[9]),
        "active_phase_count": int(len(np.unique(phase_ids))),
    }
    del bits, choices, anchors, starts, stream_widths, all_positions, all_characters
    del all_base, all_choice_positions, local_values, flows, query_bits, induction, near_full, target_tokens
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
    comparator_end = 1 + local.NEAR_FEATURES + local.QUERY_BITS + local.FAR_FEATURES + QUERY_FLOW_BITS
    print(f"[MSFI-{name}] canonical multi-seam induction", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_x, train_phases, train_y, _, train_audit = examples(
        residual_train, codes, lengths, payloads, payload_widths, signatures,
        phases_by_token, grammar, base_arrays, base_stats, near_columns, TRAIN_EXAMPLES,
    )
    phases = local.phase.selected_phases(train_phases)
    full_models = local.phase.train_models(train_x, train_phases, train_y, slice(None), phases)
    comparator_models = local.phase.train_models(
        train_x, train_phases, train_y, slice(0, comparator_end), phases,
    )
    del train_x, train_phases, train_y
    gc.collect()
    cal_x, cal_phases, cal_y, cal_base, cal_audit = examples(
        calibration, codes, lengths, payloads, payload_widths, signatures,
        phases_by_token, grammar, base_arrays, base_stats, near_columns, None,
    )
    cal_full, cal_coverage = local.phase.predict_models(cal_x, cal_phases, cal_base, full_models, slice(None))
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
        test, codes, lengths, payloads, payload_widths, signatures,
        phases_by_token, grammar, base_arrays, base_stats, near_columns, None,
    )
    test_full, test_coverage = local.phase.predict_models(test_x, test_phases, test_base, full_models, slice(None))
    test_comparator, _ = local.phase.predict_models(
        test_x, test_phases, test_base, comparator_models, slice(0, comparator_end),
    )
    test_full_grid = fixed.bpc_grid(test_y, test_base, test_full, len(test))
    test_comparator_grid = fixed.bpc_grid(test_y, test_base, test_comparator, len(test))
    permutation = causal.node_permutation(test_phases, SEED + seed_offset)
    shuffled = test_x.copy()
    shuffled[:, comparator_end:] = test_x[permutation, comparator_end:]
    shuffled_full, _ = local.phase.predict_models(shuffled, test_phases, test_base, full_models, slice(None))
    clean_loss = fixed.selected_loss(test_y, test_base, test_full, float(WEIGHTS[full_index]))
    shuffled_loss = fixed.selected_loss(test_y, test_base, shuffled_full, float(WEIGHTS[full_index]))
    choice_rate = len(test_y) / len(test)
    result = {
        "arm": name,
        "selected_full_weight": float(WEIGHTS[full_index]),
        "selected_comparator_weight": float(WEIGHTS[comparator_index]),
        "base_bpc": float(test_full_grid[0]),
        "comparator_bpc": float(test_comparator_grid[comparator_index]),
        "full_bpc": float(test_full_grid[full_index]),
        "gain_over_base_bpc": float(test_full_grid[0] - test_full_grid[full_index]),
        "seam_gain_over_comparator_bpc": float(
            test_comparator_grid[comparator_index] - test_full_grid[full_index]
        ),
        "seam_shuffle": causal.block_ci(shuffled_loss - clean_loss, choice_rate),
        "calibration_full_bpc_by_weight": {
            str(float(weight)): float(cal_full_grid[index]) for index, weight in enumerate(WEIGHTS)
        },
        "test_full_bpc_by_weight": {
            str(float(weight)): float(test_full_grid[index]) for index, weight in enumerate(WEIGHTS)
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
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    near_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:500_000]
    residual_train = all_train[500_000:1_000_000]
    calibration = all_train[1_062_500:1_075_000]
    test = all_train[1_075_000:1_125_000]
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
        "seam_gain_ge_0_01": true["seam_gain_over_comparator_bpc"] >= 0.01,
        "seam_shuffle_ci_positive": true["seam_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "source_outside_order64": true["test_audit"]["maximum_source_bit_gap"] >= 64,
        "exact_pairs_excluded": true["test_audit"]["exact_pair_candidates_excluded"] > 0,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_MORPHEME_SEAM_FLOW_TO_SCALE"
        if all(gates.values()) else "KILL_MORPHEME_SEAM_FLOW_INDUCTION"
    )
    result = {
        "schema": "GLIM4_01_MORPHEME_SEAM_FLOW_INDUCTION_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "phase_train_examples": TRAIN_EXAMPLES,
            "window_characters": WINDOW,
            "flow_bits": FLOW_BITS,
            "flow_orders": list(range(1, FLOW_ORDERS + 1)),
            "query_flow_bits": QUERY_FLOW_BITS,
            "flow_induction_features": FLOW_FEATURES,
            "weights": WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "1M seam-flow audit; no scale/executable/4-02 claim",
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
        f"[MSFI] gain={true['gain_over_base_bpc']:+.6f} "
        f"seam={true['seam_gain_over_comparator_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
