#!/usr/bin/env python3
"""Longest direct GLIM component-bit-prefix induction diagnostic."""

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
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_AUDIT as fusion
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as fixed
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DESIGN = ROOT / "GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_1M.json"
WINDOW = 64
FAMILIES = 7
FEATURES_PER_FAMILY = 5
FEATURES = FAMILIES * FEATURES_PER_FAMILY
TRAIN_EXAMPLES = 200_000
SEED = 40_101_644
WEIGHTS = fixed.WEIGHTS


def component_parts(codes: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    payloads = np.zeros((len(codes), 3), dtype=np.uint32)
    widths = np.zeros((len(codes), 3), dtype=np.uint8)
    for token, (raw_code, raw_length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        code, length = int(raw_code), int(raw_length)
        bits = format(code, f"0{length}b")
        if bits[0] == "0":
            payloads[token] = np.uint32((1 << 31) | token)
            widths[token] = np.uint8(32)
            continue
        cursor = 1
        cho_length = int(bits[cursor:cursor + 5], 2)
        cursor += 5
        cho = int(bits[cursor:cursor + cho_length], 2) if cho_length else 0
        cursor += cho_length
        jung_length = int(bits[cursor:cursor + 4], 2)
        cursor += 4
        jung = int(bits[cursor:cursor + jung_length], 2) if jung_length else 0
        cursor += jung_length
        jong_length = int(bits[cursor:cursor + 5], 2)
        cursor += 5
        jong = int(bits[cursor:cursor + jong_length], 2) if jong_length else 0
        cursor += jong_length
        if cursor != length:
            raise RuntimeError("component payload parser left trailing bits")
        payloads[token] = np.asarray((cho, jung, jong), dtype=np.uint32)
        widths[token] = np.asarray((cho_length, jung_length, jong_length), dtype=np.uint8)
    return payloads, widths


@njit
def common_prefix(first: np.uint32, first_width: int, second: np.uint32, second_width: int) -> int:
    if first_width == 0 or second_width == 0:
        return 1 if first_width == 0 and second_width == 0 else 0
    width = min(first_width, second_width)
    matched = 0
    for offset in range(width):
        first_bit = int((first >> np.uint32(first_width - 1 - offset)) & np.uint32(1))
        second_bit = int((second >> np.uint32(second_width - 1 - offset)) & np.uint32(1))
        if first_bit != second_bit:
            break
        matched += 1
    return matched


@njit
def family_scores(
    ids: np.ndarray,
    payloads: np.ndarray,
    payload_widths: np.ndarray,
    query0_index: int,
    query1_index: int,
    memory0_index: int,
    memory1_index: int,
) -> np.ndarray:
    query0 = int(ids[query0_index])
    query1 = int(ids[query1_index])
    memory0 = int(ids[memory0_index])
    memory1 = int(ids[memory1_index])
    q1_cho = common_prefix(payloads[query1, 0], int(payload_widths[query1, 0]), payloads[memory1, 0], int(payload_widths[memory1, 0]))
    q1_jung = common_prefix(payloads[query1, 1], int(payload_widths[query1, 1]), payloads[memory1, 1], int(payload_widths[memory1, 1]))
    q1_jong = common_prefix(payloads[query1, 2], int(payload_widths[query1, 2]), payloads[memory1, 2], int(payload_widths[memory1, 2]))
    q0_jong = common_prefix(payloads[query0, 2], int(payload_widths[query0, 2]), payloads[memory0, 2], int(payload_widths[memory0, 2]))
    q0_jung = common_prefix(payloads[query0, 1], int(payload_widths[query0, 1]), payloads[memory0, 1], int(payload_widths[memory0, 1]))
    scores = np.zeros(FAMILIES, dtype=np.int64)
    scores[0] = q1_cho
    scores[1] = q1_jung
    scores[2] = q1_jong
    if q0_jong > 0 and q1_cho > 0:
        scores[3] = q0_jong + q1_cho
    if q1_cho > 0 and q1_jung > 0:
        scores[4] = q1_cho + q1_jung
    if q1_jung > 0 and q1_jong > 0:
        scores[5] = q1_jung + q1_jong
    if q0_jung > 0 and q1_jung > 0:
        scores[6] = q0_jung + q1_jung
    return scores


@njit
def prefix_induction_features(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    payloads: np.ndarray,
    payload_widths: np.ndarray,
    starts: np.ndarray,
    stream_widths: np.ndarray,
    character_indices: np.ndarray,
    prefix_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rows = len(character_indices)
    output = np.zeros((rows, FEATURES), dtype=np.float32)
    audit = np.zeros(10, dtype=np.int64)
    for row in range(rows):
        current = int(character_indices[row])
        prefix_length = int(prefix_lengths[row])
        if current < 3:
            continue
        current_token = int(ids[current])
        current_code = codes[current_token]
        current_length = int(lengths[current_token])
        best = np.zeros(FAMILIES, dtype=np.int64)
        counts = np.zeros(FAMILIES, dtype=np.int64)
        ones = np.zeros(FAMILIES, dtype=np.int64)
        distance_sum = np.zeros(FAMILIES, dtype=np.int64)
        nearest = np.full(FAMILIES, WINDOW + 1, dtype=np.int64)
        left = max(1, current - WINDOW - 1)
        for memory1 in range(left, current - 1):
            successor = memory1 + 1
            successor_end = starts[successor] + stream_widths[successor]
            bit_gap = starts[current] - successor_end
            if bit_gap < 64:
                continue
            memory0 = memory1 - 1
            query0_token = int(ids[current - 2])
            query1_token = int(ids[current - 1])
            memory0_token = int(ids[memory0])
            memory1_token = int(ids[memory1])
            if (
                codes[query0_token] == codes[memory0_token]
                and lengths[query0_token] == lengths[memory0_token]
                and codes[query1_token] == codes[memory1_token]
                and lengths[query1_token] == lengths[memory1_token]
            ):
                audit[3] += 1
                continue
            candidate_token = int(ids[successor])
            candidate_length = int(lengths[candidate_token])
            if candidate_length <= prefix_length:
                continue
            prefix_ok = True
            if prefix_length > 0:
                current_prefix = current_code >> np.uint64(current_length - prefix_length)
                candidate_prefix = codes[candidate_token] >> np.uint64(candidate_length - prefix_length)
                prefix_ok = current_prefix == candidate_prefix
            if not prefix_ok:
                continue
            shift = candidate_length - 1 - prefix_length
            candidate_bit = int((codes[candidate_token] >> np.uint64(shift)) & np.uint64(1))
            scores = family_scores(
                ids, payloads, payload_widths,
                current - 2, current - 1, memory0, memory1,
            )
            distance = current - successor
            for family in range(FAMILIES):
                score = int(scores[family])
                if score == 0:
                    continue
                if score > best[family]:
                    best[family] = score
                    counts[family] = 0
                    ones[family] = 0
                    distance_sum[family] = 0
                    nearest[family] = WINDOW + 1
                if score == best[family]:
                    counts[family] += 1
                    ones[family] += candidate_bit
                    distance_sum[family] += distance
                    if distance < nearest[family]:
                        nearest[family] = distance
                    audit[4] += 1
                    if bit_gap > audit[8]:
                        audit[8] = bit_gap
        active = 0
        for family in range(FAMILIES):
            count = int(counts[family])
            column = family * FEATURES_PER_FAMILY
            if count == 0:
                continue
            active += 1
            one = int(ones[family])
            zero = count - one
            output[row, column] = best[family]
            output[row, column + 1] = math.log2(1.0 + count)
            output[row, column + 2] = math.log((one + 0.5) / (zero + 0.5))
            output[row, column + 3] = 1.0 / math.sqrt(float(nearest[family]))
            output[row, column + 4] = distance_sum[family] / (count * WINDOW)
        if active > 0:
            audit[0] += 1
        audit[1] += active
        audit[2] += counts.sum()
        audit[5] += best.sum()
        if active > audit[6]:
            audit[6] = active
        maximum_score = int(best.max())
        if maximum_score > audit[7]:
            audit[7] = maximum_score
        if maximum_score >= 4:
            audit[9] += 1
    return output, audit


def examples(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    payloads: np.ndarray,
    payload_widths: np.ndarray,
    grammar: base.LegalGrammar,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
    limit: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    bits, choices, nodes, anchors = base.encode_stream(ids, codes, lengths, grammar)
    starts, stream_widths = fixed.character_starts(ids, lengths)
    all_positions = np.flatnonzero(choices)
    all_characters = np.searchsorted(starts, anchors[all_positions], side="left")
    keep = all_characters >= WINDOW + 2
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
    structural, raw_audit = prefix_induction_features(
        ids, codes, lengths, payloads, payload_widths, starts, stream_widths,
        character_indices.astype(np.int64), prefix_lengths.astype(np.int64),
    )
    matrix = np.empty((len(positions), FEATURES + 1), dtype=np.float32)
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    matrix[:, 0] = np.log(clipped / (1.0 - clipped)).astype(np.float32)
    matrix[:, 1:] = structural
    targets = bits[positions].astype(np.uint8, copy=True)
    grammar_nodes = nodes[positions].astype(np.int32, copy=True)
    rows = max(len(positions), 1)
    audit = {
        "examples": int(len(positions)),
        "query_coverage": float(raw_audit[0] / rows),
        "mean_active_families": float(raw_audit[1] / rows),
        "mean_selected_candidates": float(raw_audit[2] / rows),
        "exact_pair_candidates_excluded": int(raw_audit[3]),
        "candidate_family_updates": int(raw_audit[4]),
        "mean_best_prefix_sum": float(raw_audit[5] / rows),
        "maximum_active_families": int(raw_audit[6]),
        "maximum_prefix_score": int(raw_audit[7]),
        "maximum_source_bit_gap": int(raw_audit[8]),
        "score_ge_4_coverage": float(raw_audit[9] / rows),
    }
    del bits, choices, nodes, anchors, starts, stream_widths, all_positions, all_characters
    del all_base, all_choice_positions, structural
    return matrix, grammar_nodes, targets, probability, audit


def run_arm(
    name: str,
    base_train: np.ndarray,
    residual_train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    seed_offset: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    payloads, payload_widths = component_parts(codes, lengths)
    print(f"[HCPI-{name}] hierarchical component-prefix induction", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_x, train_nodes, train_y, _, train_audit = examples(
        residual_train, codes, lengths, payloads, payload_widths,
        grammar, base_arrays, base_stats, TRAIN_EXAMPLES,
    )
    selected_nodes = diagnostic.choose_nodes(train_nodes)
    full_models = fixed.train_models(
        train_x, train_nodes, train_y, slice(None), selected_nodes,
    )
    logit_models = fixed.train_models(
        train_x, train_nodes, train_y, slice(0, 1), selected_nodes,
    )
    del train_x, train_nodes, train_y
    gc.collect()
    cal_x, cal_nodes, cal_y, cal_base, cal_audit = examples(
        calibration, codes, lengths, payloads, payload_widths,
        grammar, base_arrays, base_stats, None,
    )
    cal_full, cal_coverage = fixed.predict_models(
        cal_x, cal_nodes, cal_base, full_models, slice(None),
    )
    cal_logit, _ = fixed.predict_models(
        cal_x, cal_nodes, cal_base, logit_models, slice(0, 1),
    )
    cal_full_grid = fixed.bpc_grid(cal_y, cal_base, cal_full, len(calibration))
    cal_logit_grid = fixed.bpc_grid(cal_y, cal_base, cal_logit, len(calibration))
    full_index = min(range(len(WEIGHTS)), key=lambda i: (cal_full_grid[i], WEIGHTS[i]))
    logit_index = min(range(len(WEIGHTS)), key=lambda i: (cal_logit_grid[i], WEIGHTS[i]))
    del cal_x, cal_nodes, cal_y, cal_base, cal_full, cal_logit
    gc.collect()
    test_x, test_nodes, test_y, test_base, test_audit = examples(
        test, codes, lengths, payloads, payload_widths,
        grammar, base_arrays, base_stats, None,
    )
    test_full, test_coverage = fixed.predict_models(
        test_x, test_nodes, test_base, full_models, slice(None),
    )
    test_logit, _ = fixed.predict_models(
        test_x, test_nodes, test_base, logit_models, slice(0, 1),
    )
    test_full_grid = fixed.bpc_grid(test_y, test_base, test_full, len(test))
    test_logit_grid = fixed.bpc_grid(test_y, test_base, test_logit, len(test))
    permutation = causal.node_permutation(test_nodes, SEED + seed_offset)
    shuffled = test_x.copy()
    shuffled[:, 1:] = test_x[permutation, 1:]
    shuffled_full, _ = fixed.predict_models(
        shuffled, test_nodes, test_base, full_models, slice(None),
    )
    clean_loss = fixed.selected_loss(test_y, test_base, test_full, float(WEIGHTS[full_index]))
    shuffled_loss = fixed.selected_loss(test_y, test_base, shuffled_full, float(WEIGHTS[full_index]))
    choice_rate = len(test_y) / len(test)
    result = {
        "arm": name,
        "selected_full_weight": float(WEIGHTS[full_index]),
        "selected_logit_only_weight": float(WEIGHTS[logit_index]),
        "base_choice_bpc": float(test_full_grid[0]),
        "full_choice_bpc": float(test_full_grid[full_index]),
        "logit_only_choice_bpc": float(test_logit_grid[logit_index]),
        "gain_over_base_bpc": float(test_full_grid[0] - test_full_grid[full_index]),
        "full_gain_over_logit_only_bpc": float(test_logit_grid[logit_index] - test_full_grid[full_index]),
        "prefix_feature_shuffle": causal.block_ci(shuffled_loss - clean_loss, choice_rate),
        "calibration_bpc_by_weight": {
            str(float(weight)): float(cal_full_grid[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "test_bpc_by_weight": {
            str(float(weight)): float(test_full_grid[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "train_audit": train_audit,
        "calibration_audit": cal_audit,
        "test_audit": test_audit,
        "full_models": len(full_models),
        "logit_only_models": len(logit_models),
        "calibration_coverage": float(cal_coverage),
        "test_coverage": float(test_coverage),
        "finite": bool(
            np.isfinite(cal_full_grid).all() and np.isfinite(cal_logit_grid).all()
            and np.isfinite(test_full_grid).all() and np.isfinite(test_logit_grid).all()
            and np.isfinite(clean_loss).all() and np.isfinite(shuffled_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, full_models, logit_models
    del test_x, test_nodes, test_y, test_base, test_full, test_logit, shuffled, shuffled_full
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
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
            codes, lengths, grammar, offset,
        )
    margins = {
        name: arms[name]["full_choice_bpc"] - arms["TRUE"]["full_choice_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_10": true["gain_over_base_bpc"] >= 0.10,
        "full_over_logit_only_ge_0_02": true["full_gain_over_logit_only_bpc"] >= 0.02,
        "prefix_shuffle_ci_positive": true["prefix_feature_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "sources_outside_order64": true["test_audit"]["maximum_source_bit_gap"] >= 64,
        "exact_pairs_excluded": true["test_audit"]["exact_pair_candidates_excluded"] > 0,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_HIERARCHICAL_COMPONENT_PREFIX_TO_BOOLEAN"
        if all(gates.values()) else "KILL_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION"
    )
    result = {
        "schema": "GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "base_table_bits": 23,
            "history_window_characters": WINDOW,
            "component_prefix_families": FAMILIES,
            "features": FEATURES,
            "train_examples": TRAIN_EXAMPLES,
            "weights": WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "component-prefix sklearn diagnostic; no integer model, scaling, or 4-02 promotion",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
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
        f"[HCPI] gain={true['gain_over_base_bpc']:+.6f} "
        f"prefix={true['full_gain_over_logit_only_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
