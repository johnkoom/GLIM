#!/usr/bin/env python3
"""Sparse Newton ledger for causal GLIM component-prefix successor routing."""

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
import GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_AUDIT as prefix
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_AUDIT as fusion
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as fixed
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
PARENT = ROOT / "GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_1M.json"
DESIGN = ROOT / "GLIM4_01_SUCCESSOR_CALIBRATED_PREFIX_ROUTER_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_SUCCESSOR_CALIBRATED_PREFIX_ROUTER_1M.json"
WINDOW = 64
FAMILIES = 7
SCORE_BINS = 6
DISTANCE_BANDS = 4
TRAIN_EXAMPLES = 200_000
MINIMUM_SUPPORT = 32
REGULARIZATION = 16.0
MAXIMUM_WEIGHT = 4.0
SEED = 40_101_645
ALPHAS = np.asarray([0.0, 0.25, 0.5, 1.0, 2.0, 4.0], dtype=np.float64)


@njit
def score_bin(score: int) -> int:
    if score <= 1:
        return 0
    if score == 2:
        return 1
    if score == 3:
        return 2
    if score <= 5:
        return 3
    if score <= 8:
        return 4
    return 5


@njit
def distance_band(distance: int) -> int:
    if distance <= 8:
        return 0
    if distance <= 16:
        return 1
    if distance <= 32:
        return 2
    return 3


@njit
def candidate_bit_and_scores(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    payloads: np.ndarray,
    payload_widths: np.ndarray,
    current: int,
    prefix_length: int,
    memory1: int,
) -> tuple[bool, int, np.ndarray]:
    current_token = int(ids[current])
    current_length = int(lengths[current_token])
    successor = memory1 + 1
    candidate_token = int(ids[successor])
    candidate_length = int(lengths[candidate_token])
    if candidate_length <= prefix_length:
        return False, 0, np.zeros(FAMILIES, dtype=np.int64)
    if prefix_length > 0:
        current_prefix = codes[current_token] >> np.uint64(current_length - prefix_length)
        candidate_prefix = codes[candidate_token] >> np.uint64(candidate_length - prefix_length)
        if current_prefix != candidate_prefix:
            return False, 0, np.zeros(FAMILIES, dtype=np.int64)
    shift = candidate_length - 1 - prefix_length
    candidate_bit = int((codes[candidate_token] >> np.uint64(shift)) & np.uint64(1))
    scores = prefix.family_scores(
        ids, payloads, payload_widths,
        current - 2, current - 1, memory1 - 1, memory1,
    )
    return True, candidate_bit, scores


@njit
def exact_pair(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    current: int,
    memory1: int,
) -> bool:
    query0 = int(ids[current - 2])
    query1 = int(ids[current - 1])
    memory0 = int(ids[memory1 - 1])
    memory_token1 = int(ids[memory1])
    return (
        codes[query0] == codes[memory0]
        and lengths[query0] == lengths[memory0]
        and codes[query1] == codes[memory_token1]
        and lengths[query1] == lengths[memory_token1]
    )


@njit
def train_ledger(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    payloads: np.ndarray,
    payload_widths: np.ndarray,
    starts: np.ndarray,
    stream_widths: np.ndarray,
    character_indices: np.ndarray,
    prefix_lengths: np.ndarray,
    grammar_nodes: np.ndarray,
    targets: np.ndarray,
    base_probability: np.ndarray,
    node_lookup: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    selected_nodes = int(node_lookup.max()) + 1
    shape = (selected_nodes, FAMILIES, SCORE_BINS, DISTANCE_BANDS)
    gradient = np.zeros(shape, dtype=np.float64)
    hessian = np.zeros(shape, dtype=np.float64)
    support = np.zeros(shape, dtype=np.int64)
    audit = np.zeros(8, dtype=np.int64)
    for row in range(len(character_indices)):
        grammar_node = int(grammar_nodes[row])
        if grammar_node >= len(node_lookup):
            continue
        node = int(node_lookup[grammar_node])
        if node < 0:
            continue
        current = int(character_indices[row])
        prefix_length = int(prefix_lengths[row])
        y = float(targets[row])
        p = float(base_probability[row])
        residual = y - p
        curvature = p * (1.0 - p)
        left = max(1, current - WINDOW - 1)
        used = 0
        for memory1 in range(left, current - 1):
            successor = memory1 + 1
            bit_gap = starts[current] - (starts[successor] + stream_widths[successor])
            if bit_gap < 64:
                continue
            if exact_pair(ids, codes, lengths, current, memory1):
                audit[2] += 1
                continue
            valid, candidate_bit, scores = candidate_bit_and_scores(
                ids, codes, lengths, payloads, payload_widths,
                current, prefix_length, memory1,
            )
            if not valid:
                continue
            sign = 1.0 if candidate_bit == 1 else -1.0
            distance = current - successor
            band = distance_band(distance)
            for family in range(FAMILIES):
                score = int(scores[family])
                if score <= 0:
                    continue
                bucket = score_bin(score)
                gradient[node, family, bucket, band] += sign * residual
                hessian[node, family, bucket, band] += curvature
                support[node, family, bucket, band] += 1
                used += 1
            if bit_gap > audit[7]:
                audit[7] = bit_gap
        if used > 0:
            audit[0] += 1
        audit[1] += used
    for node in range(selected_nodes):
        for family in range(FAMILIES):
            for bucket in range(SCORE_BINS):
                for band in range(DISTANCE_BANDS):
                    if support[node, family, bucket, band] >= MINIMUM_SUPPORT:
                        audit[3] += 1
                    audit[4] += support[node, family, bucket, band]
    audit[5] = selected_nodes
    audit[6] = len(character_indices)
    return gradient, hessian, support, audit


@njit
def predict_correction(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    payloads: np.ndarray,
    payload_widths: np.ndarray,
    starts: np.ndarray,
    stream_widths: np.ndarray,
    character_indices: np.ndarray,
    prefix_lengths: np.ndarray,
    grammar_nodes: np.ndarray,
    node_lookup: np.ndarray,
    gradient: np.ndarray,
    hessian: np.ndarray,
    support: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    output = np.zeros(len(character_indices), dtype=np.float64)
    audit = np.zeros(7, dtype=np.int64)
    for row in range(len(character_indices)):
        grammar_node = int(grammar_nodes[row])
        if grammar_node >= len(node_lookup):
            continue
        node = int(node_lookup[grammar_node])
        if node < 0:
            continue
        current = int(character_indices[row])
        prefix_length = int(prefix_lengths[row])
        family_sum = np.zeros(FAMILIES, dtype=np.float64)
        family_count = np.zeros(FAMILIES, dtype=np.int64)
        left = max(1, current - WINDOW - 1)
        for memory1 in range(left, current - 1):
            successor = memory1 + 1
            bit_gap = starts[current] - (starts[successor] + stream_widths[successor])
            if bit_gap < 64 or exact_pair(ids, codes, lengths, current, memory1):
                continue
            valid, candidate_bit, scores = candidate_bit_and_scores(
                ids, codes, lengths, payloads, payload_widths,
                current, prefix_length, memory1,
            )
            if not valid:
                continue
            sign = 1.0 if candidate_bit == 1 else -1.0
            band = distance_band(current - successor)
            for family in range(FAMILIES):
                score = int(scores[family])
                if score <= 0:
                    continue
                bucket = score_bin(score)
                count = int(support[node, family, bucket, band])
                if count < MINIMUM_SUPPORT:
                    continue
                weight = gradient[node, family, bucket, band] / (
                    hessian[node, family, bucket, band] + REGULARIZATION
                )
                if weight > MAXIMUM_WEIGHT:
                    weight = MAXIMUM_WEIGHT
                elif weight < -MAXIMUM_WEIGHT:
                    weight = -MAXIMUM_WEIGHT
                family_sum[family] += sign * weight
                family_count[family] += 1
                audit[1] += 1
        active = 0
        correction = 0.0
        for family in range(FAMILIES):
            if family_count[family] > 0:
                correction += family_sum[family] / family_count[family]
                active += 1
        if active > 0:
            output[row] = correction / active
            audit[0] += 1
            audit[2] += active
            if active > audit[3]:
                audit[3] = active
        if abs(output[row]) > audit[4] / 1_000_000.0:
            audit[4] = int(abs(output[row]) * 1_000_000.0)
    audit[5] = len(character_indices)
    audit[6] = int(np.count_nonzero(output))
    return output, audit


def prepared_examples(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
    limit: int | None,
) -> dict[str, np.ndarray]:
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
    all_base = fusion.base_choice_probabilities(bits, choices, *base_arrays, base_stats)
    all_choice_positions = np.flatnonzero(choices)
    probability = all_base[np.searchsorted(all_choice_positions, positions)]
    result = {
        "starts": starts,
        "stream_widths": stream_widths,
        "character_indices": character_indices.astype(np.int64),
        "prefix_lengths": (positions - anchors[positions]).astype(np.int64),
        "nodes": nodes[positions].astype(np.int32),
        "targets": bits[positions].astype(np.uint8),
        "base_probability": probability.astype(np.float64),
    }
    del bits, choices, nodes, anchors, all_positions, all_characters
    del all_base, all_choice_positions
    return result


def probabilities(base_probability: np.ndarray, correction: np.ndarray, alpha: float) -> np.ndarray:
    clipped = np.clip(base_probability, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)) + alpha * correction
    logits = np.clip(logits, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def loss(targets: np.ndarray, probability: np.ndarray) -> np.ndarray:
    selected = np.where(targets == 1, probability, 1.0 - probability)
    return -np.log2(np.clip(selected, 1e-30, 1.0))


def bpc_grid(
    targets: np.ndarray,
    base_probability: np.ndarray,
    correction: np.ndarray,
    characters: int,
) -> np.ndarray:
    return np.asarray([
        loss(targets, probabilities(base_probability, correction, float(alpha))).sum() / characters
        for alpha in ALPHAS
    ], dtype=np.float64)


def audit_dict(raw: np.ndarray, mode: str) -> dict[str, Any]:
    if mode == "train":
        rows = max(int(raw[6]), 1)
        return {
            "examples": int(raw[6]),
            "query_coverage": float(raw[0] / rows),
            "mean_bucket_updates": float(raw[1] / rows),
            "exact_pair_candidates_excluded": int(raw[2]),
            "supported_buckets": int(raw[3]),
            "total_bucket_updates": int(raw[4]),
            "selected_grammar_nodes": int(raw[5]),
            "maximum_source_bit_gap": int(raw[7]),
        }
    rows = max(int(raw[5]), 1)
    return {
        "examples": int(raw[5]),
        "query_coverage": float(raw[0] / rows),
        "mean_ledger_reads": float(raw[1] / rows),
        "mean_active_families": float(raw[2] / rows),
        "maximum_active_families": int(raw[3]),
        "maximum_absolute_correction": float(raw[4] / 1_000_000.0),
        "nonzero_corrections": int(raw[6]),
    }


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
    payloads, payload_widths = prefix.component_parts(codes, lengths)
    print(f"[SCPR-{name}] train compact successor-reliability ledger", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train = prepared_examples(
        residual_train, codes, lengths, grammar, base_arrays, base_stats,
        TRAIN_EXAMPLES,
    )
    selected_nodes = diagnostic.choose_nodes(train["nodes"])
    lookup_size = max(int(train["nodes"].max()) + 1, 1)
    node_lookup = np.full(lookup_size, -1, dtype=np.int32)
    for index, grammar_node in enumerate(selected_nodes):
        node_lookup[grammar_node] = index
    gradient, hessian, support, train_raw_audit = train_ledger(
        residual_train, codes, lengths, payloads, payload_widths,
        train["starts"], train["stream_widths"], train["character_indices"],
        train["prefix_lengths"], train["nodes"], train["targets"],
        train["base_probability"], node_lookup,
    )
    del train
    gc.collect()

    cal = prepared_examples(calibration, codes, lengths, grammar, base_arrays, base_stats, None)
    cal_correction, cal_raw_audit = predict_correction(
        calibration, codes, lengths, payloads, payload_widths,
        cal["starts"], cal["stream_widths"], cal["character_indices"],
        cal["prefix_lengths"], cal["nodes"], node_lookup,
        gradient, hessian, support,
    )
    cal_grid = bpc_grid(
        cal["targets"], cal["base_probability"], cal_correction, len(calibration),
    )
    selected_index = min(range(len(ALPHAS)), key=lambda i: (cal_grid[i], ALPHAS[i]))
    del cal, cal_correction
    gc.collect()

    test_examples = prepared_examples(test, codes, lengths, grammar, base_arrays, base_stats, None)
    test_correction, test_raw_audit = predict_correction(
        test, codes, lengths, payloads, payload_widths,
        test_examples["starts"], test_examples["stream_widths"],
        test_examples["character_indices"], test_examples["prefix_lengths"],
        test_examples["nodes"], node_lookup, gradient, hessian, support,
    )
    test_grid = bpc_grid(
        test_examples["targets"], test_examples["base_probability"],
        test_correction, len(test),
    )
    alpha = float(ALPHAS[selected_index])
    clean_loss = loss(
        test_examples["targets"],
        probabilities(test_examples["base_probability"], test_correction, alpha),
    )
    permutation = causal.node_permutation(test_examples["nodes"], SEED + seed_offset)
    shuffled_loss = loss(
        test_examples["targets"],
        probabilities(
            test_examples["base_probability"], test_correction[permutation], alpha,
        ),
    )
    choice_rate = len(test_examples["targets"]) / len(test)
    ledger_bytes = gradient.nbytes + hessian.nbytes + support.nbytes
    result = {
        "arm": name,
        "selected_alpha": alpha,
        "base_choice_bpc": float(test_grid[0]),
        "routed_choice_bpc": float(test_grid[selected_index]),
        "gain_over_base_bpc": float(test_grid[0] - test_grid[selected_index]),
        "correction_shuffle": causal.block_ci(shuffled_loss - clean_loss, choice_rate),
        "calibration_bpc_by_alpha": {
            str(float(alpha_value)): float(cal_grid[index])
            for index, alpha_value in enumerate(ALPHAS)
        },
        "test_bpc_by_alpha": {
            str(float(alpha_value)): float(test_grid[index])
            for index, alpha_value in enumerate(ALPHAS)
        },
        "train_audit": audit_dict(train_raw_audit, "train"),
        "calibration_audit": audit_dict(cal_raw_audit, "predict"),
        "test_audit": audit_dict(test_raw_audit, "predict"),
        "ledger_bytes": int(ledger_bytes),
        "ledger_shape": list(gradient.shape),
        "finite": bool(
            np.isfinite(gradient).all() and np.isfinite(hessian).all()
            and np.isfinite(cal_grid).all() and np.isfinite(test_grid).all()
            and np.isfinite(clean_loss).all() and np.isfinite(shuffled_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, gradient, hessian, support
    del test_examples, test_correction, clean_loss, shuffled_loss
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
        name: arms[name]["routed_choice_bpc"] - arms["TRUE"]["routed_choice_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_10": true["gain_over_base_bpc"] >= 0.10,
        "true_alpha_positive": true["selected_alpha"] > 0.0,
        "correction_shuffle_ci_positive": true["correction_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "ledger_le_4MiB": max(row["ledger_bytes"] for row in arms.values()) <= 4 * 1024 * 1024,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_SUCCESSOR_CALIBRATED_PREFIX_ROUTER"
        if all(gates.values()) else "KILL_SUCCESSOR_CALIBRATED_PREFIX_ROUTER"
    )
    result = {
        "schema": "GLIM4_01_SUCCESSOR_CALIBRATED_PREFIX_ROUTER_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "base_table_bits": 23,
            "history_window_characters": WINDOW,
            "families": FAMILIES,
            "score_bins": SCORE_BINS,
            "distance_bands": DISTANCE_BANDS,
            "minimum_support": MINIMUM_SUPPORT,
            "regularization": REGULARIZATION,
            "maximum_weight": MAXIMUM_WEIGHT,
            "train_examples": TRAIN_EXAMPLES,
            "alphas": ALPHAS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "compact Newton-ledger diagnostic; no scaling or 4-02 promotion",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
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
        f"[SCPR] gain={true['gain_over_base_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f} "
        f"ledger={true['ledger_bytes'] / 1048576.0:.3f}MiB",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
