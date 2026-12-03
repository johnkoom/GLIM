#!/usr/bin/env python3
"""Causal diagnostic for a sparse long-range GLIM structural induction circuit."""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit
from sklearn.ensemble import HistGradientBoostingClassifier

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_AUDIT as fusion
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DESIGN = ROOT / "GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_1M.json"
WINDOW = 64
FAMILIES = 7
BANDS = 4
LANES = FAMILIES * BANDS
FEATURES_PER_LANE = 3
FEATURES = LANES * FEATURES_PER_LANE
TRAIN_EXAMPLES = 200_000
SEED = 40_101_641
WEIGHTS = np.asarray([0.0, 0.125, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)


def codeword_fields(codes: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Parse variable GLIM codewords into direct special/cho/jung/jong addresses."""
    fields = np.zeros((len(codes), 4), dtype=np.uint32)
    for token, (raw_code, raw_length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        code, length = int(raw_code), int(raw_length)
        bits = format(code, f"0{length}b")
        if bits[0] == "0":
            special = np.uint32((1 << 31) | code)
            fields[token] = special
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
            raise RuntimeError("variable GLIM field parser left trailing bits")
        fields[token, 0] = np.uint32(0)
        fields[token, 1] = np.uint32((cho_length << 18) | cho)
        fields[token, 2] = np.uint32((jung_length << 18) | jung)
        fields[token, 3] = np.uint32((jong_length << 18) | jong)
    return fields


def character_starts(ids: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    widths = lengths[ids].astype(np.int64, copy=False)
    starts = np.empty(len(ids), dtype=np.int64)
    starts[0] = 0
    if len(ids) > 1:
        starts[1:] = np.cumsum(widths[:-1], dtype=np.int64)
    return starts, widths


@njit
def distance_band(gap: int) -> int:
    if gap <= 8:
        return 0
    if gap <= 16:
        return 1
    if gap <= 32:
        return 2
    return 3


@njit
def induction_features(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    fields: np.ndarray,
    starts: np.ndarray,
    widths: np.ndarray,
    character_indices: np.ndarray,
    prefix_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rows = len(character_indices)
    output = np.zeros((rows, FEATURES), dtype=np.float32)
    audit = np.zeros(9, dtype=np.int64)
    for row in range(rows):
        current = int(character_indices[row])
        prefix_length = int(prefix_lengths[row])
        if current < 3:
            continue
        current_token = int(ids[current])
        current_code = codes[current_token]
        current_length = int(lengths[current_token])
        if prefix_length >= current_length:
            continue
        query0 = int(ids[current - 2])
        query1 = int(ids[current - 1])
        total = np.zeros(LANES, dtype=np.int64)
        compatible = np.zeros(LANES, dtype=np.int64)
        ones = np.zeros(LANES, dtype=np.int64)
        left = max(1, current - WINDOW - 1)
        for memory1 in range(left, current - 1):
            successor = memory1 + 1
            successor_end = starts[successor] + widths[successor]
            bit_gap = starts[current] - successor_end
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
            flags[0] = fields[query1, 1] == fields[memory_token1, 1]
            flags[1] = fields[query1, 2] == fields[memory_token1, 2]
            flags[2] = fields[query1, 3] == fields[memory_token1, 3]
            flags[3] = (
                fields[query0, 3] == fields[memory_token0, 3]
                and fields[query1, 1] == fields[memory_token1, 1]
            )
            flags[4] = (
                fields[query0, 2] == fields[memory_token0, 2]
                and fields[query1, 2] == fields[memory_token1, 2]
            )
            flags[5] = (
                fields[query1, 1] == fields[memory_token1, 1]
                and fields[query1, 2] == fields[memory_token1, 2]
            )
            flags[6] = (
                fields[query1, 2] == fields[memory_token1, 2]
                and fields[query1, 3] == fields[memory_token1, 3]
            )
            if flags.sum() == 0:
                continue
            gap = current - successor
            band = distance_band(gap)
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
            for family in range(FAMILIES):
                if flags[family] == 0:
                    continue
                lane = family * BANDS + band
                total[lane] += 1
                if prefix_ok:
                    compatible[lane] += 1
                    ones[lane] += candidate_bit
            audit[4] += 1
            if bit_gap > audit[8]:
                audit[8] = bit_gap
        active = 0
        surviving = 0
        for lane in range(LANES):
            column = lane * FEATURES_PER_LANE
            count = int(total[lane])
            live = int(compatible[lane])
            one = int(ones[lane])
            if count > 0:
                active += 1
                output[row, column] = math.log2(1.0 + count)
                output[row, column + 1] = live / count
            if live > 0:
                surviving += 1
                zero = live - one
                output[row, column + 2] = math.log((one + 0.5) / (zero + 0.5))
        if active > 0:
            audit[0] += 1
        if surviving > 0:
            audit[1] += 1
        audit[2] += active
        audit[5] += surviving
        audit[6] += total.sum()
        audit[7] += compatible.sum()
    return output, audit


def examples(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    fields: np.ndarray,
    grammar: base.LegalGrammar,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
    limit: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float | int]]:
    bits, choices, nodes, anchors = base.encode_stream(ids, codes, lengths, grammar)
    starts, widths = character_starts(ids, lengths)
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
    choice_indices = np.searchsorted(all_choice_positions, positions)
    probability = all_base[choice_indices]
    structural, raw_audit = induction_features(
        ids, codes, lengths, fields, starts, widths,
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
        "address_coverage": float(raw_audit[0] / rows),
        "prefix_survival_coverage": float(raw_audit[1] / rows),
        "mean_active_lanes": float(raw_audit[2] / rows),
        "exact_pair_candidates_excluded": int(raw_audit[3]),
        "mean_structural_candidates": float(raw_audit[4] / rows),
        "mean_surviving_lanes": float(raw_audit[5] / rows),
        "mean_lane_updates": float(raw_audit[6] / rows),
        "mean_prefix_survivors": float(raw_audit[7] / rows),
        "maximum_source_bit_gap": int(raw_audit[8]),
    }
    del bits, choices, nodes, anchors, starts, widths, all_positions, all_characters
    del all_base, all_choice_positions, structural
    return matrix, grammar_nodes, targets, probability, audit


def train_models(
    matrix: np.ndarray,
    nodes: np.ndarray,
    targets: np.ndarray,
    columns: slice,
    selected_nodes: list[int],
) -> dict[int, HistGradientBoostingClassifier]:
    models: dict[int, HistGradientBoostingClassifier] = {}
    for grammar_node in selected_nodes:
        rows = np.flatnonzero(nodes == grammar_node)
        if len(rows) < diagnostic.MIN_NODE_EXAMPLES or len(np.unique(targets[rows])) < 2:
            continue
        model = causal.new_model()
        model.fit(matrix[rows, columns], targets[rows])
        models[grammar_node] = model
    return models


def predict_models(
    matrix: np.ndarray,
    nodes: np.ndarray,
    base_probability: np.ndarray,
    models: dict[int, HistGradientBoostingClassifier],
    columns: slice,
) -> tuple[np.ndarray, float]:
    result = base_probability.copy()
    covered = 0
    for grammar_node, model in models.items():
        rows = np.flatnonzero(nodes == grammar_node)
        if len(rows):
            result[rows] = model.predict_proba(matrix[rows, columns])[:, 1]
            covered += len(rows)
    return result, covered / max(len(nodes), 1)


def bpc_grid(
    targets: np.ndarray,
    base_probability: np.ndarray,
    learned_probability: np.ndarray,
    characters: int,
) -> np.ndarray:
    losses = np.empty(len(WEIGHTS), dtype=np.float64)
    for index, weight in enumerate(WEIGHTS):
        probability = (1.0 - weight) * base_probability + weight * learned_probability
        selected = np.where(targets == 1, probability, 1.0 - probability)
        losses[index] = -np.log2(np.clip(selected, 1e-30, 1.0)).sum() / characters
    return losses


def selected_loss(
    targets: np.ndarray,
    base_probability: np.ndarray,
    learned_probability: np.ndarray,
    weight: float,
) -> np.ndarray:
    probability = (1.0 - weight) * base_probability + weight * learned_probability
    selected = np.where(targets == 1, probability, 1.0 - probability)
    return -np.log2(np.clip(selected, 1e-30, 1.0))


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
    fields = codeword_fields(codes, lengths)
    print(f"[SIRC-{name}] order64 and causal induction features", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_x, train_nodes, train_y, _, train_audit = examples(
        residual_train, codes, lengths, fields, grammar, base_arrays, base_stats,
        TRAIN_EXAMPLES,
    )
    selected_nodes = diagnostic.choose_nodes(train_nodes)
    full_models = train_models(train_x, train_nodes, train_y, slice(None), selected_nodes)
    logit_models = train_models(train_x, train_nodes, train_y, slice(0, 1), selected_nodes)
    del train_x, train_nodes, train_y
    gc.collect()

    cal_x, cal_nodes, cal_y, cal_base, cal_audit = examples(
        calibration, codes, lengths, fields, grammar, base_arrays, base_stats, None,
    )
    cal_full, cal_coverage = predict_models(
        cal_x, cal_nodes, cal_base, full_models, slice(None),
    )
    cal_logit, _ = predict_models(
        cal_x, cal_nodes, cal_base, logit_models, slice(0, 1),
    )
    cal_full_grid = bpc_grid(cal_y, cal_base, cal_full, len(calibration))
    cal_logit_grid = bpc_grid(cal_y, cal_base, cal_logit, len(calibration))
    full_index = min(range(len(WEIGHTS)), key=lambda i: (cal_full_grid[i], WEIGHTS[i]))
    logit_index = min(range(len(WEIGHTS)), key=lambda i: (cal_logit_grid[i], WEIGHTS[i]))
    del cal_x, cal_nodes, cal_y, cal_base, cal_full, cal_logit
    gc.collect()

    test_x, test_nodes, test_y, test_base, test_audit = examples(
        test, codes, lengths, fields, grammar, base_arrays, base_stats, None,
    )
    test_full, test_coverage = predict_models(
        test_x, test_nodes, test_base, full_models, slice(None),
    )
    test_logit, _ = predict_models(
        test_x, test_nodes, test_base, logit_models, slice(0, 1),
    )
    test_full_grid = bpc_grid(test_y, test_base, test_full, len(test))
    test_logit_grid = bpc_grid(test_y, test_base, test_logit, len(test))

    permutation = causal.node_permutation(test_nodes, SEED + seed_offset)
    shuffled = test_x.copy()
    shuffled[:, 1:] = test_x[permutation, 1:]
    shuffled_full, _ = predict_models(
        shuffled, test_nodes, test_base, full_models, slice(None),
    )
    clean_loss = selected_loss(
        test_y, test_base, test_full, float(WEIGHTS[full_index]),
    )
    shuffled_loss = selected_loss(
        test_y, test_base, shuffled_full, float(WEIGHTS[full_index]),
    )
    choice_rate = len(test_y) / len(test)
    result = {
        "arm": name,
        "selected_full_weight": float(WEIGHTS[full_index]),
        "selected_logit_only_weight": float(WEIGHTS[logit_index]),
        "base_choice_bpc": float(test_full_grid[0]),
        "full_choice_bpc": float(test_full_grid[full_index]),
        "logit_only_choice_bpc": float(test_logit_grid[logit_index]),
        "gain_over_base_bpc": float(test_full_grid[0] - test_full_grid[full_index]),
        "full_gain_over_logit_only_bpc": float(
            test_logit_grid[logit_index] - test_full_grid[full_index]
        ),
        "structural_feature_shuffle": causal.block_ci(
            shuffled_loss - clean_loss, choice_rate,
        ),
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
        "structural_shuffle_ci_positive": true["structural_feature_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "all_sources_beyond_order64": true["test_audit"]["maximum_source_bit_gap"] >= 64,
        "exact_pairs_excluded": true["test_audit"]["exact_pair_candidates_excluded"] > 0,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_STRUCTURAL_INDUCTION_RESIDUAL_TO_BOOLEAN"
        if all(gates.values()) else "KILL_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT"
    )
    result = {
        "schema": "GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "base_table_bits": 23,
            "history_window_characters": WINDOW,
            "structural_address_families": FAMILIES,
            "distance_bands": ["3-8", "9-16", "17-32", "33-64"],
            "features": FEATURES,
            "train_examples": TRAIN_EXAMPLES,
            "weights": WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "causal sklearn capacity diagnostic; no integer model, scaling, or 4-02 promotion",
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
        f"[SIRC] gain={true['gain_over_base_bpc']:+.6f} "
        f"structural={true['full_gain_over_logit_only_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
