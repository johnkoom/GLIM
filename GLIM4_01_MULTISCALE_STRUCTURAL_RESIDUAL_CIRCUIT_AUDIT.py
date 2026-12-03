#!/usr/bin/env python3
"""Joint near-bit and causal far-induction residual circuit diagnostic."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_AUDIT as fusion
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as induction
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SEALED = ROOT / "GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_SCALE_1M.json"
PARENT = ROOT / "GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_1M.json"
DESIGN = ROOT / "GLIM4_01_MULTISCALE_STRUCTURAL_RESIDUAL_CIRCUIT_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_MULTISCALE_STRUCTURAL_RESIDUAL_CIRCUIT_1M.json"
NEAR_FEATURES = 128
TRAIN_EXAMPLES = 200_000
SEED = 40_101_642
WEIGHTS = np.asarray([0.0, 0.125, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)


def examples(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    fields: np.ndarray,
    grammar: base.LegalGrammar,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
    near_columns: np.ndarray,
    limit: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float | int]]:
    bits, choices, nodes, anchors = base.encode_stream(ids, codes, lengths, grammar)
    starts, widths = induction.character_starts(ids, lengths)
    all_positions = np.flatnonzero(choices)
    all_characters = np.searchsorted(starts, anchors[all_positions], side="left")
    keep = all_characters >= induction.WINDOW + 2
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
    far_features, raw_audit = induction.induction_features(
        ids, codes, lengths, fields, starts, widths,
        character_indices.astype(np.int64), prefix_lengths.astype(np.int64),
    )
    near_full = aligned.aligned_history_matrix(
        ids, codes, lengths, anchors, positions, 256, 8, 49,
    )
    near_features = near_full[:, near_columns]
    matrix = np.empty(
        (len(positions), 1 + NEAR_FEATURES + induction.FEATURES), dtype=np.float32,
    )
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    matrix[:, 0] = np.log(clipped / (1.0 - clipped)).astype(np.float32)
    matrix[:, 1:1 + NEAR_FEATURES] = near_features
    matrix[:, 1 + NEAR_FEATURES:] = far_features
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
    del all_base, all_choice_positions, far_features, near_full, near_features
    return matrix, grammar_nodes, targets, probability, audit


def train_models(
    matrix: np.ndarray,
    nodes: np.ndarray,
    targets: np.ndarray,
    columns: np.ndarray,
    selected_nodes: list[int],
) -> dict[int, HistGradientBoostingClassifier]:
    models: dict[int, HistGradientBoostingClassifier] = {}
    for grammar_node in selected_nodes:
        rows = np.flatnonzero(nodes == grammar_node)
        if len(rows) < diagnostic.MIN_NODE_EXAMPLES or len(np.unique(targets[rows])) < 2:
            continue
        model = causal.new_model()
        model.fit(matrix[rows][:, columns], targets[rows])
        models[grammar_node] = model
    return models


def predict_models(
    matrix: np.ndarray,
    nodes: np.ndarray,
    base_probability: np.ndarray,
    models: dict[int, HistGradientBoostingClassifier],
    columns: np.ndarray,
) -> tuple[np.ndarray, float]:
    result = base_probability.copy()
    covered = 0
    for grammar_node, model in models.items():
        rows = np.flatnonzero(nodes == grammar_node)
        if len(rows):
            result[rows] = model.predict_proba(matrix[rows][:, columns])[:, 1]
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
    near_columns: np.ndarray,
    seed_offset: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    fields = induction.codeword_fields(codes, lengths)
    full_columns = np.arange(1 + NEAR_FEATURES + induction.FEATURES, dtype=np.int64)
    near_model_columns = np.arange(1 + NEAR_FEATURES, dtype=np.int64)
    far_start = 1 + NEAR_FEATURES
    print(f"[MSRC-{name}] order64 + near raw bits + far structural induction", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_x, train_nodes, train_y, _, train_audit = examples(
        residual_train, codes, lengths, fields, grammar, base_arrays, base_stats,
        near_columns, TRAIN_EXAMPLES,
    )
    selected_nodes = diagnostic.choose_nodes(train_nodes)
    full_models = train_models(
        train_x, train_nodes, train_y, full_columns, selected_nodes,
    )
    near_models = train_models(
        train_x, train_nodes, train_y, near_model_columns, selected_nodes,
    )
    del train_x, train_nodes, train_y
    gc.collect()

    cal_x, cal_nodes, cal_y, cal_base, cal_audit = examples(
        calibration, codes, lengths, fields, grammar, base_arrays, base_stats,
        near_columns, None,
    )
    cal_full, cal_coverage = predict_models(
        cal_x, cal_nodes, cal_base, full_models, full_columns,
    )
    cal_near, _ = predict_models(
        cal_x, cal_nodes, cal_base, near_models, near_model_columns,
    )
    cal_full_grid = bpc_grid(cal_y, cal_base, cal_full, len(calibration))
    cal_near_grid = bpc_grid(cal_y, cal_base, cal_near, len(calibration))
    full_index = min(range(len(WEIGHTS)), key=lambda i: (cal_full_grid[i], WEIGHTS[i]))
    near_index = min(range(len(WEIGHTS)), key=lambda i: (cal_near_grid[i], WEIGHTS[i]))
    del cal_x, cal_nodes, cal_y, cal_base, cal_full, cal_near
    gc.collect()

    test_x, test_nodes, test_y, test_base, test_audit = examples(
        test, codes, lengths, fields, grammar, base_arrays, base_stats,
        near_columns, None,
    )
    test_full, test_coverage = predict_models(
        test_x, test_nodes, test_base, full_models, full_columns,
    )
    test_near, _ = predict_models(
        test_x, test_nodes, test_base, near_models, near_model_columns,
    )
    test_full_grid = bpc_grid(test_y, test_base, test_full, len(test))
    test_near_grid = bpc_grid(test_y, test_base, test_near, len(test))

    permutation = causal.node_permutation(test_nodes, SEED + seed_offset)
    shuffled = test_x.copy()
    shuffled[:, far_start:] = test_x[permutation, far_start:]
    shuffled_full, _ = predict_models(
        shuffled, test_nodes, test_base, full_models, full_columns,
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
        "selected_near_only_weight": float(WEIGHTS[near_index]),
        "base_choice_bpc": float(test_full_grid[0]),
        "full_choice_bpc": float(test_full_grid[full_index]),
        "near_only_choice_bpc": float(test_near_grid[near_index]),
        "gain_over_base_bpc": float(test_full_grid[0] - test_full_grid[full_index]),
        "far_gain_over_near_only_bpc": float(
            test_near_grid[near_index] - test_full_grid[full_index]
        ),
        "far_structural_shuffle": causal.block_ci(
            shuffled_loss - clean_loss, choice_rate,
        ),
        "calibration_full_bpc_by_weight": {
            str(float(weight)): float(cal_full_grid[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "test_full_bpc_by_weight": {
            str(float(weight)): float(test_full_grid[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "test_near_bpc_by_weight": {
            str(float(weight)): float(test_near_grid[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "train_audit": train_audit,
        "calibration_audit": cal_audit,
        "test_audit": test_audit,
        "full_models": len(full_models),
        "near_only_models": len(near_models),
        "calibration_coverage": float(cal_coverage),
        "test_coverage": float(test_coverage),
        "finite": bool(
            np.isfinite(cal_full_grid).all() and np.isfinite(cal_near_grid).all()
            and np.isfinite(test_full_grid).all() and np.isfinite(test_near_grid).all()
            and np.isfinite(clean_loss).all() and np.isfinite(shuffled_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, full_models, near_models
    del test_x, test_nodes, test_y, test_base, test_full, test_near, shuffled, shuffled_full
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    near_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
    if len(near_columns) != NEAR_FEATURES:
        raise RuntimeError("sealed near feature contract changed")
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
        "far_over_near_ge_0_01": true["far_gain_over_near_only_bpc"] >= 0.01,
        "far_shuffle_ci_positive": true["far_structural_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "far_sources_outside_order64": true["test_audit"]["maximum_source_bit_gap"] >= 64,
        "exact_pairs_excluded": true["test_audit"]["exact_pair_candidates_excluded"] > 0,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_MULTISCALE_STRUCTURAL_RESIDUAL_TO_BOOLEAN"
        if all(gates.values()) else "KILL_MULTISCALE_STRUCTURAL_RESIDUAL_CIRCUIT"
    )
    result = {
        "schema": "GLIM4_01_MULTISCALE_STRUCTURAL_RESIDUAL_CIRCUIT_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "base_table_bits": 23,
            "near_raw_features": NEAR_FEATURES,
            "far_structural_features": induction.FEATURES,
            "joint_features_including_base": 1 + NEAR_FEATURES + induction.FEATURES,
            "history_window_characters": induction.WINDOW,
            "train_examples": TRAIN_EXAMPLES,
            "weights": WEIGHTS.tolist(),
            "near_columns_sha256": provenance.array_sha256(near_columns),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "joint sklearn capacity diagnostic; no integer model, scaling, or 4-02 promotion",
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
        f"[MSRC] gain={true['gain_over_base_bpc']:+.6f} "
        f"far={true['far_gain_over_near_only_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
