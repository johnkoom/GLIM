#!/usr/bin/env python3
"""Diagnostic: train compact boundary-bit trees directly on order64 residual errors."""

from __future__ import annotations

import gc
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_LOCAL as aligned
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_AUDIT as fusion
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SEALED = ROOT / "GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_SCALE_1M.json"
DESIGN = ROOT / "GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_1M.json"
WEIGHTS = np.asarray([0.0, 0.125, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
FEATURES = 128
TRAIN_EXAMPLES = 200_000
MAX_NODE_MODELS = 64
MIN_NODE_EXAMPLES = 512
SEED = 40101


def selected_features(serialized: dict[str, Any]) -> np.ndarray:
    counts: Counter[int] = Counter()
    for tree in serialized["trees"]:
        for node in tree["nodes"]:
            lag = int(node["split_lag"])
            if lag > 0:
                counts[lag - 1] += 1
    ordered = sorted(counts, key=lambda feature: (-counts[feature], feature))
    if len(ordered) < FEATURES:
        raise RuntimeError("sealed forest exposed too few distinct raw-bit addresses")
    return np.asarray(ordered[:FEATURES], dtype=np.int64)


def examples_with_targets(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
    feature_columns: np.ndarray,
    limit: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bits, choices, nodes, anchors = base.encode_stream(ids, codes, lengths, grammar)
    all_positions = np.flatnonzero(choices)
    all_positions = all_positions[anchors[all_positions] >= 256]
    if limit is not None and len(all_positions) > limit:
        selected = np.linspace(0, len(all_positions) - 1, limit, dtype=np.int64)
        positions = all_positions[selected]
    else:
        positions = all_positions
    all_base = fusion.base_choice_probabilities(bits, choices, *base_arrays, base_stats)
    all_choice_positions = np.flatnonzero(choices)
    choice_indices = np.searchsorted(all_choice_positions, positions)
    probability = all_base[choice_indices]
    full = aligned.aligned_history_matrix(ids, codes, lengths, anchors, positions, 256, 8, 49)
    selected_bits = full[:, feature_columns].astype(np.float32, copy=True)
    matrix = np.empty((len(positions), len(feature_columns) + 1), dtype=np.float32)
    matrix[:, 0] = np.log(
        np.clip(probability, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - probability, 1e-6, 1.0)
    ).astype(np.float32)
    matrix[:, 1:] = selected_bits
    targets = bits[positions].astype(np.uint8, copy=True)
    grammar_nodes = nodes[positions].astype(np.int32, copy=True)
    del bits, choices, nodes, anchors, full, selected_bits, all_base, all_choice_positions
    return matrix, grammar_nodes, targets, probability


def choose_nodes(nodes: np.ndarray) -> list[int]:
    values, counts = np.unique(nodes, return_counts=True)
    order = np.argsort(-counts)
    result = []
    for index in order:
        if int(counts[index]) < MIN_NODE_EXAMPLES or len(result) >= MAX_NODE_MODELS:
            break
        result.append(int(values[index]))
    return result


def train_models(
    matrix: np.ndarray, nodes: np.ndarray, targets: np.ndarray,
) -> dict[int, HistGradientBoostingClassifier]:
    models = {}
    for grammar_node in choose_nodes(nodes):
        selected = np.flatnonzero(nodes == grammar_node)
        if len(np.unique(targets[selected])) < 2:
            continue
        model = HistGradientBoostingClassifier(
            loss="log_loss", learning_rate=0.1, max_iter=32, max_leaf_nodes=15,
            max_depth=4, min_samples_leaf=64, l2_regularization=4.0,
            random_state=SEED, early_stopping=False,
        )
        model.fit(matrix[selected], targets[selected])
        models[grammar_node] = model
    return models


def predict_models(
    matrix: np.ndarray,
    nodes: np.ndarray,
    base_probability: np.ndarray,
    models: dict[int, HistGradientBoostingClassifier],
) -> tuple[np.ndarray, float]:
    result = base_probability.copy()
    covered = 0
    for grammar_node, model in models.items():
        selected = np.flatnonzero(nodes == grammar_node)
        if len(selected) == 0:
            continue
        result[selected] = model.predict_proba(matrix[selected])[:, 1]
        covered += len(selected)
    return result, covered / max(len(nodes), 1)


def bpc_grid(
    targets: np.ndarray,
    base_probability: np.ndarray,
    residual_probability: np.ndarray,
    characters: int,
) -> np.ndarray:
    result = np.empty(len(WEIGHTS), dtype=np.float64)
    for index, weight in enumerate(WEIGHTS):
        probability = (1.0 - weight) * base_probability + weight * residual_probability
        selected = np.where(targets == 1, probability, 1.0 - probability)
        result[index] = -np.log2(np.clip(selected, 1e-30, 1.0)).sum() / characters
    return result


def run_arm(
    name: str,
    base_train: np.ndarray,
    residual_train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    serialized_forest: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    feature_columns = selected_features(serialized_forest)
    print(f"[RBB-{name}] train order64 on first 500K", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    print(f"[RBB-{name}] collect residual GLIM bits", flush=True)
    train_x, train_nodes, train_y, _train_base = examples_with_targets(
        residual_train, codes, lengths, grammar, base_arrays, base_stats,
        feature_columns, TRAIN_EXAMPLES,
    )
    print(f"[RBB-{name}] fit node-conditional residual bit boost", flush=True)
    models = train_models(train_x, train_nodes, train_y)
    del train_x, train_nodes, train_y, _train_base
    gc.collect()
    cal_x, cal_nodes, cal_y, cal_base = examples_with_targets(
        calibration, codes, lengths, grammar, base_arrays, base_stats,
        feature_columns, None,
    )
    cal_residual, cal_coverage = predict_models(cal_x, cal_nodes, cal_base, models)
    cal_losses = bpc_grid(cal_y, cal_base, cal_residual, len(calibration))
    selected_index = min(range(len(WEIGHTS)), key=lambda i: (cal_losses[i], WEIGHTS[i]))
    del cal_x, cal_nodes, cal_y, cal_base, cal_residual
    gc.collect()
    test_x, test_nodes, test_y, test_base = examples_with_targets(
        test, codes, lengths, grammar, base_arrays, base_stats,
        feature_columns, None,
    )
    test_residual, test_coverage = predict_models(test_x, test_nodes, test_base, models)
    test_losses = bpc_grid(test_y, test_base, test_residual, len(test))
    result = {
        "arm": name,
        "selected_weight": float(WEIGHTS[selected_index]),
        "calibration_bpc_by_weight": {
            str(float(weight)): float(cal_losses[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "test_bpc_by_weight": {
            str(float(weight)): float(test_losses[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "base_choice_bpc": float(test_losses[0]),
        "combined_choice_bpc": float(test_losses[selected_index]),
        "gain_over_base_bpc": float(test_losses[0] - test_losses[selected_index]),
        "node_models": len(models),
        "calibration_coverage": float(cal_coverage),
        "test_coverage": float(test_coverage),
        "selected_feature_count": len(feature_columns),
        "selected_far_feature_count": int(sum((int(feature) // 98) + 1 >= 4 for feature in feature_columns)),
        "finite": bool(np.isfinite(cal_losses).all() and np.isfinite(test_losses).all()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, models, test_x, test_nodes, test_y, test_base, test_residual
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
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
    grammar = base.LegalGrammar([char for char in chars if not g712.is_hangul(char)])
    arms = {
        "TRUE": run_arm(
            "TRUE", base_train, residual_train, calibration, test,
            true_codes, true_lengths, grammar, sealed["arms"]["TRUE"]["model"],
        ),
        "SHUFFLE": run_arm(
            "SHUFFLE", base_train, residual_train, calibration, test,
            shuffle_codes, shuffle_lengths, grammar, sealed["arms"]["SHUFFLE"]["model"],
        ),
    }
    margin = arms["SHUFFLE"]["combined_choice_bpc"] - arms["TRUE"]["combined_choice_bpc"]
    gates = {
        "true_gain_ge_0_01": arms["TRUE"]["gain_over_base_bpc"] >= 0.01,
        "true_weight_positive": arms["TRUE"]["selected_weight"] > 0.0,
        "shuffle_worse_than_true": margin > 0.0,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_RESIDUAL_BIT_BOOST_TO_BOOLEAN_IMPLEMENTATION" if all(gates.values()) else "KILL_ORDER64_RESIDUAL_BIT_BOOST"
    result = {
        "schema": "GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train), "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration), "test_chars": len(test),
            "base_table_bits": 23, "train_examples": TRAIN_EXAMPLES,
            "features": FEATURES, "maximum_node_models": MAX_NODE_MODELS,
            "weights": WEIGHTS.tolist(),
        },
        "arms": arms,
        "shuffle_minus_true_bpc": margin,
        "gates": gates,
        "claim_boundary": "sklearn diagnostic only; no final GLIM model or 4-02 promotion",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "sealed_sha256": provenance.sha256_file(SEALED),
            "cache_sha256": provenance.sha256_file(CACHE),
            "base_train_sha256": provenance.array_sha256(base_train),
            "residual_train_sha256": provenance.array_sha256(residual_train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[RBB] gain={arms['TRUE']['gain_over_base_bpc']:+.6f} "
        f"shuffle={margin:+.6f} verdict={verdict}", flush=True,
    )


if __name__ == "__main__":
    main()
