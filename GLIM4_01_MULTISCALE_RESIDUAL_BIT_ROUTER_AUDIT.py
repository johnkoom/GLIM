#!/usr/bin/env python3
"""Dedicated far-lane audit for the GLIM order64 residual bit router."""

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
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SEALED = ROOT / "GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_SCALE_1M.json"
DESIGN = ROOT / "GLIM4_01_MULTISCALE_RESIDUAL_BIT_ROUTER_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_MULTISCALE_RESIDUAL_BIT_ROUTER_1M.json"
A_WEIGHTS = np.asarray([0.0, 0.5, 0.75, 1.0], dtype=np.float64)
B_WEIGHTS = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
FAR_FEATURES = 64
SEED = 40101


def ranked_features(serialized: dict[str, Any]) -> list[int]:
    counts: Counter[int] = Counter()
    for tree in serialized["trees"]:
        for node in tree["nodes"]:
            lag = int(node["split_lag"])
            if lag > 0:
                counts[lag - 1] += 1
    return sorted(counts, key=lambda feature: (-counts[feature], feature))


def feature_contract(serialized: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ranked = ranked_features(serialized)
    full = np.asarray(ranked[:diagnostic.FEATURES], dtype=np.int64)
    far = np.asarray([
        feature for feature in ranked if (int(feature) // (49 * 2)) + 1 >= 4
    ][:FAR_FEATURES], dtype=np.int64)
    if len(far) != FAR_FEATURES:
        raise RuntimeError("sealed train forest exposed fewer than 64 distinct far addresses")
    union = np.asarray(sorted(set(full.tolist()) | set(far.tolist())), dtype=np.int64)
    return full, far, union


def model_columns(features: np.ndarray, union: np.ndarray) -> np.ndarray:
    lookup = {int(feature): index + 1 for index, feature in enumerate(union.tolist())}
    return np.asarray([0] + [lookup[int(feature)] for feature in features], dtype=np.int64)


def train_models(
    matrix: np.ndarray,
    nodes: np.ndarray,
    targets: np.ndarray,
    columns: np.ndarray,
    selected_nodes: list[int],
) -> dict[int, HistGradientBoostingClassifier]:
    models = {}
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
) -> np.ndarray:
    result = base_probability.copy()
    for grammar_node, model in models.items():
        rows = np.flatnonzero(nodes == grammar_node)
        if len(rows):
            result[rows] = model.predict_proba(matrix[rows][:, columns])[:, 1]
    return result


def logits(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def routed_probability(
    base_probability: np.ndarray,
    full_probability: np.ndarray,
    far_probability: np.ndarray,
    a_weight: float,
    b_weight: float,
) -> np.ndarray:
    base_logit = logits(base_probability)
    value = (
        base_logit
        + a_weight * (logits(full_probability) - base_logit)
        + b_weight * (logits(far_probability) - base_logit)
    )
    value = np.clip(value, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-value))


def grid(
    targets: np.ndarray,
    base_probability: np.ndarray,
    full_probability: np.ndarray,
    far_probability: np.ndarray,
    characters: int,
) -> tuple[np.ndarray, np.ndarray]:
    losses = np.empty((len(A_WEIGHTS), len(B_WEIGHTS)), dtype=np.float64)
    for a_index, a_weight in enumerate(A_WEIGHTS):
        for b_index, b_weight in enumerate(B_WEIGHTS):
            probability = routed_probability(
                base_probability, full_probability, far_probability,
                float(a_weight), float(b_weight),
            )
            selected = np.where(targets == 1, probability, 1.0 - probability)
            losses[a_index, b_index] = -np.log2(np.clip(selected, 1e-30, 1.0)).sum() / characters
    selected = min(
        ((a, b) for a in range(len(A_WEIGHTS)) for b in range(len(B_WEIGHTS))),
        key=lambda pair: (losses[pair], A_WEIGHTS[pair[0]], B_WEIGHTS[pair[1]]),
    )
    return losses, np.asarray(selected, dtype=np.int64)


def choice_loss(
    targets: np.ndarray,
    base_probability: np.ndarray,
    full_probability: np.ndarray,
    far_probability: np.ndarray,
    a_weight: float,
    b_weight: float,
) -> np.ndarray:
    probability = routed_probability(
        base_probability, full_probability, far_probability, a_weight, b_weight,
    )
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
    full_features: np.ndarray,
    far_features: np.ndarray,
    union_features: np.ndarray,
    seed_offset: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    full_columns = model_columns(full_features, union_features)
    far_columns = model_columns(far_features, union_features)
    print(f"[MRBR-{name}] train order64 and full/far residual lanes", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_x, train_nodes, train_y, _ = diagnostic.examples_with_targets(
        residual_train, codes, lengths, grammar, base_arrays, base_stats,
        union_features, diagnostic.TRAIN_EXAMPLES,
    )
    selected_nodes = diagnostic.choose_nodes(train_nodes)
    full_models = train_models(train_x, train_nodes, train_y, full_columns, selected_nodes)
    far_models = train_models(train_x, train_nodes, train_y, far_columns, selected_nodes)
    del train_x, train_nodes, train_y
    gc.collect()

    cal_x, cal_nodes, cal_y, cal_base = diagnostic.examples_with_targets(
        calibration, codes, lengths, grammar, base_arrays, base_stats, union_features, None,
    )
    cal_full = predict_models(cal_x, cal_nodes, cal_base, full_models, full_columns)
    cal_far = predict_models(cal_x, cal_nodes, cal_base, far_models, far_columns)
    calibration_grid, selected = grid(cal_y, cal_base, cal_full, cal_far, len(calibration))
    a_index, b_index = int(selected[0]), int(selected[1])
    a_weight, b_weight = float(A_WEIGHTS[a_index]), float(B_WEIGHTS[b_index])
    del cal_x, cal_nodes, cal_y, cal_base, cal_full, cal_far
    gc.collect()

    test_x, test_nodes, test_y, test_base = diagnostic.examples_with_targets(
        test, codes, lengths, grammar, base_arrays, base_stats, union_features, None,
    )
    test_full = predict_models(test_x, test_nodes, test_base, full_models, full_columns)
    test_far = predict_models(test_x, test_nodes, test_base, far_models, far_columns)
    test_grid, _unused = grid(test_y, test_base, test_full, test_far, len(test))
    clean_loss = choice_loss(test_y, test_base, test_full, test_far, a_weight, b_weight)
    removal_loss = choice_loss(test_y, test_base, test_full, test_far, a_weight, 0.0)

    permutation = causal.node_permutation(test_nodes, SEED + seed_offset)
    shuffled = test_x.copy()
    shuffled[:, far_columns[1:]] = test_x[permutation][:, far_columns[1:]]
    shuffled_full = predict_models(shuffled, test_nodes, test_base, full_models, full_columns)
    shuffled_far = predict_models(shuffled, test_nodes, test_base, far_models, far_columns)
    shuffled_loss = choice_loss(
        test_y, test_base, shuffled_full, shuffled_far, a_weight, b_weight,
    )
    choice_rate = len(test_y) / len(test)
    base_bpc = float(test_grid[0, 0])
    combined_bpc = float(test_grid[a_index, b_index])
    result = {
        "arm": name,
        "selected_full_weight": a_weight,
        "selected_far_weight": b_weight,
        "base_choice_bpc": base_bpc,
        "combined_choice_bpc": combined_bpc,
        "gain_over_base_bpc": base_bpc - combined_bpc,
        "calibration_bpc_grid": {
            f"full={float(a)},far={float(b)}": float(calibration_grid[ai, bi])
            for ai, a in enumerate(A_WEIGHTS) for bi, b in enumerate(B_WEIGHTS)
        },
        "test_bpc_grid": {
            f"full={float(a)},far={float(b)}": float(test_grid[ai, bi])
            for ai, a in enumerate(A_WEIGHTS) for bi, b in enumerate(B_WEIGHTS)
        },
        "far_removal": causal.block_ci(removal_loss - clean_loss, choice_rate),
        "far_bit_shuffle": causal.block_ci(shuffled_loss - clean_loss, choice_rate),
        "full_models": len(full_models),
        "far_models": len(far_models),
        "full_feature_count": len(full_features),
        "far_feature_count": len(far_features),
        "union_feature_count": len(union_features),
        "finite": bool(
            np.isfinite(calibration_grid).all() and np.isfinite(test_grid).all()
            and np.isfinite(clean_loss).all() and np.isfinite(removal_loss).all()
            and np.isfinite(shuffled_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, full_models, far_models
    del test_x, test_nodes, test_y, test_base, test_full, test_far, shuffled, shuffled_full, shuffled_far
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    full_features, far_features, union_features = feature_contract(sealed["arms"]["TRUE"]["model"])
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
    arms = {}
    for offset, (name, codes, lengths) in enumerate((
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    )):
        arms[name] = run_arm(
            name, base_train, residual_train, calibration, test, codes, lengths,
            grammar, full_features, far_features, union_features, offset,
        )
    margins = {
        name: arms[name]["combined_choice_bpc"] - arms["TRUE"]["combined_choice_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_10": true["gain_over_base_bpc"] >= 0.10,
        "true_far_weight_positive": true["selected_far_weight"] > 0.0,
        "far_removal_ci_positive": true["far_removal"]["ci95_low"] > 0.0,
        "far_shuffle_ci_positive": true["far_bit_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_MULTISCALE_RESIDUAL_ROUTER_TO_INTEGER" if all(gates.values()) else "KILL_MULTISCALE_RESIDUAL_BIT_ROUTER"
    result = {
        "schema": "GLIM4_01_MULTISCALE_RESIDUAL_BIT_ROUTER_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train), "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration), "test_chars": len(test),
            "base_table_bits": 23, "train_examples": diagnostic.TRAIN_EXAMPLES,
            "full_features_sha256": provenance.array_sha256(full_features),
            "far_features_sha256": provenance.array_sha256(far_features),
            "union_features_sha256": provenance.array_sha256(union_features),
            "full_weights": A_WEIGHTS.tolist(), "far_weights": B_WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "sklearn multiscale diagnostic; no integer model, scaling, or 4-02 promotion",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "sealed_sha256": provenance.sha256_file(SEALED),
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
        f"[MRBR] gain={true['gain_over_base_bpc']:+.6f} far={true['far_bit_shuffle']['delta_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
