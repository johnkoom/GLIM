#!/usr/bin/env python3
"""Causal audit of raw GLIM bits in the order64 residual bit-boost diagnostic."""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SEALED = ROOT / "GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_SCALE_1M.json"
DESIGN = ROOT / "GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_1M.json"
SEED = 40101


def new_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        loss="log_loss", learning_rate=0.1, max_iter=32, max_leaf_nodes=15,
        max_depth=4, min_samples_leaf=64, l2_regularization=4.0,
        random_state=SEED, early_stopping=False,
    )


def train_node_models(
    matrix: np.ndarray,
    nodes: np.ndarray,
    targets: np.ndarray,
    columns: slice,
    selected_nodes: list[int],
) -> dict[int, HistGradientBoostingClassifier]:
    models = {}
    for grammar_node in selected_nodes:
        rows = np.flatnonzero(nodes == grammar_node)
        if len(rows) < diagnostic.MIN_NODE_EXAMPLES or len(np.unique(targets[rows])) < 2:
            continue
        model = new_model()
        model.fit(matrix[rows, columns], targets[rows])
        models[grammar_node] = model
    return models


def predict_node_models(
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
        if len(rows) == 0:
            continue
        result[rows] = model.predict_proba(matrix[rows, columns])[:, 1]
        covered += len(rows)
    return result, covered / max(len(nodes), 1)


def selected_loss(
    targets: np.ndarray,
    base_probability: np.ndarray,
    model_probability: np.ndarray,
    weight: float,
) -> np.ndarray:
    probability = (1.0 - weight) * base_probability + weight * model_probability
    selected = np.where(targets == 1, probability, 1.0 - probability)
    return -np.log2(np.clip(selected, 1e-30, 1.0))


def block_ci(delta_choice_loss: np.ndarray, choice_rate: float) -> dict[str, float | int]:
    block = 256
    blocks = len(delta_choice_loss) // block
    if blocks < 2:
        return {"delta_bpc": float(delta_choice_loss.mean() * choice_rate), "ci95_low": float("nan"), "ci95_high": float("nan"), "blocks": blocks}
    values = delta_choice_loss[:blocks * block].reshape(blocks, block).mean(axis=1) * choice_rate
    mean = float(values.mean())
    half = 1.96 * float(values.std(ddof=1)) / math.sqrt(blocks)
    return {"delta_bpc": mean, "ci95_low": mean - half, "ci95_high": mean + half, "blocks": blocks}


def node_permutation(nodes: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    permutation = np.arange(len(nodes), dtype=np.int64)
    for node in np.unique(nodes):
        rows = np.flatnonzero(nodes == node)
        shuffled = rows.copy()
        rng.shuffle(shuffled)
        permutation[rows] = shuffled
    return permutation


def run_arm(
    name: str,
    base_train: np.ndarray,
    residual_train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    feature_columns: np.ndarray,
    seed_offset: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    print(f"[RBBC-{name}] train order64 base", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_x, train_nodes, train_y, _ = diagnostic.examples_with_targets(
        residual_train, codes, lengths, grammar, base_arrays, base_stats,
        feature_columns, diagnostic.TRAIN_EXAMPLES,
    )
    selected_nodes = diagnostic.choose_nodes(train_nodes)
    print(f"[RBBC-{name}] train full and logit-only residual laws", flush=True)
    full_models = train_node_models(train_x, train_nodes, train_y, slice(None), selected_nodes)
    logit_models = train_node_models(train_x, train_nodes, train_y, slice(0, 1), selected_nodes)
    del train_x, train_nodes, train_y
    gc.collect()

    cal_x, cal_nodes, cal_y, cal_base = diagnostic.examples_with_targets(
        calibration, codes, lengths, grammar, base_arrays, base_stats, feature_columns, None,
    )
    cal_full, cal_coverage = predict_node_models(cal_x, cal_nodes, cal_base, full_models, slice(None))
    cal_logit, _ = predict_node_models(cal_x, cal_nodes, cal_base, logit_models, slice(0, 1))
    full_grid = diagnostic.bpc_grid(cal_y, cal_base, cal_full, len(calibration))
    logit_grid = diagnostic.bpc_grid(cal_y, cal_base, cal_logit, len(calibration))
    full_index = min(range(len(diagnostic.WEIGHTS)), key=lambda i: (full_grid[i], diagnostic.WEIGHTS[i]))
    logit_index = min(range(len(diagnostic.WEIGHTS)), key=lambda i: (logit_grid[i], diagnostic.WEIGHTS[i]))
    del cal_x, cal_nodes, cal_y, cal_base, cal_full, cal_logit
    gc.collect()

    test_x, test_nodes, test_y, test_base = diagnostic.examples_with_targets(
        test, codes, lengths, grammar, base_arrays, base_stats, feature_columns, None,
    )
    test_full, test_coverage = predict_node_models(test_x, test_nodes, test_base, full_models, slice(None))
    test_logit, _ = predict_node_models(test_x, test_nodes, test_base, logit_models, slice(0, 1))
    full_test_grid = diagnostic.bpc_grid(test_y, test_base, test_full, len(test))
    logit_test_grid = diagnostic.bpc_grid(test_y, test_base, test_logit, len(test))
    full_weight = float(diagnostic.WEIGHTS[full_index])
    logit_weight = float(diagnostic.WEIGHTS[logit_index])
    clean_loss = selected_loss(test_y, test_base, test_full, full_weight)
    logit_loss = selected_loss(test_y, test_base, test_logit, logit_weight)

    permutation = node_permutation(test_nodes, SEED + seed_offset)
    raw_shuffled_x = test_x.copy()
    raw_shuffled_x[:, 1:] = test_x[permutation, 1:]
    raw_shuffled_probability, _ = predict_node_models(
        raw_shuffled_x, test_nodes, test_base, full_models, slice(None),
    )
    raw_shuffled_loss = selected_loss(test_y, test_base, raw_shuffled_probability, full_weight)
    del raw_shuffled_x, raw_shuffled_probability

    far_model_columns = np.asarray([
        index + 1 for index, feature in enumerate(feature_columns)
        if (int(feature) // (49 * 2)) + 1 >= 4
    ], dtype=np.int64)
    far_shuffled_x = test_x.copy()
    far_shuffled_x[:, far_model_columns] = test_x[permutation][:, far_model_columns]
    far_shuffled_probability, _ = predict_node_models(
        far_shuffled_x, test_nodes, test_base, full_models, slice(None),
    )
    far_shuffled_loss = selected_loss(test_y, test_base, far_shuffled_probability, full_weight)
    choice_rate = len(test_y) / len(test)
    base_bpc = float(full_test_grid[0])
    full_bpc = float(full_test_grid[full_index])
    logit_bpc = float(logit_test_grid[logit_index])
    result = {
        "arm": name,
        "selected_full_weight": full_weight,
        "selected_logit_only_weight": logit_weight,
        "base_choice_bpc": base_bpc,
        "full_choice_bpc": full_bpc,
        "logit_only_choice_bpc": logit_bpc,
        "gain_over_base_bpc": base_bpc - full_bpc,
        "full_gain_over_logit_only_bpc": logit_bpc - full_bpc,
        "full_calibration_bpc_by_weight": {
            str(float(weight)): float(full_grid[index]) for index, weight in enumerate(diagnostic.WEIGHTS)
        },
        "full_test_bpc_by_weight": {
            str(float(weight)): float(full_test_grid[index]) for index, weight in enumerate(diagnostic.WEIGHTS)
        },
        "logit_only_test_bpc_by_weight": {
            str(float(weight)): float(logit_test_grid[index]) for index, weight in enumerate(diagnostic.WEIGHTS)
        },
        "raw_bit_shuffle": block_ci(raw_shuffled_loss - clean_loss, choice_rate),
        "far_bit_shuffle": block_ci(far_shuffled_loss - clean_loss, choice_rate),
        "node_models": len(full_models),
        "calibration_coverage": float(cal_coverage),
        "test_coverage": float(test_coverage),
        "far_feature_count": int(len(far_model_columns)),
        "finite": bool(
            np.isfinite(full_grid).all() and np.isfinite(logit_grid).all()
            and np.isfinite(full_test_grid).all() and np.isfinite(logit_test_grid).all()
            and np.isfinite(raw_shuffled_loss).all() and np.isfinite(far_shuffled_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, full_models, logit_models
    del test_x, test_nodes, test_y, test_base, test_full, test_logit
    del clean_loss, logit_loss, raw_shuffled_loss, far_shuffled_x, far_shuffled_probability, far_shuffled_loss
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    feature_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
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
            name, base_train, residual_train, calibration, test,
            codes, lengths, grammar, feature_columns, offset,
        )
    margins = {
        name: arms[name]["full_choice_bpc"] - arms["TRUE"]["full_choice_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_10": true["gain_over_base_bpc"] >= 0.10,
        "full_over_logit_only_ge_0_02": true["full_gain_over_logit_only_bpc"] >= 0.02,
        "raw_shuffle_delta_ge_0_02": true["raw_bit_shuffle"]["delta_bpc"] >= 0.02,
        "raw_shuffle_ci_positive": true["raw_bit_shuffle"]["ci95_low"] > 0.0,
        "far_shuffle_ci_positive": true["far_bit_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_RESIDUAL_GLIM_BITS_TO_INTEGER_IMPLEMENTATION" if all(gates.values()) else "KILL_RESIDUAL_BIT_BOOST_CAUSAL_GATE"
    result = {
        "schema": "GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train), "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration), "test_chars": len(test),
            "base_table_bits": 23, "train_examples": diagnostic.TRAIN_EXAMPLES,
            "fixed_feature_count": len(feature_columns),
            "fixed_feature_columns_sha256": provenance.array_sha256(feature_columns),
            "weights": diagnostic.WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "sklearn causal diagnostic; no final GLIM model or 4-02 promotion",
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
        f"[RBBC] gain={true['gain_over_base_bpc']:+.6f} raw={true['raw_bit_shuffle']['delta_bpc']:+.6f} "
        f"far={true['far_bit_shuffle']['delta_bpc']:+.6f} shuffle={margins['SHUFFLE']:+.6f} "
        f"token={margins['TOKEN']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
