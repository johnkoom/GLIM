#!/usr/bin/env python3
"""Confidence-gated selector for dedicated far GLIM bit laws."""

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
import GLIM4_01_MULTISCALE_RESIDUAL_BIT_ROUTER_AUDIT as multiscale
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SEALED = ROOT / "GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_SCALE_1M.json"
DESIGN = ROOT / "GLIM4_01_SELECTIVE_FAR_BIT_ROUTER_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_SELECTIVE_FAR_BIT_ROUTER_1M.json"
SEED = 40101


def logit(probability: np.ndarray) -> np.ndarray:
    value = np.clip(probability, 1e-6, 1.0 - 1e-6)
    return np.log(value / (1.0 - value))


def router_features(
    base_probability: np.ndarray,
    full_probability: np.ndarray,
    far_probability: np.ndarray | None,
) -> np.ndarray:
    base_logit = logit(base_probability)
    full_logit = logit(full_probability)
    if far_probability is None:
        return np.stack((
            base_logit, full_logit,
            np.abs(full_logit - base_logit),
            np.abs(full_probability - 0.5),
        ), axis=1).astype(np.float32)
    far_logit = logit(far_probability)
    return np.stack((
        base_logit, full_logit, far_logit,
        np.abs(full_logit - base_logit),
        np.abs(far_logit - base_logit),
        np.abs(far_logit - full_logit),
        np.abs(full_probability - 0.5),
        np.abs(far_probability - 0.5),
    ), axis=1).astype(np.float32)


def new_router() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        loss="log_loss", learning_rate=0.1, max_iter=32, max_leaf_nodes=7,
        max_depth=3, min_samples_leaf=128, l2_regularization=8.0,
        random_state=SEED, early_stopping=False,
    )


def probability_loss(targets: np.ndarray, probability: np.ndarray) -> np.ndarray:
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
    full_columns = multiscale.model_columns(full_features, union_features)
    far_columns = multiscale.model_columns(far_features, union_features)
    print(f"[SFBR-{name}] train base/full/far laws", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_x, train_nodes, train_y, _ = diagnostic.examples_with_targets(
        residual_train, codes, lengths, grammar, base_arrays, base_stats,
        union_features, diagnostic.TRAIN_EXAMPLES,
    )
    selected_nodes = diagnostic.choose_nodes(train_nodes)
    full_models = multiscale.train_models(
        train_x, train_nodes, train_y, full_columns, selected_nodes,
    )
    far_models = multiscale.train_models(
        train_x, train_nodes, train_y, far_columns, selected_nodes,
    )
    del train_x, train_nodes, train_y
    gc.collect()

    cal_x, cal_nodes, cal_y, cal_base = diagnostic.examples_with_targets(
        calibration, codes, lengths, grammar, base_arrays, base_stats, union_features, None,
    )
    cal_full = multiscale.predict_models(
        cal_x, cal_nodes, cal_base, full_models, full_columns,
    )
    cal_far = multiscale.predict_models(
        cal_x, cal_nodes, cal_base, far_models, far_columns,
    )
    far_router = new_router()
    nofar_router = new_router()
    far_router.fit(router_features(cal_base, cal_full, cal_far), cal_y)
    nofar_router.fit(router_features(cal_base, cal_full, None), cal_y)
    del cal_x, cal_nodes, cal_y, cal_base, cal_full, cal_far
    gc.collect()

    test_x, test_nodes, test_y, test_base = diagnostic.examples_with_targets(
        test, codes, lengths, grammar, base_arrays, base_stats, union_features, None,
    )
    test_full = multiscale.predict_models(
        test_x, test_nodes, test_base, full_models, full_columns,
    )
    test_far = multiscale.predict_models(
        test_x, test_nodes, test_base, far_models, far_columns,
    )
    far_probability = far_router.predict_proba(
        router_features(test_base, test_full, test_far),
    )[:, 1]
    nofar_probability = nofar_router.predict_proba(
        router_features(test_base, test_full, None),
    )[:, 1]
    base_loss = probability_loss(test_y, test_base)
    far_loss = probability_loss(test_y, far_probability)
    nofar_loss = probability_loss(test_y, nofar_probability)

    permutation = causal.node_permutation(test_nodes, SEED + seed_offset)
    shuffled = test_x.copy()
    shuffled[:, far_columns[1:]] = test_x[permutation][:, far_columns[1:]]
    shuffled_full = multiscale.predict_models(
        shuffled, test_nodes, test_base, full_models, full_columns,
    )
    shuffled_far = multiscale.predict_models(
        shuffled, test_nodes, test_base, far_models, far_columns,
    )
    shuffled_probability = far_router.predict_proba(
        router_features(test_base, shuffled_full, shuffled_far),
    )[:, 1]
    shuffled_loss = probability_loss(test_y, shuffled_probability)
    choice_rate = len(test_y) / len(test)
    base_bpc = float(base_loss.sum() / len(test))
    combined_bpc = float(far_loss.sum() / len(test))
    nofar_bpc = float(nofar_loss.sum() / len(test))
    result = {
        "arm": name,
        "base_choice_bpc": base_bpc,
        "selective_far_choice_bpc": combined_bpc,
        "no_far_router_choice_bpc": nofar_bpc,
        "gain_over_base_bpc": base_bpc - combined_bpc,
        "far_advantage_over_no_far_bpc": nofar_bpc - combined_bpc,
        "far_bit_shuffle": causal.block_ci(shuffled_loss - far_loss, choice_rate),
        "full_models": len(full_models),
        "far_models": len(far_models),
        "router_features": 8,
        "no_far_router_features": 4,
        "finite": bool(
            np.isfinite(base_loss).all() and np.isfinite(far_loss).all()
            and np.isfinite(nofar_loss).all() and np.isfinite(shuffled_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, full_models, far_models, far_router, nofar_router
    del test_x, test_nodes, test_y, test_base, test_full, test_far
    del far_probability, nofar_probability, shuffled, shuffled_full, shuffled_far, shuffled_probability
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    full_features, far_features, union_features = multiscale.feature_contract(
        sealed["arms"]["TRUE"]["model"],
    )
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
        name: arms[name]["selective_far_choice_bpc"] - arms["TRUE"]["selective_far_choice_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_10": true["gain_over_base_bpc"] >= 0.10,
        "far_advantage_ge_0_01": true["far_advantage_over_no_far_bpc"] >= 0.01,
        "far_shuffle_ci_positive": true["far_bit_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_SELECTIVE_FAR_ROUTER_TO_INTEGER" if all(gates.values()) else "KILL_SELECTIVE_FAR_BIT_ROUTER"
    result = {
        "schema": "GLIM4_01_SELECTIVE_FAR_BIT_ROUTER_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train), "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration), "test_chars": len(test),
            "base_table_bits": 23, "train_examples": diagnostic.TRAIN_EXAMPLES,
            "full_feature_count": len(full_features), "far_feature_count": len(far_features),
            "union_feature_count": len(union_features),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "sklearn selective-router diagnostic; no integer model, scaling, or 4-02 promotion",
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
        f"[SFBR] gain={true['gain_over_base_bpc']:+.6f} far={true['far_advantage_over_no_far_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
