#!/usr/bin/env python3
"""Per-family causal map for the sealed HCPI diagnostic contract."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_AUDIT as hcpi
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as fixed
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
PARENT = ROOT / "GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_1M.json"
DESIGN = ROOT / "GLIM4_01_HCPI_FAMILY_CAUSAL_MAP_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_HCPI_FAMILY_CAUSAL_MAP_1M.json"
FAMILY_NAMES = (
    "current_cho", "current_jung", "current_jong", "previous_jong_to_current_cho",
    "current_cho_plus_jung", "current_jung_plus_jong", "previous_jung_to_current_jung",
)
SEED = 40_101_646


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
    payloads, payload_widths = hcpi.component_parts(codes, lengths)
    print(f"[HCMAP-{name}] fit frozen-contract HCPI", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_x, train_nodes, train_y, _, _ = hcpi.examples(
        residual_train, codes, lengths, payloads, payload_widths,
        grammar, base_arrays, base_stats, hcpi.TRAIN_EXAMPLES,
    )
    selected_nodes = diagnostic.choose_nodes(train_nodes)
    models = fixed.train_models(train_x, train_nodes, train_y, slice(None), selected_nodes)
    del train_x, train_nodes, train_y
    gc.collect()
    cal_x, cal_nodes, cal_y, cal_base, _ = hcpi.examples(
        calibration, codes, lengths, payloads, payload_widths,
        grammar, base_arrays, base_stats, None,
    )
    cal_full, _ = fixed.predict_models(cal_x, cal_nodes, cal_base, models, slice(None))
    cal_grid = fixed.bpc_grid(cal_y, cal_base, cal_full, len(calibration))
    selected_index = min(
        range(len(hcpi.WEIGHTS)), key=lambda i: (cal_grid[i], hcpi.WEIGHTS[i]),
    )
    weight = float(hcpi.WEIGHTS[selected_index])
    del cal_x, cal_nodes, cal_y, cal_base, cal_full
    gc.collect()
    test_x, test_nodes, test_y, test_base, _ = hcpi.examples(
        test, codes, lengths, payloads, payload_widths,
        grammar, base_arrays, base_stats, None,
    )
    clean_probability, _ = fixed.predict_models(
        test_x, test_nodes, test_base, models, slice(None),
    )
    clean_loss = fixed.selected_loss(test_y, test_base, clean_probability, weight)
    permutation = causal.node_permutation(test_nodes, SEED + seed_offset)
    family_map: dict[str, Any] = {}
    choice_rate = len(test_y) / len(test)
    for family, family_name in enumerate(FAMILY_NAMES):
        shuffled = test_x.copy()
        start = 1 + family * hcpi.FEATURES_PER_FAMILY
        end = start + hcpi.FEATURES_PER_FAMILY
        shuffled[:, start:end] = test_x[permutation, start:end]
        shuffled_probability, _ = fixed.predict_models(
            shuffled, test_nodes, test_base, models, slice(None),
        )
        shuffled_loss = fixed.selected_loss(
            test_y, test_base, shuffled_probability, weight,
        )
        family_map[family_name] = causal.block_ci(
            shuffled_loss - clean_loss, choice_rate,
        )
        del shuffled, shuffled_probability, shuffled_loss
    result = {
        "arm": name,
        "selected_weight": weight,
        "clean_bpc": float(clean_loss.sum() / len(test)),
        "family_causal_map": family_map,
        "positive_ci_families": [
            family_name for family_name, row in family_map.items()
            if row["ci95_low"] > 0.0
        ],
        "finite": bool(np.isfinite(clean_loss).all()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, models
    del test_x, test_nodes, test_y, test_base, clean_probability, clean_loss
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
    result = {
        "schema": "GLIM4_01_HCPI_FAMILY_CAUSAL_MAP_V1",
        "verdict": "DIAGNOSTIC_ONLY",
        "family_names": FAMILY_NAMES,
        "arms": arms,
        "claim_boundary": "frozen-model test ablation map; no candidate promotion",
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
    print("[HCMAP] family causal map complete", flush=True)


if __name__ == "__main__":
    main()
