#!/usr/bin/env python3
"""Capacity-scaled phase Boolean forest over frozen GLIM canonical addresses."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_AUDIT as frozen
import GLIM4_01_CANONICAL_LABELED_ADDRESS_SCALE_10M_AUDIT as scale
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM4_01_PHASE_BOOLEAN_FOREST_SCALE_10M.json"
DESIGN = ROOT / "GLIM4_01_PHASE_BOOLEAN_FOREST_SCALE_10M_사전설계.md"
PARENT = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_SCALE_10M.json"
TRAIN_EXAMPLES = 800_000
SEED = 40_101_655


def new_boolean_forest() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        loss="log_loss",
        learning_rate=0.05,
        max_iter=64,
        max_leaf_nodes=31,
        max_depth=6,
        min_samples_leaf=128,
        l2_regularization=8.0,
        random_state=SEED,
        early_stopping=False,
    )


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    scale.TRAIN_EXAMPLES = TRAIN_EXAMPLES
    scale.TABLE_BITS = 25
    frozen.phase.causal.new_model = new_boolean_forest
    sealed = json.loads(frozen.SEALED.read_text(encoding="utf-8"))
    near_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
    with np.load(frozen.CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:5_000_000]
    residual_train = all_train[5_000_000:10_000_000]
    calibration = all_train[10_000_000:10_050_000]
    test = all_train[10_050_000:10_150_000]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[:10_000_000], minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED + 1, False,
    )
    grammar = base.LegalGrammar([char for char in chars if not g712.is_hangul(char)])
    arms: dict[str, Any] = {}
    arms["TRUE"] = scale.run_arm(
        "TRUE", base_train, residual_train, calibration, test,
        true_codes, true_lengths, grammar, near_columns, 0,
    )
    true = arms["TRUE"]
    scout_gates = {
        "true_gain_ge_0_15": true["gain_over_base_bpc"] >= 0.15,
        "far_gain_ge_0_02": true["far_gain_over_near_label_bpc"] >= 0.02,
        "far_shuffle_ci_positive": true["far_value_shuffle"]["ci95_low"] > 0.0,
        "base_drop_lt_0_01": true["base_hash"]["drop_rate"] < 0.01,
        "finite": true["finite"],
    }
    if all(scout_gates.values()):
        for offset, (name, codes, lengths) in enumerate((
            ("SHUFFLE", shuffle_codes, shuffle_lengths),
            ("TOKEN", token_codes, token_lengths),
        ), start=1):
            arms[name] = scale.run_arm(
                name, base_train, residual_train, calibration, test,
                codes, lengths, grammar, near_columns, offset,
            )
    controls_ran = "SHUFFLE" in arms and "TOKEN" in arms
    margins = {
        name: arms[name]["full_choice_bpc"] - true["full_choice_bpc"]
        for name in ("SHUFFLE", "TOKEN") if name in arms
    }
    gates = {
        **scout_gates,
        "controls_ran": controls_ran,
        "shuffle_margin_ge_0_10": controls_ran and margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": controls_ran and margins["TOKEN"] >= 0.10,
        "all_control_base_drop_lt_0_01": controls_ran and max(
            arms[name]["base_hash"]["drop_rate"] for name in ("SHUFFLE", "TOKEN")
        ) < 0.01,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_PHASE_BOOLEAN_FOREST_BUILD_EXECUTABLE"
        if all(gates.values()) else "KILL_PHASE_BOOLEAN_FOREST_AT_10M"
    )
    result = {
        "schema": "GLIM4_01_PHASE_BOOLEAN_FOREST_SCALE_10M_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "phase_train_examples": TRAIN_EXAMPLES,
            "base_table_bits": 25,
            "forest": {
                "stages": 64,
                "maximum_depth": 6,
                "maximum_leaves": 31,
                "minimum_leaf_examples": 128,
                "learning_rate": 0.05,
                "l2": 8.0,
            },
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "arms": arms,
        "scout_gates": scout_gates,
        "controls_ran": controls_ran,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "capacity-scaled 10M audit; no executable/40M/4-02 claim",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_sha256": provenance.sha256_file(PARENT),
            "frozen_source_sha256": provenance.sha256_file(Path(frozen.__file__)),
            "scale_source_sha256": provenance.sha256_file(Path(scale.__file__)),
            "cache_sha256": provenance.sha256_file(frozen.CACHE),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[PBF10] gain={true['gain_over_base_bpc']:+.6f} "
        f"far={true['far_gain_over_near_label_bpc']:+.6f} "
        f"controls={controls_ran} margins={margins}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
