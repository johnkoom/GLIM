#!/usr/bin/env python3
"""Untuned 50K holdout replication of the phase-tied multiscale circuit."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_PHASE_TIED_MULTISCALE_BITFLOW_CIRCUIT_AUDIT as circuit
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SEALED = ROOT / "GLIM4_01_BOUNDARY_ALIGNED_BIT_LAW_SCALE_1M.json"
PARENT = ROOT / "GLIM4_01_PHASE_TIED_MULTISCALE_BITFLOW_CIRCUIT_1M.json"
DESIGN = ROOT / "GLIM4_01_PHASE_TIED_MULTISCALE_REPLICATION_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_PHASE_TIED_MULTISCALE_REPLICATION_1M_50K.json"


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    near_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:500_000]
    residual_train = all_train[500_000:1_000_000]
    calibration = all_val[:12_500]
    test = all_val[25_000:75_000]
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
        arms[name] = circuit.run_arm(
            name, base_train, residual_train, calibration, test,
            codes, lengths, grammar, near_columns, offset + 100,
        )
    margins = {
        name: arms[name]["full_choice_bpc"] - arms["TRUE"]["full_choice_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_10": true["gain_over_base_bpc"] >= 0.10,
        "far_over_near_ge_0_01": true["far_gain_over_near_only_bpc"] >= 0.01,
        "far_shuffle_ci_positive": true["far_prefix_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "sources_outside_order64": true["test_audit"]["maximum_source_bit_gap"] >= 64,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_REPLICATION_TO_INTEGER_BOOLEAN"
        if all(gates.values()) else "KILL_PHASE_TIED_MULTISCALE_AFTER_REPLICATION"
    )
    result = {
        "schema": "GLIM4_01_PHASE_TIED_MULTISCALE_REPLICATION_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_slice": [0, 12_500],
            "discarded_seen_test_slice": [12_500, 25_000],
            "replication_test_slice": [25_000, 75_000],
            "replication_test_chars": len(test),
            "near_columns_sha256": provenance.array_sha256(near_columns),
            "no_model_or_hyperparameter_changes": True,
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "independent 50K replication; sklearn capacity model, not final integer circuit",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_audit_sha256": provenance.sha256_file(PARENT),
            "sealed_sha256": provenance.sha256_file(SEALED),
            "cache_sha256": provenance.sha256_file(CACHE),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[PTMB-REPL] gain={true['gain_over_base_bpc']:+.6f} "
        f"far={true['far_gain_over_near_only_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
