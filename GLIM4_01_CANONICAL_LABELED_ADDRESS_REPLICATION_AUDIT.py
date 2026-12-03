#!/usr/bin/env python3
"""Fresh 50K confirmation of the frozen canonical labeled-address circuit."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_AUDIT as frozen
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_REPLICATION_1M_50K.json"
DESIGN = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_REPLICATION_사전설계.md"
PARENT = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_1M.json"


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    sealed = json.loads(frozen.SEALED.read_text(encoding="utf-8"))
    near_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
    with np.load(frozen.CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:500_000]
    residual_train = all_train[500_000:1_000_000]
    calibration = all_val[75_000:87_500]
    test = all_val[87_500:137_500]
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
        arms[name] = frozen.run_arm(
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
        "far_over_near_label_ge_0_01": true["far_gain_over_near_label_bpc"] >= 0.01,
        "far_shuffle_ci_positive": true["far_value_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "sources_outside_order64": true["test_audit"]["maximum_source_bit_gap"] >= 64,
        "exact_pairs_excluded": true["test_audit"]["exact_pair_candidates_excluded"] > 0,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_CANONICAL_LABELED_ADDRESS_REPLICATION"
        if all(gates.values()) else "KILL_CANONICAL_LABELED_ADDRESS_AFTER_REPLICATION"
    )
    result = {
        "schema": "GLIM4_01_CANONICAL_LABELED_ADDRESS_REPLICATION_V1",
        "verdict": verdict,
        "configuration": {
            "algorithm_frozen": True,
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_slice": [75_000, 87_500],
            "test_slice": [87_500, 137_500],
            "test_chars": len(test),
            "weights": frozen.WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "fresh 50K replication only; no scale or 4-02 promotion",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_sha256": provenance.sha256_file(PARENT),
            "frozen_source_sha256": provenance.sha256_file(Path(frozen.__file__)),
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
        f"[CLAP-REP] gain={true['gain_over_base_bpc']:+.6f} "
        f"far={true['far_gain_over_near_label_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
