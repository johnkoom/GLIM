#!/usr/bin/env python3
"""Preregistered 40M scale audit of confidence-gated GLIM dual rails."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_ROUTER_AUDIT as router
import GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_SCALE_10M_AUDIT as scale
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
PARENT = ROOT / "GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_SCALE_10M.json"
DESIGN = ROOT / "GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_SCALE_40M_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_SCALE_40M.json"
TRAIN_EXAMPLES = 800_000
TABLE_BITS = 26
TRIE_NODE_CAP = 50_000_001


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    if parent["verdict"] != "PASS_CONFIDENCE_GATED_DUAL_RAIL_10M_TO_40M":
        raise RuntimeError("10M parent did not pass")
    scale.TRAIN_EXAMPLES = TRAIN_EXAMPLES
    scale.TABLE_BITS = TABLE_BITS
    scale.TRIE_NODE_CAP = TRIE_NODE_CAP
    sealed = json.loads(router.SEALED.read_text(encoding="utf-8"))
    near_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
    with np.load(router.CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    memory_train = all_train[:20_000_000]
    rail_train = all_train[20_000_000:40_000_000]
    calibration = all_val[262_500:275_000]
    test = all_val[275_000:325_000]
    boundary = np.asarray([not g712.is_hangul(char) for char in chars], dtype=np.uint8)
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[:40_000_000], minlength=len(chars))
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
        arms[name] = scale.run_arm(
            name, memory_train, rail_train, calibration, test, codes, lengths,
            grammar, near_columns, boundary, offset + 40,
        )
    true = arms["TRUE"]
    margins = {
        name: arms[name]["full_bpc"] - true["full_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    gates = {
        "true_gain_ge_0_15": true["gain_over_base_bpc"] >= 0.15,
        "exact_adds_ge_0_10": true["gain_over_canonical_fallback_only_bpc"] >= 0.10,
        "canonical_fallback_adds_ge_0_015": true["gain_over_exact_only_bpc"] >= 0.015,
        "exact_shuffle_ci_positive": true["exact_rail_shuffle"]["ci95_low"] > 0.0,
        "canonical_fallback_shuffle_ci_positive": (
            true["canonical_fallback_shuffle"]["ci95_low"] > 0.0
        ),
        "shuffle_margin_ge_0_08": margins["SHUFFLE"] >= 0.08,
        "token_margin_ge_0_08": margins["TOKEN"] >= 0.08,
        "base_drop_lt_0_01": max(row["base_hash"]["drop_rate"] for row in arms.values()) < 0.01,
        "trie_overflow_zero": all(row["trie"]["overflow"] == 0 for row in arms.values()),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_CONFIDENCE_GATED_DUAL_RAIL_40M_TO_100M"
        if all(gates.values()) else "KILL_CONFIDENCE_GATED_DUAL_RAIL_AT_40M"
    )
    result = {
        "schema": "GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_SCALE_40M_V1",
        "verdict": verdict,
        "configuration": {
            "memory_train_chars": len(memory_train),
            "rail_train_chars": len(rail_train),
            "calibration_slice": [262_500, 275_000],
            "test_slice": [275_000, 325_000],
            "rail_train_examples": TRAIN_EXAMPLES,
            "base_table_bits": TABLE_BITS,
            "trie_node_cap": TRIE_NODE_CAP,
            "confidence_threshold": router.CONFIDENCE_THRESHOLD,
            "weights": router.WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "40M scale audit; no 100M/executable/4-02 claim",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_sha256": provenance.sha256_file(PARENT),
            "scale_source_sha256": provenance.sha256_file(Path(scale.__file__)),
            "router_source_sha256": provenance.sha256_file(Path(router.__file__)),
            "cache_sha256": provenance.sha256_file(router.CACHE),
            "memory_train_sha256": provenance.array_sha256(memory_train),
            "rail_train_sha256": provenance.array_sha256(rail_train),
            "calibration_sha256": provenance.array_sha256(calibration),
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
        f"[CGDR40] gain={true['gain_over_base_bpc']:+.6f} "
        f"exact_add={true['gain_over_canonical_fallback_only_bpc']:+.6f} "
        f"fallback_add={true['gain_over_exact_only_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
