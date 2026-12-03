#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 453R: preserve standard GLIM memory and add one Q6 delta residual."""

from __future__ import annotations

import argparse
from pathlib import Path

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_452P_XNOR_Q6_DELTA_FAST_WEIGHT_GATE as G452


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_453R_XNOR_Q6_델타잔차_표준기억보존_CARD.md"
OUTPUT = ROOT / "_glim3_453r_local" / "glim3_453r_results.json"
CODE_VERSION = "GLIM3_453R_XNOR_Q6_DELTA_RESIDUAL_GATE_V1"


class DeltaResidualRelation(G452.DeltaFastWeightMemory):
    def forward(self, states, additive_control: bool):
        memory, diagnostics = super().forward(states, additive_control)
        corrected = self.core.fixed_word(states + 0.5 * memory)
        diagnostics["mid_state_change"] = (corrected != states).float().mean()
        diagnostics["relation_word"] = memory
        diagnostics["finite"] = diagnostics["finite"] & corrected.isfinite().all()
        return corrected, diagnostics


def run(self_test: bool):
    originals = {
        "relation": G437.JointBinaryRelation,
        "xnor": G437.xnor_audit,
        "direct": G437.direct_gate,
        "card": G437.CARD,
        "output": G437.OUTPUT,
        "version": G437.CODE_VERSION,
    }
    try:
        G437.JointBinaryRelation = DeltaResidualRelation
        G437.xnor_audit = G452.delta_exactness_audit
        G437.direct_gate = G452.delta_direct_gate
        G437.CARD = CARD
        G437.OUTPUT = OUTPUT
        G437.CODE_VERSION = CODE_VERSION
        result = G437.run(self_test)
    finally:
        G437.JointBinaryRelation = originals["relation"]
        G437.xnor_audit = originals["xnor"]
        G437.direct_gate = originals["direct"]
        G437.CARD = originals["card"]
        G437.OUTPUT = originals["output"]
        G437.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_437P_SELF_TEST_PASS": "GLIM3_453R_SELF_TEST_PASS",
        "GLIM3_437P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_453R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_437P_QUALITY_FAIL": "GLIM3_453R_QUALITY_FAIL_CLOSE_DELTA_RESIDUAL",
        "GLIM3_437P_NO_SCORE_STOP": "GLIM3_453R_NO_SCORE_STOP_CLOSE_DELTA_RESIDUAL",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "key_query_bits_per_head": G452.KEY_BITS,
            "value_bits_per_head": G452.VALUE_BITS,
            "fast_weight_state": "signed_q6_rne_saturating",
            "delta_divisor": G452.KEY_BITS,
            "main_update": "error_correcting_delta",
            "control_update": "additive_same_qkv",
            "standard_second_glim_memory_preserved": True,
            "fixed_residual_scale": 0.5,
            "human_semantic_labels": False,
            "external_models_weights_embeddings": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 structural repair preserving standard GLIM memory; "
            "no official 58/66/38, packed-XNOR speed, or quality claim before independent validation"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_453R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("델타잔차 표준기억보존 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
