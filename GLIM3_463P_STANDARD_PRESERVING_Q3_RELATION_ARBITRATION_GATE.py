#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 463P: learned Q3 arbitration between standard and Q3 relation paths."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_463P_표준보존_Q3관계_자동중재_CARD.md"
OUTPUT = ROOT / "_glim3_463p_local" / "glim3_463p_results.json"
CODE_VERSION = "GLIM3_463P_STANDARD_PRESERVING_Q3_RELATION_ARBITRATION_GATE_V1"


class StandardPreservingArbitratedGLIM(G437.JointGLIM):
    def __init__(self, core, frame_table):
        super().__init__(core, frame_table)
        self.arbitrator = core.BitSliceLinear(G437.DIM, 1)

    def forward(
        self,
        token_ids,
        relation_enabled: bool,
        value_ownership_control: bool = False,
        return_internal: bool = False,
    ):
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        standard_final = self.base.context_layers[1](first, context_mode="full")
        if relation_enabled:
            middle, diagnostics = self.relation(first, value_ownership_control)
            relation_final = self.base.context_layers[1](middle, context_mode="full")
            evidence = self.core.fixed_word(first * diagnostics["relation_word"])
            gate_word = self.core.importance_word(self.arbitrator(evidence)) / 7.0
            final = self.core.fixed_word(
                standard_final + gate_word * (relation_final - standard_final)
            )
            diagnostics = dict(diagnostics)
            diagnostics["gate"] = gate_word
            diagnostics["mid_state_change"] = (final != standard_final).float().mean()
            diagnostics["finite"] = diagnostics["finite"] & torch.isfinite(final).all()
        else:
            middle = first
            final = standard_final
            diagnostics = {
                "relation": None,
                "relation_word": torch.zeros_like(first),
                "gate": torch.zeros((*first.shape[:-1], 1), device=first.device),
                "selected_fraction": torch.zeros((), device=first.device),
                "mid_state_change": torch.zeros((), device=first.device),
                "finite": torch.isfinite(final).all(),
            }
        logits = self.base.score_states(final)
        if return_internal:
            return logits, first, middle, final, diagnostics
        return logits


def arbitration_direct_gate(activation, xnor, training):
    checks = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": xnor["qkv_q3_mismatches"] == 0,
        "causal_exact": xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "multi_source_active": xnor["multi_source_query_fraction"] >= 0.20,
        "finite": xnor["nonfinite_values"] == 0,
        "arbitration_active": 0.05 <= activation["nonzero_gate_channel_fraction"] <= 0.95,
        "middle_changes": activation["mid_q3_state_change_fraction"] >= 0.05,
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "qkv_signs_learn": training["main"]["relation_sign_flip_fraction"] > 0,
        "parameters_learn": training["main"]["parameter_changed_fraction"] > 0,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


def run(self_test: bool):
    originals = {
        "model": G437.JointGLIM,
        "direct": G460.q3_direct_gate,
        "card": G460.CARD,
        "output": G460.OUTPUT,
        "version": G460.CODE_VERSION,
    }
    try:
        G437.JointGLIM = StandardPreservingArbitratedGLIM
        G460.q3_direct_gate = arbitration_direct_gate
        G460.CARD = CARD
        G460.OUTPUT = OUTPUT
        G460.CODE_VERSION = CODE_VERSION
        result = G460.run(self_test)
    finally:
        G437.JointGLIM = originals["model"]
        G460.q3_direct_gate = originals["direct"]
        G460.CARD = originals["card"]
        G460.OUTPUT = originals["output"]
        G460.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_460P_SELF_TEST_PASS": "GLIM3_463P_SELF_TEST_PASS",
        "GLIM3_460P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_463P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_460P_QUALITY_FAIL_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_463P_QUALITY_FAIL_CLOSE_STANDARD_RELATION_ARBITRATION",
        "GLIM3_460P_NO_SCORE_STOP_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_463P_NO_SCORE_STOP_CLOSE_STANDARD_RELATION_ARBITRATION",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "standard_path_always_computed": True,
            "relation_path_tokenwise_q3_arbitration": True,
            "human_arbitration_labels": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin Q3 standard-relation arbitration scout with float attention softmax; "
            "not packed speed, fully-binary normalization, or official 58/66/38 promotion"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print(result["verdict"] if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
