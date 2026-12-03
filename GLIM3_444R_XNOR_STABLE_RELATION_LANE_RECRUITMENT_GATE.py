#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 444R: stable learned binary lane recruitment for relation memory."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_439P_XNOR_LEARNED_ADDRESS_LEDGER_GATE as G439
import GLIM3_441P_XNOR_KV_INTEGER_LINEAR_ATTENTION_GATE as G441
import GLIM3_443P_XNOR_BINARY_MEMORY_ARBITER_GATE as G443


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_444R_XNOR_관계차선_안정모집_CARD.md"
OUTPUT = ROOT / "_glim3_444r_local" / "glim3_444r_results.json"
CODE_VERSION = "GLIM3_444R_XNOR_STABLE_RELATION_LANE_RECRUITMENT_GATE_V1"


class StrictBoolSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.save_for_backward(value)
        return (value > 0).to(value.dtype)

    @staticmethod
    def backward(ctx, gradient):
        (value,) = ctx.saved_tensors
        return gradient * (value.abs() <= 1).to(gradient.dtype)


class StableLaneSignedKV(G441.IntegerKVLinearAttention):
    def __init__(self, core, dim: int) -> None:
        super().__init__(core, dim)
        self.lane_gate_shadow = nn.Parameter(torch.zeros(dim))


class StableLaneArbiterGLIM(G439.LedgerGLIM):
    def forward(
        self,
        token_ids: torch.Tensor,
        relation_enabled: bool,
        value_ownership_control: bool = False,
        return_internal: bool = False,
    ):
        identity = self.base.encode_ids(token_ids)
        first = self.base.context_layers[0](identity, context_mode="full")
        if relation_enabled:
            relation_memory, diagnostics = self.relation(first, value_ownership_control)
            standard_memory, _, _ = self.base.context_layers[1]._memory_from_sequence(
                first, "full", False
            )
            lane_gate = StrictBoolSTE.apply(self.relation.lane_gate_shadow).view(1, 1, -1)
            chosen_memory = self.core.fixed_word(
                lane_gate * relation_memory + (1.0 - lane_gate) * standard_memory
            )
            final, _ = self.base.context_layers[1]._apply_context(first, chosen_memory)
            diagnostics["gate"] = lane_gate.expand_as(first)
            diagnostics["mid_state_change"] = (
                chosen_memory != standard_memory
            ).float().mean()
            middle = chosen_memory
        else:
            middle = first
            final = self.base.context_layers[1](first, context_mode="full")
            diagnostics = {
                "relation": None,
                "relation_word": torch.zeros_like(first),
                "gate": torch.zeros_like(first),
                "selected_fraction": torch.zeros((), device=first.device),
                "mid_state_change": torch.zeros((), device=first.device),
                "finite": torch.isfinite(first).all(),
            }
        logits = self.base.score_states(final)
        if return_internal:
            return logits, first, middle, final, diagnostics
        return logits


def run(self_test: bool):
    originals = {
        "relation": G439.LearnedAddressLedger,
        "model": G439.LedgerGLIM,
        "xnor": G439.ledger_xnor_audit,
        "direct": G439.ledger_direct_gate,
        "card": G439.CARD,
        "output": G439.OUTPUT,
        "version": G439.CODE_VERSION,
    }
    try:
        G439.LearnedAddressLedger = StableLaneSignedKV
        G439.LedgerGLIM = StableLaneArbiterGLIM
        G439.ledger_xnor_audit = G441.linear_xnor_audit
        G439.ledger_direct_gate = G443.arbiter_direct_gate
        G439.CARD = CARD
        G439.OUTPUT = OUTPUT
        G439.CODE_VERSION = CODE_VERSION
        result = G439.run(self_test)
    finally:
        G439.LearnedAddressLedger = originals["relation"]
        G439.LedgerGLIM = originals["model"]
        G439.ledger_xnor_audit = originals["xnor"]
        G439.ledger_direct_gate = originals["direct"]
        G439.CARD = originals["card"]
        G439.OUTPUT = originals["output"]
        G439.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_439P_SELF_TEST_PASS": "GLIM3_444R_SELF_TEST_PASS",
        "GLIM3_439P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_444R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_439P_QUALITY_FAIL": "GLIM3_444R_QUALITY_FAIL_CLOSE_BINARY_MEMORY_ARBITER",
        "GLIM3_439P_NO_SCORE_STOP": "GLIM3_444R_NO_SCORE_STOP_CLOSE_BINARY_MEMORY_ARBITER",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "position_conditioned_source_gate": False,
            "shared_lane_recruitment_gate": True,
            "gate_initially_standard_memory": True,
        })
        result["activation"]["relation_read_nonempty_fraction"] = result["activation"].pop("nonempty_read_fraction")
        result["activation"]["recruited_relation_lane_fraction"] = result["activation"].pop("ledger_nonzero_fraction")
        result["activation"]["chosen_standard_memory_difference_fraction"] = result["activation"].pop("mid_q3_state_change_fraction")
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 stable-binary-lane-arbiter primary screen; no "
            "official 58/66/38 or quality-improvement claim before independent split"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_444R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("관계차선 안정모집 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
