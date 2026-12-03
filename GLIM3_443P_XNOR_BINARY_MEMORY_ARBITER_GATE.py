#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 443P: learned binary arbitration between standard and signed-KV memories."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_439P_XNOR_LEARNED_ADDRESS_LEDGER_GATE as G439
import GLIM3_441P_XNOR_KV_INTEGER_LINEAR_ATTENTION_GATE as G441


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_443P_XNOR_표준관계기억_이진중재_CARD.md"
OUTPUT = ROOT / "_glim3_443p_local" / "glim3_443p_results.json"
CODE_VERSION = "GLIM3_443P_XNOR_BINARY_MEMORY_ARBITER_GATE_V1"


class BoolGateSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        ctx.save_for_backward(value)
        return (value >= 0).to(value.dtype)

    @staticmethod
    def backward(ctx, gradient):
        (value,) = ctx.saved_tensors
        return gradient * (value.abs() <= 1).to(gradient.dtype)


class ArbitratedSignedKV(G441.IntegerKVLinearAttention):
    def __init__(self, core, dim: int) -> None:
        super().__init__(core, dim)
        self.source_gate = core.BitSliceLinear(dim, dim)


class BinaryMemoryArbiterGLIM(G439.LedgerGLIM):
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
            relation_memory, diagnostics = self.relation(
                first, value_ownership_control
            )
            standard_memory, _, _ = self.base.context_layers[1]._memory_from_sequence(
                first, "full", False
            )
            gate_logits = self.relation.source_gate(first)
            source_gate = BoolGateSTE.apply(gate_logits)
            chosen_memory = self.core.fixed_word(
                source_gate * relation_memory + (1.0 - source_gate) * standard_memory
            )
            final, _ = self.base.context_layers[1]._apply_context(first, chosen_memory)
            diagnostics["gate"] = source_gate
            diagnostics["mid_state_change"] = (
                chosen_memory != standard_memory
            ).float().mean()
            diagnostics["finite"] = diagnostics["finite"] & torch.isfinite(chosen_memory).all()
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


def arbiter_direct_gate(activation, xnor, training):
    gate_density = activation["nonzero_gate_channel_fraction"]
    checks = {
        "xnor_exact": xnor["qk_dot_xnor_mismatches"] == 0,
        "matrix_read_exact": xnor["kv_matrix_pair_sum_mismatches"] == 0,
        "qkv_binary": xnor["nonbinary_qkv_values"] == 0,
        "relation_read_nonempty": activation["selected_one_fraction"] >= 0.05,
        "source_gate_not_saturated": 0.05 <= gate_density <= 0.95,
        "chosen_memory_differs": activation["mid_q3_state_change_fraction"] >= 0.05,
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "relation_signs_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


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
        G439.LearnedAddressLedger = ArbitratedSignedKV
        G439.LedgerGLIM = BinaryMemoryArbiterGLIM
        G439.ledger_xnor_audit = G441.linear_xnor_audit
        G439.ledger_direct_gate = arbiter_direct_gate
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
        "GLIM3_439P_SELF_TEST_PASS": "GLIM3_443P_SELF_TEST_PASS",
        "GLIM3_439P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_443P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_439P_QUALITY_FAIL": "GLIM3_443P_QUALITY_FAIL",
        "GLIM3_439P_NO_SCORE_STOP": "GLIM3_443P_NO_SCORE_STOP",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "standard_memory_preserved": True,
            "signed_kv_relation_memory": True,
            "binary_source_gate": True,
            "float_source_mixture": False,
            "source_gate_per_position_channel": True,
        })
        result["activation"]["relation_read_nonempty_fraction"] = result["activation"].pop("nonempty_read_fraction")
        result["activation"]["binary_relation_source_fraction"] = result["activation"].pop("ledger_nonzero_fraction")
        result["activation"]["chosen_standard_memory_difference_fraction"] = result["activation"].pop("mid_q3_state_change_fraction")
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 binary-two-memory-arbiter primary screen; no "
            "official 58/66/38 or quality-improvement claim before independent split"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_443P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("표준·관계기억 이진중재 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
