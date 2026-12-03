#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 439P: jointly learned exact-binary address ledger over multiple past values."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_439P_XNOR_학습주소_다중증거장부_CARD.md"
OUTPUT = ROOT / "_glim3_439p_local" / "glim3_439p_results.json"
CODE_VERSION = "GLIM3_439P_XNOR_LEARNED_ADDRESS_LEDGER_GATE_V1"
ADDRESS_BITS = 4
VALUE_BITS = 16


class LearnedAddressLedger(nn.Module):
    def __init__(self, core, dim: int) -> None:
        super().__init__()
        self.core = core
        self.dim = dim
        self.query_shadow = nn.Parameter(torch.empty(G437.HEADS * ADDRESS_BITS, dim))
        self.key_shadow = nn.Parameter(torch.empty(G437.HEADS * ADDRESS_BITS, dim))
        self.value_shadow = nn.Parameter(torch.empty(G437.HEADS * VALUE_BITS, dim))
        bound = 1.0 / math.sqrt(dim)
        nn.init.uniform_(self.query_shadow, -bound, bound)
        nn.init.uniform_(self.key_shadow, -bound, bound)
        nn.init.uniform_(self.value_shadow, -bound, bound)

    def _project(
        self, states: torch.Tensor, shadow: torch.Tensor, width: int
    ) -> torch.Tensor:
        projected = F.linear(
            self.core.fixed_word(states), self.core.hard_sign(shadow)
        ) / self.core.power_of_two_divisor(self.dim)
        binary = self.core.hard_sign(projected)
        shape = (states.size(0), states.size(1), G437.HEADS, width)
        return binary.view(shape).transpose(1, 2)

    def binary_qkv(self, states: torch.Tensor, value_ownership_control: bool):
        value_source = (
            torch.roll(states, shifts=1, dims=0)
            if value_ownership_control
            else states
        )
        return (
            self._project(states, self.query_shadow, ADDRESS_BITS),
            self._project(states, self.key_shadow, ADDRESS_BITS),
            self._project(value_source, self.value_shadow, VALUE_BITS),
        )

    def relation_matrix(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        products = query.unsqueeze(-2) * key.unsqueeze(-3)
        hard = ((products + 1.0) * 0.5).prod(dim=-1)
        # Forward is exact 0/1. Only backward uses a smooth exact-address surrogate.
        score = products.sum(dim=-1)
        soft = torch.sigmoid(2.0 * (score - (ADDRESS_BITS - 1.0)))
        return hard + soft - soft.detach()

    def forward(self, states: torch.Tensor, value_ownership_control: bool):
        batch, length, _ = states.shape
        query, key, value = self.binary_qkv(states, value_ownership_control)
        relation = self.relation_matrix(query, key)
        causal = torch.tril(
            torch.ones(length, length, dtype=relation.dtype, device=states.device),
            diagonal=-1,
        )
        relation = relation * causal
        count = relation.sum(dim=-1, keepdim=True)
        summed = torch.matmul(relation, value)
        majority = torch.where(
            count > 0, self.core.hard_sign(summed), torch.zeros_like(summed)
        )
        compact = majority.transpose(1, 2).reshape(batch, length, -1)
        memory = self.core.fixed_word(compact.repeat_interleave(2, dim=-1))
        eligible_pairs = causal.sum() * batch * G437.HEADS
        eligible_queries = max(length - 1, 0) * batch * G437.HEADS
        nonempty = (count[:, :, 1:, :] > 0).float().sum() if length > 1 else count.sum() * 0
        return memory, {
            "relation": relation,
            "relation_word": memory,
            "gate": (memory != 0).to(memory.dtype),
            "selected_fraction": nonempty / max(eligible_queries, 1),
            "relation_density": relation.sum() / eligible_pairs.clamp_min(1),
            "mid_state_change": (memory != states).float().mean(),
            "finite": torch.isfinite(memory).all() & torch.isfinite(relation).all(),
        }


class LedgerGLIM(G437.JointGLIM):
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
            memory, diagnostics = self.relation(first, value_ownership_control)
            final, _ = self.base.context_layers[1]._apply_context(first, memory)
            middle = memory
        else:
            middle = first
            final = self.base.context_layers[1](first, context_mode="full")
            diagnostics = {
                "relation": None,
                "relation_word": torch.zeros_like(first),
                "gate": torch.zeros_like(first),
                "selected_fraction": torch.zeros((), device=first.device),
                "relation_density": torch.zeros((), device=first.device),
                "mid_state_change": torch.zeros((), device=first.device),
                "finite": torch.isfinite(first).all(),
            }
        logits = self.base.score_states(final)
        if return_internal:
            return logits, first, middle, final, diagnostics
        return logits


@torch.no_grad()
def ledger_xnor_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    identity = model.base.encode_ids(x)
    first = model.base.context_layers[0](identity, context_mode="full")
    query, key, _ = model.relation.binary_qkv(first, False)
    dot = torch.matmul(query, key.transpose(-2, -1)).round().to(torch.int64)
    matches = (query.unsqueeze(-2) == key.unsqueeze(-3)).sum(-1).to(torch.int64)
    rebuilt = 2 * matches - ADDRESS_BITS
    relation = model.relation.relation_matrix(query, key)
    exact = (matches == ADDRESS_BITS).to(relation.dtype)
    _, diagnostics = model.relation(first, False)
    return {
        "qk_dot_xnor_mismatches": int(torch.count_nonzero(dot != rebuilt)),
        "exact_address_relation_mismatches": int(torch.count_nonzero(relation != exact)),
        "nonbinary_relation_values": int(torch.count_nonzero((relation != 0) & (relation != 1))),
        "tested_scores": int(dot.numel()),
        "relation_density": float(diagnostics["relation_density"]),
    }


def ledger_direct_gate(activation, xnor, training):
    checks = {
        "xnor_exact": xnor["qk_dot_xnor_mismatches"] == 0,
        "address_relation_exact": xnor["exact_address_relation_mismatches"] == 0,
        "relation_binary": xnor["nonbinary_relation_values"] == 0,
        "relation_density": 0.01 <= xnor["relation_density"] <= 0.50,
        "nonempty_reads": activation["selected_one_fraction"] >= 0.05,
        "ledger_nonzero": activation["nonzero_gate_channel_fraction"] >= 0.05,
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "relation_signs_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


def run(self_test: bool):
    originals = {
        "relation": G437.JointBinaryRelation,
        "model": G437.JointGLIM,
        "xnor": G437.xnor_audit,
        "direct": G437.direct_gate,
        "card": G437.CARD,
        "output": G437.OUTPUT,
        "version": G437.CODE_VERSION,
    }
    try:
        G437.JointBinaryRelation = LearnedAddressLedger
        G437.JointGLIM = LedgerGLIM
        G437.xnor_audit = ledger_xnor_audit
        G437.direct_gate = ledger_direct_gate
        G437.CARD = CARD
        G437.OUTPUT = OUTPUT
        G437.CODE_VERSION = CODE_VERSION
        result = G437.run(self_test)
    finally:
        G437.JointBinaryRelation = originals["relation"]
        G437.JointGLIM = originals["model"]
        G437.xnor_audit = originals["xnor"]
        G437.direct_gate = originals["direct"]
        G437.CARD = originals["card"]
        G437.OUTPUT = originals["output"]
        G437.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_437P_SELF_TEST_PASS": "GLIM3_439P_SELF_TEST_PASS",
        "GLIM3_437P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_439P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_437P_QUALITY_FAIL": "GLIM3_439P_QUALITY_FAIL",
        "GLIM3_437P_NO_SCORE_STOP": "GLIM3_439P_NO_SCORE_STOP",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "address_bits_per_head": ADDRESS_BITS,
            "address_buckets_per_head": 1 << ADDRESS_BITS,
            "value_bits_per_head": VALUE_BITS,
            "single_winner": False,
            "all_exact_address_matches_accumulated": True,
            "integer_value_ledger": True,
            "second_glim_native_read_compose": True,
        })
        result["activation"]["nonempty_read_fraction"] = result["activation"].pop("selected_one_fraction")
        result["activation"]["ledger_nonzero_fraction"] = result["activation"].pop("nonzero_gate_channel_fraction")
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 exact-address-ledger primary screen; no official "
            "58/66/38 or quality-improvement claim before independent split"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_439P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("학습주소 다중증거장부 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
