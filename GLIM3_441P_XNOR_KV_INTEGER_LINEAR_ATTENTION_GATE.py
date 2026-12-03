#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 441P: binary Q/K/V linear attention using a causal integer KV matrix."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_439P_XNOR_LEARNED_ADDRESS_LEDGER_GATE as G439


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_441P_XNOR_KV정수행렬_선형주의_CARD.md"
OUTPUT = ROOT / "_glim3_441p_local" / "glim3_441p_results.json"
CODE_VERSION = "GLIM3_441P_XNOR_KV_INTEGER_LINEAR_ATTENTION_GATE_V1"
KEY_BITS = 8
VALUE_BITS = 16


class IntegerKVLinearAttention(nn.Module):
    def __init__(self, core, dim: int) -> None:
        super().__init__()
        self.core = core
        self.dim = dim
        self.query_shadow = nn.Parameter(torch.empty(G437.HEADS * KEY_BITS, dim))
        self.key_shadow = nn.Parameter(torch.empty(G437.HEADS * KEY_BITS, dim))
        self.value_shadow = nn.Parameter(torch.empty(G437.HEADS * VALUE_BITS, dim))
        bound = 1.0 / math.sqrt(dim)
        nn.init.uniform_(self.query_shadow, -bound, bound)
        nn.init.uniform_(self.key_shadow, -bound, bound)
        nn.init.uniform_(self.value_shadow, -bound, bound)

    def _project(self, states: torch.Tensor, shadow: torch.Tensor, width: int):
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
            self._project(states, self.query_shadow, KEY_BITS),
            self._project(states, self.key_shadow, KEY_BITS),
            self._project(value_source, self.value_shadow, VALUE_BITS),
        )

    @staticmethod
    def raw_matrix_read(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor):
        outer = key.unsqueeze(-1) * value.unsqueeze(-2)
        prefix = torch.cumsum(outer, dim=2) - outer
        return torch.einsum("bhtk,bhtkv->bhtv", query, prefix)

    def forward(self, states: torch.Tensor, value_ownership_control: bool):
        batch, length, _ = states.shape
        query, key, value = self.binary_qkv(states, value_ownership_control)
        raw = self.raw_matrix_read(query, key, value)
        past = torch.arange(length, dtype=raw.dtype, device=states.device)
        denominator = (past * KEY_BITS).clamp_min(1).view(1, 1, length, 1)
        averaged = raw / denominator
        compact = averaged.transpose(1, 2).reshape(batch, length, -1)
        memory = self.core.fixed_word(compact.repeat_interleave(2, dim=-1))
        nonempty = (raw[:, :, 1:, :] != 0).any(dim=-1).float().mean() if length > 1 else raw.sum() * 0
        return memory, {
            "relation": None,
            "relation_word": memory,
            "gate": (memory != 0).to(memory.dtype),
            "selected_fraction": nonempty,
            "relation_density": torch.ones((), device=states.device),
            "mid_state_change": (memory != states).float().mean(),
            "finite": torch.isfinite(memory).all() & torch.isfinite(raw).all(),
        }


@torch.no_grad()
def linear_xnor_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    identity = model.base.encode_ids(x)
    first = model.base.context_layers[0](identity, context_mode="full")
    query, key, value = model.relation.binary_qkv(first, False)
    dot = torch.matmul(query, key.transpose(-2, -1)).round().to(torch.int64)
    matches = (query.unsqueeze(-2) == key.unsqueeze(-3)).sum(-1).to(torch.int64)
    rebuilt = 2 * matches - KEY_BITS
    matrix_read = model.relation.raw_matrix_read(query, key, value)
    causal = torch.tril(
        torch.ones(seq_len, seq_len, dtype=dot.dtype, device=device), diagonal=-1
    )
    pair_read = torch.einsum(
        "bhts,bhsv->bhtv", dot.to(value.dtype) * causal, value
    )
    _, diagnostics = model.relation(first, False)
    return {
        "qk_dot_xnor_mismatches": int(torch.count_nonzero(dot != rebuilt)),
        "kv_matrix_pair_sum_mismatches": int(torch.count_nonzero(matrix_read != pair_read)),
        "nonbinary_qkv_values": int(sum(
            torch.count_nonzero((tensor != -1) & (tensor != 1)).item()
            for tensor in (query, key, value)
        )),
        "tested_scores": int(dot.numel()),
        "nonempty_read_fraction": float(diagnostics["selected_fraction"]),
    }


def linear_direct_gate(activation, xnor, training):
    checks = {
        "xnor_exact": xnor["qk_dot_xnor_mismatches"] == 0,
        "matrix_read_exact": xnor["kv_matrix_pair_sum_mismatches"] == 0,
        "qkv_binary": xnor["nonbinary_qkv_values"] == 0,
        "nonempty_reads": activation["selected_one_fraction"] >= 0.05,
        "memory_nonzero": activation["nonzero_gate_channel_fraction"] >= 0.05,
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
        "xnor": G439.ledger_xnor_audit,
        "direct": G439.ledger_direct_gate,
        "card": G439.CARD,
        "output": G439.OUTPUT,
        "version": G439.CODE_VERSION,
    }
    try:
        G439.LearnedAddressLedger = IntegerKVLinearAttention
        G439.ledger_xnor_audit = linear_xnor_audit
        G439.ledger_direct_gate = linear_direct_gate
        G439.CARD = CARD
        G439.OUTPUT = OUTPUT
        G439.CODE_VERSION = CODE_VERSION
        result = G439.run(self_test)
    finally:
        G439.LearnedAddressLedger = originals["relation"]
        G439.ledger_xnor_audit = originals["xnor"]
        G439.ledger_direct_gate = originals["direct"]
        G439.CARD = originals["card"]
        G439.OUTPUT = originals["output"]
        G439.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_439P_SELF_TEST_PASS": "GLIM3_441P_SELF_TEST_PASS",
        "GLIM3_439P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_441P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_439P_QUALITY_FAIL": "GLIM3_441P_QUALITY_FAIL",
        "GLIM3_439P_NO_SCORE_STOP": "GLIM3_441P_NO_SCORE_STOP",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "key_query_bits_per_head": KEY_BITS,
            "value_bits_per_head": VALUE_BITS,
            "exact_address_buckets": False,
            "integer_kv_outer_product_ledger": True,
            "softmax": False,
            "single_winner": False,
        })
        result["activation"]["linear_read_nonempty_fraction"] = result["activation"].pop("nonempty_read_fraction")
        result["activation"]["linear_memory_nonzero_fraction"] = result["activation"].pop("ledger_nonzero_fraction")
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 binary-KV-linear-attention primary screen; no "
            "official 58/66/38 or quality-improvement claim before independent split"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_441P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("XNOR KV 선형주의 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
