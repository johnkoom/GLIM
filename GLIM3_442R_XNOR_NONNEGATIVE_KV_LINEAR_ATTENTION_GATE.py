#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 442R: nonnegative XNOR-count recurrent linear attention."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_441P_XNOR_KV_INTEGER_LINEAR_ATTENTION_GATE as G441


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_442R_XNOR_비음수KV선형주의_CARD.md"
OUTPUT = ROOT / "_glim3_442r_local" / "glim3_442r_results.json"
CODE_VERSION = "GLIM3_442R_XNOR_NONNEGATIVE_KV_LINEAR_ATTENTION_GATE_V1"


class NonnegativeXNORLinearAttention(G441.IntegerKVLinearAttention):
    @staticmethod
    def xnor_count_read(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor):
        outer = key.unsqueeze(-1) * value.unsqueeze(-2)
        kv_prefix = torch.cumsum(outer, dim=2) - outer
        dot_value = torch.einsum("bhtk,bhtkv->bhtv", query, kv_prefix)
        value_prefix = torch.cumsum(value, dim=2) - value
        numerator_twice = dot_value + G441.KEY_BITS * value_prefix
        key_prefix = torch.cumsum(key, dim=2) - key
        dot_sum = torch.einsum("bhtk,bhtk->bht", query, key_prefix).unsqueeze(-1)
        past = torch.arange(key.size(2), dtype=query.dtype, device=query.device)
        denominator_twice = dot_sum + G441.KEY_BITS * past.view(1, 1, -1, 1)
        return numerator_twice, denominator_twice

    def forward(self, states: torch.Tensor, value_ownership_control: bool):
        batch, length, _ = states.shape
        query, key, value = self.binary_qkv(states, value_ownership_control)
        numerator, denominator = self.xnor_count_read(query, key, value)
        averaged = torch.where(
            denominator > 0,
            numerator / denominator.clamp_min(1),
            torch.zeros_like(numerator),
        )
        compact = averaged.transpose(1, 2).reshape(batch, length, -1)
        memory = self.core.fixed_word(compact.repeat_interleave(2, dim=-1))
        nonempty = (denominator[:, :, 1:, :] > 0).float().mean() if length > 1 else denominator.sum() * 0
        return memory, {
            "relation": None,
            "relation_word": memory,
            "gate": (memory != 0).to(memory.dtype),
            "selected_fraction": nonempty,
            "relation_density": torch.ones((), device=states.device),
            "mid_state_change": (memory != states).float().mean(),
            "finite": torch.isfinite(memory).all() & torch.isfinite(averaged).all(),
        }


@torch.no_grad()
def nonnegative_xnor_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    identity = model.base.encode_ids(x)
    first = model.base.context_layers[0](identity, context_mode="full")
    query, key, value = model.relation.binary_qkv(first, False)
    dot = torch.matmul(query, key.transpose(-2, -1)).round().to(torch.int64)
    matches = (query.unsqueeze(-2) == key.unsqueeze(-3)).sum(-1).to(torch.int64)
    rebuilt = 2 * matches - G441.KEY_BITS
    numerator2, denominator2 = model.relation.xnor_count_read(query, key, value)
    causal = torch.tril(
        torch.ones(seq_len, seq_len, dtype=matches.dtype, device=device), diagonal=-1
    )
    weights = matches.to(value.dtype) * causal
    pair_numerator = torch.einsum("bhts,bhsv->bhtv", weights, value)
    pair_denominator = weights.sum(dim=-1, keepdim=True)
    _, diagnostics = model.relation(first, False)
    return {
        "qk_dot_xnor_mismatches": int(torch.count_nonzero(dot != rebuilt)),
        "xnor_numerator_mismatches": int(torch.count_nonzero(numerator2 != 2 * pair_numerator)),
        "xnor_denominator_mismatches": int(torch.count_nonzero(denominator2 != 2 * pair_denominator)),
        "nonbinary_qkv_values": int(sum(
            torch.count_nonzero((tensor != -1) & (tensor != 1)).item()
            for tensor in (query, key, value)
        )),
        "tested_scores": int(dot.numel()),
        "nonempty_read_fraction": float(diagnostics["selected_fraction"]),
    }


def nonnegative_direct_gate(activation, xnor, training):
    checks = {
        "xnor_exact": xnor["qk_dot_xnor_mismatches"] == 0,
        "numerator_exact": xnor["xnor_numerator_mismatches"] == 0,
        "denominator_exact": xnor["xnor_denominator_mismatches"] == 0,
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
        "relation": G441.IntegerKVLinearAttention,
        "xnor": G441.linear_xnor_audit,
        "direct": G441.linear_direct_gate,
        "card": G441.CARD,
        "output": G441.OUTPUT,
        "version": G441.CODE_VERSION,
    }
    try:
        G441.IntegerKVLinearAttention = NonnegativeXNORLinearAttention
        G441.linear_xnor_audit = nonnegative_xnor_audit
        G441.linear_direct_gate = nonnegative_direct_gate
        G441.CARD = CARD
        G441.OUTPUT = OUTPUT
        G441.CODE_VERSION = CODE_VERSION
        result = G441.run(self_test)
    finally:
        G441.IntegerKVLinearAttention = originals["relation"]
        G441.linear_xnor_audit = originals["xnor"]
        G441.linear_direct_gate = originals["direct"]
        G441.CARD = originals["card"]
        G441.OUTPUT = originals["output"]
        G441.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_441P_SELF_TEST_PASS": "GLIM3_442R_SELF_TEST_PASS",
        "GLIM3_441P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_442R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_441P_QUALITY_FAIL": "GLIM3_442R_QUALITY_FAIL_CLOSE_KV_LINEAR_ATTENTION",
        "GLIM3_441P_NO_SCORE_STOP": "GLIM3_442R_NO_SCORE_STOP_CLOSE_KV_LINEAR_ATTENTION",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "signed_similarity": False,
            "nonnegative_xnor_count_weight": True,
            "integer_weight_range": [0, G441.KEY_BITS],
            "normalized_by_total_xnor_count": True,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 nonnegative-XNOR-linear-attention primary screen; "
            "no official 58/66/38 or quality-improvement claim before independent split"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_442R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("비음수 XNOR 선형주의 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
