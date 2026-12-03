#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 457R: binary Q/K XNOR attention with Q3 values."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_456P_XNOR_SOFT_MULTI_ATTENTION_GATE as G456


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_457R_XNOR_Q3값_부분이진다중주의_CARD.md"
OUTPUT = ROOT / "_glim3_457r_local" / "glim3_457r_results.json"
CODE_VERSION = "GLIM3_457R_XNOR_Q3_VALUE_PARTIAL_BINARY_ATTENTION_GATE_V1"


class Q3ValueSoftAttention(G456.SoftMultiBinaryAttention):
    def binary_qkv(self, states, value_ownership_control: bool):
        value_source = torch.roll(states, shifts=1, dims=0) if value_ownership_control else states
        query = self._project(states, self.query_shadow)
        key = self._project(states, self.key_shadow)
        projected = F.linear(
            self.core.fixed_word(value_source), self.core.hard_sign(self.value_shadow)
        ) / self.core.power_of_two_divisor(self.dim)
        value = self.core.fixed_word(projected)
        shape = (states.size(0), states.size(1), G437.HEADS, G437.HEAD_DIM)
        value = value.view(shape).transpose(1,2)
        return query, key, value


@torch.no_grad()
def partial_binary_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    first = model.base.context_layers[0](model.base.encode_ids(x), context_mode="full")
    query, key, value = model.relation.binary_qkv(first, False)
    dot = torch.matmul(query, key.transpose(-2,-1)).round().to(torch.int64)
    matches = (query.unsqueeze(-2) == key.unsqueeze(-3)).sum(-1).to(torch.int64)
    rebuilt = 2 * matches - G437.HEAD_DIM
    _, diagnostics = model.relation(first, False)
    relation = diagnostics["relation"]
    forbidden = torch.triu(torch.ones(seq_len,seq_len,dtype=torch.bool,device=device), diagonal=0)
    row_sums = relation[:,:,1:,:].sum(-1)
    support = (relation[:,:,1:,:] > 1e-6).sum(-1)
    scaled_value = value * 8.0
    return {
        "qk_dot_xnor_mismatches": int(torch.count_nonzero(dot != rebuilt)),
        "nonbinary_qk_values": int(sum(
            torch.count_nonzero((tensor != -1) & (tensor != 1)).item() for tensor in (query,key)
        )),
        "q3_value_grid_mismatches": int(torch.count_nonzero(scaled_value != torch.round(scaled_value))),
        "q3_value_range_violations": int(torch.count_nonzero((value < -4.0) | (value > 3.875))),
        "causal_mask_nonzero_values": int(torch.count_nonzero(relation.masked_select(forbidden.view(1,1,seq_len,seq_len)))),
        "attention_row_sum_max_error": float((row_sums - 1.0).abs().max()),
        "multi_source_query_fraction": float((support >= 2).float().mean()),
        "nonfinite_values": int(torch.count_nonzero(~relation.isfinite()) + torch.count_nonzero(~value.isfinite())),
        "tested_scores": int(dot.numel()),
        "tested_q3_values": int(value.numel()),
    }


def partial_direct_gate(activation, xnor, training):
    checks = {
        "xnor_exact": xnor["qk_dot_xnor_mismatches"] == 0,
        "qk_binary": xnor["nonbinary_qk_values"] == 0,
        "value_q3_grid": xnor["q3_value_grid_mismatches"] == 0,
        "value_q3_range": xnor["q3_value_range_violations"] == 0,
        "causal_exact": xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "multi_source_active": xnor["multi_source_query_fraction"] >= 0.20,
        "finite": xnor["nonfinite_values"] == 0,
        "gate_active": activation["nonzero_gate_channel_fraction"] >= 0.05,
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "projection_signs_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


def run(self_test: bool):
    originals = {
        "relation": G456.SoftMultiBinaryAttention,
        "xnor": G456.multi_attention_audit,
        "direct": G456.multi_direct_gate,
        "card": G456.CARD,
        "output": G456.OUTPUT,
        "version": G456.CODE_VERSION,
    }
    try:
        G456.SoftMultiBinaryAttention = Q3ValueSoftAttention
        G456.multi_attention_audit = partial_binary_audit
        G456.multi_direct_gate = partial_direct_gate
        G456.CARD = CARD
        G456.OUTPUT = OUTPUT
        G456.CODE_VERSION = CODE_VERSION
        result = G456.run(self_test)
    finally:
        G456.SoftMultiBinaryAttention = originals["relation"]
        G456.multi_attention_audit = originals["xnor"]
        G456.multi_direct_gate = originals["direct"]
        G456.CARD = originals["card"]
        G456.OUTPUT = originals["output"]
        G456.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_456P_SELF_TEST_PASS": "GLIM3_457R_SELF_TEST_PASS",
        "GLIM3_456P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_457R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_456P_QUALITY_FAIL": "GLIM3_457R_QUALITY_FAIL_CLOSE_MULTI_ATTENTION",
        "GLIM3_456P_NO_SCORE_STOP": "GLIM3_457R_NO_SCORE_STOP_CLOSE_MULTI_ATTENTION",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "qk_binary_pm1": True,
            "value_q3_six_bit": True,
            "qkv_binary_pm1": False,
            "partial_binary_attention": True,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "binary QK/XNOR with Q3 values and float softmax; not fully-binary attention, "
            "not packed speed, and no official 58/66/38 claim before independent validation"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_457R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("XNOR Q3값 부분이진 다중주의 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
