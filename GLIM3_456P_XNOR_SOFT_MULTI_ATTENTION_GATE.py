#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 456P: binary Q/K/V and causal multi-source soft attention."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_456P_XNOR_다중주의_CARD.md"
OUTPUT = ROOT / "_glim3_456p_local" / "glim3_456p_results.json"
CODE_VERSION = "GLIM3_456P_XNOR_SOFT_MULTI_ATTENTION_GATE_V1"


class SoftMultiBinaryAttention(G437.JointBinaryRelation):
    def forward(self, states, value_ownership_control: bool):
        batch, length, _ = states.shape
        query, key, value = self.binary_qkv(states, value_ownership_control)
        score = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(G437.HEAD_DIM)
        allowed = torch.tril(
            torch.ones(length, length, dtype=torch.bool, device=states.device), diagonal=-1
        )
        masked = score.masked_fill(~allowed.view(1,1,length,length), -1e4)
        relation = torch.softmax(masked.float(), dim=-1).to(score.dtype)
        has_past = (torch.arange(length, device=states.device) > 0).to(score.dtype)
        relation = relation * has_past.view(1, 1, length, 1)
        mixed = torch.matmul(relation, value)
        mixed = mixed.transpose(1,2).reshape(batch, length, G437.RELATION_DIM)
        relation_word = self.output(mixed)
        gate = self.core.importance_word(self.gate_shadow) / 7.0
        corrected = self.core.fixed_word(states + 0.5 * gate * relation_word)
        row_mass = relation[:, :, 1:, :].sum(dim=-1) if length > 1 else relation.sum(dim=-1)
        selected = row_mass.mean() if row_mass.numel() else relation.sum() * 0
        return corrected, {
            "relation": relation,
            "relation_word": relation_word,
            "gate": gate,
            "selected_fraction": selected,
            "mid_state_change": (corrected != states).float().mean(),
            "finite": torch.isfinite(corrected).all() & torch.isfinite(relation).all(),
        }


@torch.no_grad()
def multi_attention_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    first = model.base.context_layers[0](model.base.encode_ids(x), context_mode="full")
    query, key, value = model.relation.binary_qkv(first, False)
    dot = torch.matmul(query, key.transpose(-2,-1)).round().to(torch.int64)
    matches = (query.unsqueeze(-2) == key.unsqueeze(-3)).sum(-1).to(torch.int64)
    rebuilt = 2 * matches - G437.HEAD_DIM
    _, diagnostics = model.relation(first, False)
    relation = diagnostics["relation"]
    forbidden = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=0
    )
    row_sums = relation[:, :, 1:, :].sum(-1)
    support = (relation[:, :, 1:, :] > 1e-6).sum(-1)
    return {
        "qk_dot_xnor_mismatches": int(torch.count_nonzero(dot != rebuilt)),
        "nonbinary_qkv_values": int(sum(
            torch.count_nonzero((tensor != -1) & (tensor != 1)).item()
            for tensor in (query,key,value)
        )),
        "causal_mask_nonzero_values": int(torch.count_nonzero(relation.masked_select(forbidden.view(1,1,seq_len,seq_len)))),
        "attention_row_sum_max_error": float((row_sums - 1.0).abs().max()),
        "multi_source_query_fraction": float((support >= 2).float().mean()),
        "nonfinite_values": int(torch.count_nonzero(~relation.isfinite())),
        "tested_scores": int(dot.numel()),
    }


def multi_direct_gate(activation, xnor, training):
    checks = {
        "xnor_exact": xnor["qk_dot_xnor_mismatches"] == 0,
        "qkv_binary": xnor["nonbinary_qkv_values"] == 0,
        "causal_exact": xnor["causal_mask_nonzero_values"] == 0,
        "rows_normalized": xnor["attention_row_sum_max_error"] <= 1e-6,
        "multi_source_active": xnor["multi_source_query_fraction"] >= 0.20,
        "finite": xnor["nonfinite_values"] == 0,
        "gate_active": activation["nonzero_gate_channel_fraction"] >= 0.05,
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "qkv_signs_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, passed in checks.items() if not passed]
    return not failures, failures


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
        G437.JointBinaryRelation = SoftMultiBinaryAttention
        G437.xnor_audit = multi_attention_audit
        G437.direct_gate = multi_direct_gate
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
        "GLIM3_437P_SELF_TEST_PASS": "GLIM3_456P_SELF_TEST_PASS",
        "GLIM3_437P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_456P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_437P_QUALITY_FAIL": "GLIM3_456P_QUALITY_FAIL",
        "GLIM3_437P_NO_SCORE_STOP": "GLIM3_456P_NO_SCORE_STOP",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "single_winner": False,
            "causal_multi_source_attention": True,
            "score_scale": "sqrt_head_dim",
            "qkv_binary_pm1": True,
            "attention_normalization_float_softmax": True,
            "actual_fully_binary_attention": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "binary QKV/XNOR score quality scout with float softmax; not actual fully-binary "
            "attention, not packed speed, and no official 58/66/38 claim before independent validation"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_456P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("XNOR 다중주의 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
