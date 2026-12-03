#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 482P: Q3/XNOR Cog signed attention."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_482P_Q3_XNOR_Cog_부호주의_CARD.md"
OUTPUT = ROOT / "_glim3_482p_local" / "glim3_482p_results.json"
CODE_VERSION = "GLIM3_482P_Q3_XNOR_COG_SIGNED_ATTENTION_GATE_V2_Q3_ZERO_EXACT"


class CogSignedQ3Attention(G460.Q3BitSliceMultiAttention):
    def forward(self, states, value_ownership_control):
        batch, length, _ = states.shape
        query, key, value = self.q3_qkv(states, value_ownership_control)
        score = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(G437.HEAD_DIM)
        allowed = torch.tril(torch.ones(length, length, dtype=torch.bool, device=states.device), diagonal=-1)
        allowed4 = allowed.view(1, 1, length, length)
        absolute = score.abs().masked_fill(~allowed4, -1e4)
        maximum = absolute.max(-1, keepdim=True).values
        signed_exp = torch.sign(score) * torch.exp((absolute - maximum).float()).to(score.dtype)
        signed_exp = signed_exp * allowed4.to(score.dtype)
        signed = signed_exp / signed_exp.abs().sum(-1, keepdim=True).clamp_min(1e-12)
        has_past = (torch.arange(length, device=states.device) > 0).to(score.dtype).view(1, 1, length, 1)
        signed = signed * has_past
        mixed = torch.matmul(signed, value).transpose(1, 2).reshape(batch, length, G437.RELATION_DIM)
        relation_word = self.output(mixed)
        gate = self.core.importance_word(self.gate_shadow) / 7.0
        corrected = self.core.fixed_word(states + 0.5 * gate * relation_word)
        return corrected, {
            "relation": signed,
            "relation_word": relation_word,
            "gate": gate,
            "selected_fraction": (signed[:, :, 1:].abs().sum(-1) > 0).float().mean(),
            "mid_state_change": (corrected != states).float().mean(),
            "finite": torch.isfinite(corrected).all() & torch.isfinite(signed).all(),
            "raw_score": score,
        }


@torch.no_grad()
def xnor_audit(model, data, seq_len, device):
    base = G460.q3_bitslice_audit
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    first = model.base.context_layers[0](model.base.encode_ids(x), context_mode="full")
    query, key, value = model.relation.q3_qkv(first, False)
    qi, qb = G460._int6_bits(query)
    ki, kb = G460._int6_bits(key)
    direct = (qi.unsqueeze(-2) * ki.unsqueeze(-3)).sum(-1)
    weighted = torch.zeros_like(direct)
    for i, ci in enumerate(G460.COEFFICIENTS):
        for j, cj in enumerate(G460.COEFFICIENTS):
            weighted += ci * cj * (qb[..., i].unsqueeze(-2) == kb[..., j].unsqueeze(-3)).sum(-1)
    rebuilt = (weighted - G437.HEAD_DIM - qi.sum(-1).unsqueeze(-1) - ki.sum(-1).unsqueeze(-2)) // 2
    _, diag = model.relation(first, False)
    attention = diag["relation"]
    allowed = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=-1)
    forbidden = ~allowed
    allowed_values = attention.masked_select(allowed.view(1, 1, seq_len, seq_len))
    valid_rows = attention[:, :, 1:]
    positive = allowed_values > 0
    negative = allowed_values < 0
    absolute_total = allowed_values.abs().sum().clamp_min(1e-12)
    return {
        "qk_dot_xnor_mismatches": int(torch.count_nonzero(direct != rebuilt)),
        "tested_scores": int(direct.numel()),
        "q3_value_mismatches": int(sum(torch.count_nonzero(t != model.core.fixed_word(t)) for t in (query, key, value, diag["relation_word"]))),
        "causal_nonzero": int(torch.count_nonzero(attention.masked_select(forbidden.view(1, 1, seq_len, seq_len)))),
        "absolute_row_sum_max_error": float((valid_rows.abs().sum(-1) - 1).abs().max()),
        "positive_density": float(positive.float().mean()),
        "negative_density": float(negative.float().mean()),
        "positive_absolute_mass": float(allowed_values.clamp_min(0).sum() / absolute_total),
        "negative_absolute_mass": float((-allowed_values.clamp_max(0)).sum() / absolute_total),
        "nonzero_row_fraction": float((valid_rows.abs().sum(-1) > 0).float().mean()),
    }


def direct_gate(activation, xnor, training):
    checks = {
        "xnor_exact": xnor["qk_dot_xnor_mismatches"] == 0,
        "q3_exact": xnor["q3_value_mismatches"] == 0,
        "causal_exact": xnor["causal_nonzero"] == 0,
        "absolute_rows_normalized": xnor["absolute_row_sum_max_error"] <= 1e-6,
        "positive_density": xnor["positive_density"] >= 0.20,
        "negative_density": xnor["negative_density"] >= 0.20,
        "positive_mass": xnor["positive_absolute_mass"] >= 0.20,
        "negative_mass": xnor["negative_absolute_mass"] >= 0.20,
        "nonzero_rows": xnor["nonzero_row_fraction"] >= 0.95,
        "gate_active": activation["nonzero_gate_channel_fraction"] >= 0.05,
        "middle_changes": activation["mid_q3_state_change_fraction"] >= 0.05,
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "qkv_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, ok in checks.items() if not ok]
    return not failures, failures


def run(self_test):
    originals = {"relation": G437.JointBinaryRelation, "xnor": G437.xnor_audit, "direct": G437.direct_gate, "card": G437.CARD, "output": G437.OUTPUT, "version": G437.CODE_VERSION}
    try:
        G437.JointBinaryRelation = CogSignedQ3Attention
        G437.xnor_audit = xnor_audit
        G437.direct_gate = direct_gate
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
    if not self_test:
        quality = result.get("quality") or {}
        result["verdict"] = "GLIM3_482P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT" if quality.get("quality_gate_pass") else "GLIM3_482P_NO_SCORE_OR_QUALITY_FAIL_CLOSE_Q3_COG_SIGNED_ATTENTION"
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print("GLIM3_482P_SELF_TEST_PASS" if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
