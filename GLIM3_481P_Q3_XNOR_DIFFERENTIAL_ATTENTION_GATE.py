#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 481P: Q3/XNOR differential attention with two softmax maps."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_481P_Q3_XNOR_차분주의_CARD.md"
OUTPUT = ROOT / "_glim3_481p_local" / "glim3_481p_results.json"
CODE_VERSION = "GLIM3_481P_Q3_XNOR_DIFFERENTIAL_ATTENTION_GATE_V2_ALLOWED_DENOMINATOR"
COEFFICIENTS = (1, 2, 4, 8, 16, -32)


class DifferentialQ3Attention(G460.Q3BitSliceMultiAttention):
    def __init__(self, core, dim):
        super().__init__(core, dim)
        bound = 1.0 / math.sqrt(dim)
        self.query2_shadow = nn.Parameter(torch.empty(G437.RELATION_DIM, dim))
        self.key2_shadow = nn.Parameter(torch.empty(G437.RELATION_DIM, dim))
        nn.init.uniform_(self.query2_shadow, -bound, bound)
        nn.init.uniform_(self.key2_shadow, -bound, bound)

    def forward(self, states, value_ownership_control):
        batch, length, _ = states.shape
        q1, k1, value = self.q3_qkv(states, value_ownership_control)
        q2 = self._project_q3(states, self.query2_shadow)
        k2 = self._project_q3(states, self.key2_shadow)
        score1 = torch.matmul(q1, k1.transpose(-2, -1)) / math.sqrt(G437.HEAD_DIM)
        score2 = torch.matmul(q2, k2.transpose(-2, -1)) / math.sqrt(G437.HEAD_DIM)
        allowed = torch.tril(torch.ones(length, length, dtype=torch.bool, device=states.device), diagonal=-1)
        map1 = torch.softmax(score1.masked_fill(~allowed.view(1, 1, length, length), -1e4).float(), dim=-1).to(score1.dtype)
        map2 = torch.softmax(score2.masked_fill(~allowed.view(1, 1, length, length), -1e4).float(), dim=-1).to(score2.dtype)
        has_past = (torch.arange(length, device=states.device) > 0).to(score1.dtype).view(1, 1, length, 1)
        map1 = map1 * has_past
        map2 = map2 * has_past
        differential = map1 - map2
        mixed = torch.matmul(differential, value).transpose(1, 2).reshape(batch, length, G437.RELATION_DIM)
        relation_word = self.output(mixed)
        gate = self.core.importance_word(self.gate_shadow) / 7.0
        corrected = self.core.fixed_word(states + 0.5 * gate * relation_word)
        return corrected, {
            "relation": map1,
            "relation2": map2,
            "differential": differential,
            "relation_word": relation_word,
            "gate": gate,
            "selected_fraction": (differential[:, :, 1:].abs().sum(-1) > 0).float().mean(),
            "mid_state_change": (corrected != states).float().mean(),
            "finite": torch.isfinite(corrected).all() & torch.isfinite(differential).all(),
        }


def relation_signs(model):
    return {
        name: (getattr(model.relation, name).detach() >= 0).cpu()
        for name in ("query_shadow", "key_shadow", "query2_shadow", "key2_shadow", "value_shadow")
    }


def int6_bits(word):
    integer = torch.round(word * 8).to(torch.int64)
    unsigned = integer & 63
    return integer, torch.stack([(unsigned >> shift) & 1 for shift in range(6)], dim=-1)


def rebuild_dot(query, key):
    qi, qb = int6_bits(query)
    ki, kb = int6_bits(key)
    direct = (qi.unsqueeze(-2) * ki.unsqueeze(-3)).sum(-1)
    weighted = torch.zeros_like(direct)
    for i, ci in enumerate(COEFFICIENTS):
        for j, cj in enumerate(COEFFICIENTS):
            weighted += ci * cj * (qb[..., i].unsqueeze(-2) == kb[..., j].unsqueeze(-3)).sum(-1)
    rebuilt = (weighted - G437.HEAD_DIM - qi.sum(-1).unsqueeze(-1) - ki.sum(-1).unsqueeze(-2)) // 2
    return int(torch.count_nonzero(direct != rebuilt)), int(direct.numel())


@torch.no_grad()
def xnor_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    first = model.base.context_layers[0](model.base.encode_ids(x), context_mode="full")
    q1, k1, value = model.relation.q3_qkv(first, False)
    q2 = model.relation._project_q3(first, model.relation.query2_shadow)
    k2 = model.relation._project_q3(first, model.relation.key2_shadow)
    mismatch1, count1 = rebuild_dot(q1, k1)
    mismatch2, count2 = rebuild_dot(q2, k2)
    _, diag = model.relation(first, False)
    m1, m2, diff = diag["relation"], diag["relation2"], diag["differential"]
    forbidden = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=0)
    allowed = ~forbidden
    valid1 = m1[:, :, 1:]
    valid2 = m2[:, :, 1:]
    allowed_diff = diff.masked_select(allowed.view(1, 1, seq_len, seq_len))
    return {
        "qk_dot_xnor_mismatches": mismatch1 + mismatch2,
        "tested_scores": count1 + count2,
        "q3_value_mismatches": int(sum(torch.count_nonzero(t != model.core.fixed_word(t)) for t in (q1, k1, q2, k2, value, diag["relation_word"]))),
        "causal_nonzero": int(torch.count_nonzero(m1.masked_select(forbidden.view(1, 1, seq_len, seq_len))) + torch.count_nonzero(m2.masked_select(forbidden.view(1, 1, seq_len, seq_len)))),
        "map_row_sum_max_error": float(torch.maximum((valid1.sum(-1) - 1).abs().max(), (valid2.sum(-1) - 1).abs().max())),
        "differential_row_sum_max_error": float(diff[:, :, 1:].sum(-1).abs().max()),
        "positive_mass_fraction": float((allowed_diff > 0).float().mean()),
        "negative_mass_fraction": float((allowed_diff < 0).float().mean()),
        "map_top1_difference_fraction": float((m1[:, :, 1:].argmax(-1) != m2[:, :, 1:].argmax(-1)).float().mean()),
    }


def direct_gate(activation, xnor, training):
    checks = {
        "dual_xnor_exact": xnor["qk_dot_xnor_mismatches"] == 0,
        "q3_exact": xnor["q3_value_mismatches"] == 0,
        "causal_exact": xnor["causal_nonzero"] == 0,
        "map_rows_normalized": xnor["map_row_sum_max_error"] <= 1e-6,
        "differential_zero_sum": xnor["differential_row_sum_max_error"] <= 1e-6,
        "positive_mass": xnor["positive_mass_fraction"] >= 0.20,
        "negative_mass": xnor["negative_mass_fraction"] >= 0.20,
        "maps_differ": xnor["map_top1_difference_fraction"] >= 0.20,
        "gate_active": activation["nonzero_gate_channel_fraction"] >= 0.05,
        "middle_changes": activation["mid_q3_state_change_fraction"] >= 0.05,
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "all_projections_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, ok in checks.items() if not ok]
    return not failures, failures


def run(self_test):
    originals = {
        "relation": G437.JointBinaryRelation,
        "signs": G437.relation_signs,
        "xnor": G437.xnor_audit,
        "direct": G437.direct_gate,
        "card": G437.CARD,
        "output": G437.OUTPUT,
        "version": G437.CODE_VERSION,
    }
    try:
        G437.JointBinaryRelation = DifferentialQ3Attention
        G437.relation_signs = relation_signs
        G437.xnor_audit = xnor_audit
        G437.direct_gate = direct_gate
        G437.CARD = CARD
        G437.OUTPUT = OUTPUT
        G437.CODE_VERSION = CODE_VERSION
        result = G437.run(self_test)
    finally:
        G437.JointBinaryRelation = originals["relation"]
        G437.relation_signs = originals["signs"]
        G437.xnor_audit = originals["xnor"]
        G437.direct_gate = originals["direct"]
        G437.CARD = originals["card"]
        G437.OUTPUT = originals["output"]
        G437.CODE_VERSION = originals["version"]
    if not self_test:
        quality = result.get("quality") or {}
        result["verdict"] = "GLIM3_481P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT" if quality.get("quality_gate_pass") else "GLIM3_481P_NO_SCORE_OR_QUALITY_FAIL_CLOSE_Q3_DIFFERENTIAL_ATTENTION"
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print("GLIM3_481P_SELF_TEST_PASS" if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
