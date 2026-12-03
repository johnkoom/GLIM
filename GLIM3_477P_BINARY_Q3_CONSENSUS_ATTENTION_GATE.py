#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 477P: agreement-gated one-bit and Q3 causal attention."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_477P_1비트_Q3_합의주의_직접관문_CARD.md"
OUTPUT = ROOT / "_glim3_477p_local" / "glim3_477p_results.json"
CODE_VERSION = "GLIM3_477P_BINARY_Q3_CONSENSUS_ATTENTION_GATE_V1"
COEFFICIENTS = (1, 2, 4, 8, 16, -32)


class ConsensusRelation(nn.Module):
    def __init__(self, core: Any, dim: int) -> None:
        super().__init__()
        self.core = core
        self.dim = dim
        self.coarse = G437.JointBinaryRelation(core, dim)
        self.fine = G460.Q3BitSliceMultiAttention(core, dim)

    @property
    def query_shadow(self):
        return self.coarse.query_shadow

    @property
    def key_shadow(self):
        return self.coarse.key_shadow

    @property
    def value_shadow(self):
        return self.coarse.value_shadow

    def binary_qkv(self, states, value_ownership_control):
        return self.coarse.binary_qkv(states, value_ownership_control)

    def forward(self, states, value_ownership_control):
        _, coarse = self.coarse(states, value_ownership_control)
        _, fine = self.fine(states, value_ownership_control)
        coarse_owner = coarse["relation"].argmax(-1)
        fine_owner = fine["relation"].argmax(-1)
        valid = torch.arange(states.size(1), device=states.device).view(1, 1, -1) > 0
        per_head_agreement = (coarse_owner == fine_owner) & valid
        agreement = per_head_agreement.any(1).to(states.dtype).unsqueeze(-1)
        relation_word = self.core.fixed_word(
            0.5 * coarse["relation_word"] + 0.5 * fine["relation_word"]
        )
        coarse_gate = self.core.importance_word(self.coarse.gate_shadow) / 7.0
        fine_gate = self.core.importance_word(self.fine.gate_shadow) / 7.0
        gate = self.core.fixed_word(0.5 * coarse_gate + 0.5 * fine_gate)
        corrected = self.core.fixed_word(states + 0.5 * agreement * gate * relation_word)
        return corrected, {
            "relation": coarse["relation"],
            "relation_word": relation_word,
            "gate": gate,
            "selected_fraction": agreement[:, 1:].mean() if states.size(1) > 1 else agreement.sum() * 0,
            "mid_state_change": (corrected != states).float().mean(),
            "finite": coarse["finite"] & fine["finite"] & torch.isfinite(corrected).all(),
            "agreement": agreement,
            "per_head_agreement": per_head_agreement,
            "fine_relation": fine["relation"],
        }


class ConsensusGLIM(G437.JointGLIM):
    def __init__(self, core, frame_table):
        super().__init__(core, frame_table)
        self.relation = ConsensusRelation(core, G437.DIM)


def relation_signs(model):
    result = {}
    for prefix, relation in (("coarse", model.relation.coarse), ("fine", model.relation.fine)):
        for name in ("query_shadow", "key_shadow", "value_shadow"):
            result[f"{prefix}_{name}"] = (getattr(relation, name).detach() >= 0).cpu()
    return result


def _int6_bits(word):
    integer = torch.round(word * 8.0).to(torch.int64)
    unsigned = integer & 63
    bits = torch.stack([(unsigned >> shift) & 1 for shift in range(6)], dim=-1)
    return integer, bits


@torch.no_grad()
def xnor_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    first = model.base.context_layers[0](model.base.encode_ids(x), context_mode="full")
    cq, ck, _ = model.relation.coarse.binary_qkv(first, False)
    coarse_dot = torch.matmul(cq, ck.transpose(-2, -1)).round().to(torch.int64)
    coarse_rebuilt = 2 * (cq.unsqueeze(-2) == ck.unsqueeze(-3)).sum(-1).to(torch.int64) - G437.HEAD_DIM
    fq, fk, fv = model.relation.fine.q3_qkv(first, False)
    qi, qb = _int6_bits(fq)
    ki, kb = _int6_bits(fk)
    direct = (qi.unsqueeze(-2) * ki.unsqueeze(-3)).sum(-1)
    weighted = torch.zeros_like(direct)
    for i, ci in enumerate(COEFFICIENTS):
        for j, cj in enumerate(COEFFICIENTS):
            weighted += ci * cj * (qb[..., i].unsqueeze(-2) == kb[..., j].unsqueeze(-3)).sum(-1)
    rebuilt = (weighted - G437.HEAD_DIM - qi.sum(-1).unsqueeze(-1) - ki.sum(-1).unsqueeze(-2)) // 2
    _, diag = model.relation(first, False)
    fine = diag["fine_relation"]
    forbidden = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=0)
    return {
        "qk_dot_xnor_mismatches": int(torch.count_nonzero(coarse_dot != coarse_rebuilt) + torch.count_nonzero(direct != rebuilt)),
        "tested_scores": int(coarse_dot.numel() + direct.numel()),
        "q3_value_mismatches": int(sum(torch.count_nonzero(t != model.core.fixed_word(t)) for t in (fq, fk, fv))),
        "fine_causal_nonzero": int(torch.count_nonzero(fine.masked_select(forbidden.view(1, 1, seq_len, seq_len)))),
        "fine_row_sum_max_error": float((fine[:, :, 1:].sum(-1) - 1).abs().max()),
    }


def direct_gate(activation, xnor, training):
    checks = {
        "both_xnor_exact": xnor["qk_dot_xnor_mismatches"] == 0,
        "q3_exact": xnor["q3_value_mismatches"] == 0,
        "fine_causal_exact": xnor["fine_causal_nonzero"] == 0,
        "fine_rows_normalized": xnor["fine_row_sum_max_error"] <= 1e-6,
        "agreement_nonconstant": 0.20 <= activation["selected_one_fraction"] <= 0.80,
        "gate_active": activation["nonzero_gate_channel_fraction"] >= 0.05,
        "middle_changes": activation["mid_q3_state_change_fraction"] >= 0.05,
        "ownership_changes_state": activation["main_control_final_q3_difference_fraction"] >= 0.05,
        "main_changes_argmax": activation["main_anchor_argmax_difference_fraction"] >= 0.05,
        "ownership_changes_argmax": activation["main_control_argmax_difference_fraction"] >= 0.05,
        "both_scales_learn": training["main"]["relation_sign_flip_fraction"] > 0,
    }
    failures = [name for name, ok in checks.items() if not ok]
    return not failures, failures


def run(self_test):
    originals = {
        "model": G437.JointGLIM,
        "signs": G437.relation_signs,
        "xnor": G437.xnor_audit,
        "direct": G437.direct_gate,
        "card": G437.CARD,
        "output": G437.OUTPUT,
        "version": G437.CODE_VERSION,
    }
    try:
        G437.JointGLIM = ConsensusGLIM
        G437.relation_signs = relation_signs
        G437.xnor_audit = xnor_audit
        G437.direct_gate = direct_gate
        G437.CARD = CARD
        G437.OUTPUT = OUTPUT
        G437.CODE_VERSION = CODE_VERSION
        result = G437.run(self_test)
    finally:
        G437.JointGLIM = originals["model"]
        G437.relation_signs = originals["signs"]
        G437.xnor_audit = originals["xnor"]
        G437.direct_gate = originals["direct"]
        G437.CARD = originals["card"]
        G437.OUTPUT = originals["output"]
        G437.CODE_VERSION = originals["version"]
    if not self_test:
        quality = result.get("quality") or {}
        result["verdict"] = (
            "GLIM3_477P_QUALITY_PASS_BINARY_Q3_CONSENSUS_ATTENTION"
            if quality.get("quality_gate_pass")
            else "GLIM3_477P_NO_SCORE_OR_QUALITY_FAIL_CLOSE_BINARY_Q3_CONSENSUS"
        )
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print("GLIM3_477P_SELF_TEST_PASS" if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
