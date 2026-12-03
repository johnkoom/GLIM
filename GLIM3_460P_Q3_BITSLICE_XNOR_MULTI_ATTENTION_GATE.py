#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 460P: Q3 Q/K/V attention with exact XNOR bit-slice dot products."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_460P_Q3비트면_XNOR_다중주의_CARD.md"
OUTPUT = ROOT / "_glim3_460p_local" / "glim3_460p_results.json"
CODE_VERSION = "GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE_V1"
COEFFICIENTS = (1, 2, 4, 8, 16, -32)


class Q3BitSliceMultiAttention(G437.JointBinaryRelation):
    def _project_q3(self, states, shadow):
        weights = self.core.hard_sign(shadow)
        projected = F.linear(self.core.fixed_word(states), weights)
        projected = projected / self.core.power_of_two_divisor(self.dim)
        word = self.core.fixed_word(projected)
        shape = (states.size(0), states.size(1), G437.HEADS, G437.HEAD_DIM)
        return word.view(shape).transpose(1, 2)

    def q3_qkv(self, states, value_ownership_control: bool):
        value_source = (
            torch.roll(states, shifts=1, dims=0)
            if value_ownership_control
            else states
        )
        return (
            self._project_q3(states, self.query_shadow),
            self._project_q3(states, self.key_shadow),
            self._project_q3(value_source, self.value_shadow),
        )

    def forward(self, states, value_ownership_control: bool):
        batch, length, _ = states.shape
        query, key, value = self.q3_qkv(states, value_ownership_control)
        score = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(G437.HEAD_DIM)
        allowed = torch.tril(
            torch.ones(length, length, dtype=torch.bool, device=states.device), diagonal=-1
        )
        masked = score.masked_fill(~allowed.view(1, 1, length, length), -1e4)
        relation = torch.softmax(masked.float(), dim=-1).to(score.dtype)
        has_past = (torch.arange(length, device=states.device) > 0).to(score.dtype)
        relation = relation * has_past.view(1, 1, length, 1)
        mixed = torch.matmul(relation, value)
        mixed = mixed.transpose(1, 2).reshape(batch, length, G437.RELATION_DIM)
        relation_word = self.output(mixed)
        gate = self.core.importance_word(self.gate_shadow) / 7.0
        corrected = self.core.fixed_word(states + 0.5 * gate * relation_word)
        row_mass = relation[:, :, 1:, :].sum(-1) if length > 1 else relation.sum() * 0
        selected = row_mass.mean() if row_mass.numel() else relation.sum() * 0
        return corrected, {
            "relation": relation,
            "relation_word": relation_word,
            "gate": gate,
            "selected_fraction": selected,
            "mid_state_change": (corrected != states).float().mean(),
            "finite": torch.isfinite(corrected).all() & torch.isfinite(relation).all(),
        }


def _int6_bits(word):
    integer = torch.round(word * 8.0).to(torch.int64)
    unsigned = integer & 63
    bits = torch.stack([(unsigned >> shift) & 1 for shift in range(6)], dim=-1)
    return integer, bits


@torch.no_grad()
def q3_bitslice_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    first = model.base.context_layers[0](model.base.encode_ids(x), context_mode="full")
    query, key, value = model.relation.q3_qkv(first, False)
    q_int, q_bits = _int6_bits(query)
    k_int, k_bits = _int6_bits(key)
    direct = (q_int.unsqueeze(-2) * k_int.unsqueeze(-3)).sum(-1)
    weighted_matches = torch.zeros_like(direct)
    for i, ci in enumerate(COEFFICIENTS):
        q_plane = q_bits[..., i].unsqueeze(-2)
        for j, cj in enumerate(COEFFICIENTS):
            k_plane = k_bits[..., j].unsqueeze(-3)
            matches = (q_plane == k_plane).sum(-1).to(torch.int64)
            weighted_matches.add_(ci * cj * matches)
    q_sum = q_int.sum(-1).unsqueeze(-1)
    k_sum = k_int.sum(-1).unsqueeze(-2)
    rebuilt = (weighted_matches - G437.HEAD_DIM - q_sum - k_sum) // 2

    _, diagnostics = model.relation(first, False)
    relation = diagnostics["relation"]
    forbidden = torch.triu(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=0
    )
    row_sums = relation[:, :, 1:, :].sum(-1)
    support = (relation[:, :, 1:, :] > 1e-6).sum(-1)
    qkv_q3_mismatch = sum(
        torch.count_nonzero(tensor != model.relation.core.fixed_word(tensor)).item()
        for tensor in (query, key, value)
    )
    return {
        "q3_dot_xnor_mismatches": int(torch.count_nonzero(direct != rebuilt)),
        "qkv_q3_mismatches": int(qkv_q3_mismatch),
        "causal_mask_nonzero_values": int(
            torch.count_nonzero(
                relation.masked_select(forbidden.view(1, 1, seq_len, seq_len))
            )
        ),
        "attention_row_sum_max_error": float((row_sums - 1.0).abs().max()),
        "multi_source_query_fraction": float((support >= 2).float().mean()),
        "nonfinite_values": int(torch.count_nonzero(~relation.isfinite())),
        "tested_scores": int(direct.numel()),
        "xnor_plane_pairs_per_score": 36,
    }


def q3_direct_gate(activation, xnor, training):
    checks = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qkv_q3_exact": xnor["qkv_q3_mismatches"] == 0,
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
        G437.JointBinaryRelation = Q3BitSliceMultiAttention
        G437.xnor_audit = q3_bitslice_audit
        G437.direct_gate = q3_direct_gate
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
        "GLIM3_437P_SELF_TEST_PASS": "GLIM3_460P_SELF_TEST_PASS",
        "GLIM3_437P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_460P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_437P_QUALITY_FAIL": "GLIM3_460P_QUALITY_FAIL_CLOSE_Q3_BITSLICE_ATTENTION",
        "GLIM3_437P_NO_SCORE_STOP": "GLIM3_460P_NO_SCORE_STOP_CLOSE_Q3_BITSLICE_ATTENTION",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "qkv_q3_six_bit": True,
            "qk_one_bit": False,
            "q3_dot_exact_xnor_plane_pairs": 36,
            "causal_multi_source_attention": True,
            "attention_normalization_float_softmax": True,
            "actual_fully_binary_attention": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "Q3 QKV with exact XNOR-eligible bit-slice dot and float softmax; no packed speed, "
            "fully-binary normalization, or official 58/66/38 claim before independent validation"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print(result["verdict"] if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
