#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 436P: one centered-bipolar repair of 435P bool XNOR attention."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_435P_BIBERT_XNOR_MULTI_ATTENTION_GATE as G435


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_436P_중심맞춤_XNOR_양극주의집중_CARD.md"
OUTPUT = ROOT / "_glim3_436p_local" / "glim3_436p_results.json"
CODE_VERSION = "GLIM3_436P_CENTERED_BIPOLAR_XNOR_ATTENTION_GATE_V1"


class CenteredBipolarAttention(G435.BinaryMultiAttentionLogitResidual):
    def forward(self, states: torch.Tensor, value_ownership_control: bool):
        batch, length, _ = states.shape
        value_source = torch.roll(states, shifts=1, dims=0) if value_ownership_control else states
        query, key, value = self.binary_qkv(states, value_source)
        score = torch.matmul(query, key.transpose(-2, -1)) / G435.G432.HEAD_DIM
        causal = torch.tril(
            torch.ones(length, length, dtype=score.dtype, device=states.device), diagonal=-1
        )
        count = causal.sum(dim=-1, keepdim=True).clamp_min(1)
        center = (score * causal).sum(dim=-1, keepdim=True) / count
        relation = G435.sign_ste(score - center) * causal
        summed = torch.matmul(relation, value)
        has_past = causal.sum(dim=-1).reshape(1, 1, length, 1) > 0
        mixed = torch.where(has_past, G435.sign_ste(summed), torch.zeros_like(summed))
        mixed = mixed.transpose(1, 2).reshape(batch, length, G435.G432.ATTN_DIM)
        output_q3 = G435.G432.q3(self.output_shadow)
        valid_delta = torch.nn.functional.linear(mixed, output_q3) / G435.G432.ATTN_DIM
        unknown = torch.zeros_like(valid_delta[..., :1])
        delta = torch.cat((unknown, valid_delta), dim=-1)
        eligible = causal.sum() * batch * G435.G432.HEADS
        positive = ((relation > 0).to(relation.dtype) * causal).sum()
        return delta, {
            "weights_finite": torch.isfinite(relation).all(),
            "delta_finite": torch.isfinite(delta).all(),
            "relation_density": positive / eligible.clamp_min(1),
            "selected_count_mean": positive / (batch * G435.G432.HEADS * length),
        }


def run(self_test: bool):
    original_class = G435.BinaryMultiAttentionLogitResidual
    original_card = G435.CARD
    original_output = G435.OUTPUT
    original_version = G435.CODE_VERSION
    try:
        G435.BinaryMultiAttentionLogitResidual = CenteredBipolarAttention
        G435.CARD = CARD
        G435.OUTPUT = OUTPUT
        G435.CODE_VERSION = CODE_VERSION
        result = G435.run(self_test)
    finally:
        G435.BinaryMultiAttentionLogitResidual = original_class
        G435.CARD = original_card
        G435.OUTPUT = original_output
        G435.CODE_VERSION = original_version
    mapping = {
        "GLIM3_435P_SELF_TEST_PASS": "GLIM3_436P_SELF_TEST_PASS",
        "GLIM3_435P_SELF_TEST_FAIL": "GLIM3_436P_SELF_TEST_FAIL",
        "GLIM3_435P_INVALID": "GLIM3_436P_INVALID",
        "GLIM3_435P_NO_SCORE_STOP": "GLIM3_436P_NO_SCORE_STOP_CLOSE_BINARY_ATTENTION",
        "GLIM3_435P_BIBERT_XNOR_ATTENTION_QUALITY_PASS": "GLIM3_436P_CENTERED_BIPOLAR_XNOR_QUALITY_PASS",
        "GLIM3_435P_BIBERT_XNOR_ATTENTION_QUALITY_FAIL": "GLIM3_436P_QUALITY_FAIL_CLOSE_BINARY_ATTENTION",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    result["configuration"].update({
        "attention_mask_binary_01": False,
        "attention_relation_binary_pm1": True,
        "row_centered_integer_comparator": True,
        "repair_of_435p": True,
    })
    result["asset_hashes"]["code"] = G435.G432.sha256_file(Path(__file__))
    result["asset_hashes"]["card"] = G435.G432.sha256_file(CARD)
    result["claim_boundary"] = "centered bipolar logical XNOR attention; no packed-speed or official-score claim"
    G435.G432.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_436P_CENTERED_BIPOLAR_XNOR_QUALITY_PASS":
        quality = result["quality"]
        print("중심맞춤 이진주의집중 품질 개선 성공")
        print(f"BPC {quality['base']['bpc']:.6f} -> {quality['ordered']['bpc']:.6f}, accuracy {quality['base']['accuracy']:.6%} -> {quality['ordered']['accuracy']:.6%}")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
