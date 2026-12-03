#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 438R: one structural repair, direct weaving of selected binary values."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_438R_XNOR_단일관계_직접차선엮기_CARD.md"
OUTPUT = ROOT / "_glim3_438r_local" / "glim3_438r_results.json"
CODE_VERSION = "GLIM3_438R_XNOR_DIRECT_LANE_WEAVE_GATE_V1"


class DirectLaneRelation(G437.JointBinaryRelation):
    def forward(self, states: torch.Tensor, value_ownership_control: bool):
        batch, length, _ = states.shape
        query, key, value = self.binary_qkv(states, value_ownership_control)
        score = torch.matmul(query, key.transpose(-2, -1)) / G437.HEAD_DIM
        allowed = torch.tril(
            torch.ones(length, length, dtype=torch.bool, device=states.device),
            diagonal=-1,
        )
        masked = score.masked_fill(~allowed.view(1, 1, length, length), -1e4)
        masked[:, :, 0, :] = 0.0
        soft = torch.softmax(masked.float(), dim=-1).to(score.dtype)
        relation = G437.HardOneHotSTE.apply(soft)
        relation[:, :, 0, :] = 0.0
        selected_value = torch.matmul(relation, value)
        selected_value = selected_value.transpose(1, 2).reshape(
            batch, length, G437.RELATION_DIM
        )
        corrected = states.clone()
        if length > 1:
            woven = corrected[:, 1:, :].clone()
            woven[..., 1::2] = selected_value[:, 1:, :]
            corrected = torch.cat((corrected[:, :1], woven), dim=1)
        corrected = self.core.fixed_word(corrected)
        lane_mask = torch.zeros(G437.DIM, dtype=states.dtype, device=states.device)
        lane_mask[1::2] = 1.0
        has_past = max(length - 1, 0) * batch * G437.HEADS
        selected = relation[:, :, 1:, :].sum() if length > 1 else relation.sum() * 0
        return corrected, {
            "relation": relation,
            "relation_word": selected_value,
            "gate": lane_mask,
            "selected_fraction": selected / max(has_past, 1),
            "mid_state_change": (corrected != states).float().mean(),
            "finite": torch.isfinite(corrected).all() & torch.isfinite(score).all(),
        }


def run(self_test: bool):
    original_class = G437.JointBinaryRelation
    original_card = G437.CARD
    original_output = G437.OUTPUT
    original_version = G437.CODE_VERSION
    try:
        G437.JointBinaryRelation = DirectLaneRelation
        G437.CARD = CARD
        G437.OUTPUT = OUTPUT
        G437.CODE_VERSION = CODE_VERSION
        result = G437.run(self_test)
    finally:
        G437.JointBinaryRelation = original_class
        G437.CARD = original_card
        G437.OUTPUT = original_output
        G437.CODE_VERSION = original_version
    mapping = {
        "GLIM3_437P_SELF_TEST_PASS": "GLIM3_438R_SELF_TEST_PASS",
        "GLIM3_437P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_438R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_437P_QUALITY_FAIL": "GLIM3_438R_QUALITY_FAIL_CLOSE_JOINT_SINGLE_WINNER",
        "GLIM3_437P_NO_SCORE_STOP": "GLIM3_438R_NO_SCORE_STOP_CLOSE_JOINT_SINGLE_WINNER",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "learned_relation_output": False,
            "learned_relation_gate": False,
            "direct_odd_lane_weave": True,
            "preserved_even_state_lanes": True,
        })
        result["claim_boundary"] = (
            "same-origin dim64 two-layer direct-lane primary screen; no official "
            "58/66/38 or quality-improvement claim before independent split"
        )
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_438R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("직접 차선엮기 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
