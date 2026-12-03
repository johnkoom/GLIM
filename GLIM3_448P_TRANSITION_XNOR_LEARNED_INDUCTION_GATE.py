#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 448P: learned binary induction attention over two-state transitions."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_448P_두상태_XNOR_학습유도주의_CARD.md"
OUTPUT = ROOT / "_glim3_448p_local" / "glim3_448p_results.json"
CODE_VERSION = "GLIM3_448P_TRANSITION_XNOR_LEARNED_INDUCTION_GATE_V1"


class TransitionInductionRelation(G437.JointBinaryRelation):
    def __init__(self, core, dim: int) -> None:
        super().__init__(core, dim)
        transition_dim = 2 * dim
        self.query_shadow = nn.Parameter(
            torch.empty(G437.RELATION_DIM, transition_dim)
        )
        self.key_shadow = nn.Parameter(
            torch.empty(G437.RELATION_DIM, transition_dim)
        )
        bound = 1.0 / math.sqrt(transition_dim)
        nn.init.uniform_(self.query_shadow, -bound, bound)
        nn.init.uniform_(self.key_shadow, -bound, bound)

    def _transition_project(self, transition, shadow):
        projected = F.linear(
            self.core.fixed_word(transition), self.core.hard_sign(shadow)
        ) / self.core.power_of_two_divisor(transition.size(-1))
        binary = self.core.hard_sign(projected)
        shape = (
            transition.size(0),
            transition.size(1),
            G437.HEADS,
            G437.HEAD_DIM,
        )
        return binary.view(shape).transpose(1, 2)

    def binary_qkv(self, states, value_ownership_control: bool):
        previous = torch.roll(states, shifts=1, dims=1).clone()
        previous[:, 0, :] = 0.0
        transition = torch.cat((previous, states), dim=-1)
        query = self._transition_project(transition, self.query_shadow)
        key = self._transition_project(transition, self.key_shadow)
        value_source = (
            torch.roll(states, shifts=1, dims=0)
            if value_ownership_control
            else states
        )
        following = torch.roll(value_source, shifts=-1, dims=1).clone()
        following[:, -1, :] = 0.0
        value = self._project(following, self.value_shadow)
        return query, key, value

    def forward(self, states, value_ownership_control: bool):
        batch, length, _ = states.shape
        query, key, value = self.binary_qkv(states, value_ownership_control)
        score = torch.matmul(query, key.transpose(-2, -1)) / G437.HEAD_DIM
        allowed = torch.tril(
            torch.ones(length, length, dtype=torch.bool, device=states.device),
            diagonal=-1,
        )
        allowed[:, 0] = False  # key zero has no preceding state, hence no transition.
        masked = score.masked_fill(~allowed.view(1, 1, length, length), -1e4)
        masked[:, :, :2, :] = 0.0
        soft = torch.softmax(masked.float(), dim=-1).to(score.dtype)
        relation = G437.HardOneHotSTE.apply(soft)
        relation[:, :, :2, :] = 0.0
        mixed = torch.matmul(relation, value)
        mixed = mixed.transpose(1, 2).reshape(batch, length, G437.RELATION_DIM)
        relation_word = self.output(mixed)
        gate = self.core.importance_word(self.gate_shadow) / 7.0
        corrected = self.core.fixed_word(states + 0.5 * gate * relation_word)
        eligible = max(length - 2, 0) * batch * G437.HEADS
        selected = relation[:, :, 2:, :].sum() if length > 2 else relation.sum() * 0
        return corrected, {
            "relation": relation,
            "relation_word": relation_word,
            "gate": gate,
            "selected_fraction": selected / max(eligible, 1),
            "mid_state_change": (corrected != states).float().mean(),
            "finite": torch.isfinite(corrected).all() & torch.isfinite(score).all(),
        }


def run(self_test: bool):
    original_class = G437.JointBinaryRelation
    original_card = G437.CARD
    original_output = G437.OUTPUT
    original_version = G437.CODE_VERSION
    try:
        G437.JointBinaryRelation = TransitionInductionRelation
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
        "GLIM3_437P_SELF_TEST_PASS": "GLIM3_448P_SELF_TEST_PASS",
        "GLIM3_437P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_448P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_437P_QUALITY_FAIL": "GLIM3_448P_QUALITY_FAIL_CLOSE_LEARNED_TRANSITION_INDUCTION",
        "GLIM3_437P_NO_SCORE_STOP": "GLIM3_448P_NO_SCORE_STOP_CLOSE_LEARNED_TRANSITION_INDUCTION",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "query_key_input": "previous_and_current_q3_state",
            "value_input": "state_immediately_after_past_transition",
            "raw_exact_bigram_rule_used": False,
            "relation_target_labels_used": False,
            "transition_qk_learned_from_next_character_only": True,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 learned-transition-induction primary screen; no "
            "official score or semantic claim before independent split"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_448P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("두 상태 XNOR 학습 유도주의 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
