#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 450P: self-supervised transition Q/K with GLIM58 input-identity V."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_448P_TRANSITION_XNOR_LEARNED_INDUCTION_GATE as G448
import GLIM3_449P_TRANSITION_RECURRENCE_SELF_SUPERVISED_GATE as G449


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_450P_GLIM58입력값_자기학습유도주의_CARD.md"
OUTPUT = ROOT / "_glim3_450p_local" / "glim3_450p_results.json"
CODE_VERSION = "GLIM3_450P_GLIM58_IDENTITY_VALUE_SELF_SUPERVISED_INDUCTION_GATE_V1"


class IdentityValueTransitionRelation(G448.TransitionInductionRelation):
    def __init__(self, core, dim):
        super().__init__(core, dim)
        self.identity_value_source = None

    def binary_qkv(self, states, value_ownership_control: bool):
        previous = torch.roll(states, shifts=1, dims=1).clone()
        previous[:, 0, :] = 0.0
        transition = torch.cat((previous, states), dim=-1)
        query = self._transition_project(transition, self.query_shadow)
        key = self._transition_project(transition, self.key_shadow)
        if self.identity_value_source is None:
            raise G437.GateError("missing GLIM58 identity value source")
        value_source = (
            torch.roll(self.identity_value_source, shifts=1, dims=0)
            if value_ownership_control
            else self.identity_value_source
        )
        following = torch.roll(value_source, shifts=-1, dims=1).clone()
        following[:, -1, :] = 0.0
        value = self._project(following, self.value_shadow)
        return query, key, value


class IdentityValueSelfSupervisedGLIM(G449.SelfSupervisedTransitionGLIM):
    def forward(
        self,
        token_ids,
        relation_enabled: bool,
        value_ownership_control: bool = False,
        return_internal: bool = False,
    ):
        identity = self.base.encode_ids(token_ids)
        self.relation.identity_value_source = identity
        first = self.base.context_layers[0](identity, context_mode="full")
        if relation_enabled:
            middle, diagnostics = self.relation(first, value_ownership_control)
        else:
            middle = first
            diagnostics = {
                "relation": None,
                "relation_word": torch.zeros_like(first),
                "gate": torch.zeros(G437.DIM, device=first.device),
                "selected_fraction": torch.zeros((), device=first.device),
                "mid_state_change": torch.zeros((), device=first.device),
                "finite": torch.isfinite(first).all(),
            }
        final = self.base.context_layers[1](middle, context_mode="full")
        logits = self.base.score_states(final)
        if self.training:
            query, key, _ = self.relation.binary_qkv(first, False)
            labels, valid = G449.transition_labels(self.base.frame_table[token_ids])
            self.aux_relation_loss = G449.balanced_recurrence_loss(
                query, key, labels, valid
            )
        else:
            self.aux_relation_loss = None
        if return_internal:
            return logits, first, middle, final, diagnostics
        return logits


def run(self_test: bool):
    originals = {
        "relation": G448.TransitionInductionRelation,
        "model": G449.SelfSupervisedTransitionGLIM,
        "card": G449.CARD,
        "output": G449.OUTPUT,
        "version": G449.CODE_VERSION,
    }
    try:
        G448.TransitionInductionRelation = IdentityValueTransitionRelation
        G449.SelfSupervisedTransitionGLIM = IdentityValueSelfSupervisedGLIM
        G449.CARD = CARD
        G449.OUTPUT = OUTPUT
        G449.CODE_VERSION = CODE_VERSION
        result = G449.run(self_test)
    finally:
        G448.TransitionInductionRelation = originals["relation"]
        G449.SelfSupervisedTransitionGLIM = originals["model"]
        G449.CARD = originals["card"]
        G449.OUTPUT = originals["output"]
        G449.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_449P_SELF_TEST_PASS": "GLIM3_450P_SELF_TEST_PASS",
        "GLIM3_449P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_450P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_449P_QUALITY_FAIL_CLOSE_SELF_SUPERVISED_TRANSITION_INDUCTION": "GLIM3_450P_QUALITY_FAIL_CLOSE_SELF_SUPERVISED_TRANSITION_INDUCTION",
        "GLIM3_449P_NO_SCORE_STOP_CLOSE_SELF_SUPERVISED_TRANSITION_INDUCTION": "GLIM3_450P_NO_SCORE_STOP_CLOSE_SELF_SUPERVISED_TRANSITION_INDUCTION",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "value_source": "GLIM58_input_compiler_identity_after_past_transition",
            "context_layer_state_used_as_value": False,
            "target_future_value_used": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_450P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("GLIM58 입력값 자기학습 유도주의 1차 품질통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
