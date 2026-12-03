#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 459P: automatically learned binary event-boundary memory."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_457R_XNOR_Q3_VALUE_PARTIAL_BINARY_ATTENTION_GATE as G457


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_459P_자동사건경계_XNOR_주의_CARD.md"
OUTPUT = ROOT / "_glim3_459p_local" / "glim3_459p_results.json"
CODE_VERSION = "GLIM3_459P_AUTOMATIC_EVENT_BOUNDARY_XNOR_ATTENTION_GATE_V1"


class AutomaticEventBoundaryMemory(G457.Q3ValueSoftAttention):
    """Learn when to close an event; retain the closed Q3 summary."""

    def __init__(self, core, dim):
        super().__init__(core, dim)
        self.boundary_bias = nn.Parameter(torch.full((G437.HEADS,), -2.0))

    def _boundary_qk(self, states, ownership_control: bool):
        source = torch.roll(states, shifts=1, dims=0) if ownership_control else states
        return (
            self._project(source, self.query_shadow),
            self._project(source, self.key_shadow),
        )

    def forward(self, states, value_ownership_control: bool):
        batch, length, _ = states.shape
        query, key = self._boundary_qk(states, value_ownership_control)
        _, _, value = self.binary_qkv(states, False)

        score = torch.zeros(
            batch, G437.HEADS, length, dtype=states.dtype, device=states.device
        )
        if length > 1:
            score[:, :, 1:] = (query[:, :, 1:] * key[:, :, :-1]).sum(-1)
            score[:, :, 1:] = score[:, :, 1:] / (G437.HEAD_DIM ** 0.5)
        probability = torch.sigmoid(
            -score + self.boundary_bias.view(1, G437.HEADS, 1)
        )
        hard = (probability >= 0.5).to(states.dtype)
        # Subtract first so the forward value is exactly 0/1, not merely close.
        boundary = hard + (probability - probability.detach())
        boundary = boundary.clone()
        boundary[:, :, 0] = 0.0

        closed = torch.zeros_like(value[:, :, 0])
        running = value[:, :, 0]
        reads = [closed]
        for index in range(1, length):
            bit = boundary[:, :, index].unsqueeze(-1)
            closed = self.core.fixed_word(bit * running + (1.0 - bit) * closed)
            continued = self.core.fixed_word(0.75 * running + 0.25 * value[:, :, index])
            running = self.core.fixed_word(bit * value[:, :, index] + (1.0 - bit) * continued)
            reads.append(closed)

        mixed = torch.stack(reads, dim=2)
        mixed = mixed.transpose(1, 2).reshape(batch, length, G437.RELATION_DIM)
        relation_word = self.output(mixed)
        gate = self.core.importance_word(self.gate_shadow) / 7.0
        corrected = self.core.fixed_word(states + 0.5 * gate * relation_word)
        selected = boundary[:, :, 1:].mean() if length > 1 else boundary.sum() * 0
        return corrected, {
            "relation": boundary,
            "relation_word": relation_word,
            "gate": gate,
            "selected_fraction": selected,
            "mid_state_change": (corrected != states).float().mean(),
            "finite": (
                torch.isfinite(corrected).all()
                & torch.isfinite(boundary).all()
                & torch.isfinite(mixed).all()
            ),
            "event_reads": mixed,
            "boundary_score": score,
        }


@torch.no_grad()
def event_audit(model, data, seq_len, device):
    x, _ = G437.pack(data["val_ids"], data["val_starts"][:2], seq_len, device)
    first = model.base.context_layers[0](model.base.encode_ids(x), context_mode="full")
    query, key = model.relation._boundary_qk(first, False)
    dot = (query[:, :, 1:] * key[:, :, :-1]).sum(-1).round().to(torch.int64)
    matches = (query[:, :, 1:] == key[:, :, :-1]).sum(-1).to(torch.int64)
    rebuilt = 2 * matches - G437.HEAD_DIM
    _, diagnostics = model.relation(first, False)
    boundary = diagnostics["relation"].detach()
    event_reads = diagnostics["event_reads"]
    q3_rebuilt = model.relation.core.fixed_word(event_reads)
    return {
        "qk_dot_xnor_mismatches": int(torch.count_nonzero(dot != rebuilt)),
        "nonbinary_boundary_values": int(
            torch.count_nonzero((boundary != 0) & (boundary != 1))
        ),
        "event_q3_mismatches": int(torch.count_nonzero(event_reads != q3_rebuilt)),
        "boundary_fraction": float(boundary[:, :, 1:].mean()),
        "nonfinite_values": int(
            torch.count_nonzero(~event_reads.isfinite())
            + torch.count_nonzero(~diagnostics["boundary_score"].isfinite())
        ),
        "tested_scores": int(dot.numel()),
    }


def event_direct_gate(activation, xnor, training):
    checks = {
        "xnor_exact": xnor["qk_dot_xnor_mismatches"] == 0,
        "boundary_binary": xnor["nonbinary_boundary_values"] == 0,
        "event_q3_exact": xnor["event_q3_mismatches"] == 0,
        "finite": xnor["nonfinite_values"] == 0,
        "boundary_active": 0.02 <= activation["selected_one_fraction"] <= 0.40,
        "gate_active": activation["nonzero_gate_channel_fraction"] >= 0.05,
        "middle_changes": activation["mid_q3_state_change_fraction"] >= 0.05,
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
        G437.JointBinaryRelation = AutomaticEventBoundaryMemory
        G437.xnor_audit = event_audit
        G437.direct_gate = event_direct_gate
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
        "GLIM3_437P_SELF_TEST_PASS": "GLIM3_459P_SELF_TEST_PASS",
        "GLIM3_437P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_459P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_437P_QUALITY_FAIL": "GLIM3_459P_QUALITY_FAIL_CLOSE_AUTOMATIC_EVENT_BOUNDARY",
        "GLIM3_437P_NO_SCORE_STOP": "GLIM3_459P_NO_SCORE_STOP_CLOSE_AUTOMATIC_EVENT_BOUNDARY",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "automatically_learned_event_boundary": True,
            "human_boundary_rules": False,
            "qk_and_boundary_binary": True,
            "event_value_and_state_q3": True,
            "attention_normalization_float_softmax": False,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "small same-origin automatic event-boundary scout; no official 58/66/38, "
            "packed speed, or semantic-understanding claim before independent validation"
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
