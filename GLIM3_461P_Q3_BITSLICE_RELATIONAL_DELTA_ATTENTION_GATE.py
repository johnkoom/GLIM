#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 461P: Q3 bit-slice attention sends only past-current relation delta."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_460P_Q3_BITSLICE_XNOR_MULTI_ATTENTION_GATE as G460


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_461P_Q3비트면_관계차이주의_CARD.md"
OUTPUT = ROOT / "_glim3_461p_local" / "glim3_461p_results.json"
CODE_VERSION = "GLIM3_461P_Q3_BITSLICE_RELATIONAL_DELTA_ATTENTION_GATE_V1"


class Q3BitSliceRelationalDeltaAttention(G460.Q3BitSliceMultiAttention):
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
        mixed = torch.matmul(relation, value) - value
        mixed[:, :, 0, :] = 0.0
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


def run(self_test: bool):
    originals = {
        "relation": G460.Q3BitSliceMultiAttention,
        "card": G460.CARD,
        "output": G460.OUTPUT,
        "version": G460.CODE_VERSION,
    }
    try:
        G460.Q3BitSliceMultiAttention = Q3BitSliceRelationalDeltaAttention
        G460.CARD = CARD
        G460.OUTPUT = OUTPUT
        G460.CODE_VERSION = CODE_VERSION
        result = G460.run(self_test)
    finally:
        G460.Q3BitSliceMultiAttention = originals["relation"]
        G460.CARD = originals["card"]
        G460.OUTPUT = originals["output"]
        G460.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_460P_SELF_TEST_PASS": "GLIM3_461P_SELF_TEST_PASS",
        "GLIM3_460P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_461P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_460P_QUALITY_FAIL_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_461P_QUALITY_FAIL_CLOSE_Q3_RELATIONAL_DELTA",
        "GLIM3_460P_NO_SCORE_STOP_CLOSE_Q3_BITSLICE_ATTENTION": "GLIM3_461P_NO_SCORE_STOP_CLOSE_Q3_RELATIONAL_DELTA",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"]["relation_message"] = "attended_past_q3_value_minus_current_q3_value"
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "Q3 XNOR-eligible relational-delta attention scout with float softmax; no packed, "
            "fully-binary, or official 58/66/38 claim before independent validation"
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
