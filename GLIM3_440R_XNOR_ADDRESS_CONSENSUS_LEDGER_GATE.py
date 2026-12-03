#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 440R: preserve exact-address ledger consensus magnitude in Q3."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_439P_XNOR_LEARNED_ADDRESS_LEDGER_GATE as G439


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_440R_XNOR_주소장부_합의세기보존_CARD.md"
OUTPUT = ROOT / "_glim3_440r_local" / "glim3_440r_results.json"
CODE_VERSION = "GLIM3_440R_XNOR_ADDRESS_CONSENSUS_LEDGER_GATE_V1"


class ConsensusAddressLedger(G439.LearnedAddressLedger):
    def forward(self, states: torch.Tensor, value_ownership_control: bool):
        batch, length, _ = states.shape
        query, key, value = self.binary_qkv(states, value_ownership_control)
        relation = self.relation_matrix(query, key)
        causal = torch.tril(
            torch.ones(length, length, dtype=relation.dtype, device=states.device),
            diagonal=-1,
        )
        relation = relation * causal
        count = relation.sum(dim=-1, keepdim=True)
        summed = torch.matmul(relation, value)
        consensus = torch.where(
            count > 0, summed / count.clamp_min(1), torch.zeros_like(summed)
        )
        compact = consensus.transpose(1, 2).reshape(batch, length, -1)
        memory = self.core.fixed_word(compact.repeat_interleave(2, dim=-1))
        eligible_pairs = causal.sum() * batch * G437.HEADS
        eligible_queries = max(length - 1, 0) * batch * G437.HEADS
        nonempty = (count[:, :, 1:, :] > 0).float().sum() if length > 1 else count.sum() * 0
        return memory, {
            "relation": relation,
            "relation_word": memory,
            "gate": (memory != 0).to(memory.dtype),
            "selected_fraction": nonempty / max(eligible_queries, 1),
            "relation_density": relation.sum() / eligible_pairs.clamp_min(1),
            "mid_state_change": (memory != states).float().mean(),
            "finite": torch.isfinite(memory).all() & torch.isfinite(relation).all(),
        }


def run(self_test: bool):
    originals = {
        "relation": G439.LearnedAddressLedger,
        "card": G439.CARD,
        "output": G439.OUTPUT,
        "version": G439.CODE_VERSION,
    }
    try:
        G439.LearnedAddressLedger = ConsensusAddressLedger
        G439.CARD = CARD
        G439.OUTPUT = OUTPUT
        G439.CODE_VERSION = CODE_VERSION
        result = G439.run(self_test)
    finally:
        G439.LearnedAddressLedger = originals["relation"]
        G439.CARD = originals["card"]
        G439.OUTPUT = originals["output"]
        G439.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_439P_SELF_TEST_PASS": "GLIM3_440R_SELF_TEST_PASS",
        "GLIM3_439P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_440R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_439P_QUALITY_FAIL": "GLIM3_440R_QUALITY_FAIL_CLOSE_ADDRESS_LEDGER",
        "GLIM3_439P_NO_SCORE_STOP": "GLIM3_440R_NO_SCORE_STOP_CLOSE_ADDRESS_LEDGER",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "sign_majority_ledger": False,
            "q3_consensus_magnitude": True,
            "integer_sum_and_count_preserved": True,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 Q3-consensus address-ledger primary screen; no "
            "official 58/66/38 or quality-improvement claim before independent split"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_440R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("주소장부 합의세기 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
