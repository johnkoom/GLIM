#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 455R: one shared binary address projects both horizon query and key."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_454P_BINARY_HORIZON_PERMUTATION_ATTENTION_GATE as G454


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_455R_공유이진주소_시간대순열주의_CARD.md"
OUTPUT = ROOT / "_glim3_455r_local" / "glim3_455r_results.json"
CODE_VERSION = "GLIM3_455R_TIED_BINARY_HORIZON_PERMUTATION_GATE_V1"


class TiedBinaryHorizonAddress(nn.Module):
    def __init__(self, core, dim: int) -> None:
        super().__init__()
        self.core = core
        self.dim = dim
        width = G454.BASE_LANES * G454.ADDRESS_BITS
        self.address_shadow = nn.Parameter(torch.empty(width, dim))
        nn.init.uniform_(self.address_shadow, -1.0 / math.sqrt(dim), 1.0 / math.sqrt(dim))

    def _project(self, states):
        projected = F.linear(
            self.core.fixed_word(states), self.core.hard_sign(self.address_shadow)
        ) / self.core.power_of_two_divisor(self.dim)
        bits = self.core.hard_sign(projected)
        return bits.view(
            states.size(0), states.size(1), G454.BASE_LANES, G454.ADDRESS_BITS
        )

    one_hot = staticmethod(G454.BinaryHorizonAddress.one_hot)

    def addresses(self, states, ownership_control: bool):
        key_source = torch.roll(states, shifts=1, dims=0) if ownership_control else states
        query_bits = self._project(states)
        key_bits = self._project(key_source)
        return query_bits, key_bits, self.one_hot(query_bits), self.one_hot(key_bits)


def tied_signs(model):
    return {"address_shadow": (model.relation.address_shadow.detach() >= 0).cpu()}


def run(self_test: bool):
    originals = {
        "relation": G454.BinaryHorizonAddress,
        "signs": G454.route_signs,
        "card": G454.CARD,
        "output": G454.OUTPUT,
        "version": G454.CODE_VERSION,
    }
    try:
        G454.BinaryHorizonAddress = TiedBinaryHorizonAddress
        G454.route_signs = tied_signs
        G454.CARD = CARD
        G454.OUTPUT = OUTPUT
        G454.CODE_VERSION = CODE_VERSION
        result = G454.run(self_test)
    finally:
        G454.BinaryHorizonAddress = originals["relation"]
        G454.route_signs = originals["signs"]
        G454.CARD = originals["card"]
        G454.OUTPUT = originals["output"]
        G454.CODE_VERSION = originals["version"]
    mapping = {
        "GLIM3_454P_SELF_TEST_PASS": "GLIM3_455R_SELF_TEST_PASS",
        "GLIM3_454P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_455R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_454P_QUALITY_FAIL": "GLIM3_455R_QUALITY_FAIL_CLOSE_HORIZON_ROUTING",
        "GLIM3_454P_NO_SCORE_STOP": "GLIM3_455R_NO_SCORE_STOP_CLOSE_HORIZON_ROUTING",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "query_key_address_projection_tied": True,
            "main_query_key_address_exact_same": True,
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin tied-binary-horizon-address structural repair; no official "
            "58/66/38, packed-address speed, or quality claim before independent validation"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_455R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("공유이진주소 시간대순열 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
