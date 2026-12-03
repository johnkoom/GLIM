#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 446R: preserve shortest GLIM memory, gate only longer horizons."""

from __future__ import annotations

import argparse
from pathlib import Path

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_445P_XNOR_RELATION_WRITE_PERMISSION_GATE as G445


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_446R_XNOR_장기기억_관계쓰기허가_CARD.md"
OUTPUT = ROOT / "_glim3_446r_local" / "glim3_446r_results.json"
CODE_VERSION = "GLIM3_446R_XNOR_LONG_MEMORY_WRITE_PERMISSION_GATE_V1"


def run(self_test: bool):
    original_memory = G445.gated_native_memory
    original_card = G445.CARD
    original_output = G445.OUTPUT
    original_version = G445.CODE_VERSION

    def long_only_memory(core, layer, current, permission):
        adjusted = permission.clone()
        adjusted[..., : layer.horizon_dim] = 1.0
        return original_memory(core, layer, current, adjusted)

    try:
        G445.gated_native_memory = long_only_memory
        G445.CARD = CARD
        G445.OUTPUT = OUTPUT
        G445.CODE_VERSION = CODE_VERSION
        result = G445.run(self_test)
    finally:
        G445.gated_native_memory = original_memory
        G445.CARD = original_card
        G445.OUTPUT = original_output
        G445.CODE_VERSION = original_version
    mapping = {
        "GLIM3_445P_SELF_TEST_PASS": "GLIM3_446R_SELF_TEST_PASS",
        "GLIM3_445P_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT": "GLIM3_446R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT",
        "GLIM3_445P_QUALITY_FAIL": "GLIM3_446R_QUALITY_FAIL_CLOSE_RELATION_WRITE_PERMISSION",
        "GLIM3_445P_NO_SCORE_STOP": "GLIM3_446R_NO_SCORE_STOP_CLOSE_RELATION_WRITE_PERMISSION",
    }
    result["verdict"] = mapping[result["verdict"]]
    result["code_version"] = CODE_VERSION
    if "configuration" in result:
        result["configuration"].update({
            "shortest_horizon_always_writes": True,
            "relation_gated_horizons": [16, 64, 256],
        })
        result["asset_hashes"]["code"] = G437.sha256_file(Path(__file__))
        result["asset_hashes"]["card"] = G437.sha256_file(CARD)
        result["claim_boundary"] = (
            "same-origin dim64 long-memory-write-permission primary screen; no "
            "official 58/66/38 or quality-improvement claim before independent split"
        )
        G437.atomic_json(OUTPUT, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    if result["verdict"] == "GLIM3_446R_PRIMARY_QUALITY_PASS_NEEDS_INDEPENDENT":
        print("장기기억 관계쓰기허가 1차 품질관문 통과 — 독립검증 필요")
    elif args.self_test:
        print(result["verdict"])
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
