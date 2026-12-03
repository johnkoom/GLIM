#!/usr/bin/env python3
"""GLIM3 203V2: 직접 운반 완전충돌 제거 대조수리."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_203_CARRIER_ABLATION_PREFLIGHT as v1


CODE_VERSION = "GLIM3_203V2_CARRIER_COLLISION_REPAIR_V1"
CARD_PATH = Path("GLIM3_203V2_직접운반_완전충돌제거_대조수리_실험카드.md")
V1_SOURCE_PATH = Path("GLIM3_203_CARRIER_ABLATION_PREFLIGHT.py")
DEFAULT_RESULTS_PATH = Path("glim3_203v2_carrier_collision_repair_results.json")


def direct_carrier_collision_repaired(word: str, seed: int) -> tuple[int, ...]:
    """7개 구조 MinHash lane과 1개 전체글몸 정체성 lane을 사용한다."""
    features = v1.raw_features(word)
    positions = []
    for lane in range(v1.LANES - 1):
        lane_seed = (
            int(seed).to_bytes(8, "little")
            + lane.to_bytes(2, "little")
            + b"DIRECT"
        )
        winner = min(
            (v1.hash64(lane_seed + feature.to_bytes(4, "little")), feature)
            for feature in features
        )[0]
        positions.append(lane * v1.LANE_WIDTH + winner % v1.LANE_WIDTH)

    lane = v1.LANES - 1
    digest = hashlib.blake2b(
        v1.word_glim_payload(word)
        + int(seed).to_bytes(8, "little")
        + lane.to_bytes(2, "little"),
        digest_size=8,
        person=b"GLIM203V2IDENT",
    ).digest()
    positions.append(
        lane * v1.LANE_WIDTH + int.from_bytes(digest, "little") % v1.LANE_WIDTH
    )
    return tuple(positions)


def run(results_path: Path) -> dict[str, Any]:
    original_direct = v1.direct_carrier
    v1.direct_carrier = direct_carrier_collision_repaired
    try:
        seed_results = [v1.evaluate_seed(seed) for seed in v1.SEEDS]
    finally:
        v1.direct_carrier = original_direct

    summary = v1.aggregate(seed_results)
    common_gates, separated = v1.gate_results(summary)
    collision_counts = summary["integrity"]["complete_carrier_collisions"]
    common_gates["all_complete_carrier_collisions_zero"] = all(
        collision_counts[arm] == 0 for arm in v1.ARMS
    )
    failed = [name for name, passed in common_gates.items() if not passed]
    verdict = (
        "GLIM3_203V2_FAIR_CARRIER_PASS__OPEN_204"
        if not failed
        else "GLIM3_203V2_FAIR_CARRIER_FAIL__DO_NOT_OPEN_204"
    )
    payload = {
        "code_version": CODE_VERSION,
        "question": "직접운반 완전충돌 0 뒤에도 근접 글몸구조가 연결회수를 방해하는가",
        "invalidated_v1_claim": "V1 산란-직접 차이는 직접팔 완전충돌 때문에 소리구조 오염 제거 효과로 사용하지 않음",
        "config": {
            **{
                "field_dim": v1.FIELD_DIM,
                "lanes": v1.LANES,
                "lane_width": v1.LANE_WIDTH,
                "carrier_ones": v1.CARRIER_ONES,
                "context_words": v1.CONTEXT_WORDS,
                "relations": v1.RELATIONS,
                "choices": v1.CHOICES,
                "train_repeats": v1.TRAIN_REPEATS,
                "queries_per_relation": v1.QUERIES_PER_RELATION,
                "seeds": v1.SEEDS,
            },
            "direct_structural_minhash_lanes": 7,
            "direct_identity_lane": 1,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "float_learned_parameters": 0,
        },
        "seed_results": seed_results,
        "aggregate": summary,
        "common_gates": common_gates,
        "separated_findings": separated,
        "failed_common_gates": failed,
        "verdict": verdict,
        "claim_boundary": "합성 공정운반 대조이며 자연 의미나 글림 음운구조의 의미 기여를 증명하지 않는다",
        "provenance": {
            "source_sha256": v1.sha256_file(Path(__file__)),
            "card_sha256": v1.sha256_file(CARD_PATH),
            "v1_source_sha256": v1.sha256_file(V1_SOURCE_PATH),
        },
    }
    v1.atomic_json(payload, results_path)
    return payload


def print_summary(result: dict[str, Any]) -> None:
    aggregate = result["aggregate"]
    print("[GLIM3-203V2]", json.dumps(result["config"], ensure_ascii=False))
    print("[ALIGNED]", json.dumps(aggregate["aligned_accuracy_mean"], ensure_ascii=False))
    print("[CONTROLS]", json.dumps(aggregate["control_accuracy_mean"], ensure_ascii=False))
    print("[OVERLAP]", json.dumps(aggregate["overlap_mean"], ensure_ascii=False))
    print(
        "[DIFFERENCES]",
        json.dumps(
            {
                "scatter_minus_direct": aggregate["scatter_minus_direct"],
                "scatter_minus_random_hash": aggregate["scatter_minus_random_hash"],
                "scatter_minus_strongest_control": aggregate["scatter_minus_strongest_control"],
                "collisions": aggregate["integrity"]["complete_carrier_collisions"],
            },
            ensure_ascii=False,
        ),
    )
    print("[COMMON-GATES]", json.dumps(result["common_gates"], ensure_ascii=False))
    print("[SEPARATED]", json.dumps(result["separated_findings"], ensure_ascii=False))
    print("[VERDICT]", result["verdict"], "failed=", result["failed_common_gates"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run(args.results)
    print_summary(result)


if __name__ == "__main__":
    main()
