#!/usr/bin/env python3
"""GLIM3 282P: 오른쪽1·다중관계 눈을 상대 점수간격으로 결선한다."""

from __future__ import annotations

import json
from pathlib import Path
import random

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_EXTERNAL8 as g281
import GLIM3_클로드_06_UNIFIED as c06


RESULTS = Path("glim3_282p_two_connection_eyes_confidence_runoff_results.json")


def prediction_and_confidence(scores, candidates):
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i]))
    top = scores[order[0]]
    second = scores[order[1]]
    leaders = [index for index, value in enumerate(scores) if value == top]
    prediction = candidates[leaders[0]] if top > 0 and len(leaders) == 1 else None
    confidence = ((top - second) << 16) // max(1, top) if prediction is not None else 0
    return prediction, confidence


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    base_graph = g271.build_graph(train_rows, word_id)
    tests = g271.test_queries(test_rows, base_graph, nearby, word_id, 266_001)
    channel_profiles = g281.build_channel_profiles(train_rows, word_id)
    output_profiles = channel_profiles[g281.OUTPUT_CHANNEL]
    if output_profiles != base_graph["profiles"]:
        raise AssertionError("오른쪽1 표 불일치")

    rng = random.Random(g281.REBUILD_SEED)
    records = []
    for sentence_hash, source, target, _old_candidates in tests:
        pool = [
            word for word in nearby(target)
            if word != target and (source, word) not in base_graph["seen_pairs"]
        ]
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        records.append((sentence_hash, source, target, candidates))

    output = g281.output_matrix(output_profiles, word_id)
    base_state = g281.state_matrix(
        channel_profiles, output_profiles, word_id, output_only=True
    )
    multi_state = g281.state_matrix(channel_profiles, output_profiles, word_id)
    base_outcomes, base_scores = g281.evaluate_matrix(
        base_state, output, records, word_id
    )
    multi_outcomes, multi_scores = g281.evaluate_matrix(
        multi_state, output, records, word_id
    )

    runoff = []
    reverse = []
    both = base_only = multi_only = neither = disagreements = 0
    groups = []
    for record, left_scores, right_scores, left_hit, right_hit in zip(
        records, base_scores, multi_scores, base_outcomes, multi_outcomes
    ):
        _sentence_hash, _source, target, candidates = record
        left_pred, left_conf = prediction_and_confidence(left_scores, candidates)
        right_pred, right_conf = prediction_and_confidence(right_scores, candidates)
        if left_pred != right_pred:
            disagreements += 1
        if left_hit and right_hit:
            both += 1
        elif left_hit:
            base_only += 1
        elif right_hit:
            multi_only += 1
        else:
            neither += 1
        chosen = right_pred if right_conf > left_conf else left_pred
        opposite = right_pred if right_conf < left_conf else left_pred
        runoff.append(int(chosen == target))
        reverse.append(int(opposite == target))
        groups.append(record[0])

    outcomes = {
        "오른쪽1": base_outcomes,
        "다중관계": multi_outcomes,
        "자기확신결선": runoff,
        "반대결선": reverse,
    }
    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    union_accuracy = 100.0 * (both + base_only + multi_only) / len(records)
    union_gain = union_accuracy - accuracies["오른쪽1"]
    gain = accuracies["자기확신결선"] - accuracies["오른쪽1"]
    bootstrap = g244.sentence_bootstrap(
        outcomes, groups, "자기확신결선", "오른쪽1", 282_700
    )
    gates = {
        "G1_exact_reproduction": (
            abs(accuracies["오른쪽1"] - 53.20388349514563) < 1e-12
            and abs(accuracies["다중관계"] - 50.35598705501618) < 1e-12
        ),
        "G2_oracle_union_gain_ge_5pp": union_gain >= 5.0,
        "G3_multi_only_rate_ge_5pct": multi_only / len(records) >= 0.05,
        "G4_runoff_gain_ge_1pp": gain >= 1.0,
        "G5_bootstrap_low_gt_zero": bootstrap["ci95"][0] > 0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_282P_TWO_CONNECTION_EYES_CONFIDENCE_RUNOFF_V1",
        "verdict": (
            "GLIM3_282P_TWO_CONNECTION_EYES_CONFIDENCE_RUNOFF_DEVELOPMENT_PASS"
            if passed else "GLIM3_282P_TWO_CONNECTION_EYES_CONFIDENCE_RUNOFF_DEVELOPMENT_FAIL"
        ),
        "split_audit": split_audit,
        "queries": len(records),
        "accuracy_percent": accuracies,
        "complementarity": {
            "both": both,
            "base_only": base_only,
            "multi_only": multi_only,
            "neither": neither,
            "disagreements": disagreements,
            "union_accuracy_percent": union_accuracy,
            "union_gain_percent_points": union_gain,
        },
        "delta_percent_points": {"runoff_vs_base": gain},
        "bootstrap_vs_base": bootstrap,
        "gates": gates,
        "claim_boundary": [
            "외부8 전 후보 직접미본 개발판의 무학습 두 연결눈 결선",
            "외부10 독립 재현 전 승격 아님",
            "자유생성·101·packed-XNOR 주장이 아님",
        ],
    }
    RESULTS.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        "verdict": result["verdict"],
        "accuracy_percent": result["accuracy_percent"],
        "complementarity": result["complementarity"],
        "delta_percent_points": result["delta_percent_points"],
        "gates": result["gates"],
    }, ensure_ascii=False))
