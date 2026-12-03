#!/usr/bin/env python3
"""GLIM3 278P: 비후퇴 겹다리에서 x=t 후보 자기대여 경로만 제거한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_275P_NONBACKTRACKING_CCTC as g275


RESULTS = Path("glim3_278p_candidate_self_donor_removal_results.json")
CONTROL_SEEDS = (278_501, 278_502, 278_503)


def candidate_self_echo(graph, source, candidate, maps):
    """y=t를 이미 뺀 뒤에도 남은 x=t 기여를 정수 그대로 반환한다."""
    whole = maps[candidate].get(candidate, 0)
    if whole <= 0:
        return 0
    direct = graph["profiles"].get(source, {}).get(candidate, 0)
    self_loop = graph["profiles"].get(candidate, {}).get(candidate, 0)
    endpoint_part = 0
    if direct > 0 and len(graph["inverse"].get(candidate, ())) <= 3_000:
        endpoint_part = direct * self_loop * self_loop
    remaining = whole - endpoint_part
    if remaining < 0:
        raise AssertionError((source, candidate, whole, endpoint_part))
    return remaining


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def self_test():
    mapping = g275.derangement(8, random.Random(278_001))
    if sorted(mapping) != list(range(8)) or any(i == mapping[i] for i in range(8)):
        raise AssertionError(mapping)
    return {"mapping": mapping, "fixed": 0}


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    tests = g271.test_queries(test_rows, graph, nearby, word_id, 266_001)
    rngs = {seed: random.Random(seed) for seed in CONTROL_SEEDS}

    outcomes = {"비후퇴기준": [], "자기대여제거": []}
    controls = {str(seed): [] for seed in CONTROL_SEEDS}
    groups = []
    active_queries = active_candidates = order_changes = removed_total = 0

    for sentence_hash, source, target, candidates in tests:
        maps = g271.contribution_maps(graph, source, candidates)
        raw = g271.scores_from_maps(maps, candidates)
        endpoint = {word: g275.endpoint_echo(graph, source, word) for word in candidates}
        baseline = {word: raw[word] - endpoint[word] for word in candidates}
        self_echo = {
            word: candidate_self_echo(graph, source, word, maps)
            for word in candidates
        }
        main = {word: baseline[word] - self_echo[word] for word in candidates}
        if any(value < 0 for value in main.values()):
            raise AssertionError("제거 뒤 음수 점수")

        active_queries += int(any(self_echo.values()))
        active_candidates += sum(value > 0 for value in self_echo.values())
        removed_total += sum(self_echo.values())
        base_order = tuple(sorted(candidates, key=lambda word: (-baseline[word], word)))
        main_order = tuple(sorted(candidates, key=lambda word: (-main[word], word)))
        order_changes += int(base_order != main_order)

        outcomes["비후퇴기준"].append(
            int(g271.unique_positive(baseline, candidates) == target)
        )
        outcomes["자기대여제거"].append(
            int(g271.unique_positive(main, candidates) == target)
        )
        for seed in CONTROL_SEEDS:
            mapping = g275.derangement(len(candidates), rngs[seed])
            control = {
                word: baseline[word] - self_echo[candidates[mapping[index]]]
                for index, word in enumerate(candidates)
            }
            controls[str(seed)].append(
                int(g271.unique_positive(control, candidates) == target)
            )
        groups.append(sentence_hash)

    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {seed: accuracy(values) for seed, values in controls.items()}
    strongest_control = max(control_accuracy, key=control_accuracy.get)
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "자기대여제거", "비후퇴기준", 278_700
    )
    control_name = f"제거량뒤섞기_{strongest_control}"
    boot_control = g244.sentence_bootstrap(
        {"자기대여제거": outcomes["자기대여제거"],
         control_name: controls[strongest_control]},
        groups, "자기대여제거", control_name, 278_701,
    )
    gain_base = accuracies["자기대여제거"] - accuracies["비후퇴기준"]
    gain_control = accuracies["자기대여제거"] - control_accuracy[strongest_control]
    query_rate = active_queries / len(tests)
    order_rate = order_changes / len(tests)
    gates = {
        "G1_nonbacktracking_base_exact": (
            abs(accuracies["비후퇴기준"] - 51.067961165048544) < 1e-12
        ),
        "G2_self_donor_query_rate_ge_5pct": query_rate >= 0.05,
        "G3_gain_over_base_ge_1pp": gain_base >= 1.0,
        "G4_base_bootstrap_low_gt_zero": boot_base["ci95"][0] > 0,
        "G5_gain_over_control_ge_1pp": gain_control >= 1.0,
        "G6_control_bootstrap_low_gt_zero": boot_control["ci95"][0] > 0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_278P_CANDIDATE_SELF_DONOR_REMOVAL_V1",
        "verdict": (
            "GLIM3_278P_CANDIDATE_SELF_DONOR_REMOVAL_DEVELOPMENT_PASS"
            if passed else
            "GLIM3_278P_CANDIDATE_SELF_DONOR_REMOVAL_DEVELOPMENT_FAIL"
        ),
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "queries": len(tests),
        "accuracy_percent": accuracies,
        "self_donor_audit": {
            "active_queries": active_queries,
            "query_rate": query_rate,
            "active_candidates": active_candidates,
            "mean_candidates_per_query": active_candidates / len(tests),
            "order_changes": order_changes,
            "order_change_rate": order_rate,
            "removed_integer_total": removed_total,
        },
        "control_accuracy_percent": control_accuracy,
        "strongest_control_seed": strongest_control,
        "delta_percent_points": {
            "main_vs_base": gain_base,
            "main_vs_strongest_control": gain_control,
        },
        "bootstrap_vs_base": boot_base,
        "bootstrap_vs_control": boot_control,
        "gates": gates,
        "claim_boundary": [
            "외부8 개발판의 x=t 자기대여 경로 제거",
            "외부9 독립 재현 전 승격 아님",
            "자유생성·101·packed-XNOR 주장이 아님",
        ],
    }
    RESULTS.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False))
        raise SystemExit(0)
    result = run()
    print(json.dumps({
        "verdict": result["verdict"],
        "accuracy_percent": result["accuracy_percent"],
        "self_donor_audit": result["self_donor_audit"],
        "control_accuracy_percent": result["control_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "gates": result["gates"],
    }, ensure_ascii=False))
