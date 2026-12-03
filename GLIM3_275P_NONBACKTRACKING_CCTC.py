#!/usr/bin/env python3
"""GLIM3 275P: C C^T C에서 후보 끝점으로 되감긴 y=t 꼬리물기만 제거한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271


RESULTS = Path("glim3_275p_nonbacktracking_cctc_results.json")
CONTROL_SEEDS = (275_501, 275_502, 275_503)


def endpoint_echo(graph, source, candidate):
    direct = graph["profiles"].get(source, {}).get(candidate, 0)
    column = graph["inverse"].get(candidate, ())
    if direct <= 0 or len(column) > 3_000:
        return 0
    return direct * sum(
        graph["profiles"][donor][candidate] ** 2
        for donor in column if donor != source
    )


def derangement(size, rng):
    order = list(range(size))
    rng.shuffle(order)
    mapping = list(range(size))
    for position, index in enumerate(order):
        mapping[index] = order[(position + 1) % size]
    if any(mapping[index] == index for index in range(size)):
        raise AssertionError("고정점 없는 제거량 뒤섞기 실패")
    return mapping


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def self_test():
    mapping = derangement(8, random.Random(275_001))
    if sorted(mapping) != list(range(8)):
        raise AssertionError(mapping)
    return {"mapping": mapping, "fixed": 0}


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    tests = g271.test_queries(test_rows, graph, nearby, word_id, 266_001)
    rngs = {seed: random.Random(seed) for seed in CONTROL_SEEDS}

    outcomes = {"기준": [], "비후퇴겹다리": []}
    controls = {str(seed): [] for seed in CONTROL_SEEDS}
    groups = []
    echo_queries = 0
    echo_candidates = 0
    order_changes = 0
    removed_total = 0
    for sentence_hash, source, target, candidates in tests:
        maps = g271.contribution_maps(graph, source, candidates)
        base = g271.scores_from_maps(maps, candidates)
        echo = {word: endpoint_echo(graph, source, word) for word in candidates}
        main = {word: base[word] - echo[word] for word in candidates}
        echo_queries += int(any(echo.values()))
        echo_candidates += sum(value > 0 for value in echo.values())
        removed_total += sum(echo.values())
        base_order = tuple(sorted(candidates, key=lambda word: (-base[word], word)))
        main_order = tuple(sorted(candidates, key=lambda word: (-main[word], word)))
        order_changes += int(base_order != main_order)
        outcomes["기준"].append(int(g271.unique_positive(base, candidates) == target))
        outcomes["비후퇴겹다리"].append(int(g271.unique_positive(main, candidates) == target))
        for seed in CONTROL_SEEDS:
            mapping = derangement(len(candidates), rngs[seed])
            control = {
                word: base[word] - echo[candidates[mapping[index]]]
                for index, word in enumerate(candidates)
            }
            controls[str(seed)].append(int(g271.unique_positive(control, candidates) == target))
        groups.append(sentence_hash)

    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {seed: accuracy(values) for seed, values in controls.items()}
    strongest_control = max(control_accuracy, key=control_accuracy.get)
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "비후퇴겹다리", "기준", 275_700
    )
    control_name = f"제거량뒤섞기_{strongest_control}"
    boot_control = g244.sentence_bootstrap(
        {"비후퇴겹다리": outcomes["비후퇴겹다리"], control_name: controls[strongest_control]},
        groups, "비후퇴겹다리", control_name, 275_701,
    )
    gain_base = accuracies["비후퇴겹다리"] - accuracies["기준"]
    gain_control = accuracies["비후퇴겹다리"] - control_accuracy[strongest_control]
    echo_rate = echo_queries / len(tests)
    order_change_rate = order_changes / len(tests)
    gates = {
        "G1_base_exact_reproduction": abs(accuracies["기준"] - 49.64401294498382) < 1e-12,
        "G2_echo_and_order_change_ge_20pct": echo_rate >= 0.20 and order_change_rate >= 0.20,
        "G3_gain_over_base_ge_1pp": gain_base >= 1.0,
        "G4_base_bootstrap_low_gt_zero": boot_base["ci95"][0] > 0,
        "G5_gain_over_control_ge_1pp": gain_control >= 1.0,
        "G6_control_bootstrap_low_gt_zero": boot_control["ci95"][0] > 0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_275P_NONBACKTRACKING_CCTC_V1",
        "verdict": "GLIM3_275P_NONBACKTRACKING_CCTC_DEVELOPMENT_PASS" if passed else "GLIM3_275P_NONBACKTRACKING_CCTC_DEVELOPMENT_FAIL",
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "queries": len(tests),
        "accuracy_percent": accuracies,
        "echo_audit": {
            "queries_with_echo": echo_queries,
            "query_rate": echo_rate,
            "candidates_with_echo": echo_candidates,
            "mean_echo_candidates_per_query": echo_candidates / len(tests),
            "order_changes": order_changes,
            "order_change_rate": order_change_rate,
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
            "외부8 개발판의 y=t 비후퇴 경로 제거",
            "외부9 독립 재현 전 승격 아님",
            "자유생성·101·packed-XNOR 주장이 아님",
        ],
    }
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
        "echo_audit": result["echo_audit"],
        "control_accuracy_percent": result["control_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "gates": result["gates"],
    }, ensure_ascii=False))
