#!/usr/bin/env python3
"""GLIM3 276A: 꼬리물기 없는 C C^T C를 외부 9번에서 독립 재현한다."""

from __future__ import annotations

import json
from pathlib import Path
import random

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_267A_LOSSLESS_CCTC_INDEPENDENT_EXTERNAL9 as a267
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_275P_NONBACKTRACKING_CCTC as g275


RESULTS = Path("glim3_276a_nonbacktracking_cctc_independent_external9_results.json")
CONTROL_SEEDS = (276_501, 276_502, 276_503)


def run():
    train_rows, test_rows, split_audit = a267.read_external9(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    tests = g271.test_queries(test_rows, graph, nearby, word_id, 267_001)
    rngs = {seed: random.Random(seed) for seed in CONTROL_SEEDS}

    outcomes = {"기준": [], "비후퇴겹다리": []}
    controls = {str(seed): [] for seed in CONTROL_SEEDS}
    groups = []
    echo_queries = echo_candidates = order_changes = removed_total = 0
    for sentence_hash, source, target, candidates in tests:
        maps = g271.contribution_maps(graph, source, candidates)
        base = g271.scores_from_maps(maps, candidates)
        echo = {
            word: g275.endpoint_echo(graph, source, word) for word in candidates
        }
        main = {word: base[word] - echo[word] for word in candidates}
        echo_queries += int(any(echo.values()))
        echo_candidates += sum(value > 0 for value in echo.values())
        removed_total += sum(echo.values())
        order_changes += int(
            tuple(sorted(candidates, key=lambda word: (-base[word], word)))
            != tuple(sorted(candidates, key=lambda word: (-main[word], word)))
        )
        outcomes["기준"].append(
            int(g271.unique_positive(base, candidates) == target)
        )
        outcomes["비후퇴겹다리"].append(
            int(g271.unique_positive(main, candidates) == target)
        )
        for seed in CONTROL_SEEDS:
            mapping = g275.derangement(len(candidates), rngs[seed])
            control = {
                word: base[word] - echo[candidates[mapping[index]]]
                for index, word in enumerate(candidates)
            }
            controls[str(seed)].append(
                int(g271.unique_positive(control, candidates) == target)
            )
        groups.append(sentence_hash)

    accuracies = {name: g275.accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {
        seed: g275.accuracy(values) for seed, values in controls.items()
    }
    strongest_control = max(control_accuracy, key=control_accuracy.get)
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "비후퇴겹다리", "기준", 276_700
    )
    control_name = f"제거량뒤섞기_{strongest_control}"
    boot_control = g244.sentence_bootstrap(
        {"비후퇴겹다리": outcomes["비후퇴겹다리"], control_name: controls[strongest_control]},
        groups, "비후퇴겹다리", control_name, 276_701,
    )
    gain_base = accuracies["비후퇴겹다리"] - accuracies["기준"]
    gain_control = accuracies["비후퇴겹다리"] - control_accuracy[strongest_control]
    echo_rate = echo_queries / len(tests)
    order_change_rate = order_changes / len(tests)
    gates = {
        "G1_base_exact_and_split": (
            abs(accuracies["기준"] - 50.29810298102981) < 1e-12
            and split_audit["exact_train_test_overlap"] == 0
            and split_audit["exact_prior_overlap"] == 0
        ),
        "G2_gain_over_base_ge_1pp": gain_base >= 1.0,
        "G3_base_bootstrap_low_gt_zero": boot_base["ci95"][0] > 0,
        "G4_gain_over_control_ge_1pp": gain_control >= 1.0,
        "G5_control_bootstrap_low_gt_zero": boot_control["ci95"][0] > 0,
        "G6_echo_and_order_change_positive": echo_rate > 0 and order_change_rate > 0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_276A_NONBACKTRACKING_CCTC_INDEPENDENT_EXTERNAL9_V1",
        "verdict": "GLIM3_276A_NONBACKTRACKING_CCTC_INDEPENDENT_PASS" if passed else "GLIM3_276A_NONBACKTRACKING_CCTC_INDEPENDENT_FAIL",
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
            "두 독립 외부판의 y=t 비후퇴 Q8 겹다리",
            "자유생성·101·packed-XNOR 주장이 아님",
            "미등록 글몸 후퇴선은 변경하지 않음",
        ],
    }
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        "verdict": result["verdict"],
        "accuracy_percent": result["accuracy_percent"],
        "echo_audit": result["echo_audit"],
        "control_accuracy_percent": result["control_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "gates": result["gates"],
    }, ensure_ascii=False))
