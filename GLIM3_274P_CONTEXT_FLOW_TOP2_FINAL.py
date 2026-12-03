#!/usr/bin/env python3
"""GLIM3 274P: 267A 상위2 안에서만 문맥 연결흐름으로 결선한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_273P_CONTEXT_CONNECTION_FLOW_CCTC as g273


RESULTS = Path("glim3_274p_context_flow_top2_final_results.json")
CONTROL_SEEDS = (274_501, 274_502, 274_503)


def top2(scores, candidates):
    return [
        word for word in candidates
        if sum(scores[other] > scores[word] for other in candidates) < 2
    ]


def choose_final(base_scores, flow_scores, candidates):
    base = g271.unique_positive(base_scores, candidates)
    finalists = top2(base_scores, candidates)
    flow = g271.unique_positive(flow_scores, finalists)
    return flow if flow is not None else base, len(finalists)


def self_test():
    candidates = ["가", "나", "다", "라"]
    base = {"가": 9, "나": 8, "다": 2, "라": 1}
    flow = {"가": 3, "나": 7, "다": 8, "라": 9}
    chosen, count = choose_final(base, flow, candidates)
    if chosen != "나" or count != 2:
        raise AssertionError((chosen, count))
    return {"chosen": chosen, "finalists": count}


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    rows = g273.test_queries_with_history(test_rows, graph, nearby, word_id, 266_001)
    mappings = {}
    fixed = {}
    for seed in CONTROL_SEEDS:
        mappings[seed], fixed[seed] = g273.history_derangements(rows, seed)

    outcomes = {"기준": [], "문맥상위2결선": []}
    controls = {str(seed): [] for seed in CONTROL_SEEDS}
    active = []
    finalist_sizes = []
    groups = []
    for index, row in enumerate(rows):
        current_state, _ = g273.flow_state((row["source"],), graph["profiles"])
        base_scores = g273.score_state(
            current_state, row["source"], row["candidates"], graph
        )
        base_prediction = g271.unique_positive(base_scores, row["candidates"])
        finalists = top2(base_scores, row["candidates"])
        context_state, prior_active = g273.flow_state(
            (*row["history"], row["source"]), graph["profiles"]
        )
        flow_scores = g273.score_state(
            context_state, row["source"], finalists, graph
        )
        prediction, finalist_count = choose_final(
            base_scores, flow_scores, row["candidates"]
        )
        outcomes["기준"].append(int(base_prediction == row["target"]))
        outcomes["문맥상위2결선"].append(int(prediction == row["target"]))
        active.append(prior_active and finalist_count >= 2)
        finalist_sizes.append(finalist_count)

        for seed in CONTROL_SEEDS:
            wrong_history = rows[mappings[seed][index]]["history"]
            control_state, _ = g273.flow_state(
                (*wrong_history, row["source"]), graph["profiles"]
            )
            control_scores = g273.score_state(
                control_state, row["source"], finalists, graph
            )
            control_prediction, _ = choose_final(
                base_scores, control_scores, row["candidates"]
            )
            controls[str(seed)].append(int(control_prediction == row["target"]))
        groups.append(row["sentence_hash"])

    accuracies = {name: g271.accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {
        seed: g271.accuracy(values) for seed, values in controls.items()
    }
    strongest_control = max(control_accuracy, key=control_accuracy.get)
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "문맥상위2결선", "기준", 274_700
    )
    control_name = f"문맥뒤섞기결선_{strongest_control}"
    boot_control = g244.sentence_bootstrap(
        {"문맥상위2결선": outcomes["문맥상위2결선"], control_name: controls[strongest_control]},
        groups, "문맥상위2결선", control_name, 274_701,
    )
    gain_base = accuracies["문맥상위2결선"] - accuracies["기준"]
    gain_control = accuracies["문맥상위2결선"] - control_accuracy[strongest_control]
    active_rate = sum(active) / len(active)
    gates = {
        "G1_base_exact_reproduction": abs(accuracies["기준"] - 49.64401294498382) < 1e-12,
        "G2_context_final_activation_ge_50pct": active_rate >= 0.50,
        "G3_gain_over_base_ge_1pp": gain_base >= 1.0,
        "G4_base_bootstrap_low_gt_zero": boot_base["ci95"][0] > 0,
        "G5_gain_over_control_ge_1pp": gain_control >= 1.0,
        "G6_control_bootstrap_low_gt_zero": boot_control["ci95"][0] > 0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_274P_CONTEXT_FLOW_TOP2_FINAL_V1",
        "verdict": "GLIM3_274P_CONTEXT_FLOW_TOP2_DEVELOPMENT_PASS" if passed else "GLIM3_274P_CONTEXT_FLOW_TOP2_DEVELOPMENT_FAIL",
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "queries": len(rows),
        "accuracy_percent": accuracies,
        "activation": {"queries": sum(active), "rate": active_rate},
        "finalist_size": {
            "mean": sum(finalist_sizes) / len(finalist_sizes),
            "maximum": max(finalist_sizes),
        },
        "control_fixed_points": fixed,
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
            "외부8 개발판의 상위2 문맥흐름 결선",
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
        "activation": result["activation"],
        "control_accuracy_percent": result["control_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "gates": result["gates"],
    }, ensure_ascii=False))
