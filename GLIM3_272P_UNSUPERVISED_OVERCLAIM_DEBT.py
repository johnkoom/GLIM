#!/usr/bin/env python3
"""GLIM3 272P: 유일 1위 경로의 과잉주장 빚을 정답표지 없이 Q7로 학습한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271


RESULTS = Path("glim3_272p_unsupervised_overclaim_debt_results.json")
CONTROL_SEEDS = (272_501, 272_502, 272_503)


def apply_debt(weights, maps, candidates, claimant, word_id):
    others = [word for word in candidates if word != claimant]
    donors = set(maps[claimant])
    for word in others:
        donors.update(maps[word])
    changed = 0
    for donor in donors:
        claim = maps[claimant].get(donor, 0) * len(others)
        other = sum(maps[word].get(donor, 0) for word in others)
        if claim > other:
            weights[word_id[donor]] -= 1
            changed += 1
        elif claim < other:
            weights[word_id[donor]] += 1
            changed += 1
    return changed


def learn_fold(graph, queries, word_id, fold_index):
    main = np.zeros(len(word_id), dtype=np.int32)
    controls = {seed: np.zeros(len(word_id), dtype=np.int32) for seed in CONTROL_SEEDS}
    rngs = {seed: random.Random(seed + fold_index) for seed in CONTROL_SEEDS}
    audit = {
        "queries": len(queries), "main_claims": 0, "main_updates": 0,
        "control_updates": {str(seed): 0 for seed in CONTROL_SEEDS},
    }
    for _sentence_hash, source, _hidden_target, candidates in queries:
        maps = g271.contribution_maps(graph, source, candidates)
        scores = g271.scores_from_maps(maps, candidates)
        claimant = g271.unique_positive(scores, candidates)
        if claimant is None:
            continue
        audit["main_claims"] += 1
        audit["main_updates"] += apply_debt(
            main, maps, candidates, claimant, word_id
        )
        claim_index = candidates.index(claimant)
        for seed in CONTROL_SEEDS:
            offset = rngs[seed].randrange(1, len(candidates))
            fake_claimant = candidates[(claim_index + offset) % len(candidates)]
            audit["control_updates"][str(seed)] += apply_debt(
                controls[seed], maps, candidates, fake_claimant, word_id
            )
    return main, controls, audit


def self_test():
    maps = {
        "주장": {"독점": 9, "공통": 2},
        "후보1": {"공통": 2, "분산": 3},
        "후보2": {"공통": 2, "분산": 3},
    }
    word_id = {"독점": 0, "공통": 1, "분산": 2}
    weights = np.zeros(3, dtype=np.int32)
    changed = apply_debt(weights, maps, list(maps), "주장", word_id)
    if changed != 2 or weights.tolist() != [-1, 0, 1]:
        raise AssertionError((changed, weights.tolist()))
    return {"changed": changed, "debt": weights.tolist()}


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    folds = [[], []]
    for row in train_rows:
        folds[int(row[0][:16], 16) & 1].append(row)

    learned = []
    learned_controls = {seed: [] for seed in CONTROL_SEEDS}
    fold_audits = []
    for fold_index in (0, 1):
        graph = g271.build_graph(folds[fold_index], word_id)
        calibration = g271.calibration_queries(
            folds[1-fold_index], graph, nearby, word_id, 271_100 + fold_index
        )
        main, controls, audit = learn_fold(graph, calibration, word_id, fold_index)
        learned.append(main)
        for seed in CONTROL_SEEDS:
            learned_controls[seed].append(controls[seed])
        fold_audits.append({
            "fit_rows": len(folds[fold_index]),
            "calibration_rows_source": len(folds[1-fold_index]),
            "graph_pairs": graph["pairs"],
            **audit,
        })
        del graph

    debt = np.clip(learned[0] + learned[1], -127, 127).astype(np.int8)
    controls_q7 = {
        seed: np.clip(values[0] + values[1], -127, 127).astype(np.int8)
        for seed, values in learned_controls.items()
    }
    full_graph = g271.build_graph(train_rows, word_id)
    tests = g271.test_queries(test_rows, full_graph, nearby, word_id, 266_001)
    outcomes = {"기준": [], "과잉주장빚": []}
    control_outcomes = {str(seed): [] for seed in CONTROL_SEEDS}
    groups = []
    for sentence_hash, source, target, candidates in tests:
        maps = g271.contribution_maps(full_graph, source, candidates)
        base = g271.scores_from_maps(maps, candidates)
        main = g271.scores_from_maps(maps, candidates, debt, word_id)
        outcomes["기준"].append(int(g271.unique_positive(base, candidates) == target))
        outcomes["과잉주장빚"].append(int(g271.unique_positive(main, candidates) == target))
        for seed in CONTROL_SEEDS:
            control = g271.scores_from_maps(maps, candidates, controls_q7[seed], word_id)
            control_outcomes[str(seed)].append(
                int(g271.unique_positive(control, candidates) == target)
            )
        groups.append(sentence_hash)

    accuracies = {name: g271.accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {
        seed: g271.accuracy(values) for seed, values in control_outcomes.items()
    }
    strongest_control = max(control_accuracy, key=control_accuracy.get)
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "과잉주장빚", "기준", 272_700
    )
    control_name = f"가짜주장_{strongest_control}"
    boot_control = g244.sentence_bootstrap(
        {"과잉주장빚": outcomes["과잉주장빚"], control_name: control_outcomes[strongest_control]},
        groups, "과잉주장빚", control_name, 272_701,
    )
    gain_base = accuracies["과잉주장빚"] - accuracies["기준"]
    gain_control = accuracies["과잉주장빚"] - control_accuracy[strongest_control]
    gates = {
        "G1_base_exact_reproduction": abs(accuracies["기준"] - 49.64401294498382) < 1e-12,
        "G2_calibration_each_fold_ge_2000": all(audit["queries"] >= 2_000 for audit in fold_audits),
        "G3_gain_over_base_ge_1pp": gain_base >= 1.0,
        "G4_base_bootstrap_low_gt_zero": boot_base["ci95"][0] > 0,
        "G5_gain_over_control_ge_05pp": gain_control >= 0.5,
        "G6_control_bootstrap_low_gt_zero": boot_control["ci95"][0] > 0,
        "G7_q7_local_state": debt.dtype == np.int8 and debt.nbytes == len(vocabulary),
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_272P_UNSUPERVISED_OVERCLAIM_DEBT_V1",
        "verdict": "GLIM3_272P_OVERCLAIM_DEBT_DEVELOPMENT_PASS" if passed else "GLIM3_272P_OVERCLAIM_DEBT_DEVELOPMENT_FAIL",
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "folds": fold_audits,
        "test_queries": len(tests),
        "accuracy_percent": accuracies,
        "control_accuracy_percent": control_accuracy,
        "strongest_control_seed": strongest_control,
        "delta_percent_points": {
            "main_vs_base": gain_base,
            "main_vs_strongest_control": gain_control,
        },
        "bootstrap_vs_base": boot_base,
        "bootstrap_vs_control": boot_control,
        "debt_state": {
            "dtype": str(debt.dtype), "bytes": debt.nbytes,
            "nonzero": int(np.count_nonzero(debt)),
            "positive": int(np.count_nonzero(debt > 0)),
            "negative": int(np.count_nonzero(debt < 0)),
            "minimum": int(debt.min()), "maximum": int(debt.max()),
        },
        "gates": gates,
        "claim_boundary": [
            "외부8 개발판의 정답무표지 과잉주장 Q7 빚",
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
        "control_accuracy_percent": result["control_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "debt_state": result["debt_state"],
        "gates": result["gates"],
    }, ensure_ascii=False))
