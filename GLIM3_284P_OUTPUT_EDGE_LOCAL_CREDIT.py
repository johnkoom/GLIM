#!/usr/bin/env python3
"""GLIM3 284P: 자연 예측실수로 출력간선별 Q7 신용을 국소 학습한다."""

from __future__ import annotations

import collections
import json
from pathlib import Path
import random

import numpy as np
from scipy.sparse import coo_matrix

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_EXTERNAL8 as g281
import GLIM3_283P_EXACT_CONTEXT_STATE_CCTC_EXTERNAL8 as g283


RESULTS = Path("glim3_284p_output_edge_local_credit_results.json")
CALIBRATION_PER_FOLD = 2_000
CONTROL_SEEDS = (284_501, 284_502, 284_503)


def strict_calibration_queries(rows, graph, nearby, word_id, seed):
    """맞은쌍과 오답후보를 모두 해당 학습겹의 직접미본으로 만든다."""
    rng = random.Random(seed)
    pending = []
    for sentence_hash, sentence in rows:
        for source, target in zip(sentence, sentence[1:]):
            if (
                source in graph["profiles"]
                and target in word_id
                and (source, target) not in graph["seen_pairs"]
            ):
                pending.append((sentence_hash, source, target))
    rng.shuffle(pending)
    output = []
    leaks = 0
    for sentence_hash, source, target in pending:
        pool = [
            word for word in nearby(target)
            if word != target and (source, word) not in graph["seen_pairs"]
        ]
        if len(pool) < 7:
            continue
        candidates = [target] + rng.sample(pool, 7)
        rng.shuffle(candidates)
        leaks += sum((source, word) in graph["seen_pairs"] for word in candidates)
        output.append((sentence_hash, source, target, candidates))
        if len(output) >= CALIBRATION_PER_FOLD:
            break
    return output, leaks


def best_wrong(scores, candidates, target):
    wrong = [word for word in candidates if word != target]
    maximum = max(scores[word] for word in wrong)
    return min(word for word in wrong if scores[word] == maximum)


def update_edges(credit, maps, scores, candidates, target):
    """한 실수의 정답 출력간선은 올리고 최고오답 출력간선은 내린다."""
    wrong = best_wrong(scores, candidates, target)
    if scores[target] > scores[wrong]:
        return 0, 0
    changes = 0
    for donor in maps[target]:
        credit[(donor, target)] += 1
        changes += 1
    for donor in maps[wrong]:
        credit[(donor, wrong)] -= 1
        changes += 1
    return 1, changes


def learn_fold(graph, queries, fold_index):
    main = collections.Counter()
    controls = {seed: collections.Counter() for seed in CONTROL_SEEDS}
    audits = {
        "queries": len(queries),
        "main_mistakes": 0,
        "main_edge_updates": 0,
        "control_mistakes": {str(seed): 0 for seed in CONTROL_SEEDS},
        "control_edge_updates": {str(seed): 0 for seed in CONTROL_SEEDS},
    }
    for _digest, source, target, candidates in queries:
        maps = g271.contribution_maps(graph, source, candidates)
        scores = g271.scores_from_maps(maps, candidates)
        mistake, changes = update_edges(main, maps, scores, candidates, target)
        audits["main_mistakes"] += mistake
        audits["main_edge_updates"] += changes
        target_index = candidates.index(target)
        for offset_index, seed in enumerate(CONTROL_SEEDS, start=1):
            # 후보수 8과 서로소인 홀수 이동으로 정답 고정점을 없앤다.
            offset = (2 * offset_index - 1 + fold_index * 2) % len(candidates)
            if offset == 0:
                offset = 1
            pseudo = candidates[(target_index + offset) % len(candidates)]
            mistake, changes = update_edges(
                controls[seed], maps, scores, candidates, pseudo
            )
            audits["control_mistakes"][str(seed)] += mistake
            audits["control_edge_updates"][str(seed)] += changes
    return main, controls, audits


def combine_credits(parts):
    total = collections.Counter()
    for part in parts:
        total.update(part)
    return {
        edge: max(-127, min(127, value))
        for edge, value in total.items() if value
    }


def weighted_output_matrix(profiles, word_id, credit):
    rows = []
    cols = []
    values = []
    for source, profile in profiles.items():
        for target, value in profile.items():
            rows.append(word_id[source])
            cols.append(word_id[target])
            values.append(value * (128 + credit.get((source, target), 0)))
    return coo_matrix(
        (np.asarray(values, dtype=np.int64),
         (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(len(word_id), len(word_id)), dtype=np.int64,
    ).tocsr()


def accuracy(values):
    return 100.0 * sum(values) / len(values)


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
        queries, leaks = strict_calibration_queries(
            folds[1-fold_index], graph, nearby, word_id, 284_100 + fold_index
        )
        main, controls, audit = learn_fold(graph, queries, fold_index)
        learned.append(main)
        for seed in CONTROL_SEEDS:
            learned_controls[seed].append(controls[seed])
        fold_audits.append({
            "fit_rows": len(folds[fold_index]),
            "calibration_rows_source": len(folds[1-fold_index]),
            "candidate_pair_leaks": leaks,
            **audit,
        })
        del graph

    credit = combine_credits(learned)
    control_credit = {
        seed: combine_credits(parts)
        for seed, parts in learned_controls.items()
    }

    full_graph = g271.build_graph(train_rows, word_id)
    records5 = g283.make_queries(test_rows, full_graph, nearby, word_id)
    records = [
        (digest, source, target, candidates)
        for digest, _previous, source, target, candidates in records5
    ]
    candidate_leaks = sum(
        (source, candidate) in full_graph["seen_pairs"]
        for _digest, source, _target, candidates in records
        for candidate in candidates
    )
    if candidate_leaks:
        raise AssertionError(("시험 후보 직접쌍 누출", candidate_leaks))

    channels = g281.build_channel_profiles(train_rows, word_id)
    profiles = channels[g281.OUTPUT_CHANNEL]
    if profiles != full_graph["profiles"]:
        raise AssertionError("오른쪽1 연결표 불일치")
    state = g281.state_matrix(channels, profiles, word_id, output_only=True)
    baseline_output = weighted_output_matrix(profiles, word_id, {})
    main_output = weighted_output_matrix(profiles, word_id, credit)
    base_outcomes, base_scores = g281.evaluate_matrix(
        state, baseline_output, records, word_id
    )
    main_outcomes, main_scores = g281.evaluate_matrix(
        state, main_output, records, word_id
    )
    controls = {}
    for seed in CONTROL_SEEDS:
        output = weighted_output_matrix(profiles, word_id, control_credit[seed])
        controls[str(seed)] = g281.evaluate_matrix(
            state, output, records, word_id
        )[0]

    outcomes = {"기준": base_outcomes, "출력간선신용": main_outcomes}
    groups = [record[0] for record in records]
    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {
        seed: accuracy(values) for seed, values in controls.items()
    }
    strongest = max(control_accuracy, key=control_accuracy.get)
    order_changes = sum(
        tuple(sorted(range(8), key=lambda i: (-main[i], i)))
        != tuple(sorted(range(8), key=lambda i: (-base[i], i)))
        for main, base in zip(main_scores, base_scores)
    )
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "출력간선신용", "기준", 284_700
    )
    control_name = f"가짜정답_{strongest}"
    boot_control = g244.sentence_bootstrap(
        {"출력간선신용": main_outcomes, control_name: controls[strongest]},
        groups, "출력간선신용", control_name, 284_701,
    )
    gain_base = accuracies["출력간선신용"] - accuracies["기준"]
    gain_control = accuracies["출력간선신용"] - control_accuracy[strongest]
    gates = {
        "G1_base_exact_and_test_leak_zero": (
            abs(accuracies["기준"] - 53.20388349514563) < 1e-12
            and candidate_leaks == 0
        ),
        "G2_calibration_valid": all(
            item["queries"] >= CALIBRATION_PER_FOLD
            and item["candidate_pair_leaks"] == 0
            for item in fold_audits
        ),
        "G3_gain_over_base": gain_base >= 1.0 and boot_base["ci95"][0] > 0,
        "G4_gain_over_control": (
            gain_control >= 1.0 and boot_control["ci95"][0] > 0
        ),
        "G5_state_and_activation": (
            len(credit) >= 1_000 and order_changes / len(records) >= 0.05
        ),
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_284P_OUTPUT_EDGE_LOCAL_CREDIT_V1",
        "verdict": (
            "GLIM3_284P_OUTPUT_EDGE_LOCAL_CREDIT_DEVELOPMENT_PASS"
            if passed else
            "GLIM3_284P_OUTPUT_EDGE_LOCAL_CREDIT_DEVELOPMENT_FAIL"
        ),
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "folds": fold_audits,
        "queries": len(records),
        "candidate_pair_leaks": candidate_leaks,
        "accuracy_percent": accuracies,
        "control_accuracy_percent": control_accuracy,
        "strongest_control": strongest,
        "delta_percent_points": {
            "main_vs_base": gain_base,
            "main_vs_strongest_control": gain_control,
        },
        "bootstrap_vs_base": boot_base,
        "bootstrap_vs_control": boot_control,
        "credit_state": {
            "nonzero_edges": len(credit),
            "positive": sum(value > 0 for value in credit.values()),
            "negative": sum(value < 0 for value in credit.values()),
            "minimum": min(credit.values(), default=0),
            "maximum": max(credit.values(), default=0),
            "logical_value_bytes": len(credit),
        },
        "order_change_rate": order_changes / len(records),
        "gates": gates,
        "claim_boundary": [
            "외부8 전 후보 직접미본 개발판의 출력간선 국소신용",
            "외부9 독립 재현 전 승격 아님",
            "자유생성·101·고정크기압축·packed-XNOR 주장이 아님",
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
        "control_accuracy_percent": result["control_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "credit_state": result["credit_state"],
        "order_change_rate": result["order_change_rate"],
        "gates": result["gates"],
    }, ensure_ascii=False))
