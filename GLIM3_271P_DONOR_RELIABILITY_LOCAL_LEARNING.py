#!/usr/bin/env python3
"""GLIM3 271P: 대여자별 Q7 신뢰도를 두 갈래 엄격미본 오답에서 국소학습한다."""

from __future__ import annotations

import argparse
import collections
import functools
import json
from pathlib import Path
import random

import numpy as np

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_클로드_06_UNIFIED as c06
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


RESULTS = Path("glim3_271p_donor_reliability_local_learning_results.json")
CALIBRATION_PER_FOLD = 2_000
TEST_QUERY_LIMIT = 3_000
CONTROL_SEEDS = (271_501, 271_502, 271_503)


def build_vocabulary(rows):
    frequency = collections.Counter()
    for _digest, sentence in rows:
        frequency.update(sentence)
    vocabulary = [
        word for word, _ in frequency.most_common(c06.어휘상한)
        if c06.글몸펴기(word) is not None
    ]
    return vocabulary, {word: index for index, word in enumerate(vocabulary)}, frequency


def build_graph(rows, word_id):
    pair_counts = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    row_sum = collections.Counter()
    total = 0
    for _digest, sentence in rows:
        for source, target in zip(sentence, sentence[1:]):
            if source in word_id and target in word_id:
                pair_counts[source][target] += 1
                row_sum[source] += 1
                incoming[target] += 1
                total += 1
    profiles = {}
    for source, targets in pair_counts.items():
        profile = {}
        for target, count in targets.items():
            numerator = count * total
            denominator = row_sum[source] * incoming[target]
            if numerator > denominator:
                profile[target] = q8_log2_ratio(numerator, denominator)
        if profile:
            profiles[source] = profile
    inverse = collections.defaultdict(list)
    for source, profile in profiles.items():
        for target in profile:
            inverse[target].append(source)

    @functools.lru_cache(maxsize=None)
    def shared_dots(source):
        scores = collections.Counter()
        for bridge, source_value in profiles.get(source, {}).items():
            column = inverse[bridge]
            if len(column) > 3_000:
                continue
            for donor in column:
                if donor != source:
                    scores[donor] += source_value * profiles[donor][bridge]
        return scores

    return {
        "profiles": profiles,
        "inverse": inverse,
        "seen_pairs": {
            (source, target)
            for source, targets in pair_counts.items()
            for target in targets
        },
        "shared_dots": shared_dots,
        "pairs": total,
    }


def contribution_maps(graph, source, candidates):
    dots = graph["shared_dots"](source)
    maps = {}
    for candidate in candidates:
        local = {}
        for donor in graph["inverse"].get(candidate, ()):
            similarity = dots.get(donor, 0)
            if similarity > 0:
                local[donor] = similarity * graph["profiles"][donor][candidate]
        maps[candidate] = local
    return maps


def scores_from_maps(maps, candidates, weights=None, word_id=None):
    if weights is None:
        return {word: sum(maps[word].values()) for word in candidates}
    return {
        word: sum(
            (128 + int(weights[word_id[donor]])) * value
            for donor, value in maps[word].items()
        )
        for word in candidates
    }


def unique_positive(scores, candidates):
    maximum = max(scores[word] for word in candidates)
    leaders = [word for word in candidates if scores[word] == maximum]
    return leaders[0] if maximum > 0 and len(leaders) == 1 else None


def nearby_builder(vocabulary, frequency):
    order = sorted(vocabulary, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(order)}

    def nearby(target):
        index = rank[target]
        return [
            word for word in order[max(0, index-c06.창):index+c06.창+1]
            if word != target
        ]

    return nearby


def calibration_queries(rows, graph, nearby, word_id, seed):
    rng = random.Random(seed)
    queries = []
    for sentence_hash, sentence in rows:
        for source, target in zip(sentence, sentence[1:]):
            if (
                source in graph["profiles"]
                and target in word_id
                and (source, target) not in graph["seen_pairs"]
            ):
                queries.append((sentence_hash, source, target))
    rng.shuffle(queries)
    output = []
    for sentence_hash, source, target in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        output.append((sentence_hash, source, target, candidates))
        if len(output) >= CALIBRATION_PER_FOLD:
            break
    return output


def test_queries(rows, graph, nearby, word_id, seed):
    """266P와 같은 순서로 미등록 질의의 난수소비까지 보존한다."""
    rng = random.Random(seed)
    queries = []
    for sentence_hash, sentence in rows:
        for source, target in zip(sentence, sentence[1:]):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in graph["profiles"]
            if registered and (source, target) in graph["seen_pairs"]:
                continue
            queries.append((sentence_hash, source, target, registered))
    rng.shuffle(queries)
    queries = queries[:TEST_QUERY_LIMIT]
    output = []
    for sentence_hash, source, target, registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        if registered:
            output.append((sentence_hash, source, target, candidates))
    return output


def best_wrong(scores, candidates, target):
    wrong = [word for word in candidates if word != target]
    maximum = max(scores[word] for word in wrong)
    leaders = sorted(word for word in wrong if scores[word] == maximum)
    return leaders[0]


def apply_credit(weights, maps, scores, candidates, target, word_id):
    wrong = best_wrong(scores, candidates, target)
    if scores[target] > scores[wrong]:
        return 0, 0
    target_map = maps[target]
    wrong_map = maps[wrong]
    changed = 0
    for donor in target_map.keys() | wrong_map.keys():
        left = target_map.get(donor, 0)
        right = wrong_map.get(donor, 0)
        if left > right:
            weights[word_id[donor]] += 1
            changed += 1
        elif left < right:
            weights[word_id[donor]] -= 1
            changed += 1
    return 1, changed


def learn_fold(graph, queries, word_id, fold_index):
    main = np.zeros(len(word_id), dtype=np.int32)
    controls = {seed: np.zeros(len(word_id), dtype=np.int32) for seed in CONTROL_SEEDS}
    control_rng = {seed: random.Random(seed + fold_index) for seed in CONTROL_SEEDS}
    audit = {"queries": len(queries), "main_mistakes": 0, "main_coordinate_updates": 0,
             "control_mistakes": {str(seed): 0 for seed in CONTROL_SEEDS},
             "control_coordinate_updates": {str(seed): 0 for seed in CONTROL_SEEDS}}
    for _sentence_hash, source, target, candidates in queries:
        maps = contribution_maps(graph, source, candidates)
        scores = scores_from_maps(maps, candidates)
        mistake, updates = apply_credit(main, maps, scores, candidates, target, word_id)
        audit["main_mistakes"] += mistake
        audit["main_coordinate_updates"] += updates
        true_index = candidates.index(target)
        for seed in CONTROL_SEEDS:
            offset = control_rng[seed].randrange(1, len(candidates))
            pseudo_target = candidates[(true_index + offset) % len(candidates)]
            mistake, updates = apply_credit(
                controls[seed], maps, scores, candidates, pseudo_target, word_id
            )
            audit["control_mistakes"][str(seed)] += mistake
            audit["control_coordinate_updates"][str(seed)] += updates
    return main, controls, audit


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def self_test():
    maps = {
        "정답": {"좋은대여자": 5, "공통": 2},
        "오답": {"나쁜대여자": 7, "공통": 2},
    }
    scores = {word: sum(value.values()) for word, value in maps.items()}
    word_id = {"좋은대여자": 0, "나쁜대여자": 1, "공통": 2}
    weights = np.zeros(3, dtype=np.int32)
    mistake, changed = apply_credit(
        weights, maps, scores, ["정답", "오답"], "정답", word_id
    )
    if mistake != 1 or changed != 2 or weights.tolist() != [1, -1, 0]:
        raise AssertionError((mistake, changed, weights.tolist()))
    q7 = np.clip(weights, -127, 127).astype(np.int8)
    adjusted = scores_from_maps(maps, ["정답", "오답"], q7, word_id)
    if adjusted["정답"] <= 0 or adjusted["오답"] <= 0:
        raise AssertionError("경로보존 배율이 0 이하가 됐다")
    return {"credit": weights.tolist(), "q7": q7.tolist(), "adjusted": adjusted}


def run():
    train_rows, test_rows_source, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = build_vocabulary(train_rows)
    nearby = nearby_builder(vocabulary, frequency)
    folds = [[], []]
    for row in train_rows:
        fold = int(row[0][:16], 16) & 1
        folds[fold].append(row)

    learned = []
    learned_controls = {seed: [] for seed in CONTROL_SEEDS}
    fold_audits = []
    for fold_index in (0, 1):
        graph = build_graph(folds[fold_index], word_id)
        calibration = calibration_queries(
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

    reliability = np.clip(learned[0] + learned[1], -127, 127).astype(np.int8)
    controls_q7 = {
        seed: np.clip(values[0] + values[1], -127, 127).astype(np.int8)
        for seed, values in learned_controls.items()
    }
    del learned, learned_controls

    full_graph = build_graph(train_rows, word_id)
    tests = test_queries(test_rows_source, full_graph, nearby, word_id, 266_001)
    outcomes = {"기준": [], "대여자신뢰": []}
    control_outcomes = {str(seed): [] for seed in CONTROL_SEEDS}
    groups = []
    for sentence_hash, source, target, candidates in tests:
        maps = contribution_maps(full_graph, source, candidates)
        base = scores_from_maps(maps, candidates)
        main = scores_from_maps(maps, candidates, reliability, word_id)
        outcomes["기준"].append(int(unique_positive(base, candidates) == target))
        outcomes["대여자신뢰"].append(int(unique_positive(main, candidates) == target))
        for seed in CONTROL_SEEDS:
            control = scores_from_maps(maps, candidates, controls_q7[seed], word_id)
            control_outcomes[str(seed)].append(int(unique_positive(control, candidates) == target))
        groups.append(sentence_hash)

    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {seed: accuracy(values) for seed, values in control_outcomes.items()}
    strongest_control = max(control_accuracy, key=control_accuracy.get)
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "대여자신뢰", "기준", 271_700
    )
    control_name = f"가짜정답_{strongest_control}"
    boot_control = g244.sentence_bootstrap(
        {"대여자신뢰": outcomes["대여자신뢰"], control_name: control_outcomes[strongest_control]},
        groups, "대여자신뢰", control_name, 271_701,
    )
    gain_base = accuracies["대여자신뢰"] - accuracies["기준"]
    gain_control = accuracies["대여자신뢰"] - control_accuracy[strongest_control]
    gates = {
        "G1_base_exact_reproduction": abs(accuracies["기준"] - 49.64401294498382) < 1e-12,
        "G2_calibration_each_fold_ge_2000": all(
            audit["queries"] >= CALIBRATION_PER_FOLD for audit in fold_audits
        ),
        "G3_gain_over_base_ge_1pp": gain_base >= 1.0,
        "G4_base_bootstrap_low_gt_zero": boot_base["ci95"][0] > 0,
        "G5_gain_over_control_ge_1pp": gain_control >= 1.0,
        "G6_control_bootstrap_low_gt_zero": boot_control["ci95"][0] > 0,
        "G7_q7_local_state": reliability.dtype == np.int8 and reliability.nbytes == len(vocabulary),
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING_V1",
        "verdict": "GLIM3_271P_DONOR_RELIABILITY_DEVELOPMENT_PASS" if passed else "GLIM3_271P_DONOR_RELIABILITY_DEVELOPMENT_FAIL",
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
        "reliability_state": {
            "dtype": str(reliability.dtype),
            "bytes": reliability.nbytes,
            "nonzero": int(np.count_nonzero(reliability)),
            "positive": int(np.count_nonzero(reliability > 0)),
            "negative": int(np.count_nonzero(reliability < 0)),
            "minimum": int(reliability.min()),
            "maximum": int(reliability.max()),
        },
        "gates": gates,
        "claim_boundary": [
            "외부8 개발판의 대여자별 정수 국소신뢰 학습",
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
        "folds": result["folds"],
        "accuracy_percent": result["accuracy_percent"],
        "control_accuracy_percent": result["control_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "reliability_state": result["reliability_state"],
        "gates": result["gates"],
    }, ensure_ascii=False))
