#!/usr/bin/env python3
"""GLIM3 291P: GLIM58 연결경로 모양의 공통 Q3 신뢰를 교차학습한다."""

from __future__ import annotations

import collections
import functools
import json
from pathlib import Path
import random

import numpy as np

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_EXTERNAL8 as g281
import GLIM3_283P_EXACT_CONTEXT_STATE_CCTC_EXTERNAL8 as g283
import GLIM3_288P_CONTINUOUS_BITS_DISTANCE2_LEARNING as g288
import GLIM3_클로드_06_UNIFIED as c06
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


RESULTS = Path("glim3_291p_shared_path_shape_local_learning_results.json")
CONTROL_SEEDS = (291_501, 291_502, 291_503)
CALIBRATION_LIMIT = 2_000
FEATURES = ("전체합", "최대하나", "최대둘", "대여자수")


def transform_rows(rows):
    return [
        (digest, [g288.word_key(word) for word in sentence])
        for digest, sentence in rows
    ]


def build_vocabulary(rows):
    frequency = collections.Counter()
    for _digest, sentence in rows:
        frequency.update(word for word in sentence if word is not None)
    vocabulary = [word for word, _ in frequency.most_common(c06.어휘상한)]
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
        "shared_dots": shared_dots,
        "seen_pairs": {(s, t) for s, targets in pair_counts.items() for t in targets},
        "pairs": total,
    }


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


def strict_queries(rows, graph, nearby, word_id, seed, limit):
    rng = random.Random(seed)
    pending = []
    for digest, sentence in rows:
        for source, target in zip(sentence, sentence[1:]):
            if (
                source in graph["profiles"] and target in word_id
                and (source, target) not in graph["seen_pairs"]
            ):
                pending.append((digest, source, target))
    rng.shuffle(pending)
    output = []
    for digest, source, target in pending:
        pool = [
            candidate for candidate in nearby(target)
            if (source, candidate) not in graph["seen_pairs"]
        ]
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        output.append((digest, source, target, candidates))
        if len(output) >= limit:
            break
    return output


def feature_ranks(graph, source, candidates):
    dots = graph["shared_dots"](source)
    feature_values = {name: [] for name in FEATURES}
    for candidate in candidates:
        contributions = []
        for donor in graph["inverse"].get(candidate, ()):
            similarity = dots.get(donor, 0)
            if similarity > 0:
                contributions.append(similarity * graph["profiles"][donor][candidate])
        contributions.sort(reverse=True)
        feature_values["전체합"].append(sum(contributions))
        feature_values["최대하나"].append(contributions[0] if contributions else 0)
        feature_values["최대둘"].append(sum(contributions[:2]))
        feature_values["대여자수"].append(len(contributions))
    ranks = np.empty((len(candidates), len(FEATURES)), dtype=np.int8)
    for column, name in enumerate(FEATURES):
        values = feature_values[name]
        for row, value in enumerate(values):
            ranks[row, column] = sum(other > value for other in values)
    return ranks, feature_values["전체합"]


def prediction(weights, ranks, total_values):
    scores = -(ranks.astype(np.int16) @ weights.astype(np.int16))
    maximum = int(scores.max())
    leaders = np.flatnonzero(scores == maximum)
    if len(leaders) == 1:
        return int(leaders[0])
    total_max = max(total_values[index] for index in leaders)
    total_leaders = [index for index in leaders if total_values[index] == total_max]
    return int(total_leaders[0]) if total_max > 0 and len(total_leaders) == 1 else -1


def learn(records, graph, pseudo_offset=0):
    weights = np.array([7, 0, 0, 0], dtype=np.int8)
    mistakes = updates = 0
    for _digest, source, target, candidates in records:
        ranks, total = feature_ranks(graph, source, candidates)
        true_index = candidates.index(target)
        label = (true_index + pseudo_offset) % len(candidates) if pseudo_offset else true_index
        chosen = prediction(weights, ranks, total)
        if chosen == label:
            continue
        mistakes += 1
        if chosen < 0:
            chosen = min(
                (index for index in range(len(candidates)) if index != label),
                key=lambda index: (int(ranks[index, 0]), index),
            )
        for feature in range(len(FEATURES)):
            if ranks[label, feature] < ranks[chosen, feature]:
                weights[feature] = min(7, int(weights[feature]) + 1)
                updates += 1
            elif ranks[label, feature] > ranks[chosen, feature]:
                weights[feature] = max(-7, int(weights[feature]) - 1)
                updates += 1
    return weights, mistakes, updates


def combine(left, right):
    return np.clip(left.astype(np.int16) + right.astype(np.int16), -7, 7).astype(np.int8)


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def run():
    train_raw, test_raw, split_audit = ext8.read_external8(400_000)
    train = transform_rows(train_raw)
    test = transform_rows(test_raw)
    vocabulary, word_id, frequency = build_vocabulary(train)
    nearby = nearby_builder(vocabulary, frequency)
    folds = [[], []]
    for row in train:
        folds[int(row[0][:16], 16) & 1].append(row)

    learned = []
    control_learned = {seed: [] for seed in CONTROL_SEEDS}
    fold_audit = []
    for fold_index in (0, 1):
        graph = build_graph(folds[fold_index], word_id)
        records = strict_queries(
            folds[1-fold_index], graph, nearby, word_id,
            291_100 + fold_index, CALIBRATION_LIMIT,
        )
        weights, mistakes, updates = learn(records, graph)
        learned.append(weights)
        controls = {}
        for offset, seed in enumerate(CONTROL_SEEDS, start=1):
            values, wrong, changed = learn(records, graph, pseudo_offset=offset)
            control_learned[seed].append(values)
            controls[str(seed)] = {
                "weights": values.tolist(), "mistakes": wrong, "updates": changed
            }
        fold_audit.append({
            "fit_rows": len(folds[fold_index]),
            "calibration_rows": len(records),
            "graph_pairs": graph["pairs"],
            "weights": weights.tolist(),
            "mistakes": mistakes,
            "updates": updates,
            "controls": controls,
        })
        del graph

    weights = combine(learned[0], learned[1])
    control_weights = {
        str(seed): combine(values[0], values[1])
        for seed, values in control_learned.items()
    }

    # 기존 공식 엄격미본 문항과 기준을 그대로 재사용한다.
    raw_vocabulary, raw_word_id, raw_frequency = g271.build_vocabulary(train_raw)
    raw_nearby = g271.nearby_builder(raw_vocabulary, raw_frequency)
    raw_graph = g271.build_graph(train_raw, raw_word_id)
    raw_records5 = g283.make_queries(test_raw, raw_graph, raw_nearby, raw_word_id)
    raw_records = [
        (digest, source, target, candidates)
        for digest, _previous, source, target, candidates in raw_records5
    ]
    channels = g281.build_channel_profiles(train_raw, raw_word_id)
    output_profiles = channels[g281.OUTPUT_CHANNEL]
    raw_output = g281.output_matrix(output_profiles, raw_word_id)
    raw_state = g281.state_matrix(
        channels, output_profiles, raw_word_id, output_only=True
    )
    base_outcomes, _base_scores = g281.evaluate_matrix(
        raw_state, raw_output, raw_records, raw_word_id
    )

    full_graph = build_graph(train, word_id)
    outcomes = {"낱말기준": base_outcomes, "공통경로모양": []}
    controls = {seed: [] for seed in control_weights}
    fires = 0
    active_main = []
    active_base = []
    active_control = {seed: [] for seed in control_weights}
    groups = []
    for index, raw_record in enumerate(raw_records):
        digest, source_raw, target_raw, candidates_raw = raw_record
        source = g288.word_key(source_raw)
        target = g288.word_key(target_raw)
        candidates = [g288.word_key(word) for word in candidates_raw]
        if source not in full_graph["profiles"] or target not in word_id or any(c not in word_id for c in candidates):
            main_hit = base_outcomes[index]
            outcomes["공통경로모양"].append(main_hit)
            for seed in controls:
                controls[seed].append(main_hit)
            groups.append(digest)
            continue
        ranks, total = feature_ranks(full_graph, source, candidates)
        main_index = prediction(weights, ranks, total)
        fire = main_index >= 0
        fires += int(fire)
        main_hit = int(fire and candidates[main_index] == target) if fire else base_outcomes[index]
        outcomes["공통경로모양"].append(main_hit)
        if fire:
            active_main.append(main_hit)
            active_base.append(base_outcomes[index])
        for seed, values in control_weights.items():
            control_index = prediction(values, ranks, total)
            control_hit = (
                int(control_index >= 0 and candidates[control_index] == target)
                if control_index >= 0 else base_outcomes[index]
            )
            controls[seed].append(control_hit)
            if fire:
                active_control[seed].append(control_hit)
        groups.append(digest)

    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {seed: accuracy(values) for seed, values in controls.items()}
    strongest = max(control_accuracy, key=control_accuracy.get)
    main_gain = accuracies["공통경로모양"] - accuracies["낱말기준"]
    control_gain = accuracies["공통경로모양"] - control_accuracy[strongest]
    control_name = f"가짜표지_{strongest}"
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "공통경로모양", "낱말기준", 291_700
    )
    boot_control = g244.sentence_bootstrap(
        {"공통경로모양": outcomes["공통경로모양"], control_name: controls[strongest]},
        groups, "공통경로모양", control_name, 291_701,
    )
    direct_leaks = sum(
        int((record[1], candidate) in raw_graph["seen_pairs"])
        for record in raw_records for candidate in record[3]
    )
    fire_rate = fires / len(raw_records)
    gates = {
        "G1_base_exact_and_direct_leak_zero": (
            abs(accuracies["낱말기준"] - 53.20388349514563) < 1e-12
            and direct_leaks == 0
        ),
        "G2_calibration_each_fold_ge_1000": all(
            row["calibration_rows"] >= 1_000 for row in fold_audit
        ),
        "G3_fire_rate_ge_20pct": fire_rate >= 0.20,
        "G4_gain_over_base": main_gain >= 1.0 and boot_base["ci95"][0] > 0,
        "G5_gain_over_control": control_gain >= 1.0 and boot_control["ci95"][0] > 0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_291P_SHARED_PATH_SHAPE_LOCAL_LEARNING_V1",
        "verdict": (
            "GLIM3_291P_SHARED_PATH_SHAPE_DEVELOPMENT_PASS"
            if passed else "GLIM3_291P_SHARED_PATH_SHAPE_DEVELOPMENT_FAIL"
        ),
        "split_audit": split_audit,
        "glim_vocabulary": len(vocabulary),
        "fold_audit": fold_audit,
        "weights": weights.tolist(),
        "control_weights": {seed: values.tolist() for seed, values in control_weights.items()},
        "features": FEATURES,
        "queries": len(raw_records),
        "fires": fires,
        "fire_rate": fire_rate,
        "direct_candidate_leaks": direct_leaks,
        "accuracy_percent": accuracies,
        "active_accuracy_percent": {
            "낱말기준": accuracy(active_base) if active_base else 0.0,
            "공통경로모양": accuracy(active_main) if active_main else 0.0,
            **{
                f"가짜표지_{seed}": accuracy(values) if values else 0.0
                for seed, values in active_control.items()
            },
        },
        "control_accuracy_percent": control_accuracy,
        "strongest_control": strongest,
        "delta_percent_points": {
            "main_vs_base": main_gain,
            "main_vs_strongest_control": control_gain,
        },
        "bootstrap_vs_base": boot_base,
        "bootstrap_vs_control": boot_control,
        "gates": gates,
        "claim_boundary": [
            "외부8 전 후보 직접미본 개발판의 전 어휘 공통 경로모양 Q3 학습",
            "외부9 독립 재현 전 승격 아님",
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
        "weights": result["weights"],
        "control_weights": result["control_weights"],
        "accuracy_percent": result["accuracy_percent"],
        "active_accuracy_percent": result["active_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "gates": result["gates"],
    }, ensure_ascii=False))
