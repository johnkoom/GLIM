#!/usr/bin/env python3
"""GLIM3 261P: 역할쌍별 두 의미눈의 국소 승패를 배워 배차한다."""

from __future__ import annotations

import collections
import functools
import json
import random
from pathlib import Path

import numpy as np

import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_256A_DUAL_CODE_NEIGHBOR_LOAN_EXTERNAL7 as b256
import GLIM3_클로드_06_UNIFIED as c06
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


RESULTS = Path("glim3_261p_local_two_eye_router_learning_external7_results.json")
CALIB_SEED = 261_101
QUERY_SEED = 261_001
SHUFFLE_SEEDS = (261_501, 261_502, 261_503)


def run():
    train_rows, test_rows, split_audit = b256.read_external_range(400_000)
    base_rows = []
    router_rows = []
    for digest, words in train_rows:
        (router_rows if int(digest[:8], 16) % 5 == 1 else base_rows).append((digest, words))
    base_sentences = [words for _digest, words in base_rows]

    frequency = collections.Counter()
    for sentence in base_sentences:
        frequency.update(sentence)
    vocabulary = [word for word, _ in frequency.most_common(c06.어휘상한) if c06.글몸펴기(word) is not None]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    size = len(vocabulary)

    pair_counts = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    row_sum = collections.Counter()
    total_pairs = 0
    for sentence in base_sentences:
        for source, target in zip(sentence, sentence[1:]):
            if source in word_id and target in word_id:
                pair_counts[source][target] += 1
                row_sum[source] += 1
                incoming[target] += 1
                total_pairs += 1

    profiles = {}
    for source, targets in pair_counts.items():
        profile = {}
        for target, count in targets.items():
            numerator = count * total_pairs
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
    def exact_neighbors(source):
        scores = collections.Counter()
        for target, query_value in profiles.get(source, {}).items():
            column = inverse[target]
            if len(column) > 3000:
                continue
            for neighbor in column:
                if neighbor != source:
                    scores[neighbor] += query_value * profiles[neighbor][target]
        return tuple(word for word, _value in scores.most_common(c06.이웃수))

    permutations = {}
    fixed_points = {}
    for seed in SHUFFLE_SEEDS:
        indices, fixed = b253.frequency_matched_permutation(vocabulary, frequency, seed)
        permutations[seed] = {word: vocabulary[int(indices[index])] for index, word in enumerate(vocabulary)}
        fixed_points[seed] = fixed

    def loan(source_neighbors, candidates, weights=None):
        scores = collections.Counter()
        for neighbor in source_neighbors:
            factor = 1 if weights is None else weights.get(neighbor, 0)
            if factor <= 0:
                continue
            profile = profiles[neighbor]
            for candidate in candidates:
                scores[candidate] += factor * profile.get(candidate, 0)
        return {candidate: scores[candidate] for candidate in candidates}

    def context_words(previous):
        return (previous, *exact_neighbors(previous)) if previous in profiles else ()

    def routed_scores(previous, source_neighbors, candidates):
        weights = collections.Counter()
        for context_word in context_words(previous):
            profile = profiles.get(context_word, {})
            for neighbor in source_neighbors:
                weights[neighbor] += profile.get(neighbor, 0)
        return loan(source_neighbors, candidates, weights) if max(weights.values(), default=0) > 0 else loan(source_neighbors, candidates)

    frequency_order = sorted(vocabulary, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}

    def nearby(target):
        index = rank[target]
        return [word for word in frequency_order[max(0, index-c06.창):index+c06.창+1] if word != target]

    seen_base_pairs = {(source, target) for source, targets in pair_counts.items() for target in targets}
    seen_router_pairs = set()
    for _digest, sentence in router_rows:
        seen_router_pairs.update(
            (source, target) for source, target in zip(sentence, sentence[1:])
            if source in word_id and target in word_id
        )

    calibration_queries = []
    for sentence_hash, sentence in router_rows:
        for position in range(1, len(sentence)-1):
            previous, source, target = sentence[position-1:position+2]
            if source not in profiles or previous not in profiles or target not in word_id:
                continue
            if (source, target) in seen_base_pairs:
                continue
            calibration_queries.append((sentence_hash, previous, source, target))
    calibration_rng = random.Random(CALIB_SEED)
    calibration_rng.shuffle(calibration_queries)
    calibration_queries = calibration_queries[:6000]

    gate_counts = collections.defaultdict(lambda: [0, 0])
    calibration_used = calibration_disagreements = calibration_informative = 0
    for _sentence_hash, previous, source, target in calibration_queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + calibration_rng.sample(pool, c06.후보수 - 1)
        calibration_rng.shuffle(candidates)
        source_neighbors = exact_neighbors(source)
        baseline_choice = b253.unique_choice(loan(source_neighbors, candidates), candidates)
        route_choice = b253.unique_choice(routed_scores(previous, source_neighbors, candidates), candidates)
        calibration_used += 1
        if baseline_choice == route_choice:
            continue
        calibration_disagreements += 1
        baseline_correct = baseline_choice == target
        route_correct = route_choice == target
        if baseline_correct == route_correct:
            continue
        calibration_informative += 1
        gate_counts[(previous, source)][int(route_correct)] += 1

    global_wins = [sum(value[0] for value in gate_counts.values()), sum(value[1] for value in gate_counts.values())]

    def gate_wins(previous, source, permutation=None):
        previous_words = context_words(previous)
        source_words = (source, *exact_neighbors(source))
        if permutation is not None:
            previous_words = tuple(permutation[word] for word in previous_words)
        wins = [0, 0]
        for previous_word in previous_words:
            for source_word in source_words:
                value = gate_counts.get((previous_word, source_word))
                if value is not None:
                    wins[0] += value[0]
                    wins[1] += value[1]
        return wins

    profile_mask = np.array([word in profiles for word in vocabulary], dtype=bool)
    valid_indices = np.flatnonzero(profile_mask)
    glim_matrix = np.zeros((size, c06.비트폭), dtype=np.uint8)
    for word, index in word_id.items():
        glim_matrix[index] = c06.글몸펴기(word)
    block_matrix = glim_matrix.reshape(size, 3, 58)
    frequency_ranks = np.arange(size, dtype=np.int64)

    @functools.lru_cache(maxsize=None)
    def global_block_neighbors(source):
        query = c06.글몸펴기(source).reshape(3, 58)
        distance = (~np.all(block_matrix == query, axis=2)).sum(axis=1).astype(np.int64)
        distance = distance * (size + 1) + frequency_ranks
        return tuple(vocabulary[index] for index in b253.take_nearest(distance, valid_indices, c06.이웃수))

    queries = []
    seen_all_pairs = seen_base_pairs | seen_router_pairs
    for sentence_hash, sentence in test_rows:
        for position in range(1, len(sentence)-1):
            previous, source, target = sentence[position-1:position+2]
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in profiles
            if registered and (source, target) in seen_all_pairs:
                continue
            queries.append((sentence_hash, previous, source, target, registered))
    query_rng = random.Random(QUERY_SEED)
    query_rng.shuffle(queries)
    queries = queries[:3000]

    shuffle_arms = [f"앞역할뒤섞기배차_{seed}" for seed in SHUFFLE_SEEDS]
    model_arms = ["현재단항윤곽", "문맥눈", "국소승패배차", "전역승패배차", *shuffle_arms]
    arms = [*model_arms, "글림없음", "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    partitions = []
    gate_supported = gate_route_selected = 0
    shuffle_supported = {arm: 0 for arm in shuffle_arms}

    for sentence_hash, previous, source, target, registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + query_rng.sample(pool, c06.후보수 - 1)
        query_rng.shuffle(candidates)
        groups.append(sentence_hash)
        partitions.append("등록" if registered else "미등록")

        if registered:
            source_neighbors = exact_neighbors(source)
            baseline_scores = loan(source_neighbors, candidates)
            route_scores = routed_scores(previous, source_neighbors, candidates)
            baseline_choice = b253.unique_choice(baseline_scores, candidates)
            route_choice = b253.unique_choice(route_scores, candidates)
            predictions = {
                "현재단항윤곽": baseline_choice,
                "문맥눈": route_choice,
            }
            wins = gate_wins(previous, source)
            use_route = wins[1] > wins[0]
            gate_supported += int(sum(wins) > 0)
            gate_route_selected += int(use_route)
            predictions["국소승패배차"] = route_choice if use_route else baseline_choice
            predictions["전역승패배차"] = route_choice if global_wins[1] > global_wins[0] else baseline_choice
            for seed, arm in zip(SHUFFLE_SEEDS, shuffle_arms):
                control_wins = gate_wins(previous, source, permutations[seed])
                shuffle_supported[arm] += int(sum(control_wins) > 0)
                predictions[arm] = route_choice if control_wins[1] > control_wins[0] else baseline_choice
        else:
            common_choice = b253.unique_choice(loan(global_block_neighbors(source), candidates), candidates)
            predictions = {arm: common_choice for arm in model_arms}

        predictions["글림없음"] = predictions["현재단항윤곽"] if registered else None
        predictions["빈도"] = b253.unique_choice({candidate: frequency[candidate] for candidate in candidates}, candidates)
        for arm in arms:
            outcomes[arm].append(int(predictions[arm] == target))

    count = len(groups)
    registered_indices = [index for index, value in enumerate(partitions) if value == "등록"]
    unregistered_indices = [index for index, value in enumerate(partitions) if value == "미등록"]
    registered_count = len(registered_indices)
    accuracy = {arm: 100 * sum(values) / count for arm, values in outcomes.items()}
    subset = {
        arm: {
            "등록": 100 * sum(outcomes[arm][index] for index in registered_indices) / len(registered_indices),
            "미등록": 100 * sum(outcomes[arm][index] for index in unregistered_indices) / len(unregistered_indices),
        }
        for arm in arms
    }
    registered_outcomes = {arm: [values[index] for index in registered_indices] for arm, values in outcomes.items()}
    registered_groups = [groups[index] for index in registered_indices]
    strongest_shuffle = max(shuffle_arms, key=lambda arm: subset[arm]["등록"])
    bootstrap = {
        control: g244.sentence_bootstrap(registered_outcomes, registered_groups, "국소승패배차", control, 261_700 + index)
        for index, control in enumerate(("현재단항윤곽", strongest_shuffle, "전역승패배차", "문맥눈"))
    }
    overall_delta = accuracy["국소승패배차"] - accuracy["현재단항윤곽"]
    registered_delta = subset["국소승패배차"]["등록"] - subset["현재단항윤곽"]["등록"]
    shuffle_delta = subset["국소승패배차"]["등록"] - subset[strongest_shuffle]["등록"]
    verdict = "DEVELOPMENT_POSITIVE" if (
        count >= 3000
        and registered_count >= 1200
        and len(unregistered_indices) >= 1000
        and calibration_used >= 3000
        and calibration_informative >= 100
        and gate_supported / max(1, registered_count) >= 0.25
        and overall_delta >= 0.5
        and registered_delta >= 1.0
        and shuffle_delta >= 0.5
        and bootstrap["현재단항윤곽"]["ci95"][0] > 0
    ) else "DEVELOPMENT_NEGATIVE"
    return {
        "code_version": "GLIM3_261P_LOCAL_TWO_EYE_ROUTER_LEARNING_EXTERNAL7_V1",
        "status": "OPENED_DEVELOPMENT_RECON",
        "split_audit": split_audit,
        "base_train_rows": len(base_rows),
        "router_train_rows": len(router_rows),
        "vocabulary": size,
        "calibration": {
            "queries": calibration_used,
            "disagreements": calibration_disagreements,
            "informative": calibration_informative,
            "gate_states": len(gate_counts),
            "global_base_wins": global_wins[0],
            "global_route_wins": global_wins[1],
        },
        "queries": count,
        "registered": registered_count,
        "unregistered": len(unregistered_indices),
        "registered_gate_support_rate": gate_supported / max(1, registered_count),
        "registered_route_selection_rate": gate_route_selected / max(1, registered_count),
        "shuffle_support_rate": {arm: value / max(1, registered_count) for arm, value in shuffle_supported.items()},
        "shuffle_fixed_points": fixed_points,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "strongest_shuffle": strongest_shuffle,
        "delta_percent_points": {
            "overall_vs_current": overall_delta,
            "registered_vs_current": registered_delta,
            "registered_vs_shuffle": shuffle_delta,
            "registered_vs_global": subset["국소승패배차"]["등록"] - subset["전역승패배차"]["등록"],
            "registered_vs_context_eye": subset["국소승패배차"]["등록"] - subset["문맥눈"]["등록"],
        },
        "bootstrap_registered": bootstrap,
        "verdict": verdict,
    }


if __name__ == "__main__":
    payload = run()
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": payload["verdict"],
        "calibration": payload["calibration"],
        "accuracy_percent": payload["accuracy_percent"],
        "delta_percent_points": payload["delta_percent_points"],
        "registered_gate_support_rate": payload["registered_gate_support_rate"],
    }, ensure_ascii=False))
