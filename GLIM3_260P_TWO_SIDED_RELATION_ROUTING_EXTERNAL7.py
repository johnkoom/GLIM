#!/usr/bin/env python3
"""GLIM3 260P: 앞문맥 연결로 현재 낱말의 의미이웃을 배차한다."""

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


RESULTS = Path("glim3_260p_two_sided_relation_routing_external7_results.json")
QUERY_SEED = 260_001
SHUFFLE_SEEDS = (260_501, 260_502, 260_503)


def run():
    rng = random.Random(QUERY_SEED)
    train_rows, test_rows, split_audit = b256.read_external_range(400_000)
    train_sentences = [words for _digest, words in train_rows]

    frequency = collections.Counter()
    for sentence in train_sentences:
        frequency.update(sentence)
    vocabulary = [word for word, _ in frequency.most_common(c06.어휘상한) if c06.글몸펴기(word) is not None]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    size = len(vocabulary)

    pair_counts = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    row_sum = collections.Counter()
    total_pairs = 0
    for sentence in train_sentences:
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

    def route(source_neighbors, context_words):
        weights = collections.Counter()
        for context_word in context_words:
            profile = profiles.get(context_word, {})
            for neighbor in source_neighbors:
                weights[neighbor] += profile.get(neighbor, 0)
        return weights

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

    frequency_order = sorted(vocabulary, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}

    def nearby(target):
        index = rank[target]
        return [word for word in frequency_order[max(0, index-c06.창):index+c06.창+1] if word != target]

    seen_pairs = {(source, target) for source, targets in pair_counts.items() for target in targets}
    queries = []
    for sentence_hash, sentence in test_rows:
        for position in range(1, len(sentence) - 1):
            previous, source, target = sentence[position - 1:position + 2]
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in profiles
            if registered and (source, target) in seen_pairs:
                continue
            queries.append((sentence_hash, previous, source, target, registered))
    rng.shuffle(queries)
    queries = queries[:3000]

    shuffle_arms = [f"앞역할뒤섞기_{seed}" for seed in SHUFFLE_SEEDS]
    model_arms = ["현재단항윤곽", "양면연결배차", "정확앞배차", *shuffle_arms]
    arms = [*model_arms, "글림없음", "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    partitions = []
    main_activations = exact_activations = 0
    registered_baseline_unresolved = 0
    registered_main_choice_on_unresolved = 0
    registered_main_correct_on_unresolved = 0
    registered_main_only_correct = 0
    registered_baseline_only_correct = 0
    shuffle_activations = {arm: 0 for arm in shuffle_arms}

    for sentence_hash, previous, source, target, registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        groups.append(sentence_hash)
        partitions.append("등록" if registered else "미등록")

        if registered:
            source_neighbors = exact_neighbors(source)
            baseline = loan(source_neighbors, candidates)
            scores = {arm: baseline for arm in model_arms}
            if previous in profiles:
                context_words = (previous, *exact_neighbors(previous))
                main_weights = route(source_neighbors, context_words)
                if max(main_weights.values(), default=0) > 0:
                    scores["양면연결배차"] = loan(source_neighbors, candidates, main_weights)
                    main_activations += 1
                exact_weights = route(source_neighbors, (previous,))
                if max(exact_weights.values(), default=0) > 0:
                    scores["정확앞배차"] = loan(source_neighbors, candidates, exact_weights)
                    exact_activations += 1
                for seed, arm in zip(SHUFFLE_SEEDS, shuffle_arms):
                    deranged_words = tuple(permutations[seed][word] for word in context_words)
                    control_weights = route(source_neighbors, deranged_words)
                    if max(control_weights.values(), default=0) > 0:
                        scores[arm] = loan(source_neighbors, candidates, control_weights)
                        shuffle_activations[arm] += 1
        else:
            common = loan(global_block_neighbors(source), candidates)
            scores = {arm: common for arm in model_arms}

        scores["글림없음"] = scores["현재단항윤곽"] if registered else {candidate: 0 for candidate in candidates}
        scores["빈도"] = {candidate: frequency[candidate] for candidate in candidates}
        if registered:
            baseline_choice = b253.unique_choice(scores["현재단항윤곽"], candidates)
            main_choice = b253.unique_choice(scores["양면연결배차"], candidates)
            if baseline_choice is None:
                registered_baseline_unresolved += 1
                registered_main_choice_on_unresolved += int(main_choice is not None)
                registered_main_correct_on_unresolved += int(main_choice == target)
            registered_main_only_correct += int(main_choice == target and baseline_choice != target)
            registered_baseline_only_correct += int(baseline_choice == target and main_choice != target)
        for arm in arms:
            outcomes[arm].append(int(b253.unique_choice(scores[arm], candidates) == target))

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
        control: g244.sentence_bootstrap(registered_outcomes, registered_groups, "양면연결배차", control, 260_700 + index)
        for index, control in enumerate(("현재단항윤곽", strongest_shuffle, "정확앞배차"))
    }
    overall_delta = accuracy["양면연결배차"] - accuracy["현재단항윤곽"]
    registered_delta = subset["양면연결배차"]["등록"] - subset["현재단항윤곽"]["등록"]
    shuffle_delta = subset["양면연결배차"]["등록"] - subset[strongest_shuffle]["등록"]
    verdict = "DEVELOPMENT_POSITIVE" if (
        count >= 3000
        and registered_count >= 1200
        and len(unregistered_indices) >= 1000
        and main_activations / max(1, registered_count) >= 0.40
        and overall_delta >= 0.5
        and registered_delta >= 1.0
        and shuffle_delta >= 0.5
        and bootstrap["현재단항윤곽"]["ci95"][0] > 0
    ) else "DEVELOPMENT_NEGATIVE"
    return {
        "code_version": "GLIM3_260P_TWO_SIDED_RELATION_ROUTING_EXTERNAL7_V1",
        "status": "OPENED_DEVELOPMENT_RECON",
        "split_audit": split_audit,
        "vocabulary": size,
        "queries": count,
        "registered": registered_count,
        "unregistered": len(unregistered_indices),
        "registered_main_activation_rate": main_activations / max(1, registered_count),
        "registered_exact_activation_rate": exact_activations / max(1, registered_count),
        "registered_contingency": {
            "baseline_unresolved": registered_baseline_unresolved,
            "main_choice_on_unresolved": registered_main_choice_on_unresolved,
            "main_correct_on_unresolved": registered_main_correct_on_unresolved,
            "main_only_correct": registered_main_only_correct,
            "baseline_only_correct": registered_baseline_only_correct,
        },
        "shuffle_activation_rate": {arm: value / max(1, registered_count) for arm, value in shuffle_activations.items()},
        "shuffle_fixed_points": fixed_points,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "strongest_shuffle": strongest_shuffle,
        "delta_percent_points": {
            "overall_vs_current": overall_delta,
            "registered_vs_current": registered_delta,
            "registered_vs_shuffle": shuffle_delta,
            "registered_vs_exact_previous": subset["양면연결배차"]["등록"] - subset["정확앞배차"]["등록"],
        },
        "bootstrap_registered": bootstrap,
        "verdict": verdict,
    }


if __name__ == "__main__":
    payload = run()
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": payload["verdict"],
        "accuracy_percent": payload["accuracy_percent"],
        "delta_percent_points": payload["delta_percent_points"],
        "registered_main_activation_rate": payload["registered_main_activation_rate"],
    }, ensure_ascii=False))
