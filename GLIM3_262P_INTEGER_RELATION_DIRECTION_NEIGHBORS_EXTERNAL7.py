#!/usr/bin/env python3
"""GLIM3 262P: Q8 연결에너지를 제거해 방향이 같은 의미이웃을 고른다."""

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


RESULTS = Path("glim3_262p_integer_relation_direction_neighbors_external7_results.json")
QUERY_SEED = 262_001
SHUFFLE_SEEDS = (262_501, 262_502, 262_503)
FIXED_SHIFT = 24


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

    energy = {word: sum(value * value for value in profile.values()) for word, profile in profiles.items()}
    degree = {word: len(profile) for word, profile in profiles.items()}
    inverse = collections.defaultdict(list)
    for source, profile in profiles.items():
        for target in profile:
            inverse[target].append(source)

    permutations = {}
    fixed_points = {}
    profile_words = list(profiles)
    for seed in SHUFFLE_SEEDS:
        indices, fixed = b253.frequency_matched_permutation(profile_words, frequency, seed)
        permutations[seed] = {word: profile_words[int(indices[index])] for index, word in enumerate(profile_words)}
        fixed_points[seed] = fixed

    @functools.lru_cache(maxsize=None)
    def shared_dots(source):
        scores = collections.Counter()
        for target, query_value in profiles.get(source, {}).items():
            column = inverse[target]
            if len(column) > 3000:
                continue
            for neighbor in column:
                if neighbor != source:
                    scores[neighbor] += query_value * profiles[neighbor][target]
        return scores

    @functools.lru_cache(maxsize=None)
    def raw_neighbors(source):
        return tuple(word for word, _value in shared_dots(source).most_common(c06.이웃수))

    def normalized_neighbors(source, denominator):
        scored = []
        for neighbor, dot in shared_dots(source).items():
            divisor = max(1, denominator(neighbor))
            value = ((dot * dot) << FIXED_SHIFT) // divisor
            scored.append((value, dot, neighbor))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return tuple(word for _value, _dot, word in scored[:c06.이웃수])

    @functools.lru_cache(maxsize=None)
    def direction_neighbors(source):
        return normalized_neighbors(source, lambda word: energy[word])

    @functools.lru_cache(maxsize=None)
    def degree_neighbors(source):
        return normalized_neighbors(source, lambda word: degree[word])

    shuffle_neighbors = {}
    for seed in SHUFFLE_SEEDS:
        permutation = permutations[seed]

        @functools.lru_cache(maxsize=None)
        def one(source, permutation=permutation):
            return normalized_neighbors(source, lambda word: energy[permutation[word]])

        shuffle_neighbors[seed] = one

    def loan(neighbors, candidates):
        scores = collections.Counter()
        for neighbor in neighbors:
            profile = profiles[neighbor]
            for candidate in candidates:
                scores[candidate] += profile.get(candidate, 0)
        return {candidate: scores[candidate] for candidate in candidates}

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
        for source, target in zip(sentence, sentence[1:]):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in profiles
            if registered and (source, target) in seen_pairs:
                continue
            queries.append((sentence_hash, source, target, registered))
    rng.shuffle(queries)
    queries = queries[:3000]

    shuffle_arms = [f"에너지뒤섞기_{seed}" for seed in SHUFFLE_SEEDS]
    model_arms = ["무정규내적", "연결방향정규화", "연결개수정규화", *shuffle_arms]
    arms = [*model_arms, "글림없음", "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    partitions = []
    neighbor_changes = neighbor_overlap_sum = 0

    for sentence_hash, source, target, registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        groups.append(sentence_hash)
        partitions.append("등록" if registered else "미등록")

        if registered:
            raw = raw_neighbors(source)
            main = direction_neighbors(source)
            neighbor_changes += int(raw != main)
            neighbor_overlap_sum += len(set(raw) & set(main)) / max(1, len(raw))
            scores = {
                "무정규내적": loan(raw, candidates),
                "연결방향정규화": loan(main, candidates),
                "연결개수정규화": loan(degree_neighbors(source), candidates),
            }
            for seed, arm in zip(SHUFFLE_SEEDS, shuffle_arms):
                scores[arm] = loan(shuffle_neighbors[seed](source), candidates)
        else:
            common = loan(global_block_neighbors(source), candidates)
            scores = {arm: common for arm in model_arms}
        scores["글림없음"] = scores["무정규내적"] if registered else {candidate: 0 for candidate in candidates}
        scores["빈도"] = {candidate: frequency[candidate] for candidate in candidates}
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
        control: g244.sentence_bootstrap(registered_outcomes, registered_groups, "연결방향정규화", control, 262_700 + index)
        for index, control in enumerate(("무정규내적", "연결개수정규화", strongest_shuffle))
    }
    overall_delta = accuracy["연결방향정규화"] - accuracy["무정규내적"]
    registered_delta = subset["연결방향정규화"]["등록"] - subset["무정규내적"]["등록"]
    degree_delta = subset["연결방향정규화"]["등록"] - subset["연결개수정규화"]["등록"]
    shuffle_delta = subset["연결방향정규화"]["등록"] - subset[strongest_shuffle]["등록"]
    verdict = "DEVELOPMENT_POSITIVE" if (
        count >= 3000
        and registered_count >= 1200
        and len(unregistered_indices) >= 1000
        and neighbor_changes / max(1, registered_count) >= 0.25
        and overall_delta >= 0.5
        and registered_delta >= 1.0
        and degree_delta >= 0.5
        and shuffle_delta >= 0.5
        and bootstrap["무정규내적"]["ci95"][0] > 0
    ) else "DEVELOPMENT_NEGATIVE"
    return {
        "code_version": "GLIM3_262P_INTEGER_RELATION_DIRECTION_NEIGHBORS_EXTERNAL7_V1",
        "status": "OPENED_DEVELOPMENT_RECON",
        "split_audit": split_audit,
        "vocabulary": size,
        "queries": count,
        "registered": registered_count,
        "unregistered": len(unregistered_indices),
        "registered_neighbor_change_rate": neighbor_changes / max(1, registered_count),
        "registered_neighbor_overlap_rate": neighbor_overlap_sum / max(1, registered_count),
        "shuffle_fixed_points": fixed_points,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "strongest_shuffle": strongest_shuffle,
        "delta_percent_points": {
            "overall_vs_raw": overall_delta,
            "registered_vs_raw": registered_delta,
            "registered_vs_degree": degree_delta,
            "registered_vs_shuffle": shuffle_delta,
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
        "registered_neighbor_change_rate": payload["registered_neighbor_change_rate"],
        "registered_neighbor_overlap_rate": payload["registered_neighbor_overlap_rate"],
    }, ensure_ascii=False))
