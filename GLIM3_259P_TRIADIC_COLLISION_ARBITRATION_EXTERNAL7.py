#!/usr/bin/env python3
"""GLIM3 259P: 단항 의미윤곽이 못 정한 후보만 삼항 공기통계로 중재한다."""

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


RESULTS = Path("glim3_259p_triadic_collision_arbitration_external7_results.json")
QUERY_SEED = 259_001
SHUFFLE_SEEDS = (259_501, 259_502, 259_503)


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
    triple_counts = collections.defaultdict(collections.Counter)
    triple_row_sum = collections.Counter()
    triple_incoming = collections.Counter()
    total_triples = 0
    for sentence in train_sentences:
        for source, target in zip(sentence, sentence[1:]):
            if source in word_id and target in word_id:
                pair_counts[source][target] += 1
                row_sum[source] += 1
                incoming[target] += 1
                total_pairs += 1
        for previous, source, target in zip(sentence, sentence[1:], sentence[2:]):
            if previous in word_id and source in word_id and target in word_id:
                key = (previous, source)
                triple_counts[key][target] += 1
                triple_row_sum[key] += 1
                triple_incoming[target] += 1
                total_triples += 1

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

    triple_profiles = {}
    for key, targets in triple_counts.items():
        profile = {}
        for target, count in targets.items():
            numerator = count * total_triples
            denominator = triple_row_sum[key] * triple_incoming[target]
            if numerator > denominator:
                profile[target] = q8_log2_ratio(numerator, denominator)
        if profile:
            triple_profiles[key] = profile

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

    def pair_scores(neighbors, candidates):
        scores = collections.Counter()
        for neighbor in neighbors:
            for candidate in candidates:
                scores[candidate] += profiles[neighbor].get(candidate, 0)
        return {candidate: scores[candidate] for candidate in candidates}

    def event_scores(source_neighbors, previous_neighbors, candidates):
        scores = collections.Counter()
        matched_states = 0
        for source_neighbor in source_neighbors:
            for previous_neighbor in previous_neighbors:
                profile = triple_profiles.get((previous_neighbor, source_neighbor))
                if profile is None:
                    continue
                matched_states += 1
                for candidate in candidates:
                    scores[candidate] += profile.get(candidate, 0)
        return {candidate: scores[candidate] for candidate in candidates}, matched_states

    def unresolved_candidates(values, candidates):
        maximum = max(values.values())
        leaders = [candidate for candidate in candidates if values[candidate] == maximum]
        return leaders if maximum == 0 or len(leaders) > 1 else ()

    def arbitrate(baseline, learned, candidates):
        baseline_choice = b253.unique_choice(baseline, candidates)
        if baseline_choice is not None:
            return baseline_choice, False
        unresolved = unresolved_candidates(baseline, candidates)
        learned_subset = {candidate: learned[candidate] for candidate in unresolved}
        return b253.unique_choice(learned_subset, list(unresolved)), True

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
    model_arms = ["현재단항윤곽", "삼항충돌중재", "정확앞중재", *shuffle_arms]
    arms = [*model_arms, "글림없음", "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    partitions = []
    registered_unresolved = main_attempts = main_rescues = 0
    shuffle_attempts = {arm: 0 for arm in shuffle_arms}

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
            baseline = pair_scores(source_neighbors, candidates)
            baseline_choice = b253.unique_choice(baseline, candidates)
            predictions = {arm: baseline_choice for arm in model_arms}
            if baseline_choice is None:
                registered_unresolved += 1
                previous_neighbors = exact_neighbors(previous) if previous in profiles else ()
                learned, matched = event_scores(source_neighbors, previous_neighbors, candidates)
                main_choice, _used = arbitrate(baseline, learned, candidates)
                predictions["삼항충돌중재"] = main_choice
                main_attempts += int(matched > 0)
                main_rescues += int(main_choice == target)

                exact, _matched = event_scores(source_neighbors, (previous,), candidates)
                predictions["정확앞중재"] = arbitrate(baseline, exact, candidates)[0]
                for seed, arm in zip(SHUFFLE_SEEDS, shuffle_arms):
                    deranged = tuple(permutations[seed][word] for word in previous_neighbors)
                    control, control_matched = event_scores(source_neighbors, deranged, candidates)
                    predictions[arm] = arbitrate(baseline, control, candidates)[0]
                    shuffle_attempts[arm] += int(control_matched > 0)
        else:
            baseline = pair_scores(global_block_neighbors(source), candidates)
            baseline_choice = b253.unique_choice(baseline, candidates)
            predictions = {arm: baseline_choice for arm in model_arms}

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
        control: g244.sentence_bootstrap(registered_outcomes, registered_groups, "삼항충돌중재", control, 259_700 + index)
        for index, control in enumerate(("현재단항윤곽", strongest_shuffle, "정확앞중재"))
    }
    overall_delta = accuracy["삼항충돌중재"] - accuracy["현재단항윤곽"]
    registered_delta = subset["삼항충돌중재"]["등록"] - subset["현재단항윤곽"]["등록"]
    shuffle_delta = subset["삼항충돌중재"]["등록"] - subset[strongest_shuffle]["등록"]
    verdict = "DEVELOPMENT_POSITIVE" if (
        count >= 3000
        and registered_count >= 1200
        and len(unregistered_indices) >= 1000
        and overall_delta >= 0.5
        and registered_delta >= 1.0
        and shuffle_delta >= 0.5
        and bootstrap["현재단항윤곽"]["ci95"][0] > 0
    ) else "DEVELOPMENT_NEGATIVE"
    return {
        "code_version": "GLIM3_259P_TRIADIC_COLLISION_ARBITRATION_EXTERNAL7_V1",
        "status": "OPENED_DEVELOPMENT_RECON",
        "split_audit": split_audit,
        "vocabulary": size,
        "queries": count,
        "registered": registered_count,
        "unregistered": len(unregistered_indices),
        "triple_states": len(triple_profiles),
        "registered_unresolved_rate": registered_unresolved / max(1, registered_count),
        "main_event_attempt_rate_on_unresolved": main_attempts / max(1, registered_unresolved),
        "main_rescue_rate_on_unresolved": main_rescues / max(1, registered_unresolved),
        "shuffle_attempt_rate_on_unresolved": {arm: value / max(1, registered_unresolved) for arm, value in shuffle_attempts.items()},
        "shuffle_fixed_points": fixed_points,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "strongest_shuffle": strongest_shuffle,
        "delta_percent_points": {
            "overall_vs_current": overall_delta,
            "registered_vs_current": registered_delta,
            "registered_vs_shuffle": shuffle_delta,
            "registered_vs_exact_previous": subset["삼항충돌중재"]["등록"] - subset["정확앞중재"]["등록"],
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
        "registered_unresolved_rate": payload["registered_unresolved_rate"],
        "main_event_attempt_rate_on_unresolved": payload["main_event_attempt_rate_on_unresolved"],
    }, ensure_ascii=False))
