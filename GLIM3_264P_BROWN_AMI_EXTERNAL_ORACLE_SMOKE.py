#!/usr/bin/env python3
"""GLIM3 264P: 공개 Brown 평균상호정보 무리의 자연 의미 잠재력을 정찰한다."""

from __future__ import annotations

import collections
import contextlib
import functools
import io
import json
import random
from pathlib import Path

from brown_clustering import BigramCorpus, BrownClustering

import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_256A_DUAL_CODE_NEIGHBOR_LOAN_EXTERNAL7 as b256
import GLIM3_클로드_06_UNIFIED as c06
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


RESULTS = Path("glim3_264p_brown_ami_external_oracle_smoke_results.json")
QUERY_SEED = 264_001
SHUFFLE_SEEDS = (264_501, 264_502, 264_503)
MIN_COUNT = 10
CLUSTERS = 256
SCALE_SHIFT = 24
READ_LIMIT = 60_000
QUERY_LIMIT = 1500


def run():
    rng = random.Random(QUERY_SEED)
    train_rows, test_rows, split_audit = b256.read_external_range(READ_LIMIT)
    train_sentences = [words for _digest, words in train_rows]

    frequency = collections.Counter()
    for sentence in train_sentences:
        frequency.update(sentence)
    vocabulary = [word for word, _ in frequency.most_common(c06.어휘상한) if c06.글몸펴기(word) is not None]
    word_id = {word: index for index, word in enumerate(vocabulary)}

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

    def loan(neighbors, candidates):
        scores = collections.Counter()
        for neighbor in neighbors:
            profile = profiles[neighbor]
            for candidate in candidates:
                scores[candidate] += profile.get(candidate, 0)
        return {candidate: scores[candidate] for candidate in candidates}

    corpus = BigramCorpus(train_sentences, alpha=0.5, min_count=MIN_COUNT)
    clustering = BrownClustering(corpus, m=CLUSTERS)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        clusters = clustering.train()
    cluster_of = {
        word: cluster_index
        for cluster_index, members in enumerate(clusters)
        for word in members
        if word in word_id
    }
    clustered_words = list(cluster_of)

    permutations = {}
    fixed_points = {}
    for seed in SHUFFLE_SEEDS:
        indices, fixed = b253.frequency_matched_permutation(clustered_words, frequency, seed)
        permutations[seed] = {
            word: clustered_words[int(indices[index])]
            for index, word in enumerate(clustered_words)
        }
        fixed_points[seed] = fixed

    def shuffled_assignment(seed):
        permutation = permutations[seed]
        return {word: cluster_of[permutation[word]] for word in clustered_words}

    assignments = {"Brown": cluster_of}
    for seed in SHUFFLE_SEEDS:
        assignments[f"무리뒤섞기_{seed}"] = shuffled_assignment(seed)

    def build_class_model(assignment):
        class_pair = collections.Counter()
        class_out = collections.Counter()
        class_frequency = collections.Counter()
        class_size = collections.Counter()
        for word, cluster in assignment.items():
            class_frequency[cluster] += frequency[word]
            class_size[cluster] += 1
        for sentence in train_sentences:
            for source, target in zip(sentence, sentence[1:]):
                if source not in assignment or target not in assignment:
                    continue
                source_class = assignment[source]
                target_class = assignment[target]
                class_pair[(source_class, target_class)] += 1
                class_out[source_class] += 1
        return class_pair, class_out, class_frequency, class_size

    class_models = {arm: build_class_model(assignment) for arm, assignment in assignments.items()}

    def class_scores(arm, source, candidates):
        assignment = assignments[arm]
        class_pair, _class_out, class_frequency, class_size = class_models[arm]
        source_class = assignment[source]
        scores = {}
        for candidate in candidates:
            target_class = assignment[candidate]
            numerator = (class_pair[(source_class, target_class)] + 1) * (frequency[candidate] + 1)
            denominator = class_frequency[target_class] + class_size[target_class]
            scores[candidate] = (numerator << SCALE_SHIFT) // max(1, denominator)
        return scores

    frequency_order = sorted(vocabulary, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}

    def nearby(target):
        index = rank[target]
        return [word for word in frequency_order[max(0, index-c06.창):index+c06.창+1] if word != target]

    seen_pairs = {(source, target) for source, targets in pair_counts.items() for target in targets}
    queries = []
    for sentence_hash, sentence in test_rows:
        for source, target in zip(sentence, sentence[1:]):
            if target not in word_id or source not in profiles:
                continue
            if (source, target) in seen_pairs:
                continue
            queries.append((sentence_hash, source, target))
    rng.shuffle(queries)
    queries = queries[:QUERY_LIMIT]

    shuffle_arms = [f"무리뒤섞기_{seed}" for seed in SHUFFLE_SEEDS]
    shuffle_lane_arms = [f"무리뒤섞기분리차선_{seed}" for seed in SHUFFLE_SEEDS]
    shuffle_route_arms = [f"무리뒤섞기이웃배차_{seed}" for seed in SHUFFLE_SEEDS]
    model_arms = [
        "정확윤곽", "Brown", *shuffle_arms, "Brown분리차선", *shuffle_lane_arms,
        "Brown이웃배차", "같은수상위", *shuffle_route_arms,
    ]
    arms = [*model_arms, "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    active_flags = []
    route_flags = []
    brown_active = 0

    for sentence_hash, source, target in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        groups.append(sentence_hash)
        raw_neighbors = exact_neighbors(source)
        baseline = loan(raw_neighbors, candidates)
        active = source in cluster_of and all(candidate in cluster_of for candidate in candidates)
        active_flags.append(active)
        brown_active += int(active)
        scores = {"정확윤곽": baseline}
        for arm in ["Brown", *shuffle_arms]:
            scores[arm] = class_scores(arm, source, candidates) if active else baseline
        exact_choice = b253.unique_choice(baseline, candidates)
        scores["Brown분리차선"] = baseline if exact_choice is not None else scores["Brown"]
        for seed, lane_arm, direct_arm in zip(SHUFFLE_SEEDS, shuffle_lane_arms, shuffle_arms):
            scores[lane_arm] = baseline if exact_choice is not None else scores[direct_arm]
        routed = ()
        if source in cluster_of:
            routed = tuple(
                neighbor for neighbor in raw_neighbors
                if neighbor in cluster_of and cluster_of[neighbor] == cluster_of[source]
            )
        routed = routed or raw_neighbors
        route_flags.append(routed != raw_neighbors)
        scores["Brown이웃배차"] = loan(routed, candidates)
        scores["같은수상위"] = loan(raw_neighbors[:len(routed)], candidates)
        for seed, arm in zip(SHUFFLE_SEEDS, shuffle_route_arms):
            assignment = assignments[f"무리뒤섞기_{seed}"]
            selected = ()
            if source in assignment:
                selected = tuple(
                    neighbor for neighbor in raw_neighbors
                    if neighbor in assignment and assignment[neighbor] == assignment[source]
                )
            scores[arm] = loan(selected or raw_neighbors, candidates)
        scores["빈도"] = {candidate: frequency[candidate] for candidate in candidates}
        for arm in arms:
            outcomes[arm].append(int(b253.unique_choice(scores[arm], candidates) == target))

    count = len(groups)
    active_indices = [index for index, active in enumerate(active_flags) if active]
    route_indices = [index for index, active in enumerate(route_flags) if active]
    accuracy = {arm: 100 * sum(values) / count for arm, values in outcomes.items()}
    active_accuracy = {
        arm: 100 * sum(outcomes[arm][index] for index in active_indices) / max(1, len(active_indices))
        for arm in arms
    }
    route_accuracy = {
        arm: 100 * sum(outcomes[arm][index] for index in route_indices) / max(1, len(route_indices))
        for arm in ["정확윤곽", "Brown이웃배차", "같은수상위", *shuffle_route_arms]
    }
    strongest_shuffle = max(shuffle_arms, key=lambda arm: active_accuracy[arm])
    strongest_shuffle_lane = max(shuffle_lane_arms, key=lambda arm: active_accuracy[arm])
    strongest_shuffle_route = max(shuffle_route_arms, key=lambda arm: route_accuracy[arm])
    bootstrap = {
        control: g244.sentence_bootstrap(outcomes, groups, "Brown", control, 264_700 + index)
        for index, control in enumerate(("정확윤곽", strongest_shuffle))
    }
    bootstrap_lane = {
        control: g244.sentence_bootstrap(outcomes, groups, "Brown분리차선", control, 264_800 + index)
        for index, control in enumerate(("정확윤곽", strongest_shuffle_lane))
    }
    bootstrap_route = {
        control: g244.sentence_bootstrap(outcomes, groups, "Brown이웃배차", control, 264_900 + index)
        for index, control in enumerate(("정확윤곽", "같은수상위", strongest_shuffle_route))
    }
    overall_delta = accuracy["Brown"] - accuracy["정확윤곽"]
    active_delta = active_accuracy["Brown"] - active_accuracy["정확윤곽"]
    shuffle_delta = active_accuracy["Brown"] - active_accuracy[strongest_shuffle]
    lane_overall_delta = accuracy["Brown분리차선"] - accuracy["정확윤곽"]
    lane_active_delta = active_accuracy["Brown분리차선"] - active_accuracy["정확윤곽"]
    lane_shuffle_delta = active_accuracy["Brown분리차선"] - active_accuracy[strongest_shuffle_lane]
    route_overall_delta = accuracy["Brown이웃배차"] - accuracy["정확윤곽"]
    route_active_delta = route_accuracy["Brown이웃배차"] - route_accuracy["정확윤곽"]
    route_top_delta = route_accuracy["Brown이웃배차"] - route_accuracy["같은수상위"]
    route_shuffle_delta = route_accuracy["Brown이웃배차"] - route_accuracy[strongest_shuffle_route]
    verdict = "SMOKE_POSITIVE" if (
        count >= QUERY_LIMIT
        and brown_active >= 300
        and brown_active / max(1, count) >= 0.15
        and overall_delta >= 0.5
        and active_delta >= 1.0
        and shuffle_delta >= 1.0
        and bootstrap["정확윤곽"]["ci95"][0] > 0
    ) else "SMOKE_NEGATIVE"
    return {
        "code_version": "GLIM3_264P_BROWN_AMI_EXTERNAL_ORACLE_SMOKE_V1_DIAGNOSTIC_EXTENSION",
        "status": "OPENED_EXTERNAL_ORACLE_SMOKE_WITH_POSTHOC_LANE_DIAGNOSTIC",
        "split_audit": split_audit,
        "train_sentences": len(train_sentences),
        "vocabulary": len(vocabulary),
        "brown_min_count": MIN_COUNT,
        "brown_requested_clusters": CLUSTERS,
        "brown_actual_clusters": len(clusters),
        "brown_words": len(clustered_words),
        "queries": count,
        "brown_active": brown_active,
        "brown_activation_rate": brown_active / max(1, count),
        "route_active": len(route_indices),
        "route_activation_rate": len(route_indices) / max(1, count),
        "shuffle_fixed_points": fixed_points,
        "accuracy_percent": accuracy,
        "active_accuracy_percent": active_accuracy,
        "route_active_accuracy_percent": route_accuracy,
        "strongest_shuffle": strongest_shuffle,
        "strongest_shuffle_lane": strongest_shuffle_lane,
        "strongest_shuffle_route": strongest_shuffle_route,
        "delta_percent_points": {
            "overall_vs_exact": overall_delta,
            "active_vs_exact": active_delta,
            "active_vs_shuffle": shuffle_delta,
        },
        "posthoc_lane_diagnostic": {
            "overall_vs_exact": lane_overall_delta,
            "active_vs_exact": lane_active_delta,
            "active_vs_shuffle": lane_shuffle_delta,
        },
        "posthoc_route_diagnostic": {
            "overall_vs_exact": route_overall_delta,
            "active_vs_exact": route_active_delta,
            "active_vs_same_count_top": route_top_delta,
            "active_vs_shuffle": route_shuffle_delta,
        },
        "bootstrap": bootstrap,
        "bootstrap_lane": bootstrap_lane,
        "bootstrap_route": bootstrap_route,
        "verdict": verdict,
        "claim_boundary": "Brown 외부 float 전역탐욕 원리의 가능성 정찰이며 GLIM 성과 아님",
    }


if __name__ == "__main__":
    payload = run()
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": payload["verdict"],
        "brown_words": payload["brown_words"],
        "brown_active": payload["brown_active"],
        "accuracy_percent": payload["accuracy_percent"],
        "active_accuracy_percent": payload["active_accuracy_percent"],
        "delta_percent_points": payload["delta_percent_points"],
        "posthoc_lane_diagnostic": payload["posthoc_lane_diagnostic"],
        "posthoc_route_diagnostic": payload["posthoc_route_diagnostic"],
    }, ensure_ascii=False))
