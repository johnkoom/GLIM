#!/usr/bin/env python3
"""GLIM3 256A: 양의/대조 이진코드 XNOR 합으로 이웃을 고르고 정확 연결을 빌린다."""

from __future__ import annotations

import argparse
import collections
import functools
import json
import random
from pathlib import Path

import numpy as np
from scipy import sparse

import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_254A_CONTRASTIVE_BALANCED_BINARY_CODE_EXTERNAL5 as b254
import GLIM3_255A_R1_CONTRASTIVE_CODE_INDEPENDENT_EXTERNAL6 as b255
import GLIM3_클로드_06_UNIFIED as c06
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio, q8_selftest


CODE_VERSION = "GLIM3_256A_DUAL_CODE_NEIGHBOR_LOAN_EXTERNAL7_V1"
OFFSET = 2_400_000
SMOKE = Path("glim3_256a_dual_code_neighbor_loan_external7_smoke.json")
RESULTS = Path("glim3_256a_dual_code_neighbor_loan_external7_400000_results.json")
QUERY_SEED = 256_001
NEGATIVE_SEED = 254_401
SHUFFLE_SEEDS = (256_501, 256_502, 256_503)
UINT32_MAX = (1 << 32) - 1
POPCOUNT = np.array([int(index).bit_count() for index in range(256)], dtype=np.uint8)


def read_external_range(limit: int):
    original = b255.OFFSET
    b255.OFFSET = OFFSET
    try:
        return b255.read_external_range(limit)
    finally:
        b255.OFFSET = original


def dual_health(positive, contrastive, active):
    rows = np.concatenate([positive[active], contrastive[active]], axis=1)
    packed = np.packbits(rows, axis=1, bitorder="big")
    unique_rate = len({row.tobytes() for row in packed}) / max(1, len(rows))
    positive_health = b253.code_health(positive, active)
    contrastive_health = b253.code_health(contrastive, active)
    return {
        "rows": int(len(rows)),
        "pair_unique_rate": unique_rate,
        "positive": positive_health,
        "contrastive": contrastive_health,
    }


def run(limit: int):
    rng = random.Random(QUERY_SEED)
    train_rows, test_rows, split_audit = read_external_range(limit)
    train_sentences = [words for _digest, words in train_rows]

    frequency = collections.Counter()
    for sentence in train_sentences:
        frequency.update(sentence)
    vocabulary = [word for word, _ in frequency.most_common(c06.어휘상한) if c06.글몸펴기(word) is not None]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    size = len(vocabulary)

    counts = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    row_sum = collections.Counter()
    total = saturation = 0
    for sentence in train_sentences:
        for source, target in zip(sentence, sentence[1:]):
            if source not in word_id or target not in word_id:
                continue
            before = counts[source][target]
            counts[source][target] = min(UINT32_MAX, before + 1)
            saturation += int(before == UINT32_MAX)
            row_sum[source] = min(UINT32_MAX, row_sum[source] + 1)
            incoming[target] = min(UINT32_MAX, incoming[target] + 1)
            total = min(UINT32_MAX, total + 1)

    rows = []
    columns = []
    values = []
    profiles = {}
    for source, targets in counts.items():
        profile = {}
        for target, count in targets.items():
            numerator = count * total
            denominator = row_sum[source] * incoming[target]
            if numerator <= denominator:
                continue
            value = q8_log2_ratio(numerator, denominator)
            rows.append(word_id[source])
            columns.append(word_id[target])
            values.append(value)
            profile[target] = value
        if profile:
            profiles[source] = profile
    positive_matrix = sparse.csr_matrix(
        (np.asarray(values, dtype=np.int32), (rows, columns)), shape=(size, size), dtype=np.int32
    )
    _negative_perm, inverse_columns, negative_fixed = b254.column_derangement(
        vocabulary, frequency, NEGATIVE_SEED
    )
    contrastive_matrix = b254.build_signed(positive_matrix, inverse_columns)
    initial = b253.initial_balanced_codes(vocabulary)
    positive_codes = b253.learn_codes({b253.OUTPUT_CHANNEL: positive_matrix}, initial)
    contrastive_codes = b253.learn_codes({b253.OUTPUT_CHANNEL: contrastive_matrix}, initial)

    shuffled_code_pairs = {}
    fixed_points = {}
    for seed in SHUFFLE_SEEDS:
        permutation, fixed = b253.frequency_matched_permutation(vocabulary, frequency, seed)
        fixed_points[seed] = fixed
        shuffled_positive = positive_matrix[permutation, :].tocsr()
        shuffled_contrastive = contrastive_matrix[permutation, :].tocsr()
        shuffled_code_pairs[seed] = (
            b253.learn_codes({b253.OUTPUT_CHANNEL: shuffled_positive}, initial),
            b253.learn_codes({b253.OUTPUT_CHANNEL: shuffled_contrastive}, initial),
        )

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

    profile_mask = np.array([word in profiles for word in vocabulary], dtype=bool)
    valid_indices = np.flatnonzero(profile_mask)
    packed_positive = np.packbits(positive_codes["predictor"], axis=1, bitorder="big")
    packed_contrastive = np.packbits(contrastive_codes["predictor"], axis=1, bitorder="big")
    packed_shuffles = {
        seed: (
            np.packbits(pair[0]["predictor"], axis=1, bitorder="big"),
            np.packbits(pair[1]["predictor"], axis=1, bitorder="big"),
        )
        for seed, pair in shuffled_code_pairs.items()
    }

    def nearest_packed(source, first, second=None):
        source_index = word_id[source]
        distance = POPCOUNT[np.bitwise_xor(first[valid_indices], first[source_index])].sum(axis=1, dtype=np.int32)
        if second is not None:
            distance += POPCOUNT[np.bitwise_xor(second[valid_indices], second[source_index])].sum(axis=1, dtype=np.int32)
        distance = distance.astype(np.int64) * (size + 1) + valid_indices
        own = np.flatnonzero(valid_indices == source_index)
        if len(own):
            distance[own[0]] = np.iinfo(np.int64).max
        count = min(c06.이웃수, len(valid_indices) - int(len(own) > 0))
        chosen = np.argpartition(distance, count - 1)[:count]
        chosen = chosen[np.argsort(distance[chosen], kind="stable")]
        return tuple(vocabulary[valid_indices[index]] for index in chosen)

    @functools.lru_cache(maxsize=None)
    def dual_neighbors(source):
        return nearest_packed(source, packed_positive, packed_contrastive)

    @functools.lru_cache(maxsize=None)
    def positive_neighbors(source):
        return nearest_packed(source, packed_positive)

    @functools.lru_cache(maxsize=None)
    def contrastive_neighbors(source):
        return nearest_packed(source, packed_contrastive)

    shuffled_neighbor_functions = {}
    for seed in SHUFFLE_SEEDS:
        first, second = packed_shuffles[seed]

        @functools.lru_cache(maxsize=None)
        def function(source, first=first, second=second):
            return nearest_packed(source, first, second)

        shuffled_neighbor_functions[seed] = function

    glim_matrix = np.zeros((size, c06.비트폭), dtype=np.uint8)
    for word, index in word_id.items():
        glim_matrix[index] = c06.글몸펴기(word)
    block_matrix = glim_matrix.reshape(size, 3, 58)
    frequency_ranks = np.arange(size, dtype=np.int64)
    rank_base = size + 1

    @functools.lru_cache(maxsize=None)
    def global_block_neighbors(source):
        query = c06.글몸펴기(source).reshape(3, 58)
        block_distance = (~np.all(block_matrix == query, axis=2)).sum(axis=1).astype(np.int64)
        distance = block_distance * rank_base + frequency_ranks
        return tuple(vocabulary[index] for index in b253.take_nearest(distance, valid_indices, c06.이웃수))

    def loan(neighbors, candidates):
        scores = collections.Counter()
        for neighbor in neighbors:
            for target, value in profiles[neighbor].items():
                scores[target] += value
        return {candidate: scores[candidate] for candidate in candidates}

    frequency_order = sorted(vocabulary, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}

    def nearby(target):
        index = rank[target]
        return [word for word in frequency_order[max(0, index - c06.창):index + c06.창 + 1] if word != target]

    seen_pairs = {(source, target) for source, targets in counts.items() for target in targets}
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
    queries = queries[:(400 if limit == 60_000 else 3000)]

    shuffle_arms = [f"출발뒤섞기쌍경_{seed}" for seed in SHUFFLE_SEEDS]
    model_arms = ["오른쪽1정확윤곽", "쌍경코드이웃", "양의코드이웃", "대조코드이웃", *shuffle_arms]
    arms = [*model_arms, "글림없음", "진입차수", "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    partitions = []
    order_changes = 0
    for sentence_hash, source, target, registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        groups.append(sentence_hash)
        partitions.append("등록" if registered else "미등록")
        if registered:
            exact = loan(exact_neighbors(source), candidates)
            dual = loan(dual_neighbors(source), candidates)
            scores = {
                "오른쪽1정확윤곽": exact,
                "쌍경코드이웃": dual,
                "양의코드이웃": loan(positive_neighbors(source), candidates),
                "대조코드이웃": loan(contrastive_neighbors(source), candidates),
            }
            for seed, arm in zip(SHUFFLE_SEEDS, shuffle_arms):
                scores[arm] = loan(shuffled_neighbor_functions[seed](source), candidates)
            order_changes += int(
                tuple(sorted(candidates, key=lambda word: (-dual[word], word)))
                != tuple(sorted(candidates, key=lambda word: (-exact[word], word)))
            )
        else:
            common = loan(global_block_neighbors(source), candidates)
            scores = {arm: common for arm in model_arms}
        scores["글림없음"] = scores["오른쪽1정확윤곽"] if registered else {candidate: 0 for candidate in candidates}
        scores["진입차수"] = {candidate: incoming[candidate] for candidate in candidates}
        scores["빈도"] = {candidate: frequency[candidate] for candidate in candidates}
        for arm in arms:
            outcomes[arm].append(int(b253.unique_choice(scores[arm], candidates) == target))

    count = len(groups)
    registered_indices = [index for index, value in enumerate(partitions) if value == "등록"]
    unregistered_indices = [index for index, value in enumerate(partitions) if value == "미등록"]
    registered_count = len(registered_indices)
    health = dual_health(
        positive_codes["predictor"], contrastive_codes["predictor"],
        positive_codes["active"] & contrastive_codes["active"],
    )
    q8_error = q8_selftest()
    audit = {
        "code_version": CODE_VERSION,
        "source": str(b253.ARCHIVE),
        "limit": limit,
        "split_audit": split_audit,
        "vocabulary": size,
        "queries": count,
        "registered": registered_count,
        "unregistered": len(unregistered_indices),
        "positive_entries": int(positive_matrix.nnz),
        "contrastive_entries": int(contrastive_matrix.nnz),
        "dual_health": health,
        "registered_order_change_rate": order_changes / registered_count if registered_count else 0.0,
        "negative_fixed_points": negative_fixed,
        "shuffle_fixed_points": fixed_points,
        "q8_worst_error": q8_error,
        "saturation": saturation,
    }
    smoke = limit == 60_000
    if smoke:
        positive_health = health["positive"]
        contrastive_health = health["contrastive"]
        gates = {
            "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
            "G2_sample": count >= 400 and registered_count >= 120 and len(unregistered_indices) >= 80,
            "G3_activation": audit["registered_order_change_rate"] >= 0.20,
            "G4_balance": positive_health["row_ones_min"] == b253.CODE_ONES and positive_health["row_ones_max"] == b253.CODE_ONES and contrastive_health["row_ones_min"] == b253.CODE_ONES and contrastive_health["row_ones_max"] == b253.CODE_ONES,
            "G5_diversity": health["pair_unique_rate"] >= 0.95 and positive_health["column_rate_min"] >= 0.25 and positive_health["column_rate_max"] <= 0.75 and contrastive_health["column_rate_min"] >= 0.25 and contrastive_health["column_rate_max"] <= 0.75,
            "G6_execution": max([negative_fixed, *fixed_points.values()]) / max(1, size) <= 0.01 and saturation == 0 and q8_error <= 1 / 128,
        }
        return {**audit, "gates": gates, "verdict": "SMOKE_PASS" if all(gates.values()) else "SMOKE_FAIL", "scores_sealed": True}

    accuracy = {arm: 100 * sum(values) / count for arm, values in outcomes.items()}
    partition_indices = {"등록": registered_indices, "미등록": unregistered_indices}
    subset = {
        arm: {
            partition: 100 * sum(outcomes[arm][index] for index in indices) / len(indices)
            for partition, indices in partition_indices.items()
        }
        for arm in arms
    }
    registered_outcomes = {arm: [values[index] for index in registered_indices] for arm, values in outcomes.items()}
    registered_groups = [groups[index] for index in registered_indices]
    strongest_single = max(("양의코드이웃", "대조코드이웃"), key=lambda arm: subset[arm]["등록"])
    strongest_shuffle = max(shuffle_arms, key=lambda arm: subset[arm]["등록"])
    comparisons = [
        ("쌍경코드이웃", "오른쪽1정확윤곽"),
        ("쌍경코드이웃", strongest_single),
        ("쌍경코드이웃", strongest_shuffle),
    ]
    bootstrap_registered = {
        f"{main}__vs__{control}": g244.sentence_bootstrap(
            registered_outcomes, registered_groups, main, control, 256_700 + index
        )
        for index, (main, control) in enumerate(comparisons)
    }
    overall_delta = accuracy["쌍경코드이웃"] - accuracy["오른쪽1정확윤곽"]
    registered_delta = subset["쌍경코드이웃"]["등록"] - subset["오른쪽1정확윤곽"]["등록"]
    single_delta = subset["쌍경코드이웃"]["등록"] - subset[strongest_single]["등록"]
    shuffle_delta = subset["쌍경코드이웃"]["등록"] - subset[strongest_shuffle]["등록"]
    oov_exact = all(
        outcomes[arm][index] == outcomes["쌍경코드이웃"][index]
        for arm in model_arms
        for index in unregistered_indices
    )
    positive_health = health["positive"]
    contrastive_health = health["contrastive"]
    gates = {
        "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
        "G2_sample": count >= 3000 and registered_count >= 1200 and len(unregistered_indices) >= 1000,
        "G3_activation": audit["registered_order_change_rate"] >= 0.20,
        "G4_exact_improvement": overall_delta >= 0.5 and registered_delta >= 1.0 and bootstrap_registered["쌍경코드이웃__vs__오른쪽1정확윤곽"]["ci95"][0] > 0,
        "G5_dual_value": single_delta >= 0.5 and bootstrap_registered[f"쌍경코드이웃__vs__{strongest_single}"]["ci95"][0] > 0,
        "G6_deranged": shuffle_delta >= 2.0 and bootstrap_registered[f"쌍경코드이웃__vs__{strongest_shuffle}"]["ci95"][0] > 0,
        "G7_oov_exact": oov_exact,
        "G8_state_health": health["pair_unique_rate"] >= 0.95 and positive_health["row_ones_min"] == b253.CODE_ONES and positive_health["row_ones_max"] == b253.CODE_ONES and contrastive_health["row_ones_min"] == b253.CODE_ONES and contrastive_health["row_ones_max"] == b253.CODE_ONES,
        "G9_execution": max([negative_fixed, *fixed_points.values()]) / max(1, size) <= 0.01 and saturation == 0 and q8_error <= 1 / 128,
    }
    return {
        **audit,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "strongest_single": strongest_single,
        "strongest_shuffle": strongest_shuffle,
        "delta_percent_points": {
            "overall_vs_exact": overall_delta,
            "registered_vs_exact": registered_delta,
            "registered_vs_single": single_delta,
            "registered_vs_shuffle": shuffle_delta,
        },
        "bootstrap_registered": bootstrap_registered,
        "oov_exact": oov_exact,
        "gates": gates,
        "verdict": "GLIM3_256A_DUAL_CODE_NEIGHBOR_LOAN_PASS" if all(gates.values()) else "FAIL",
        "claim_boundary": "외부 게시 독립 새 SHA 겹에서 양의/대조 균형코드 XNOR 합이 정확 희소윤곽보다 더 좋은 의미이웃을 고르는지",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentences", type=int, choices=(60_000, 400_000), default=60_000)
    args = parser.parse_args()
    payload = run(args.sentences)
    path = SMOKE if args.sentences == 60_000 else RESULTS
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.sentences == 60_000:
        print(json.dumps({
            "verdict": payload["verdict"],
            "queries": payload["queries"],
            "registered": payload["registered"],
            "unregistered": payload["unregistered"],
            "registered_order_change_rate": payload["registered_order_change_rate"],
            "dual_health": payload["dual_health"],
            "scores_sealed": payload["scores_sealed"],
            "gates": payload["gates"],
        }, ensure_ascii=False))
    else:
        print(json.dumps({
            "verdict": payload["verdict"],
            "accuracy_percent": payload["accuracy_percent"],
            "delta_percent_points": payload["delta_percent_points"],
            "gates": payload["gates"],
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
