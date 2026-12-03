#!/usr/bin/env python3
"""GLIM3 257P: 대조코드의 상호정보 상위 8비트로 256 낱말무리를 만드는 정찰판."""

from __future__ import annotations

import collections
import functools
import json
import math
import random
from pathlib import Path

import numpy as np
from scipy import sparse

import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_254A_CONTRASTIVE_BALANCED_BINARY_CODE_EXTERNAL5 as b254
import GLIM3_255A_R1_CONTRASTIVE_CODE_INDEPENDENT_EXTERNAL6 as b255
import GLIM3_클로드_06_UNIFIED as c06
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


OFFSET = 2_400_000
LIMIT = 400_000
RESULTS = Path("glim3_257p_mi_binary_word_classes_external7_results.json")
QUERY_SEED = 257_001
NEGATIVE_SEED = 254_401
RANDOM_BIT_SEEDS = (257_401, 257_402, 257_403)
SHUFFLE_SEEDS = (257_501, 257_502, 257_503)


def read_data():
    original = b255.OFFSET
    b255.OFFSET = OFFSET
    try:
        return b255.read_external_range(LIMIT)
    finally:
        b255.OFFSET = original


def mutual_information_bits(codes, rows, columns, weights):
    scores = []
    total = float(weights.sum())
    for bit in range(codes.shape[1]):
        index = codes[rows, bit].astype(np.int8) * 2 + codes[columns, bit].astype(np.int8)
        joint = np.bincount(index, weights=weights, minlength=4).reshape(2, 2)
        row = joint.sum(axis=1)
        column = joint.sum(axis=0)
        value = 0.0
        for left in range(2):
            for right in range(2):
                count = joint[left, right]
                if count:
                    value += (count / total) * math.log2(count * total / (row[left] * column[right]))
        scores.append(value)
    return np.asarray(scores)


def labels_from_bits(codes, bits):
    labels = np.zeros(codes.shape[0], dtype=np.int16)
    for bit in bits:
        labels = labels * 2 + codes[:, bit].astype(np.int16)
    return labels


def class_tables(counts, labels, word_id, incoming, row_sum):
    source_class = {}
    class_total = collections.Counter()
    for word, value in incoming.items():
        class_total[int(labels[word_id[word]])] += value
    for source, targets in counts.items():
        pooled = collections.Counter()
        for target, count in targets.items():
            pooled[int(labels[word_id[target]])] += count
        source_class[source] = pooled
    return source_class, class_total


def class_score(source, candidates, labels, word_id, source_class, class_total, incoming, row_sum):
    denominator_source = max(1, row_sum[source])
    result = {}
    for candidate in candidates:
        class_id = int(labels[word_id[candidate]])
        numerator = source_class.get(source, {}).get(class_id, 0) * incoming[candidate] * (1 << 24)
        denominator = denominator_source * max(1, class_total[class_id])
        result[candidate] = numerator // denominator
    return result


def run():
    rng = random.Random(QUERY_SEED)
    train_rows, test_rows, split_audit = read_data()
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
    raw_rows = []
    raw_columns = []
    raw_values = []
    total = 0
    for sentence in train_sentences:
        for source, target in zip(sentence, sentence[1:]):
            if source not in word_id or target not in word_id:
                continue
            counts[source][target] += 1
            incoming[target] += 1
            row_sum[source] += 1
            total += 1

    q_rows = []
    q_columns = []
    q_values = []
    profiles = {}
    for source, targets in counts.items():
        profile = {}
        for target, count in targets.items():
            raw_rows.append(word_id[source])
            raw_columns.append(word_id[target])
            raw_values.append(count)
            numerator = count * total
            denominator = row_sum[source] * incoming[target]
            if numerator <= denominator:
                continue
            value = q8_log2_ratio(numerator, denominator)
            q_rows.append(word_id[source])
            q_columns.append(word_id[target])
            q_values.append(value)
            profile[target] = value
        if profile:
            profiles[source] = profile

    positive = sparse.csr_matrix(
        (np.asarray(q_values, dtype=np.int32), (q_rows, q_columns)), shape=(size, size), dtype=np.int32
    )
    _negative_perm, inverse_columns, _fixed = b254.column_derangement(vocabulary, frequency, NEGATIVE_SEED)
    contrastive = b254.build_signed(positive, inverse_columns)
    initial = b253.initial_balanced_codes(vocabulary)
    codes = b253.learn_codes({b253.OUTPUT_CHANNEL: contrastive}, initial)["target"]

    raw_rows_array = np.asarray(raw_rows, dtype=np.int32)
    raw_columns_array = np.asarray(raw_columns, dtype=np.int32)
    raw_values_array = np.asarray(raw_values, dtype=np.float64)
    bit_mi = mutual_information_bits(codes, raw_rows_array, raw_columns_array, raw_values_array)
    selected = tuple(np.argsort(-bit_mi, kind="stable")[:8].tolist())
    label_arms = {"상호정보8": labels_from_bits(codes, selected)}
    for seed in RANDOM_BIT_SEEDS:
        local = random.Random(seed)
        bits = tuple(sorted(local.sample(range(b253.CODE_BITS), 8)))
        label_arms[f"무작위8_{seed}"] = labels_from_bits(codes, bits)
    for seed in SHUFFLE_SEEDS:
        permutation, _fixed = b253.frequency_matched_permutation(vocabulary, frequency, seed)
        label_arms[f"무리뒤섞기_{seed}"] = label_arms["상호정보8"][permutation]

    tables = {
        arm: class_tables(counts, labels, word_id, incoming, row_sum)
        for arm, labels in label_arms.items()
    }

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
        return [word for word in frequency_order[max(0,index-c06.창):index+c06.창+1] if word != target]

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
    queries = queries[:3000]

    class_arms = list(label_arms)
    model_arms = ["오른쪽1정확윤곽", *class_arms]
    outcomes = {arm: [] for arm in model_arms}
    partitions = []
    for _sentence_hash, source, target, registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        partitions.append("등록" if registered else "미등록")
        if registered:
            scores = {"오른쪽1정확윤곽": loan(exact_neighbors(source), candidates)}
            for arm in class_arms:
                source_class, class_total = tables[arm]
                scores[arm] = class_score(
                    source, candidates, label_arms[arm], word_id,
                    source_class, class_total, incoming, row_sum,
                )
        else:
            common = loan(global_block_neighbors(source), candidates)
            scores = {arm: common for arm in model_arms}
        for arm in model_arms:
            outcomes[arm].append(int(b253.unique_choice(scores[arm], candidates) == target))

    count = len(partitions)
    registered_indices = [index for index, value in enumerate(partitions) if value == "등록"]
    unregistered_indices = [index for index, value in enumerate(partitions) if value == "미등록"]
    accuracy = {arm: 100 * sum(values) / count for arm, values in outcomes.items()}
    subset = {
        arm: {
            "등록": 100 * sum(outcomes[arm][index] for index in registered_indices) / len(registered_indices),
            "미등록": 100 * sum(outcomes[arm][index] for index in unregistered_indices) / len(unregistered_indices),
        }
        for arm in model_arms
    }
    occupied = {arm: int(len(np.unique(labels))) for arm, labels in label_arms.items()}
    return {
        "code_version": "GLIM3_257P_MI_BINARY_WORD_CLASSES_EXTERNAL7_V1",
        "status": "OPENED_DEVELOPMENT_RECON",
        "split_audit": split_audit,
        "vocabulary": size,
        "queries": count,
        "registered": len(registered_indices),
        "unregistered": len(unregistered_indices),
        "selected_bits": selected,
        "selected_bit_mi": [float(bit_mi[index]) for index in selected],
        "occupied_classes": occupied,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "delta_percent_points": {
            "overall_vs_exact": accuracy["상호정보8"] - accuracy["오른쪽1정확윤곽"],
            "registered_vs_exact": subset["상호정보8"]["등록"] - subset["오른쪽1정확윤곽"]["등록"],
            "registered_vs_best_random": subset["상호정보8"]["등록"] - max(subset[arm]["등록"] for arm in class_arms if arm.startswith("무작위8")),
            "registered_vs_best_shuffle": subset["상호정보8"]["등록"] - max(subset[arm]["등록"] for arm in class_arms if arm.startswith("무리뒤섞기")),
        },
        "verdict": "DEVELOPMENT_POSITIVE" if accuracy["상호정보8"] >= accuracy["오른쪽1정확윤곽"] + 0.5 and subset["상호정보8"]["등록"] >= subset["오른쪽1정확윤곽"]["등록"] + 1.0 else "DEVELOPMENT_NEGATIVE",
    }


if __name__ == "__main__":
    payload = run()
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": payload["verdict"],
        "accuracy_percent": payload["accuracy_percent"],
        "delta_percent_points": payload["delta_percent_points"],
        "occupied_classes": payload["occupied_classes"],
    }, ensure_ascii=False))
