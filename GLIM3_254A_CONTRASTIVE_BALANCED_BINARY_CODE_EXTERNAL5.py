#!/usr/bin/env python3
"""GLIM3 254A: 빈도맞춤 음성 Q8을 빼는 대조균형 이진 예측코드."""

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
import GLIM3_클로드_06_UNIFIED as c06
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio, q8_selftest


CODE_VERSION = "GLIM3_254A_CONTRASTIVE_BALANCED_BINARY_CODE_EXTERNAL5_V1"
SMOKE = Path("glim3_254a_contrastive_balanced_binary_code_external5_smoke.json")
RESULTS = Path("glim3_254a_contrastive_balanced_binary_code_external5_400000_results.json")
QUERY_SEED = 254_001
NEGATIVE_SEED = 254_401
VIEW_SHUFFLE_SEED = 254_501
UINT32_MAX = (1 << 32) - 1


def column_derangement(vocabulary, frequency, seed):
    permutation, fixed = b253.frequency_matched_permutation(vocabulary, frequency, seed)
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(len(permutation), dtype=permutation.dtype)
    return permutation, inverse, fixed


def build_signed(positive, inverse_columns):
    negative = positive[:, inverse_columns]
    signed_matrix = (positive - negative).tocsr()
    signed_matrix.eliminate_zeros()
    return signed_matrix


def run(limit: int):
    rng = random.Random(QUERY_SEED)
    train_rows, test_rows, split_audit = b253.read_external_range(limit)
    train_sentences = [words for _digest, words in train_rows]

    frequency = collections.Counter()
    for sentence in train_sentences:
        frequency.update(sentence)
    vocabulary = [word for word, _ in frequency.most_common(c06.어휘상한) if c06.글몸펴기(word) is not None]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    size = len(vocabulary)

    counts = {name: collections.defaultdict(collections.Counter) for name, _offset in b253.CHANNELS}
    incoming = {name: collections.Counter() for name, _offset in b253.CHANNELS}
    row_sum = {name: collections.Counter() for name, _offset in b253.CHANNELS}
    totals = collections.Counter()
    saturation = 0
    for sentence in train_sentences:
        length = len(sentence)
        for position, source in enumerate(sentence):
            if source not in word_id:
                continue
            for channel, offset in b253.CHANNELS:
                target_position = position + offset
                if target_position < 0 or target_position >= length:
                    continue
                target = sentence[target_position]
                if target not in word_id:
                    continue
                before = counts[channel][source][target]
                counts[channel][source][target] = min(UINT32_MAX, before + 1)
                saturation += int(before == UINT32_MAX)
                row_sum[channel][source] = min(UINT32_MAX, row_sum[channel][source] + 1)
                incoming[channel][target] = min(UINT32_MAX, incoming[channel][target] + 1)
                totals[channel] = min(UINT32_MAX, totals[channel] + 1)

    positive_matrices = {}
    output_profiles = {}
    profile_entries = {}
    for channel, _offset in b253.CHANNELS:
        rows = []
        columns = []
        values = []
        for source, targets in counts[channel].items():
            output_row = {}
            for target, count in targets.items():
                numerator = count * totals[channel]
                denominator = row_sum[channel][source] * incoming[channel][target]
                if numerator <= denominator:
                    continue
                value = q8_log2_ratio(numerator, denominator)
                rows.append(word_id[source])
                columns.append(word_id[target])
                values.append(value)
                if channel == b253.OUTPUT_CHANNEL:
                    output_row[target] = value
            if channel == b253.OUTPUT_CHANNEL and output_row:
                output_profiles[source] = output_row
        positive_matrices[channel] = sparse.csr_matrix(
            (np.asarray(values, dtype=np.int32), (rows, columns)), shape=(size, size), dtype=np.int32
        )
        profile_entries[channel] = len(values)

    _negative_perm, inverse_columns, negative_fixed = column_derangement(
        vocabulary, frequency, NEGATIVE_SEED
    )
    contrastive_matrices = {
        channel: build_signed(matrix, inverse_columns) for channel, matrix in positive_matrices.items()
    }

    initial = b253.initial_balanced_codes(vocabulary)
    main_codes = b253.learn_codes(contrastive_matrices, initial)
    positive_codes = b253.learn_codes(positive_matrices, initial)
    r1_codes = b253.learn_codes(
        {b253.OUTPUT_CHANNEL: contrastive_matrices[b253.OUTPUT_CHANNEL]}, initial
    )

    view_permutation, view_fixed = b253.frequency_matched_permutation(
        vocabulary, frequency, VIEW_SHUFFLE_SEED
    )
    deranged_matrices = {
        channel: (
            matrix
            if channel == b253.OUTPUT_CHANNEL
            else build_signed(positive_matrices[channel][view_permutation, :].tocsr(), inverse_columns)
        )
        for channel, matrix in contrastive_matrices.items()
    }
    deranged_codes = b253.learn_codes(deranged_matrices, initial)

    output_inverse = collections.defaultdict(list)
    for source, profile in output_profiles.items():
        for target in profile:
            output_inverse[target].append(source)

    @functools.lru_cache(maxsize=None)
    def exact_neighbors(source):
        scores = collections.Counter()
        for target, query_value in output_profiles.get(source, {}).items():
            column = output_inverse[target]
            if len(column) > 3000:
                continue
            for neighbor in column:
                if neighbor != source:
                    scores[neighbor] += query_value * output_profiles[neighbor][target]
        return tuple(word for word, _value in scores.most_common(c06.이웃수))

    output_mask = np.array([word in output_profiles for word in vocabulary], dtype=bool)
    valid_output_indices = np.flatnonzero(output_mask)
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
        return tuple(vocabulary[index] for index in b253.take_nearest(distance, valid_output_indices, c06.이웃수))

    def loan(neighbors, candidates):
        scores = collections.Counter()
        for neighbor in neighbors:
            for target, value in output_profiles[neighbor].items():
                scores[target] += value
        return {candidate: scores[candidate] for candidate in candidates}

    def code_scores(bundle, source, candidates):
        source_bits = bundle["predictor"][word_id[source]]
        candidate_ids = np.asarray([word_id[candidate] for candidate in candidates], dtype=np.int32)
        values = b253.CODE_BITS - np.count_nonzero(
            bundle["target"][candidate_ids] != source_bits, axis=1
        )
        return {candidate: int(value) for candidate, value in zip(candidates, values)}

    frequency_order = sorted(vocabulary, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}

    def nearby(target):
        index = rank[target]
        return [word for word in frequency_order[max(0, index - c06.창):index + c06.창 + 1] if word != target]

    seen_pairs = {
        (source, target)
        for source, targets in counts[b253.OUTPUT_CHANNEL].items()
        for target in targets
    }
    queries = []
    for sentence_hash, sentence in test_rows:
        for source, target in zip(sentence, sentence[1:]):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in output_profiles
            if registered and (source, target) in seen_pairs:
                continue
            queries.append((sentence_hash, source, target, registered))
    rng.shuffle(queries)
    # 이 구간의 미등록 기저율이 25.7%라 300개에서 77개뿐이었다.
    # 정답을 열지 않은 표본충족 재시도만 400개로 늘리고 본시험은 그대로 둔다.
    queries = queries[:(400 if limit == 60_000 else 3000)]

    model_arms = [
        "오른쪽1정확윤곽",
        "대조균형코드직접",
        "양의전용코드직접",
        "오른쪽1대조코드직접",
        "추가시야뒤섞기코드직접",
        "대조균형분리차선",
        "양의전용분리차선",
        "오른쪽1대조분리차선",
        "추가시야뒤섞기분리차선",
    ]
    arms = [*model_arms, "글림없음", "진입차수", "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    partitions = []
    order_changes = exact_abstentions = 0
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
            main = code_scores(main_codes, source, candidates)
            positive = code_scores(positive_codes, source, candidates)
            r1 = code_scores(r1_codes, source, candidates)
            deranged = code_scores(deranged_codes, source, candidates)
            order_changes += int(
                tuple(sorted(candidates, key=lambda word: (-main[word], word)))
                != tuple(sorted(candidates, key=lambda word: (-positive[word], word)))
            )
            exact_choice = b253.unique_choice(exact, candidates)
            exact_abstentions += int(exact_choice is None)
            scores = {
                "오른쪽1정확윤곽": exact,
                "대조균형코드직접": main,
                "양의전용코드직접": positive,
                "오른쪽1대조코드직접": r1,
                "추가시야뒤섞기코드직접": deranged,
                "대조균형분리차선": exact if exact_choice is not None else main,
                "양의전용분리차선": exact if exact_choice is not None else positive,
                "오른쪽1대조분리차선": exact if exact_choice is not None else r1,
                "추가시야뒤섞기분리차선": exact if exact_choice is not None else deranged,
            }
        else:
            common = loan(global_block_neighbors(source), candidates)
            scores = {arm: common for arm in model_arms}
        scores["글림없음"] = scores["오른쪽1정확윤곽"] if registered else {candidate: 0 for candidate in candidates}
        scores["진입차수"] = {candidate: incoming[b253.OUTPUT_CHANNEL][candidate] for candidate in candidates}
        scores["빈도"] = {candidate: frequency[candidate] for candidate in candidates}
        for arm in arms:
            outcomes[arm].append(int(b253.unique_choice(scores[arm], candidates) == target))

    count = len(groups)
    registered_indices = [index for index, value in enumerate(partitions) if value == "등록"]
    unregistered_indices = [index for index, value in enumerate(partitions) if value == "미등록"]
    registered_count = len(registered_indices)
    health = b253.code_health(main_codes["predictor"], main_codes["active"])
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
        "profile_entries": profile_entries,
        "contrastive_nonzero": {name: int(matrix.nnz) for name, matrix in contrastive_matrices.items()},
        "code_health": health,
        "registered_order_change_rate_vs_positive": order_changes / registered_count if registered_count else 0.0,
        "registered_exact_abstention_rate": exact_abstentions / registered_count if registered_count else 0.0,
        "negative_fixed_points": negative_fixed,
        "view_fixed_points": view_fixed,
        "q8_worst_error": q8_error,
        "saturation": saturation,
    }
    smoke = limit == 60_000
    if smoke:
        gates = {
            "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
            "G2_sample": count >= 300 and registered_count >= 120 and len(unregistered_indices) >= 80,
            "G3_activation": audit["registered_order_change_rate_vs_positive"] >= 0.20,
            "G4_balance": health["row_ones_min"] == b253.CODE_ONES and health["row_ones_max"] == b253.CODE_ONES,
            "G5_diversity": health["unique_rate"] >= 0.95 and health["column_rate_min"] >= 0.25 and health["column_rate_max"] <= 0.75,
            "G6_execution": max(negative_fixed, view_fixed) / max(1, size) <= 0.01 and saturation == 0 and q8_error <= 1 / 128,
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
    direct_controls = ["양의전용코드직접", "오른쪽1대조코드직접", "추가시야뒤섞기코드직접"]
    strongest_direct_control = max(direct_controls, key=lambda arm: subset[arm]["등록"])
    comparisons = [
        ("대조균형코드직접", strongest_direct_control),
        ("대조균형분리차선", "오른쪽1정확윤곽"),
        ("대조균형분리차선", "추가시야뒤섞기분리차선"),
    ]
    bootstrap_registered = {
        f"{main}__vs__{control}": g244.sentence_bootstrap(
            registered_outcomes, registered_groups, main, control, 254_700 + index
        )
        for index, (main, control) in enumerate(comparisons)
    }
    direct_delta = subset["대조균형코드직접"]["등록"] - subset[strongest_direct_control]["등록"]
    overall_lane_delta = accuracy["대조균형분리차선"] - accuracy["오른쪽1정확윤곽"]
    registered_lane_delta = subset["대조균형분리차선"]["등록"] - subset["오른쪽1정확윤곽"]["등록"]
    deranged_lane_delta = subset["대조균형분리차선"]["등록"] - subset["추가시야뒤섞기분리차선"]["등록"]
    oov_exact = all(
        outcomes[arm][index] == outcomes["대조균형분리차선"][index]
        for arm in model_arms
        for index in unregistered_indices
    )
    gates = {
        "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
        "G2_sample": count >= 3000 and registered_count >= 1200 and len(unregistered_indices) >= 1000,
        "G3_activation": audit["registered_order_change_rate_vs_positive"] >= 0.20,
        "G4_code_learning": direct_delta >= 1.0 and bootstrap_registered[f"대조균형코드직접__vs__{strongest_direct_control}"]["ci95"][0] > 0,
        "G5_downstream": overall_lane_delta >= 0.5 and registered_lane_delta >= 1.0 and bootstrap_registered["대조균형분리차선__vs__오른쪽1정확윤곽"]["ci95"][0] > 0,
        "G6_deranged": deranged_lane_delta >= 0.5 and bootstrap_registered["대조균형분리차선__vs__추가시야뒤섞기분리차선"]["ci95"][0] > 0,
        "G7_oov_exact": oov_exact,
        "G8_state_health": health["row_ones_min"] == b253.CODE_ONES and health["row_ones_max"] == b253.CODE_ONES and health["unique_rate"] >= 0.95 and health["column_rate_min"] >= 0.25 and health["column_rate_max"] <= 0.75,
        "G9_execution": max(negative_fixed, view_fixed) / max(1, size) <= 0.01 and saturation == 0 and q8_error <= 1 / 128,
    }
    return {
        **audit,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "strongest_direct_control": strongest_direct_control,
        "delta_percent_points": {
            "direct_registered_vs_strongest_control": direct_delta,
            "lane_overall_vs_exact": overall_lane_delta,
            "lane_registered_vs_exact": registered_lane_delta,
            "lane_registered_vs_deranged": deranged_lane_delta,
        },
        "bootstrap_registered": bootstrap_registered,
        "oov_exact": oov_exact,
        "gates": gates,
        "verdict": "GLIM3_254A_CONTRASTIVE_BALANCED_BINARY_CODE_PASS" if all(gates.values()) else "FAIL",
        "claim_boundary": "외부 게시 독립 SHA 겹에서 빈도맞춤 음성을 뺀 한 왕복 균형 이진 낱말코드의 미본 연결 학습",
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
            "registered_order_change_rate_vs_positive": payload["registered_order_change_rate_vs_positive"],
            "code_health": payload["code_health"],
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
