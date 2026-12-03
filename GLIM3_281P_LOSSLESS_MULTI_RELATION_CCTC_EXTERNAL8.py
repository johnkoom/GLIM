#!/usr/bin/env python3
"""GLIM3 281P: 관계차선별 Q8 공통윤곽을 무손실 합산하고 오른쪽1로 출력한다."""

from __future__ import annotations

import collections
import json
from pathlib import Path
import random

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_클로드_06_UNIFIED as c06
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


RESULTS = Path("glim3_281p_lossless_multi_relation_cctc_external8_results.json")
CHANNELS = (("왼쪽2", -2), ("왼쪽1", -1), ("오른쪽1", 1), ("오른쪽2", 2))
OUTPUT_CHANNEL = "오른쪽1"
CONTROL_SEEDS = (281_501, 281_502, 281_503)
REBUILD_SEED = 279_001


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def build_channel_profiles(rows, word_id):
    counts = {name: collections.defaultdict(collections.Counter) for name, _ in CHANNELS}
    incoming = {name: collections.Counter() for name, _ in CHANNELS}
    row_sum = {name: collections.Counter() for name, _ in CHANNELS}
    totals = collections.Counter()
    for _digest, sentence in rows:
        length = len(sentence)
        for index, source in enumerate(sentence):
            if source not in word_id:
                continue
            for channel, offset in CHANNELS:
                other = index + offset
                if other < 0 or other >= length:
                    continue
                target = sentence[other]
                if target not in word_id:
                    continue
                counts[channel][source][target] += 1
                row_sum[channel][source] += 1
                incoming[channel][target] += 1
                totals[channel] += 1
    profiles = {name: {} for name, _ in CHANNELS}
    for channel, _offset in CHANNELS:
        for source, targets in counts[channel].items():
            profile = {}
            for target, count in targets.items():
                numerator = count * totals[channel]
                denominator = row_sum[channel][source] * incoming[channel][target]
                if numerator > denominator:
                    profile[target] = q8_log2_ratio(numerator, denominator)
            if profile:
                profiles[channel][source] = profile
    return profiles


def make_state(channel_profiles, output_profiles, extra_permutation=None):
    mapping = {}
    for source in output_profiles:
        local = {}
        for channel, _offset in CHANNELS:
            donor = source
            if channel != OUTPUT_CHANNEL and extra_permutation is not None:
                donor = extra_permutation[source]
            for target, value in channel_profiles[channel].get(donor, {}).items():
                local[(channel, target)] = value
        mapping[source] = local
    inverse = collections.defaultdict(list)
    for source, profile in mapping.items():
        for key in profile:
            inverse[key].append(source)
    return mapping, inverse


def shared_dots(source, mapping, inverse):
    scores = collections.Counter()
    for key, source_value in mapping.get(source, {}).items():
        column = inverse[key]
        if len(column) > 3_000:
            continue
        for donor in column:
            if donor != source:
                scores[donor] += source_value * mapping[donor][key]
    return scores


def candidate_scores(source, candidates, mapping, inverse, output_profiles, output_inverse):
    dots = shared_dots(source, mapping, inverse)
    scores = {}
    for candidate in candidates:
        total = 0
        for donor in output_inverse.get(candidate, ()):
            similarity = dots.get(donor, 0)
            if similarity > 0:
                total += similarity * output_profiles[donor][candidate]
        scores[candidate] = total
    return scores


def state_matrix(channel_profiles, output_profiles, word_id, extra_permutation=None, output_only=False):
    """관계 키를 열로 둔 정수 희소행렬. 3천 초과 허브열은 기존 식처럼 제거한다."""
    size = len(word_id)
    channel_id = {name: index for index, (name, _offset) in enumerate(CHANNELS)}
    rows = []
    cols = []
    values = []
    for source in output_profiles:
        source_index = word_id[source]
        for channel, _offset in CHANNELS:
            if output_only and channel != OUTPUT_CHANNEL:
                continue
            donor = source
            if channel != OUTPUT_CHANNEL and extra_permutation is not None:
                donor = extra_permutation[source]
            base = channel_id[channel] * size
            for target, value in channel_profiles[channel].get(donor, {}).items():
                rows.append(source_index)
                cols.append(base + word_id[target])
                values.append(value)
    rows = np.asarray(rows, dtype=np.int32)
    cols = np.asarray(cols, dtype=np.int32)
    values = np.asarray(values, dtype=np.int64)
    column_counts = np.bincount(cols, minlength=len(CHANNELS) * size)
    keep = column_counts[cols] <= 3_000
    return coo_matrix(
        (values[keep], (rows[keep], cols[keep])),
        shape=(size, len(CHANNELS) * size), dtype=np.int64,
    ).tocsr()


def output_matrix(output_profiles, word_id):
    rows = []
    cols = []
    values = []
    for source, profile in output_profiles.items():
        for target, value in profile.items():
            rows.append(word_id[source])
            cols.append(word_id[target])
            values.append(value)
    return coo_matrix(
        (np.asarray(values, dtype=np.int64),
         (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(len(word_id), len(word_id)), dtype=np.int64,
    ).tocsr()


def evaluate_matrix(state, output, records, word_id, batch_size=96):
    all_scores = []
    outcomes = []
    transpose = state.transpose().tocsr()
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        source_ids = np.asarray([word_id[item[1]] for item in batch], dtype=np.int32)
        candidate_union = sorted({word_id[word] for item in batch for word in item[3]})
        union_pos = {index: position for position, index in enumerate(candidate_union)}
        similarity = state[source_ids] @ transpose
        self_values = np.asarray(
            similarity[np.arange(len(batch)), source_ids]
        ).reshape(-1)
        if np.any(self_values):
            similarity = similarity - csr_matrix(
                (self_values,
                 (np.arange(len(batch), dtype=np.int32), source_ids)),
                shape=similarity.shape,
            )
        values = (similarity @ output[:, candidate_union]).toarray()
        for row, (_sentence_hash, _source, target, candidates) in enumerate(batch):
            scores = [
                int(values[row, union_pos[word_id[word]]]) for word in candidates
            ]
            all_scores.append(scores)
            maximum = max(scores)
            leaders = [index for index, value in enumerate(scores) if value == maximum]
            prediction = candidates[leaders[0]] if maximum > 0 and len(leaders) == 1 else None
            outcomes.append(int(prediction == target))
    return outcomes, all_scores


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    base_graph = g271.build_graph(train_rows, word_id)
    tests = g271.test_queries(test_rows, base_graph, nearby, word_id, 266_001)
    channel_profiles = build_channel_profiles(train_rows, word_id)
    output_profiles = channel_profiles[OUTPUT_CHANNEL]

    # 독립 구현의 오른쪽1 표가 기존 그래프와 정확히 같은지 먼저 확인한다.
    if output_profiles != base_graph["profiles"]:
        raise AssertionError("오른쪽1 Q8 표 불일치")
    output_inverse = base_graph["inverse"]
    profile_words = list(output_profiles)
    control_permutations = {}
    fixed_points = {}
    for seed in CONTROL_SEEDS:
        indices, fixed = b253.frequency_matched_permutation(
            profile_words, frequency, seed
        )
        permutation = {
            word: profile_words[int(indices[index])]
            for index, word in enumerate(profile_words)
        }
        control_permutations[str(seed)] = permutation
        fixed_points[str(seed)] = fixed

    rng = random.Random(REBUILD_SEED)
    records = []
    skipped = leaks = 0

    for sentence_hash, source, target, _old_candidates in tests:
        pool = [
            word for word in nearby(target)
            if word != target and (source, word) not in base_graph["seen_pairs"]
        ]
        if len(pool) < c06.후보수 - 1:
            skipped += 1
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        leaks += sum((source, word) in base_graph["seen_pairs"] for word in candidates)
        records.append((sentence_hash, source, target, candidates))

    if leaks:
        raise AssertionError(("후보 직접쌍 누출", leaks))
    output = output_matrix(output_profiles, word_id)
    base_state = state_matrix(
        channel_profiles, output_profiles, word_id, output_only=True
    )
    main_state = state_matrix(channel_profiles, output_profiles, word_id)
    base_outcomes, base_scores = evaluate_matrix(base_state, output, records, word_id)
    main_outcomes, main_scores = evaluate_matrix(main_state, output, records, word_id)
    outcomes = {
        "오른쪽1무손실": base_outcomes,
        "다중관계무손실": main_outcomes,
    }
    controls = {}
    for seed in CONTROL_SEEDS:
        state = state_matrix(
            channel_profiles, output_profiles, word_id,
            extra_permutation=control_permutations[str(seed)],
        )
        controls[str(seed)], _unused = evaluate_matrix(state, output, records, word_id)
    order_changes = sum(
        tuple(sorted(range(len(record[3])), key=lambda i: (-main[i], record[3][i])))
        != tuple(sorted(range(len(record[3])), key=lambda i: (-base[i], record[3][i])))
        for record, base, main in zip(records, base_scores, main_scores)
    )
    groups = [record[0] for record in records]
    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {seed: accuracy(values) for seed, values in controls.items()}
    strongest_control = max(control_accuracy, key=control_accuracy.get)
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "다중관계무손실", "오른쪽1무손실", 281_700
    )
    control_name = f"추가차선뒤섞기_{strongest_control}"
    boot_control = g244.sentence_bootstrap(
        {"다중관계무손실": outcomes["다중관계무손실"],
         control_name: controls[strongest_control]},
        groups, "다중관계무손실", control_name, 281_701,
    )
    gain_base = accuracies["다중관계무손실"] - accuracies["오른쪽1무손실"]
    gain_control = accuracies["다중관계무손실"] - control_accuracy[strongest_control]
    gates = {
        "G1_base_exact_and_clean": (
            abs(accuracies["오른쪽1무손실"] - 53.20388349514563) < 1e-12
            and leaks == 0 and len(groups) >= 1_500
        ),
        "G2_gain_over_base_ge_1pp": gain_base >= 1.0,
        "G3_base_bootstrap_low_gt_zero": boot_base["ci95"][0] > 0,
        "G4_gain_over_control_ge_1pp": gain_control >= 1.0,
        "G5_control_bootstrap_low_gt_zero": boot_control["ci95"][0] > 0,
        "G6_order_change_rate_ge_20pct": order_changes / len(groups) >= 0.20,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_EXTERNAL8_V1",
        "verdict": (
            "GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_DEVELOPMENT_PASS"
            if passed else "GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_DEVELOPMENT_FAIL"
        ),
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "queries": len(groups),
        "candidate_pool_skipped": skipped,
        "candidate_pair_leaks": leaks,
        "accuracy_percent": accuracies,
        "control_accuracy_percent": control_accuracy,
        "strongest_control": strongest_control,
        "delta_percent_points": {
            "main_vs_base": gain_base,
            "main_vs_strongest_control": gain_control,
        },
        "bootstrap_vs_base": boot_base,
        "bootstrap_vs_control": boot_control,
        "order_change_rate": order_changes / len(groups),
        "shuffle_fixed_points": fixed_points,
        "gates": gates,
        "claim_boundary": [
            "외부8 전 후보 직접미본 개발판의 무손실 다중관계 공통윤곽",
            "외부10 독립 재현 전 승격 아님",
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
        "accuracy_percent": result["accuracy_percent"],
        "control_accuracy_percent": result["control_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "order_change_rate": result["order_change_rate"],
        "gates": result["gates"],
    }, ensure_ascii=False))
