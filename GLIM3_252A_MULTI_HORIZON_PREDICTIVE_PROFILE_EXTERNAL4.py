#!/usr/bin/env python3
"""GLIM3 252A: 방향·거리별 앞뒤 두 칸의 정수 공기초과를 낱말 상태로 학습한다."""

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import io
import json
import random
from pathlib import Path
import zipfile

import numpy as np

import GLIM3_클로드_06_UNIFIED as c06
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio, q8_selftest


CODE_VERSION = "GLIM3_252A_MULTI_HORIZON_PREDICTIVE_PROFILE_EXTERNAL4_V1"
ARCHIVE = Path(r"D:\COPURS_말뭉치\NIKL_Online_Posting_Materials_Corpus_2025_v1.0.zip")
OFFSET = 1_200_000
SMOKE = Path("glim3_252a_multi_horizon_external4_smoke.json")
RESULTS = Path("glim3_252a_multi_horizon_external4_400000_results.json")
QUERY_SEED = 252_001
SHUFFLE_SEEDS = (252_501, 252_502, 252_503)
CHANNELS = (("왼쪽2", -2), ("왼쪽1", -1), ("오른쪽1", 1), ("오른쪽2", 2))
OUTPUT_CHANNEL = "오른쪽1"
UINT32_MAX = (1 << 32) - 1


def read_external_range(limit: int):
    train = []
    test = []
    prior = set()
    seen = set()
    cursor = valid = duplicates = prior_duplicates = documents = 0
    with zipfile.ZipFile(ARCHIVE) as archive:
        entries = sorted(
            (entry for entry in archive.infolist() if entry.filename.lower().endswith(".json")),
            key=lambda entry: entry.filename,
        )
        stop = False
        for entry in entries:
            with archive.open(entry) as raw, io.TextIOWrapper(raw, encoding="utf-8", errors="ignore") as text:
                payload = json.load(text)
            for document in payload.get("document", []):
                documents += 1
                for paragraph in document.get("paragraph", []):
                    normalized = " ".join(str(paragraph.get("form", "")).split())
                    words = normalized.split()
                    if len(normalized) < 10 or len(words) < 2:
                        continue
                    digest = hashlib.sha256(normalized.encode("utf-8")).digest()
                    if cursor < OFFSET:
                        prior.add(digest)
                        cursor += 1
                        continue
                    if valid >= limit:
                        stop = True
                        break
                    valid += 1
                    if digest in prior:
                        prior_duplicates += 1
                        continue
                    if digest in seen:
                        duplicates += 1
                        continue
                    seen.add(digest)
                    row = (digest.hex(), words)
                    (test if int.from_bytes(digest[:8], "big") % 5 == 0 else train).append(row)
                if stop:
                    break
            if stop:
                break
    return train, test, {
        "offset": OFFSET,
        "valid": valid,
        "unique": len(seen),
        "duplicates_removed": duplicates,
        "excluded_prior_exact": prior_duplicates,
        "documents_scanned": documents,
        "train": len(train),
        "test": len(test),
        "exact_train_test_overlap": 0,
        "exact_prior_overlap": 0,
    }


def take_nearest(distance, valid_indices, count: int):
    count = min(count, len(valid_indices))
    if count == 0:
        return []
    local = distance[valid_indices]
    chosen = np.argpartition(local, count - 1)[:count]
    chosen = chosen[np.argsort(local[chosen], kind="stable")]
    return valid_indices[chosen].tolist()


def frequency_matched_permutation(words, frequency, seed: int):
    bins = collections.defaultdict(list)
    for word in words:
        bins[frequency[word].bit_length()].append(word)
    rng = random.Random(seed)
    mapping = {}
    fixed = 0
    for members in bins.values():
        rng.shuffle(members)
        if len(members) == 1:
            mapping[members[0]] = members[0]
            fixed += 1
        else:
            for index, word in enumerate(members):
                mapping[word] = members[(index + 1) % len(members)]
    return mapping, fixed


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

    counts = {name: collections.defaultdict(collections.Counter) for name, _offset in CHANNELS}
    incoming = {name: collections.Counter() for name, _offset in CHANNELS}
    row_sum = {name: collections.Counter() for name, _offset in CHANNELS}
    totals = collections.Counter()
    saturation = 0
    for sentence in train_sentences:
        length = len(sentence)
        for index, source in enumerate(sentence):
            if source not in word_id:
                continue
            for channel, offset in CHANNELS:
                target_index = index + offset
                if target_index < 0 or target_index >= length:
                    continue
                target = sentence[target_index]
                if target not in word_id:
                    continue
                before = counts[channel][source][target]
                counts[channel][source][target] = min(UINT32_MAX, before + 1)
                saturation += int(before == UINT32_MAX)
                row_sum[channel][source] = min(UINT32_MAX, row_sum[channel][source] + 1)
                incoming[channel][target] = min(UINT32_MAX, incoming[channel][target] + 1)
                totals[channel] = min(UINT32_MAX, totals[channel] + 1)

    channel_profiles = {name: {} for name, _offset in CHANNELS}
    for channel, _offset in CHANNELS:
        for source, targets in counts[channel].items():
            profile = {}
            for target, count in targets.items():
                numerator = count * totals[channel]
                denominator = row_sum[channel][source] * incoming[channel][target]
                if numerator > denominator:
                    profile[target] = q8_log2_ratio(numerator, denominator)
            if profile:
                channel_profiles[channel][source] = profile

    output_profiles = channel_profiles[OUTPUT_CHANNEL]
    multi_profiles = {}
    for source in vocabulary:
        profile = {}
        for channel, _offset in CHANNELS:
            for target, value in channel_profiles[channel].get(source, {}).items():
                profile[(channel, target)] = value
        if profile:
            multi_profiles[source] = profile

    r1_profiles = {
        source: {(OUTPUT_CHANNEL, target): value for target, value in profile.items()}
        for source, profile in output_profiles.items()
    }

    profile_words = [word for word in vocabulary if word in r1_profiles]
    permutations = {}
    fixed_points = {}
    deranged_profiles = {}
    for seed in SHUFFLE_SEEDS:
        permutation, fixed = frequency_matched_permutation(profile_words.copy(), frequency, seed)
        permutations[seed] = permutation
        fixed_points[seed] = fixed
        arm_profiles = {}
        for source in profile_words:
            profile = dict(r1_profiles[source])
            donor = permutation[source]
            for key, value in multi_profiles.get(donor, {}).items():
                if key[0] != OUTPUT_CHANNEL:
                    profile[key] = value
            arm_profiles[source] = profile
        deranged_profiles[seed] = arm_profiles

    def make_inverse(mapping):
        table = collections.defaultdict(list)
        for source, profile in mapping.items():
            for key in profile:
                table[key].append(source)
        return table

    multi_inverse = make_inverse(multi_profiles)
    r1_inverse = make_inverse(r1_profiles)
    deranged_inverse = {seed: make_inverse(mapping) for seed, mapping in deranged_profiles.items()}

    def nearest_from_profile(source, mapping, inverse, count):
        scores = collections.Counter()
        for key, query_value in mapping.get(source, {}).items():
            column = inverse[key]
            if len(column) > 3000:
                continue
            for neighbor in column:
                # 다음낱말 점수를 빌릴 수 있는 오른쪽1 윤곽 보유자만 이웃 후보다.
                if neighbor != source and neighbor in output_profiles:
                    scores[neighbor] += query_value * mapping[neighbor][key]
        return tuple(word for word, _value in scores.most_common(count))

    @functools.lru_cache(maxsize=None)
    def main_neighbors(source):
        return nearest_from_profile(source, multi_profiles, multi_inverse, c06.이웃수)

    @functools.lru_cache(maxsize=None)
    def r1_neighbors(source):
        return nearest_from_profile(source, r1_profiles, r1_inverse, c06.이웃수)

    deranged_neighbor_functions = {}
    for seed in SHUFFLE_SEEDS:
        mapping = deranged_profiles[seed]
        inverse = deranged_inverse[seed]

        @functools.lru_cache(maxsize=None)
        def function(source, mapping=mapping, inverse=inverse):
            return nearest_from_profile(source, mapping, inverse, c06.이웃수)

        deranged_neighbor_functions[seed] = function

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
        return tuple(vocabulary[index] for index in take_nearest(distance, valid_output_indices, c06.이웃수))

    def loan(neighbors, candidates):
        scores = collections.Counter()
        for neighbor in neighbors:
            for target, value in output_profiles[neighbor].items():
                scores[target] += value
        return {candidate: scores[candidate] for candidate in candidates}

    frequency_order = sorted(vocabulary, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}

    def nearby(target):
        index = rank[target]
        return [word for word in frequency_order[max(0, index - c06.창):index + c06.창 + 1] if word != target]

    seen_pairs = {(source, target) for source, targets in counts[OUTPUT_CHANNEL].items() for target in targets}
    queries = []
    for sentence_hash, sentence in test_rows:
        for source, target in zip(sentence, sentence[1:]):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in r1_profiles
            if registered and (source, target) in seen_pairs:
                continue
            queries.append((sentence_hash, source, target, registered))
    rng.shuffle(queries)
    # 무점수 시험은 작동성만 보므로 300개면 사전 관문(100+)에 충분하다.
    queries = queries[:(300 if limit == 60_000 else 3000)]

    shuffle_arms = [f"추가시야뒤섞기_{seed}" for seed in SHUFFLE_SEEDS]
    model_arms = ["다중시야", "오른쪽1단독", *shuffle_arms]
    arms = [*model_arms, "글림없음", "진입차수", "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    partitions = []
    registered_order_changes = 0
    for sentence_hash, source, target, registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        groups.append(sentence_hash)
        partitions.append("등록" if registered else "미등록")
        if registered:
            scores = {
                "다중시야": loan(main_neighbors(source), candidates),
                "오른쪽1단독": loan(r1_neighbors(source), candidates),
            }
            for seed, arm in zip(SHUFFLE_SEEDS, shuffle_arms):
                scores[arm] = loan(deranged_neighbor_functions[seed](source), candidates)
            main_order = tuple(sorted(candidates, key=lambda word: (-scores["다중시야"][word], word)))
            baseline_order = tuple(sorted(candidates, key=lambda word: (-scores["오른쪽1단독"][word], word)))
            registered_order_changes += int(main_order != baseline_order)
        else:
            common = loan(global_block_neighbors(source), candidates)
            scores = {arm: common for arm in model_arms}
        scores["글림없음"] = scores["오른쪽1단독"] if registered else {candidate: 0 for candidate in candidates}
        scores["진입차수"] = {candidate: incoming[OUTPUT_CHANNEL][candidate] for candidate in candidates}
        scores["빈도"] = {candidate: frequency[candidate] for candidate in candidates}
        for arm in arms:
            values = scores[arm]
            maximum = max(values.values())
            leaders = [candidate for candidate, value in values.items() if value == maximum]
            outcomes[arm].append(int(maximum > 0 and len(leaders) == 1 and leaders[0] == target))

    count = len(groups)
    registered_indices = [index for index, value in enumerate(partitions) if value == "등록"]
    unregistered_indices = [index for index, value in enumerate(partitions) if value == "미등록"]
    registered_count = len(registered_indices)
    q8_error = q8_selftest()
    audit = {
        "code_version": CODE_VERSION,
        "source": str(ARCHIVE),
        "limit": limit,
        "split_audit": split_audit,
        "vocabulary": size,
        "queries": count,
        "registered": registered_count,
        "unregistered": len(unregistered_indices),
        "channel_profile_sources": {name: len(channel_profiles[name]) for name, _offset in CHANNELS},
        "multi_profile_sources": len(multi_profiles),
        "multi_profile_entries": sum(len(profile) for profile in multi_profiles.values()),
        "registered_order_change_rate": registered_order_changes / registered_count if registered_count else 0.0,
        "shuffle_fixed_points": fixed_points,
        "q8_worst_error": q8_error,
        "saturation": saturation,
    }
    smoke = limit == 60_000
    if smoke:
        gates = {
            "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
            "G2_sample": count >= 100 and registered_count >= 40 and len(unregistered_indices) >= 40,
            "G3_direct_activation": audit["registered_order_change_rate"] >= 0.20,
            "G4_shuffle": max(fixed_points.values()) / max(1, len(profile_words)) <= 0.01,
            "G5_execution": saturation == 0 and q8_error <= 1 / 128,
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
    strongest_shuffle = max(shuffle_arms, key=lambda arm: subset[arm]["등록"])
    comparisons = ("오른쪽1단독", strongest_shuffle)
    bootstrap_registered = {
        control: g244.sentence_bootstrap(registered_outcomes, registered_groups, "다중시야", control, 252_700 + index)
        for index, control in enumerate(comparisons)
    }
    overall_delta = accuracy["다중시야"] - accuracy["오른쪽1단독"]
    registered_delta = subset["다중시야"]["등록"] - subset["오른쪽1단독"]["등록"]
    shuffle_delta = subset["다중시야"]["등록"] - subset[strongest_shuffle]["등록"]
    oov_exact = all(
        outcomes[arm][index] == outcomes["다중시야"][index]
        for arm in model_arms
        for index in unregistered_indices
    )
    gates = {
        "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
        "G2_sample": count >= 3000 and registered_count >= 1200 and len(unregistered_indices) >= 1000,
        "G3_activation": audit["registered_order_change_rate"] >= 0.20,
        "G4_absolute": accuracy["다중시야"] >= 35.0 and subset["다중시야"]["등록"] >= 48.0 and subset["다중시야"]["미등록"] >= 20.0,
        "G5_r1_improvement": overall_delta >= 1.0 and registered_delta >= 2.0 and bootstrap_registered["오른쪽1단독"]["ci95"][0] > 0,
        "G6_added_context": shuffle_delta >= 2.0 and bootstrap_registered[strongest_shuffle]["ci95"][0] > 0,
        "G7_oov_exact": oov_exact,
        "G8_execution": max(fixed_points.values()) / max(1, len(profile_words)) <= 0.01 and saturation == 0 and q8_error <= 1 / 128,
    }
    return {
        **audit,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "delta_percent_points": {
            "overall_vs_r1": overall_delta,
            "registered_vs_r1": registered_delta,
            "registered_vs_strongest_shuffle": shuffle_delta,
        },
        "strongest_shuffle": strongest_shuffle,
        "bootstrap_registered": bootstrap_registered,
        "oov_exact": oov_exact,
        "gates": gates,
        "verdict": "GLIM3_252A_MULTI_HORIZON_PREDICTIVE_PROFILE_PASS" if all(gates.values()) else "FAIL",
        "claim_boundary": "외부 게시 새 SHA 겹에서 방향·거리 분리 Q8 낱말상태가 미본 다음낱말 선택을 개선하는지",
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
