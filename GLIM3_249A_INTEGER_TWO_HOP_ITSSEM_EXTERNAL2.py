#!/usr/bin/env python3
"""GLIM3 249A: 새 외부 게시 구간에서 Q8 정수 두 홉 잇셈을 시험한다."""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
from pathlib import Path
import random
import zipfile

import numpy as np

import GLIM3_클로드_06_UNIFIED as c06
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


CODE_VERSION = "GLIM3_249A_INTEGER_TWO_HOP_ITSSEM_EXTERNAL2_V1"
ARCHIVE = Path(r"D:\COPURS_말뭉치\NIKL_Online_Posting_Materials_Corpus_2025_v1.0.zip")
OFFSET = 400_000
SMOKE = Path("glim3_249a_integer_two_hop_itssem_external2_smoke.json")
RESULTS = Path("glim3_249a_integer_two_hop_itssem_external2_400000_results.json")
QUERY_SEED = 249_001
SHUFFLE_SEEDS = (249_501, 249_502, 249_503)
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


def middle_permutation(vocabulary, frequency, seed: int):
    bins = collections.defaultdict(list)
    for word in vocabulary:
        bins[frequency[word].bit_length()].append(word)
    mapping = {}
    rng = random.Random(seed)
    fixed = 0
    for words in bins.values():
        rng.shuffle(words)
        if len(words) == 1:
            mapping[words[0]] = words[0]
            fixed += 1
        else:
            for index, word in enumerate(words):
                mapping[word] = words[(index + 1) % len(words)]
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

    pairs = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    row_sum = collections.Counter()
    total = saturation = 0
    for sentence in train_sentences:
        for source, target in zip(sentence, sentence[1:]):
            if source not in word_id or target not in word_id:
                continue
            before = pairs[source][target]
            pairs[source][target] = min(UINT32_MAX, before + 1)
            saturation += int(before == UINT32_MAX)
            row_sum[source] = min(UINT32_MAX, row_sum[source] + 1)
            incoming[target] = min(UINT32_MAX, incoming[target] + 1)
            total = min(UINT32_MAX, total + 1)

    integer_profiles = {}
    binary_profiles = {}
    raw_profiles = {}
    for source, targets in pairs.items():
        integer_profile = {}
        binary_profile = {}
        raw_profile = dict(targets)
        for target, count in targets.items():
            numerator = count * total
            denominator = row_sum[source] * incoming[target]
            if numerator > denominator:
                integer_profile[target] = q8_log2_ratio(numerator, denominator)
                binary_profile[target] = 1
        if integer_profile:
            integer_profiles[source] = integer_profile
            binary_profiles[source] = binary_profile
        if raw_profile:
            raw_profiles[source] = raw_profile

    inverse = collections.defaultdict(list)
    for source, profile in integer_profiles.items():
        for target in profile:
            inverse[target].append(source)
    profile_mask = np.array([word in integer_profiles for word in vocabulary], dtype=bool)
    valid_profile_indices = np.flatnonzero(profile_mask)
    glim_matrix = np.zeros((size, c06.비트폭), dtype=np.uint8)
    for word, index in word_id.items():
        glim_matrix[index] = c06.글몸펴기(word)
    block_matrix = glim_matrix.reshape(size, 3, 58)
    frequency_ranks = np.arange(size, dtype=np.int64)
    rank_base = size + 1

    permutations = {}
    fixed_points = {}
    for seed in SHUFFLE_SEEDS:
        permutations[seed], fixed_points[seed] = middle_permutation(vocabulary.copy(), frequency, seed)

    def profile_neighbors(source, count):
        scores = collections.Counter()
        for target, value in integer_profiles.get(source, {}).items():
            column = inverse[target]
            if len(column) > 3000:
                continue
            for neighbor in column:
                if neighbor != source:
                    scores[neighbor] += value * integer_profiles[neighbor][target]
        return [word for word, _ in scores.most_common(count)]

    def global_block_neighbors(source, count):
        query = c06.글몸펴기(source).reshape(3, 58)
        block_distance = (~np.all(block_matrix == query, axis=2)).sum(axis=1).astype(np.int64)
        distance = block_distance * rank_base + frequency_ranks
        return [vocabulary[index] for index in take_nearest(distance, valid_profile_indices, count)]

    def loan(neighbors, candidates):
        scores = collections.Counter()
        for neighbor in neighbors:
            for target, value in integer_profiles[neighbor].items():
                scores[target] += value
        return {candidate: scores[candidate] for candidate in candidates}

    def two_hop(source, candidates, mapping, permutation=None):
        scores = {candidate: 0 for candidate in candidates}
        for middle, first_value in mapping.get(source, {}).items():
            second_middle = permutation.get(middle, middle) if permutation else middle
            second = mapping.get(second_middle, {})
            for candidate in candidates:
                second_value = second.get(candidate, 0)
                if second_value:
                    scores[candidate] += first_value * second_value
        return scores

    frequency_order = sorted(vocabulary, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}

    def nearby(target):
        index = rank[target]
        return [word for word in frequency_order[max(0, index - c06.창):index + c06.창 + 1] if word != target]

    seen_pairs = {(source, target) for source, targets in pairs.items() for target in targets}
    queries = []
    for sentence_hash, sentence in test_rows:
        for source, target in zip(sentence, sentence[1:]):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in integer_profiles
            if registered and (source, target) in seen_pairs:
                continue
            queries.append((sentence_hash, source, target, registered))
    rng.shuffle(queries)
    queries = queries[:3000]

    shuffle_arms = [f"중간뒤섞기_{seed}" for seed in SHUFFLE_SEEDS]
    model_arms = ["정수두홉", "윤곽이웃", "이진두홉", "생횟수두홉"] + shuffle_arms
    arms = model_arms + ["글림없음", "진입차수", "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    partitions = []
    registered_order_changes = registered_nonconstant = 0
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
                "정수두홉": two_hop(source, candidates, integer_profiles),
                "윤곽이웃": loan(profile_neighbors(source, c06.이웃수), candidates),
                "이진두홉": two_hop(source, candidates, binary_profiles),
                "생횟수두홉": two_hop(source, candidates, raw_profiles),
            }
            for seed, arm in zip(SHUFFLE_SEEDS, shuffle_arms):
                scores[arm] = two_hop(source, candidates, integer_profiles, permutations[seed])
            main_order = tuple(sorted(candidates, key=lambda word: (-scores["정수두홉"][word], word)))
            baseline_order = tuple(sorted(candidates, key=lambda word: (-scores["윤곽이웃"][word], word)))
            registered_order_changes += int(main_order != baseline_order)
            registered_nonconstant += int(len(set(scores["정수두홉"].values())) > 1)
        else:
            common = loan(global_block_neighbors(source, c06.이웃수), candidates)
            scores = {arm: common for arm in model_arms}
        scores["글림없음"] = scores["윤곽이웃"] if registered else {candidate: 0 for candidate in candidates}
        scores["진입차수"] = {candidate: incoming[candidate] for candidate in candidates}
        scores["빈도"] = {candidate: frequency[candidate] for candidate in candidates}
        for arm in arms:
            values = scores[arm]
            maximum = max(values.values())
            leaders = [candidate for candidate, value in values.items() if value == maximum]
            outcomes[arm].append(int(maximum > 0 and len(leaders) == 1 and leaders[0] == target))

    count = len(groups)
    registered_indices = [index for index, value in enumerate(partitions) if value == "등록"]
    oov_indices = [index for index, value in enumerate(partitions) if value == "미등록"]
    registered_count = len(registered_indices)
    audit = {
        "code_version": CODE_VERSION,
        "source": str(ARCHIVE),
        "limit": limit,
        "split_audit": split_audit,
        "vocabulary": size,
        "queries": count,
        "registered": registered_count,
        "unregistered": len(oov_indices),
        "registered_order_change_rate": registered_order_changes / registered_count if registered_count else 0.0,
        "registered_nonconstant_rate": registered_nonconstant / registered_count if registered_count else 0.0,
        "shuffle_fixed_points": fixed_points,
        "saturation": saturation,
    }
    smoke = limit == 60_000
    if smoke:
        gates = {
            "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
            "G2_sample": count >= 100 and registered_count >= 40 and len(oov_indices) >= 40,
            "G3_direct_activation": audit["registered_order_change_rate"] >= 0.20 and audit["registered_nonconstant_rate"] >= 0.20,
            "G4_shuffle": max(fixed_points.values()) / size <= 0.01,
            "G5_saturation": saturation == 0,
        }
        return {**audit, "gates": gates, "verdict": "SMOKE_PASS" if all(gates.values()) else "SMOKE_FAIL", "scores_sealed": True}

    accuracy = {arm: 100 * sum(values) / count for arm, values in outcomes.items()}
    subset = {}
    partition_indices = {"등록": registered_indices, "미등록": oov_indices}
    for arm in arms:
        subset[arm] = {
            partition: 100 * sum(outcomes[arm][index] for index in indices) / len(indices)
            for partition, indices in partition_indices.items()
        }
    registered_outcomes = {arm: [values[index] for index in registered_indices] for arm, values in outcomes.items()}
    registered_groups = [groups[index] for index in registered_indices]
    strongest_simple = max(("이진두홉", "생횟수두홉"), key=lambda arm: subset[arm]["등록"])
    strongest_shuffle = max(shuffle_arms, key=lambda arm: subset[arm]["등록"])
    comparisons = ("윤곽이웃", strongest_simple, strongest_shuffle)
    bootstrap = {
        control: g244.sentence_bootstrap(registered_outcomes, registered_groups, "정수두홉", control, 249_700 + index)
        for index, control in enumerate(comparisons)
    }
    gates = {
        "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
        "G2_sample": count >= 3000 and registered_count >= 1200 and len(oov_indices) >= 1000,
        "G3_activation": audit["registered_order_change_rate"] >= 0.20 and audit["registered_nonconstant_rate"] >= 0.20,
        "G4_absolute": accuracy["정수두홉"] >= 35.0 and subset["정수두홉"]["등록"] >= 45.0 and subset["정수두홉"]["미등록"] >= 20.0,
        "G5_baseline": accuracy["정수두홉"] - accuracy["윤곽이웃"] >= 1.0 and subset["정수두홉"]["등록"] - subset["윤곽이웃"]["등록"] >= 1.5 and bootstrap["윤곽이웃"]["ci95"][0] > 0,
        "G6_excess": subset["정수두홉"]["등록"] - subset[strongest_simple]["등록"] >= 2.0,
        "G7_shuffle": subset["정수두홉"]["등록"] - subset[strongest_shuffle]["등록"] >= 5.0 and bootstrap[strongest_shuffle]["ci95"][0] > 0,
        "G8_no_glim": accuracy["정수두홉"] - accuracy["글림없음"] >= 8.0,
        "G9_execution": max(fixed_points.values()) / size <= 0.01 and saturation == 0,
    }
    return {
        **audit,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "strongest_simple": strongest_simple,
        "strongest_shuffle": strongest_shuffle,
        "bootstrap_registered": bootstrap,
        "gates": gates,
        "verdict": "GLIM3_249A_INTEGER_TWO_HOP_ITSSEM_EXTERNAL2_PASS" if all(gates.values()) else "FAIL",
        "claim_boundary": "외부 온라인 게시의 새 문단겹에서 Q8 정수 공기초과 무압축 두 홉 잇셈",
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
            "registered_nonconstant_rate": payload["registered_nonconstant_rate"],
            "scores_sealed": payload["scores_sealed"],
            "gates": payload["gates"],
        }, ensure_ascii=False))
    else:
        print(json.dumps({
            "verdict": payload["verdict"],
            "accuracy_percent": payload["accuracy_percent"],
            "subset_accuracy_percent": payload["subset_accuracy_percent"],
            "gates": payload["gates"],
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
