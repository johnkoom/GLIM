#!/usr/bin/env python3
"""GLIM3 251A: 현재 낱말과 앞 세 낱말의 정수 연결윤곽을 실행 중 합친다."""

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


CODE_VERSION = "GLIM3_251A_DYNAMIC_CONTEXT_PROFILE_EXTERNAL4_V1"
ARCHIVE = Path(r"D:\COPURS_말뭉치\NIKL_Online_Posting_Materials_Corpus_2025_v1.0.zip")
OFFSET = 1_200_000
SMOKE = Path("glim3_251a_dynamic_context_profile_external4_smoke.json")
RESULTS = Path("glim3_251a_dynamic_context_profile_external4_400000_results.json")
QUERY_SEED = 251_001
SHUFFLE_SEEDS = (251_501, 251_502, 251_503)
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

    profiles = {}
    for source, targets in pairs.items():
        profile = {}
        for target, count in targets.items():
            numerator = count * total
            denominator = row_sum[source] * incoming[target]
            if numerator > denominator:
                profile[target] = q8_log2_ratio(numerator, denominator)
        if profile:
            profiles[source] = profile

    inverse = collections.defaultdict(list)
    for source, profile in profiles.items():
        for target in profile:
            inverse[target].append(source)
    profile_mask = np.array([word in profiles for word in vocabulary], dtype=bool)
    valid_profile_indices = np.flatnonzero(profile_mask)
    glim_matrix = np.zeros((size, c06.비트폭), dtype=np.uint8)
    for word, index in word_id.items():
        glim_matrix[index] = c06.글몸펴기(word)
    block_matrix = glim_matrix.reshape(size, 3, 58)
    frequency_ranks = np.arange(size, dtype=np.int64)
    rank_base = size + 1

    profile_words = list(profiles)
    permutations = {}
    fixed_points = {}
    for seed in SHUFFLE_SEEDS:
        permutations[seed], fixed_points[seed] = frequency_matched_permutation(profile_words.copy(), frequency, seed)

    def combine_profiles(words):
        combined = collections.Counter()
        for word in words:
            combined.update(profiles.get(word, {}))
        return combined

    def profile_neighbors_from_query(query_profile, excluded, count):
        scores = collections.Counter()
        for target, query_value in query_profile.items():
            column = inverse[target]
            if len(column) > 3000:
                continue
            for neighbor in column:
                if neighbor != excluded:
                    scores[neighbor] += query_value * profiles[neighbor][target]
        return [word for word, _value in scores.most_common(count)]

    def global_block_neighbors(source, count):
        query = c06.글몸펴기(source).reshape(3, 58)
        block_distance = (~np.all(block_matrix == query, axis=2)).sum(axis=1).astype(np.int64)
        distance = block_distance * rank_base + frequency_ranks
        return [vocabulary[index] for index in take_nearest(distance, valid_profile_indices, count)]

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

    seen_pairs = {(source, target) for source, targets in pairs.items() for target in targets}
    queries = []
    for sentence_hash, sentence in test_rows:
        for index, (source, target) in enumerate(zip(sentence, sentence[1:])):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in profiles
            if registered and (source, target) in seen_pairs:
                continue
            previous = tuple(sentence[max(0, index - 3):index])
            queries.append((sentence_hash, previous, source, target, registered))
    rng.shuffle(queries)
    queries = queries[:3000]

    shuffle_arms = [f"문맥뒤섞기_{seed}" for seed in SHUFFLE_SEEDS]
    model_arms = ["동적문맥윤곽", "정적현재윤곽", "과거전용윤곽"] + shuffle_arms
    arms = model_arms + ["글림없음", "진입차수", "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    partitions = []
    context_available = registered_order_changes = 0
    for sentence_hash, previous, source, target, registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        groups.append(sentence_hash)
        partitions.append("등록" if registered else "미등록")
        if registered:
            valid_previous = [word for word in previous if word in profiles]
            context_available += int(bool(valid_previous))
            static_query = profiles[source]
            dynamic_query = combine_profiles([*valid_previous, source])
            past_query = combine_profiles(valid_previous)
            scores = {
                "동적문맥윤곽": loan(profile_neighbors_from_query(dynamic_query, source, c06.이웃수), candidates),
                "정적현재윤곽": loan(profile_neighbors_from_query(static_query, source, c06.이웃수), candidates),
                "과거전용윤곽": loan(profile_neighbors_from_query(past_query, source, c06.이웃수), candidates) if past_query else {candidate: 0 for candidate in candidates},
            }
            for seed, arm in zip(SHUFFLE_SEEDS, shuffle_arms):
                permutation = permutations[seed]
                deranged_previous = [permutation[word] for word in valid_previous]
                deranged_query = combine_profiles([*deranged_previous, source])
                scores[arm] = loan(profile_neighbors_from_query(deranged_query, source, c06.이웃수), candidates)
            main_order = tuple(sorted(candidates, key=lambda word: (-scores["동적문맥윤곽"][word], word)))
            baseline_order = tuple(sorted(candidates, key=lambda word: (-scores["정적현재윤곽"][word], word)))
            registered_order_changes += int(main_order != baseline_order)
        else:
            common = loan(global_block_neighbors(source, c06.이웃수), candidates)
            scores = {arm: common for arm in model_arms}
        scores["글림없음"] = scores["정적현재윤곽"] if registered else {candidate: 0 for candidate in candidates}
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
        "registered_context_available_rate": context_available / registered_count if registered_count else 0.0,
        "registered_order_change_rate": registered_order_changes / registered_count if registered_count else 0.0,
        "shuffle_fixed_points": fixed_points,
        "saturation": saturation,
    }
    smoke = limit == 60_000
    if smoke:
        gates = {
            "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
            "G2_sample": count >= 100 and registered_count >= 40 and len(oov_indices) >= 40,
            "G3_context": audit["registered_context_available_rate"] >= 0.60,
            "G4_direct_activation": audit["registered_order_change_rate"] >= 0.20,
            "G5_execution": max(fixed_points.values()) / len(profile_words) <= 0.01 and saturation == 0,
        }
        return {**audit, "gates": gates, "verdict": "SMOKE_PASS" if all(gates.values()) else "SMOKE_FAIL", "scores_sealed": True}

    accuracy = {arm: 100 * sum(values) / count for arm, values in outcomes.items()}
    partition_indices = {"등록": registered_indices, "미등록": oov_indices}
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
    comparisons = ("정적현재윤곽", "과거전용윤곽", strongest_shuffle)
    bootstrap = {
        control: g244.sentence_bootstrap(registered_outcomes, registered_groups, "동적문맥윤곽", control, 251_700 + index)
        for index, control in enumerate(comparisons)
    }
    gates = {
        "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
        "G2_sample": count >= 3000 and registered_count >= 1200 and len(oov_indices) >= 1000,
        "G3_activation": audit["registered_context_available_rate"] >= 0.60 and audit["registered_order_change_rate"] >= 0.20,
        "G4_absolute": accuracy["동적문맥윤곽"] >= 35.0 and subset["동적문맥윤곽"]["등록"] >= 45.0 and subset["동적문맥윤곽"]["미등록"] >= 20.0,
        "G5_static": accuracy["동적문맥윤곽"] - accuracy["정적현재윤곽"] >= 1.0 and subset["동적문맥윤곽"]["등록"] - subset["정적현재윤곽"]["등록"] >= 1.5 and bootstrap["정적현재윤곽"]["ci95"][0] > 0,
        "G6_source": subset["동적문맥윤곽"]["등록"] - subset["과거전용윤곽"]["등록"] >= 2.0,
        "G7_context": subset["동적문맥윤곽"]["등록"] - subset[strongest_shuffle]["등록"] >= 2.0 and bootstrap[strongest_shuffle]["ci95"][0] > 0,
        "G8_no_glim": accuracy["동적문맥윤곽"] - accuracy["글림없음"] >= 8.0,
        "G9_execution": max(fixed_points.values()) / len(profile_words) <= 0.01 and saturation == 0,
    }
    return {
        **audit,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "strongest_shuffle": strongest_shuffle,
        "bootstrap_registered": bootstrap,
        "gates": gates,
        "verdict": "GLIM3_251A_DYNAMIC_CONTEXT_PROFILE_EXTERNAL4_PASS" if all(gates.values()) else "FAIL",
        "claim_boundary": "외부 온라인 게시 새 문단겹에서 현재+앞3 낱말의 Q8 연결윤곽 임시 질의합",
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
            "registered_context_available_rate": payload["registered_context_available_rate"],
            "registered_order_change_rate": payload["registered_order_change_rate"],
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
