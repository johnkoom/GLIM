#!/usr/bin/env python3
"""GLIM3 245A: 글몸 음절칸 등치 미본다리를 중복제거 SHA 분할에서 재현한다."""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import math
from pathlib import Path
import random

import numpy as np

import GLIM3_클로드_06_UNIFIED as c06
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244


CODE_VERSION = "GLIM3_245A_BLOCK_EQUALITY_HASH_REPLICATION_V1"
SMOKE = Path("glim3_245a_block_equality_hash_replication_smoke.json")
RESULTS = Path("glim3_245a_block_equality_hash_replication_400000_results.json")
RANDOM_SEEDS = tuple(245_500 + i for i in range(8))
QUERY_SEED = 245_001


def read_split(limit: int):
    train = []
    test = []
    seen = set()
    duplicates = valid = 0
    with io.open(c06.본문경로, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if len(line) < 10:
                continue
            if valid >= limit:
                break
            valid += 1
            words = line.split()
            canonical = " ".join(words).encode("utf-8")
            digest = hashlib.sha256(canonical).digest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            (test if int.from_bytes(digest[:8], "big") % 5 == 0 else train).append((digest.hex(), words))
    return train, test, {"valid": valid, "unique": len(seen), "duplicates_removed": duplicates, "train": len(train), "test": len(test), "exact_overlap": 0}


def run(limit: int):
    rng = random.Random(QUERY_SEED)
    train_rows, test_rows, split_audit = read_split(limit)
    train_sentences = [words for _digest, words in train_rows]

    frequency = collections.Counter()
    for sentence in train_sentences:
        frequency.update(sentence)
    vocabulary = [word for word, _ in frequency.most_common(c06.어휘상한) if c06.글몸펴기(word) is not None]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    size = len(vocabulary)

    connections = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    total = 0
    for sentence in train_sentences:
        for source, target in zip(sentence, sentence[1:]):
            if source in word_id and target in word_id:
                connections[source][target] += 1
                incoming[target] += 1
                total += 1
    row_sum = {source: sum(targets.values()) for source, targets in connections.items()}
    profiles = {}
    for source, targets in connections.items():
        profile = {}
        for target, count in targets.items():
            value = math.log2(count * total / (row_sum[source] * incoming[target]))
            if value > 0:
                profile[target] = value
        if profile:
            profiles[source] = profile
    profile_mask = np.array([word in profiles for word in vocabulary], dtype=bool)
    profile_words = [word for word in vocabulary if word in profiles]
    inverse = collections.defaultdict(list)
    for source, profile in profiles.items():
        for target in profile:
            inverse[target].append(source)

    glim_matrix = np.zeros((size, c06.비트폭), dtype=np.uint8)
    syllable_matrix = np.zeros((size, 3), dtype=np.int32)
    syllable_lengths = np.zeros(size, dtype=np.int8)
    jamo_matrix = np.zeros((size, 9), dtype=np.int16)
    for word, index in word_id.items():
        glim_matrix[index] = c06.글몸펴기(word)
        syllable_matrix[index], syllable_lengths[index] = g244.syllable_signature(word)
        jamo_matrix[index] = g244.jamo_signature(word)
    block_matrix = glim_matrix.reshape(size, 3, 58)
    random_matrices = {seed: np.stack([g244.random_word_bits(word, seed) for word in vocabulary]) for seed in RANDOM_SEEDS}

    prefix_index = collections.defaultdict(list)
    for word in profile_words:
        prefix_index[word[0]].append(word)

    def profile_neighbors(source, count):
        scores = collections.Counter()
        for target, value in profiles.get(source, {}).items():
            column = inverse[target]
            if len(column) > 3000:
                continue
            for neighbor in column:
                if neighbor != source:
                    scores[neighbor] += value * profiles[neighbor][target]
        return [word for word, _ in scores.most_common(count)]

    block_distance_mismatches = 0

    def distance_neighbors(source, kind: str, count: int, seed=None):
        nonlocal block_distance_mismatches
        if kind in ("글몸칸", "문자칸"):
            query_bits = c06.글몸펴기(source).reshape(3, 58)
            block_distance = (~np.all(block_matrix == query_bits, axis=2)).sum(axis=1)
            query_syllables, _length = g244.syllable_signature(source)
            string_distance = (syllable_matrix != query_syllables).sum(axis=1)
            block_distance_mismatches += int(np.count_nonzero(block_distance != string_distance))
            distance = block_distance if kind == "글몸칸" else string_distance
        elif kind == "글몸비트":
            distance = (glim_matrix != c06.글몸펴기(source)).sum(axis=1)
        elif kind == "편집":
            distance = g244.levenshtein3(source, syllable_matrix, syllable_lengths)
        elif kind == "자모":
            distance = (jamo_matrix != g244.jamo_signature(source)).sum(axis=1)
        elif kind == "무작위":
            distance = (random_matrices[seed] != g244.random_word_bits(source, seed)).sum(axis=1)
        else:
            raise ValueError(kind)
        return [vocabulary[index] for index in g244.nearest(distance, profile_mask, count)]

    def prefix_neighbors(source, count):
        return sorted(prefix_index.get(source[0], []), key=lambda word: -frequency[word])[:count]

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

    seen_pairs = {(source, target) for source, targets in connections.items() for target in targets}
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

    fixed_arms = ["글몸음절칸", "문자열음절칸", "글몸개별비트", "편집거리", "자모자리", "접두", "글림없음", "진입차수", "빈도"]
    random_arms = [f"무작위주소_{seed}" for seed in RANDOM_SEEDS]
    arms = fixed_arms + random_arms
    outcomes = {arm: [] for arm in arms}
    partitions = []
    groups = []
    for sentence_hash, source, target, registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        groups.append(sentence_hash)
        partitions.append("등록" if registered else "미등록")
        if registered:
            common = loan(profile_neighbors(source, c06.이웃수), candidates)
            scores = {arm: common for arm in fixed_arms[:7]}
            for arm in random_arms:
                scores[arm] = common
        else:
            scores = {
                "글몸음절칸": loan(distance_neighbors(source, "글몸칸", c06.이웃수), candidates),
                "문자열음절칸": loan(distance_neighbors(source, "문자칸", c06.이웃수), candidates),
                "글몸개별비트": loan(distance_neighbors(source, "글몸비트", c06.이웃수), candidates),
                "편집거리": loan(distance_neighbors(source, "편집", c06.이웃수), candidates),
                "자모자리": loan(distance_neighbors(source, "자모", c06.이웃수), candidates),
                "접두": loan(prefix_neighbors(source, c06.이웃수), candidates),
                "글림없음": {candidate: 0 for candidate in candidates},
            }
            for seed, arm in zip(RANDOM_SEEDS, random_arms):
                scores[arm] = loan(distance_neighbors(source, "무작위", c06.이웃수, seed), candidates)
        scores["진입차수"] = {candidate: incoming[candidate] for candidate in candidates}
        scores["빈도"] = {candidate: frequency[candidate] for candidate in candidates}
        for arm in arms:
            values = scores[arm]
            maximum = max(values.values())
            leaders = [candidate for candidate, value in values.items() if value == maximum]
            outcomes[arm].append(int(maximum > 0 and len(leaders) == 1 and leaders[0] == target))

    count = len(groups)
    accuracy = {arm: 100 * sum(values) / count for arm, values in outcomes.items()}
    subset_accuracy = {}
    for arm in arms:
        subset_accuracy[arm] = {}
        for partition in ("등록", "미등록"):
            indices = [index for index, value in enumerate(partitions) if value == partition]
            subset_accuracy[arm][partition] = 100 * sum(outcomes[arm][index] for index in indices) / len(indices)
    best_random = max(random_arms, key=lambda arm: accuracy[arm])
    comparisons = ["글몸개별비트", "편집거리", "자모자리", "접두", best_random]
    bootstrap = {control: g244.sentence_bootstrap(outcomes, groups, "글몸음절칸", control, 245_700 + index) for index, control in enumerate(comparisons)}
    prediction_mismatches = sum(a != b for a, b in zip(outcomes["글몸음절칸"], outcomes["문자열음절칸"]))
    gates = {
        "G1_split": split_audit["exact_overlap"] == 0,
        "G2_sample": count >= (100 if limit == 60_000 else 3000) and partitions.count("미등록") >= (40 if limit == 60_000 else 1200),
        "G3_native_equivalence": block_distance_mismatches == 0 and prediction_mismatches == 0,
        "G4_absolute": accuracy["글몸음절칸"] >= 32.0 and subset_accuracy["글몸음절칸"]["미등록"] >= 20.0,
        "G5_hamming": accuracy["글몸음절칸"] - accuracy["글몸개별비트"] >= 1.5 and bootstrap["글몸개별비트"]["ci95"][0] > 0,
        "G6_baselines": accuracy["글몸음절칸"] - accuracy["접두"] >= 3.0 and accuracy["글몸음절칸"] - accuracy["글림없음"] >= 8.0,
        "G7_fair_noninferior": accuracy["글몸음절칸"] >= accuracy["편집거리"] - 0.5 and accuracy["글몸음절칸"] >= accuracy["자모자리"] - 0.5,
    }
    smoke = limit == 60_000
    if smoke:
        gates = {"G1_split": gates["G1_split"], "G2_sample": gates["G2_sample"], "G3_native_equivalence": gates["G3_native_equivalence"]}
    return {
        "code_version": CODE_VERSION,
        "limit": limit,
        "split_audit": split_audit,
        "vocabulary": size,
        "queries": count,
        "registered": partitions.count("등록"),
        "unregistered": partitions.count("미등록"),
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset_accuracy,
        "best_random": best_random,
        "bootstrap": bootstrap,
        "block_distance_mismatches": block_distance_mismatches,
        "prediction_mismatches": prediction_mismatches,
        "float_ppmi": True,
        "gates": gates,
        "verdict": "SMOKE_PASS" if smoke and all(gates.values()) else ("GLIM3_245A_BLOCK_EQUALITY_HASH_REPLICATION_PASS" if not smoke and all(gates.values()) else "FAIL"),
        "claim_boundary": "J25 중복제거 문장SHA 분할에서 GLIM 58비트 음절칸 등치 기반 미본 PPMI 윤곽 대여",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentences", type=int, choices=(60_000, 400_000), default=60_000)
    args = parser.parse_args()
    payload = run(args.sentences)
    path = SMOKE if args.sentences == 60_000 else RESULTS
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": payload["verdict"], "queries": payload["queries"], "accuracy_percent": payload["accuracy_percent"], "gates": payload["gates"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
