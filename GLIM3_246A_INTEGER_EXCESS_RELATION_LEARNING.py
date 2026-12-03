#!/usr/bin/env python3
"""GLIM3 246A: 실수 PPMI를 국소 정수카운터와 Q8 공기초과값으로 바꾼다."""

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


CODE_VERSION = "GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING_V1"
SMOKE = Path("glim3_246a_integer_excess_relation_smoke.json")
RESULTS = Path("glim3_246a_integer_excess_relation_400000_results.json")
QUERY_SEED = 246_001
UINT32_MAX = (1 << 32) - 1


def q8_log2_ratio(numerator: int, denominator: int) -> int:
    """numerator/denominator > 1의 log2를 Q8로 순수 정수 근사한다."""
    if numerator <= denominator or denominator <= 0:
        return 0
    value = (numerator << 31) // denominator
    exponent = value.bit_length() - 32
    value >>= exponent
    fraction = 0
    for index in range(8):
        value = (value * value) >> 31
        if value >= (1 << 32):
            value >>= 1
            fraction |= 1 << (7 - index)
    return exponent * 256 + fraction


def q8_selftest():
    worst = 0.0
    for numerator in range(2, 513):
        for denominator in range(1, numerator):
            exact = math.log2(numerator / denominator)
            approximate = q8_log2_ratio(numerator, denominator) / 256
            worst = max(worst, abs(exact - approximate))
    return worst


def read_disjoint(limit: int):
    train = []
    test = []
    seen = set()
    duplicates = excluded_prior = valid = 0
    with io.open(c06.본문경로, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if len(line) < 10:
                continue
            if valid >= limit:
                break
            valid += 1
            words = line.split()
            digest = hashlib.sha256(" ".join(words).encode("utf-8")).digest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            fold = int.from_bytes(digest[:8], "big") % 5
            row = (digest.hex(), words)
            if fold == 1:
                test.append(row)
            elif fold in (2, 3, 4):
                train.append(row)
            else:
                excluded_prior += 1
    return train, test, {"valid": valid, "unique": len(seen), "duplicates_removed": duplicates, "train": len(train), "test": len(test), "excluded_prior_fold0": excluded_prior, "exact_overlap": 0}


def sentence_bootstrap(outcomes, groups, main, control, seed, reps=2000):
    return g244.sentence_bootstrap(outcomes, groups, main, control, seed, reps)


def run(limit: int):
    rng = random.Random(QUERY_SEED)
    train_rows, test_rows, split_audit = read_disjoint(limit)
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

    profiles = {"정수공기초과": {}, "실수PPMI": {}, "이진공기초과": {}, "원시생횟수": {}}
    for source, targets in pairs.items():
        integer_profile = {}
        float_profile = {}
        binary_profile = {}
        raw_profile = {}
        for target, count in targets.items():
            numerator = count * total
            denominator = row_sum[source] * incoming[target]
            raw_profile[target] = count
            if numerator <= denominator:
                continue
            integer_profile[target] = q8_log2_ratio(numerator, denominator)
            float_profile[target] = math.log2(numerator / denominator)
            binary_profile[target] = 1
        if integer_profile:
            profiles["정수공기초과"][source] = integer_profile
            profiles["실수PPMI"][source] = float_profile
            profiles["이진공기초과"][source] = binary_profile
        if raw_profile:
            profiles["원시생횟수"][source] = raw_profile

    profile_mask = {name: np.array([word in mapping for word in vocabulary], dtype=bool) for name, mapping in profiles.items()}
    inverse = {}
    for name, mapping in profiles.items():
        table = collections.defaultdict(list)
        for source, profile in mapping.items():
            for target in profile:
                table[target].append(source)
        inverse[name] = table

    glim_matrix = np.zeros((size, c06.비트폭), dtype=np.uint8)
    for word, index in word_id.items():
        glim_matrix[index] = c06.글몸펴기(word)
    block_matrix = glim_matrix.reshape(size, 3, 58)

    def profile_neighbors(source, name, count):
        scores = collections.Counter()
        mapping = profiles[name]
        for target, value in mapping.get(source, {}).items():
            column = inverse[name][target]
            if len(column) > 3000:
                continue
            for neighbor in column:
                if neighbor != source:
                    scores[neighbor] += value * mapping[neighbor][target]
        return [word for word, _ in scores.most_common(count)]

    def block_neighbors(source, name, count):
        query = c06.글몸펴기(source).reshape(3, 58)
        distance = (~np.all(block_matrix == query, axis=2)).sum(axis=1)
        return [vocabulary[index] for index in g244.nearest(distance, profile_mask[name], count)]

    def loan(neighbors, candidates, name):
        scores = collections.Counter()
        mapping = profiles[name]
        for neighbor in neighbors:
            for target, value in mapping[neighbor].items():
                scores[target] += value
        return {candidate: scores[candidate] for candidate in candidates}

    frequency_order = sorted(vocabulary, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}

    def nearby(target):
        index = rank[target]
        return [word for word in frequency_order[max(0, index - c06.창):index + c06.창 + 1] if word != target]

    seen_pairs = {(source, target) for source, targets in pairs.items() for target in targets}
    queries = []
    main_profiles = profiles["정수공기초과"]
    for sentence_hash, sentence in test_rows:
        for source, target in zip(sentence, sentence[1:]):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in main_profiles
            if registered and (source, target) in seen_pairs:
                continue
            queries.append((sentence_hash, source, target, registered))
    rng.shuffle(queries)
    queries = queries[:3000]

    model_arms = tuple(profiles)
    arms = (*model_arms, "글림없음", "진입차수", "빈도")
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
        scores = {}
        for name in model_arms:
            if registered and source in profiles[name]:
                neighbors = profile_neighbors(source, name, c06.이웃수)
            elif not registered:
                neighbors = block_neighbors(source, name, c06.이웃수)
            else:
                neighbors = []
            scores[name] = loan(neighbors, candidates, name) if neighbors else {candidate: 0 for candidate in candidates}
        scores["글림없음"] = scores["정수공기초과"] if registered else {candidate: 0 for candidate in candidates}
        scores["진입차수"] = {candidate: incoming[candidate] for candidate in candidates}
        scores["빈도"] = {candidate: frequency[candidate] for candidate in candidates}
        for arm in arms:
            values = scores[arm]
            maximum = max(values.values())
            leaders = [candidate for candidate, value in values.items() if value == maximum]
            outcomes[arm].append(int(maximum > 0 and len(leaders) == 1 and leaders[0] == target))

    count = len(groups)
    accuracy = {arm: 100 * sum(values) / count for arm, values in outcomes.items()}
    subset = {}
    for arm in arms:
        subset[arm] = {}
        for partition in ("등록", "미등록"):
            indices = [index for index, value in enumerate(partitions) if value == partition]
            subset[arm][partition] = 100 * sum(outcomes[arm][index] for index in indices) / len(indices)
    controls = ("실수PPMI", "이진공기초과", "원시생횟수")
    bootstrap = {control: sentence_bootstrap(outcomes, groups, "정수공기초과", control, 246_700 + index) for index, control in enumerate(controls)}
    strongest_simple = max(("이진공기초과", "원시생횟수"), key=lambda arm: accuracy[arm])
    worst_error = q8_selftest()
    gates = {
        "G1_split": split_audit["exact_overlap"] == 0 and split_audit["excluded_prior_fold0"] > 0,
        "G2_sample": count >= (100 if limit == 60_000 else 3000) and partitions.count("미등록") >= (40 if limit == 60_000 else 1200),
        "G3_q8": worst_error <= 1 / 128,
        "G4_absolute": accuracy["정수공기초과"] >= 30.0 and subset["정수공기초과"]["미등록"] >= 20.0,
        "G5_float_noninferior": accuracy["정수공기초과"] >= accuracy["실수PPMI"] - 0.5 and bootstrap["실수PPMI"]["ci95"][0] >= -1.0,
        "G6_excess": accuracy["정수공기초과"] - accuracy[strongest_simple] >= 3.0,
        "G7_no_glim": accuracy["정수공기초과"] - accuracy["글림없음"] >= 8.0,
        "G8_saturation": saturation == 0,
    }
    smoke = limit == 60_000
    if smoke:
        gates = {"G1_split": gates["G1_split"], "G2_sample": gates["G2_sample"], "G3_q8": gates["G3_q8"], "G8_saturation": gates["G8_saturation"]}
    return {
        "code_version": CODE_VERSION,
        "limit": limit,
        "split_audit": split_audit,
        "vocabulary": size,
        "queries": count,
        "registered": partitions.count("등록"),
        "unregistered": partitions.count("미등록"),
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "strongest_simple": strongest_simple,
        "q8_worst_error": worst_error,
        "saturation": saturation,
        "bootstrap": bootstrap,
        "gates": gates,
        "verdict": "SMOKE_PASS" if smoke and all(gates.values()) else ("GLIM3_246A_INTEGER_EXCESS_RELATION_PASS" if not smoke and all(gates.values()) else "FAIL"),
        "claim_boundary": "J25 중복제거 분리SHA겹에서 정수 국소카운터와 Q8 우연초과 연결윤곽 학습",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentences", type=int, choices=(60_000, 400_000), default=60_000)
    args = parser.parse_args()
    payload = run(args.sentences)
    path = SMOKE if args.sentences == 60_000 else RESULTS
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": payload["verdict"], "accuracy_percent": payload["accuracy_percent"], "q8_worst_error": payload["q8_worst_error"], "gates": payload["gates"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
