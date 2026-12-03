#!/usr/bin/env python3
"""GLIM3 244A: 클로드06 미본 글몸다리를 공정 형태·주소 대조로 재감사한다."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np

import GLIM3_클로드_06_UNIFIED as c06


CODE_VERSION = "GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT_V1"
RESULTS = Path("glim3_244a_claude06_fair_control_400000_results.json")
SMOKE = Path("glim3_244a_claude06_fair_control_60000_smoke.json")
RANDOM_ADDRESS_SEEDS = tuple(244_500 + i for i in range(8))
EXPECTED = {
    60_000: {"글몸": 25.83, "접두": 23.17},
    400_000: {"글몸": 34.73, "접두": 31.73},
}


def hangul3(word: str):
    return tuple(character for character in word if "가" <= character <= "힣")[:3]


def syllable_signature(word: str):
    output = np.zeros(3, dtype=np.int32)
    chars = hangul3(word)
    for index, character in enumerate(chars):
        output[index] = ord(character) - 0xAC00 + 1
    return output, len(chars)


def jamo_signature(word: str):
    output = np.zeros(9, dtype=np.int16)
    chars = hangul3(word)
    for index, character in enumerate(chars):
        value = ord(character) - 0xAC00
        output[index * 3] = value // 588 + 1
        output[index * 3 + 1] = (value % 588) // 28 + 32
        output[index * 3 + 2] = value % 28 + 64
    return output


def nearest(distance, profile_mask, count: int):
    # 클로드06의 np.argpartition 동점처리까지 그대로 재현한다.
    masked = np.where(profile_mask, distance, 10 ** 6)
    count = min(count, int(profile_mask.sum()))
    return [] if count == 0 else np.argpartition(masked, count - 1)[:count].tolist()


def levenshtein3(query: str, matrix, lengths):
    chars = hangul3(query)
    width = matrix.shape[1]
    previous = np.tile(np.arange(width + 1, dtype=np.int16), (matrix.shape[0], 1))
    for row, character in enumerate(chars, start=1):
        current = np.empty_like(previous)
        current[:, 0] = row
        code = ord(character) - 0xAC00 + 1
        for column in range(1, width + 1):
            substitution = previous[:, column - 1] + (matrix[:, column - 1] != code)
            deletion = previous[:, column] + 1
            insertion = current[:, column - 1] + 1
            current[:, column] = np.minimum(np.minimum(substitution, deletion), insertion)
        previous = current
    return previous[np.arange(matrix.shape[0]), lengths]


def random_word_bits(word: str, seed: int):
    raw = hashlib.sha256((str(seed) + "\x1f" + word).encode("utf-8")).digest()
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[: c06.비트폭]


def interval(values):
    ordered = sorted(values)
    return [100 * ordered[int(0.025 * len(ordered))], 100 * ordered[min(len(ordered) - 1, int(0.975 * len(ordered)))]]


def sentence_bootstrap(outcomes, groups, main: str, control: str, seed: int, reps=2000):
    by_group = collections.defaultdict(list)
    for index, group in enumerate(groups):
        by_group[group].append(index)
    keys = sorted(by_group)
    rng = random.Random(seed)
    differences = []
    for _ in range(reps):
        chosen = [keys[rng.randrange(len(keys))] for _ in keys]
        indices = [index for key in chosen for index in by_group[key]]
        differences.append(sum(outcomes[main][i] - outcomes[control][i] for i in indices) / len(indices))
    return {"sentences": len(keys), "ci95": interval(differences)}


def run(sentence_count: int):
    rng = random.Random(c06.씨앗)
    sentences = c06.코퍼스읽기(sentence_count)
    split = int(len(sentences) * 0.8)
    train_sentences, test_sentences = sentences[:split], sentences[split:]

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

    inverse = collections.defaultdict(list)
    for source, profile in profiles.items():
        for target in profile:
            inverse[target].append(source)
    profile_mask = np.array([word in profiles for word in vocabulary], dtype=bool)
    profile_words = [word for word in vocabulary if word in profiles]

    glim_matrix = np.zeros((size, c06.비트폭), dtype=np.uint8)
    syllable_matrix = np.zeros((size, 3), dtype=np.int32)
    syllable_lengths = np.zeros(size, dtype=np.int8)
    jamo_matrix = np.zeros((size, 9), dtype=np.int16)
    for word, index in word_id.items():
        glim_matrix[index] = c06.글몸펴기(word)
        syllable_matrix[index], syllable_lengths[index] = syllable_signature(word)
        jamo_matrix[index] = jamo_signature(word)
    random_matrices = {
        seed: np.stack([random_word_bits(word, seed) for word in vocabulary])
        for seed in RANDOM_ADDRESS_SEEDS
    }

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

    def distance_neighbors(source, kind: str, count: int, seed=None):
        if kind == "글몸":
            query = c06.글몸펴기(source)
            distance = (glim_matrix != query).sum(axis=1)
        elif kind == "음절자리":
            query, _length = syllable_signature(source)
            distance = (syllable_matrix != query).sum(axis=1)
        elif kind == "자모자리":
            distance = (jamo_matrix != jamo_signature(source)).sum(axis=1)
        elif kind == "편집":
            distance = levenshtein3(source, syllable_matrix, syllable_lengths)
        elif kind == "무작위":
            distance = (random_matrices[seed] != random_word_bits(source, seed)).sum(axis=1)
        else:
            raise ValueError(kind)
        return [vocabulary[index] for index in nearest(distance, profile_mask, count)]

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
    for sentence_index, sentence in enumerate(test_sentences):
        for source, target in zip(sentence, sentence[1:]):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in profiles
            if registered and (source, target) in seen_pairs:
                continue
            queries.append((sentence_index, source, target, registered))
    rng.shuffle(queries)
    queries = queries[:3000]

    fixed_arms = ["글몸통합", "글림없음", "접두판", "편집거리판", "음절자리판", "자모자리판", "진입차수", "빈도"]
    random_arms = [f"무작위주소_{seed}" for seed in RANDOM_ADDRESS_SEEDS]
    arms = fixed_arms + random_arms
    outcomes = {arm: [] for arm in arms}
    groups = []
    registered_count = unregistered_count = 0
    for sentence_index, source, target, registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        groups.append(sentence_index)
        registered_count += int(registered)
        unregistered_count += int(not registered)

        if registered:
            common = loan(profile_neighbors(source, c06.이웃수), candidates)
            scores = {arm: common for arm in fixed_arms[:6]}
            for arm in random_arms:
                scores[arm] = common
        else:
            scores = {
                "글몸통합": loan(distance_neighbors(source, "글몸", c06.이웃수), candidates),
                "글림없음": {candidate: 0 for candidate in candidates},
                "접두판": loan(prefix_neighbors(source, c06.이웃수), candidates),
                "편집거리판": loan(distance_neighbors(source, "편집", c06.이웃수), candidates),
                "음절자리판": loan(distance_neighbors(source, "음절자리", c06.이웃수), candidates),
                "자모자리판": loan(distance_neighbors(source, "자모자리", c06.이웃수), candidates),
            }
            for seed, arm in zip(RANDOM_ADDRESS_SEEDS, random_arms):
                scores[arm] = loan(distance_neighbors(source, "무작위", c06.이웃수, seed), candidates)
        scores["진입차수"] = {candidate: incoming[candidate] for candidate in candidates}
        scores["빈도"] = {candidate: frequency[candidate] for candidate in candidates}

        for arm in arms:
            values = scores[arm]
            maximum = max(values.values())
            leaders = [candidate for candidate, value in values.items() if value == maximum]
            outcomes[arm].append(int(maximum > 0 and len(leaders) == 1 and leaders[0] == target))

    query_count = len(groups)
    accuracies = {arm: 100 * sum(values) / query_count for arm, values in outcomes.items()}
    best_random = max(random_arms, key=lambda arm: accuracies[arm])
    fair_controls = ["접두판", "편집거리판", "음절자리판", "자모자리판", best_random]
    best_fair = max(fair_controls, key=lambda arm: accuracies[arm])
    bootstrap = {
        control: sentence_bootstrap(outcomes, groups, "글몸통합", control, 244_700 + index)
        for index, control in enumerate(fair_controls)
    }
    expected = EXPECTED[sentence_count]
    reproduction = {
        "글몸오차_pp": accuracies["글몸통합"] - expected["글몸"],
        "접두오차_pp": accuracies["접두판"] - expected["접두"],
    }
    fair_gain = accuracies["글몸통합"] - accuracies[best_fair]
    no_glim_gain = accuracies["글몸통합"] - accuracies["글림없음"]
    gates = {
        "G1_reproduction": abs(reproduction["글몸오차_pp"]) <= 0.01 and abs(reproduction["접두오차_pp"]) <= 0.01,
        "G2_sample": query_count >= (100 if sentence_count == 60_000 else 3000) and unregistered_count >= (40 if sentence_count == 60_000 else 1200),
        "G3_fair_gain": fair_gain >= 3.0,
        "G4_sentence_bootstrap": bootstrap[best_fair]["ci95"][0] > 0,
        "G5_no_glim": no_glim_gain >= 8.0 and accuracies["글몸통합"] > 12.5,
    }
    smoke = sentence_count == 60_000
    if smoke:
        gates = {"G1_reproduction": gates["G1_reproduction"], "G2_sample": gates["G2_sample"]}
    return {
        "code_version": CODE_VERSION,
        "sentence_count": sentence_count,
        "vocabulary": size,
        "queries": query_count,
        "registered": registered_count,
        "unregistered": unregistered_count,
        "accuracies_percent": accuracies,
        "best_random": best_random,
        "best_fair_control": best_fair,
        "fair_gain_pp": fair_gain,
        "no_glim_gain_pp": no_glim_gain,
        "sentence_bootstrap": bootstrap,
        "reproduction": reproduction,
        "float_ppmi": True,
        "gates": gates,
        "verdict": "SMOKE_PASS" if smoke and all(gates.values()) else ("GLIM3_244A_FAIR_CONTROL_DEV_PASS" if not smoke and all(gates.values()) else "FAIL"),
        "claim_boundary": "클로드06 원 순서분할 시험대에서 미본 실마리 GLIM 다리의 공정 형태대조 개발감사",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentences", type=int, choices=(60_000, 400_000), default=60_000)
    args = parser.parse_args()
    payload = run(args.sentences)
    path = SMOKE if args.sentences == 60_000 else RESULTS
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"verdict": payload["verdict"], "accuracies_percent": payload["accuracies_percent"], "best_fair_control": payload["best_fair_control"], "fair_gain_pp": payload["fair_gain_pp"], "gates": payload["gates"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
