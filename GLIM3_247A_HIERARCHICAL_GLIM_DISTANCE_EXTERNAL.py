#!/usr/bin/env python3
"""GLIM3 247A: 계층형 글몸 미등록 다리를 외부 온라인 게시 말뭉치에서 시험한다."""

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


CODE_VERSION = "GLIM3_247A_HIERARCHICAL_GLIM_DISTANCE_EXTERNAL_V2"
ARCHIVE = Path(r"D:\COPURS_말뭉치\NIKL_Online_Posting_Materials_Corpus_2025_v1.0.zip")
SMOKE = Path("glim3_247a_hierarchical_glim_distance_external_smoke.json")
RESULTS = Path("glim3_247a_hierarchical_glim_distance_external_400000_results.json")
QUERY_SEED = 247_001
RANDOM_SEEDS = (247_501, 247_502, 247_503)
UINT32_MAX = (1 << 32) - 1
COMPONENT_SLICES = ((0, 21), (21, 35), (35, 58))


def read_external(limit: int):
    train = []
    test = []
    seen = set()
    valid = duplicates = documents = 0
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
                    if valid >= limit:
                        stop = True
                        break
                    valid += 1
                    digest = hashlib.sha256(normalized.encode("utf-8")).digest()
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
        "valid": valid,
        "unique": len(seen),
        "duplicates_removed": duplicates,
        "documents": documents,
        "train": len(train),
        "test": len(test),
        "exact_overlap": 0,
    }


def stable_random_ranks(vocabulary, seed: int):
    order = sorted(
        range(len(vocabulary)),
        key=lambda index: hashlib.sha256(f"{seed}\x1f{vocabulary[index]}".encode("utf-8")).digest(),
    )
    ranks = np.empty(len(vocabulary), dtype=np.int64)
    ranks[order] = np.arange(len(vocabulary), dtype=np.int64)
    return ranks


def component_field_signature(word: str):
    """글몸 고정칸과 같은 방식으로 빈 종성과 빈 음절칸을 0으로 둔다."""
    output = np.zeros(9, dtype=np.int16)
    for index, character in enumerate(g244.hangul3(word)):
        value = ord(character) - 0xAC00
        output[index * 3] = value // 588 + 1
        output[index * 3 + 1] = (value % 588) // 28 + 1
        output[index * 3 + 2] = value % 28
    return output


def take_nearest(distance, valid_indices, count: int):
    count = min(count, len(valid_indices))
    if count == 0:
        return []
    local = distance[valid_indices]
    chosen = np.argpartition(local, count - 1)[:count]
    chosen = chosen[np.argsort(local[chosen], kind="stable")]
    return valid_indices[chosen].tolist()


def run(limit: int):
    rng = random.Random(QUERY_SEED)
    train_rows, test_rows, split_audit = read_external(limit)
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

    profile_mask = np.array([word in profiles for word in vocabulary], dtype=bool)
    valid_profile_indices = np.flatnonzero(profile_mask)
    inverse = collections.defaultdict(list)
    for source, profile in profiles.items():
        for target in profile:
            inverse[target].append(source)

    glim_matrix = np.zeros((size, c06.비트폭), dtype=np.uint8)
    syllable_matrix = np.zeros((size, 3), dtype=np.int32)
    jamo_matrix = np.zeros((size, 9), dtype=np.int16)
    for word, index in word_id.items():
        glim_matrix[index] = c06.글몸펴기(word)
        syllable_matrix[index], _length = g244.syllable_signature(word)
        jamo_matrix[index] = component_field_signature(word)
    block_matrix = glim_matrix.reshape(size, 3, 58)
    frequency_ranks = np.arange(size, dtype=np.int64)
    random_ranks = {seed: stable_random_ranks(vocabulary, seed) for seed in RANDOM_SEEDS}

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

    native_mismatches = {"음절칸": 0, "초중종칸": 0}

    def metric_neighbors(source, count):
        query_bits = c06.글몸펴기(source)
        query_blocks = query_bits.reshape(3, 58)
        block_distance = (~np.all(block_matrix == query_blocks, axis=2)).sum(axis=1).astype(np.int64)
        component_distance = np.zeros(size, dtype=np.int64)
        for start, end in COMPONENT_SLICES:
            component_distance += (~np.all(block_matrix[:, :, start:end] == query_blocks[:, start:end], axis=2)).sum(axis=1)
        hamming_distance = (glim_matrix != query_bits).sum(axis=1).astype(np.int64)

        query_syllables, _length = g244.syllable_signature(source)
        native_mismatches["음절칸"] += int(np.count_nonzero(block_distance != (syllable_matrix != query_syllables).sum(axis=1)))
        native_mismatches["초중종칸"] += int(np.count_nonzero(component_distance != (jamo_matrix != component_field_signature(source)).sum(axis=1)))

        rank_base = size + 1
        bit_base = 175 * rank_base
        component_base = 10 * bit_base
        distances = {
            "계층글몸": block_distance * component_base + component_distance * bit_base + hamming_distance * rank_base + frequency_ranks,
            "음절칸빈도": block_distance * rank_base + frequency_ranks,
            "초중종칸빈도": component_distance * rank_base + frequency_ranks,
            "개별비트빈도": hamming_distance * rank_base + frequency_ranks,
        }
        for seed in RANDOM_SEEDS:
            distances[f"음절칸무작위_{seed}"] = block_distance * rank_base + random_ranks[seed]
        return {
            name: [vocabulary[index] for index in take_nearest(distance, valid_profile_indices, count)]
            for name, distance in distances.items()
        }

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
        for source, target in zip(sentence, sentence[1:]):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in profiles
            if registered and (source, target) in seen_pairs:
                continue
            queries.append((sentence_hash, source, target, registered))
    rng.shuffle(queries)
    queries = queries[:3000]

    structural_arms = ["계층글몸", "음절칸빈도", "초중종칸빈도", "개별비트빈도"] + [f"음절칸무작위_{seed}" for seed in RANDOM_SEEDS]
    arms = structural_arms + ["글림없음", "진입차수", "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    partitions = []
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
            scores = {arm: common for arm in structural_arms}
        else:
            neighbor_sets = metric_neighbors(source, c06.이웃수)
            scores = {arm: loan(neighbor_sets[arm], candidates) for arm in structural_arms}
        scores["글림없음"] = scores["계층글몸"] if registered else {candidate: 0 for candidate in candidates}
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
    partition_indices = {}
    for partition in ("등록", "미등록"):
        partition_indices[partition] = [index for index, value in enumerate(partitions) if value == partition]
    for arm in arms:
        subset[arm] = {
            partition: 100 * sum(outcomes[arm][index] for index in indices) / len(indices)
            for partition, indices in partition_indices.items()
        }

    best_random = max((f"음절칸무작위_{seed}" for seed in RANDOM_SEEDS), key=lambda arm: accuracy[arm])
    oov_indices = partition_indices["미등록"]
    oov_outcomes = {arm: [values[index] for index in oov_indices] for arm, values in outcomes.items()}
    oov_groups = [groups[index] for index in oov_indices]
    comparisons = ("음절칸빈도", best_random, "개별비트빈도")
    bootstrap = {
        control: g244.sentence_bootstrap(oov_outcomes, oov_groups, "계층글몸", control, 247_700 + index)
        for index, control in enumerate(comparisons)
    }
    gates = {
        "G1_split": split_audit["exact_overlap"] == 0,
        "G2_sample": count >= (100 if limit == 60_000 else 3000) and len(oov_indices) >= (40 if limit == 60_000 else 1200),
        "G3_native": native_mismatches["음절칸"] == 0 and native_mismatches["초중종칸"] == 0,
        "G4_absolute": accuracy["계층글몸"] >= 30.0 and subset["계층글몸"]["미등록"] >= 20.0,
        "G5_block": accuracy["계층글몸"] - accuracy["음절칸빈도"] >= 0.8 and subset["계층글몸"]["미등록"] - subset["음절칸빈도"]["미등록"] >= 1.5 and bootstrap["음절칸빈도"]["ci95"][0] > 0,
        "G6_random": accuracy["계층글몸"] - accuracy[best_random] >= 0.5 and subset["계층글몸"]["미등록"] - subset[best_random]["미등록"] >= 1.0 and bootstrap[best_random]["ci95"][0] > 0,
        "G7_hamming": accuracy["계층글몸"] - accuracy["개별비트빈도"] >= 1.0,
        "G8_no_glim": accuracy["계층글몸"] - accuracy["글림없음"] >= 8.0,
        "G9_saturation": saturation == 0,
    }
    smoke = limit == 60_000
    if smoke:
        gates = {name: gates[name] for name in ("G1_split", "G2_sample", "G3_native", "G9_saturation")}
    return {
        "code_version": CODE_VERSION,
        "source": str(ARCHIVE),
        "limit": limit,
        "split_audit": split_audit,
        "vocabulary": size,
        "queries": count,
        "registered": partitions.count("등록"),
        "unregistered": len(oov_indices),
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "best_random": best_random,
        "native_mismatches": native_mismatches,
        "saturation": saturation,
        "bootstrap_oov": bootstrap,
        "gates": gates,
        "verdict": "SMOKE_PASS" if smoke and all(gates.values()) else ("GLIM3_247A_HIERARCHICAL_GLIM_DISTANCE_EXTERNAL_PASS" if not smoke and all(gates.values()) else "FAIL"),
        "claim_boundary": "외부 온라인 게시 자연문에서 정수 연결윤곽을 빌리는 계층형 GLIM 미등록 주소거리",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentences", type=int, choices=(60_000, 400_000), default=60_000)
    args = parser.parse_args()
    payload = run(args.sentences)
    path = SMOKE if args.sentences == 60_000 else RESULTS
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": payload["verdict"],
        "accuracy_percent": payload["accuracy_percent"],
        "unregistered": payload["unregistered"],
        "gates": payload["gates"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
