#!/usr/bin/env python3
"""GLIM3 248A: 앞문맥으로 대체낱말을 제한하는 자연 미등록 두 홉 다리."""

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


CODE_VERSION = "GLIM3_248A_CONTEXT_CONSTRAINED_OOV_BRIDGE_EXTERNAL_V1"
ARCHIVE = Path(r"D:\COPURS_말뭉치\NIKL_Online_Posting_Materials_Corpus_2025_v1.0.zip")
SMOKE = Path("glim3_248a_context_constrained_oov_bridge_external_smoke.json")
RESULTS = Path("glim3_248a_context_constrained_oov_bridge_external_400000_results.json")
QUERY_SEED = 248_001
RANDOM_SEEDS = (248_501, 248_502, 248_503)
UINT32_MAX = (1 << 32) - 1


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
    for word, index in word_id.items():
        glim_matrix[index] = c06.글몸펴기(word)
    block_matrix = glim_matrix.reshape(size, 3, 58)
    frequency_ranks = np.arange(size, dtype=np.int64)
    random_ranks = {seed: stable_random_ranks(vocabulary, seed) for seed in RANDOM_SEEDS}
    rank_base = size + 1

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

    def block_distance(source):
        query = c06.글몸펴기(source).reshape(3, 58)
        return (~np.all(block_matrix == query, axis=2)).sum(axis=1).astype(np.int64)

    def global_block_neighbors(source, count):
        distance = block_distance(source) * rank_base + frequency_ranks
        return [vocabulary[index] for index in take_nearest(distance, valid_profile_indices, count)]

    def context_neighbor_sets(previous, source, count):
        context_profile = profiles.get(previous, {})
        pool = np.array(
            [word_id[word] for word in context_profile if word in word_id and word in profiles],
            dtype=np.int64,
        )
        if len(pool) == 0:
            return None, 0
        distance = block_distance(source)
        selected = {
            "문맥제약글몸": take_nearest(distance * rank_base + frequency_ranks, pool, count),
            "문맥빈도": take_nearest(frequency_ranks, pool, count),
        }
        for seed in RANDOM_SEEDS:
            selected[f"문맥무작위_{seed}"] = take_nearest(random_ranks[seed], pool, count)
        return selected, len(pool)

    def loan(neighbors, candidates, weights=None):
        scores = collections.Counter()
        for neighbor in neighbors:
            factor = 1 if weights is None else weights.get(neighbor, 0)
            if factor <= 0:
                continue
            for target, value in profiles[neighbor].items():
                scores[target] += factor * value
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
            previous = sentence[index - 1] if index > 0 else None
            queries.append((sentence_hash, previous, source, target, registered))
    rng.shuffle(queries)
    queries = queries[:3000]

    context_arms = ["문맥제약글몸", "문맥제약글몸_무가중", "문맥빈도"] + [f"문맥무작위_{seed}" for seed in RANDOM_SEEDS]
    arms = context_arms + ["전역음절칸", "글림없음", "진입차수", "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    partitions = []
    context_activated = selection_activated = 0
    for sentence_hash, previous, source, target, registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(candidates)
        groups.append(sentence_hash)
        partitions.append("등록" if registered else "미등록")
        if registered:
            common = loan(profile_neighbors(source, c06.이웃수), candidates)
            scores = {arm: common for arm in context_arms + ["전역음절칸"]}
        else:
            global_neighbors = global_block_neighbors(source, c06.이웃수)
            global_score = loan(global_neighbors, candidates)
            selected, pool_size = context_neighbor_sets(previous, source, c06.이웃수) if previous else (None, 0)
            if selected is None:
                scores = {arm: global_score for arm in context_arms}
            else:
                context_activated += 1
                selection_activated += int(pool_size > c06.이웃수)
                weights = profiles[previous]
                main_words = [vocabulary[index] for index in selected["문맥제약글몸"]]
                scores = {
                    "문맥제약글몸": loan(main_words, candidates, weights),
                    "문맥제약글몸_무가중": loan(main_words, candidates),
                    "문맥빈도": loan([vocabulary[index] for index in selected["문맥빈도"]], candidates, weights),
                }
                for seed in RANDOM_SEEDS:
                    arm = f"문맥무작위_{seed}"
                    scores[arm] = loan([vocabulary[index] for index in selected[arm]], candidates, weights)
            scores["전역음절칸"] = global_score
        scores["글림없음"] = scores["문맥제약글몸"] if registered else {candidate: 0 for candidate in candidates}
        scores["진입차수"] = {candidate: incoming[candidate] for candidate in candidates}
        scores["빈도"] = {candidate: frequency[candidate] for candidate in candidates}
        for arm in arms:
            values = scores[arm]
            maximum = max(values.values())
            leaders = [candidate for candidate, value in values.items() if value == maximum]
            outcomes[arm].append(int(maximum > 0 and len(leaders) == 1 and leaders[0] == target))

    count = len(groups)
    oov_indices = [index for index, value in enumerate(partitions) if value == "미등록"]
    audit = {
        "code_version": CODE_VERSION,
        "source": str(ARCHIVE),
        "limit": limit,
        "split_audit": split_audit,
        "vocabulary": size,
        "queries": count,
        "registered": partitions.count("등록"),
        "unregistered": len(oov_indices),
        "context_activated": context_activated,
        "context_activation_rate_oov": context_activated / len(oov_indices) if oov_indices else 0.0,
        "selection_activated": selection_activated,
        "selection_activation_rate_oov": selection_activated / len(oov_indices) if oov_indices else 0.0,
        "saturation": saturation,
    }
    smoke = limit == 60_000
    if smoke:
        gates = {
            "G1_split": split_audit["exact_overlap"] == 0,
            "G2_sample": count >= 100 and len(oov_indices) >= 40,
            "G3_context_activation": audit["context_activation_rate_oov"] >= 0.40,
            "G4_selection_activation": audit["selection_activation_rate_oov"] >= 0.15,
            "G5_saturation": saturation == 0,
        }
        return {**audit, "gates": gates, "verdict": "SMOKE_PASS" if all(gates.values()) else "SMOKE_FAIL", "scores_sealed": True}

    accuracy = {arm: 100 * sum(values) / count for arm, values in outcomes.items()}
    subset = {}
    partition_indices = {
        partition: [index for index, value in enumerate(partitions) if value == partition]
        for partition in ("등록", "미등록")
    }
    for arm in arms:
        subset[arm] = {
            partition: 100 * sum(outcomes[arm][index] for index in indices) / len(indices)
            for partition, indices in partition_indices.items()
        }
    best_context_control = max(
        ["문맥빈도"] + [f"문맥무작위_{seed}" for seed in RANDOM_SEEDS],
        key=lambda arm: accuracy[arm],
    )
    oov_outcomes = {arm: [values[index] for index in oov_indices] for arm, values in outcomes.items()}
    oov_groups = [groups[index] for index in oov_indices]
    comparisons = ("전역음절칸", best_context_control, "문맥제약글몸_무가중")
    bootstrap = {
        control: g244.sentence_bootstrap(oov_outcomes, oov_groups, "문맥제약글몸", control, 248_700 + index)
        for index, control in enumerate(comparisons)
    }
    gates = {
        "G1_split": split_audit["exact_overlap"] == 0,
        "G2_sample": count >= 3000 and len(oov_indices) >= 1200,
        "G3_activation": audit["context_activation_rate_oov"] >= 0.40 and audit["selection_activation_rate_oov"] >= 0.15,
        "G4_absolute": accuracy["문맥제약글몸"] >= 30.0 and subset["문맥제약글몸"]["미등록"] >= 20.0,
        "G5_global": accuracy["문맥제약글몸"] - accuracy["전역음절칸"] >= 1.0 and subset["문맥제약글몸"]["미등록"] - subset["전역음절칸"]["미등록"] >= 2.0 and bootstrap["전역음절칸"]["ci95"][0] > 0,
        "G6_context_control": accuracy["문맥제약글몸"] - accuracy[best_context_control] >= 0.5 and subset["문맥제약글몸"]["미등록"] - subset[best_context_control]["미등록"] >= 1.0 and bootstrap[best_context_control]["ci95"][0] > 0,
        "G7_weight": subset["문맥제약글몸"]["미등록"] - subset["문맥제약글몸_무가중"]["미등록"] >= 1.0,
        "G8_no_glim": accuracy["문맥제약글몸"] - accuracy["글림없음"] >= 8.0,
        "G9_saturation": saturation == 0,
    }
    return {
        **audit,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "best_context_control": best_context_control,
        "bootstrap_oov": bootstrap,
        "gates": gates,
        "verdict": "GLIM3_248A_CONTEXT_CONSTRAINED_OOV_BRIDGE_EXTERNAL_PASS" if all(gates.values()) else "FAIL",
        "claim_boundary": "외부 온라인 게시 자연문에서 앞문맥 연결로 제한한 GLIM 미등록 두 홉 다리",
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
            "unregistered": payload["unregistered"],
            "context_activation_rate_oov": payload["context_activation_rate_oov"],
            "selection_activation_rate_oov": payload["selection_activation_rate_oov"],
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
