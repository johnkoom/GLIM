#!/usr/bin/env python3
"""GLIM3 255A: 오른쪽1 대조균형 코드 분리차선을 새 외부 구간에서 독립 재현한다."""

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
from scipy import sparse

import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_254A_CONTRASTIVE_BALANCED_BINARY_CODE_EXTERNAL5 as b254
import GLIM3_클로드_06_UNIFIED as c06
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio, q8_selftest


CODE_VERSION = "GLIM3_255A_R1_CONTRASTIVE_CODE_INDEPENDENT_EXTERNAL6_V1"
OFFSET = 2_000_000
SMOKE = Path("glim3_255a_r1_contrastive_code_external6_smoke.json")
RESULTS = Path("glim3_255a_r1_contrastive_code_external6_400000_results.json")
QUERY_SEED = 255_001
NEGATIVE_SEED = 254_401
SHUFFLE_SEEDS = (255_501, 255_502, 255_503)
UINT32_MAX = (1 << 32) - 1


def read_external_range(limit: int):
    train = []
    test = []
    prior = set()
    seen = set()
    cursor = valid = duplicates = prior_duplicates = documents = 0
    with zipfile.ZipFile(b253.ARCHIVE) as archive:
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

    counts = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    row_sum = collections.Counter()
    total = saturation = 0
    for sentence in train_sentences:
        for source, target in zip(sentence, sentence[1:]):
            if source not in word_id or target not in word_id:
                continue
            before = counts[source][target]
            counts[source][target] = min(UINT32_MAX, before + 1)
            saturation += int(before == UINT32_MAX)
            row_sum[source] = min(UINT32_MAX, row_sum[source] + 1)
            incoming[target] = min(UINT32_MAX, incoming[target] + 1)
            total = min(UINT32_MAX, total + 1)

    rows = []
    columns = []
    values = []
    output_profiles = {}
    for source, targets in counts.items():
        profile = {}
        for target, count in targets.items():
            numerator = count * total
            denominator = row_sum[source] * incoming[target]
            if numerator <= denominator:
                continue
            value = q8_log2_ratio(numerator, denominator)
            rows.append(word_id[source])
            columns.append(word_id[target])
            values.append(value)
            profile[target] = value
        if profile:
            output_profiles[source] = profile
    positive = sparse.csr_matrix(
        (np.asarray(values, dtype=np.int32), (rows, columns)), shape=(size, size), dtype=np.int32
    )

    _negative_perm, inverse_columns, negative_fixed = b254.column_derangement(
        vocabulary, frequency, NEGATIVE_SEED
    )
    contrastive = b254.build_signed(positive, inverse_columns)
    initial = b253.initial_balanced_codes(vocabulary)
    main_codes = b253.learn_codes({b253.OUTPUT_CHANNEL: contrastive}, initial)
    positive_codes = b253.learn_codes({b253.OUTPUT_CHANNEL: positive}, initial)

    shuffled_codes = {}
    fixed_points = {}
    for seed in SHUFFLE_SEEDS:
        permutation, fixed = b253.frequency_matched_permutation(vocabulary, frequency, seed)
        fixed_points[seed] = fixed
        shuffled = contrastive[permutation, :].tocsr()
        shuffled_codes[seed] = b253.learn_codes({b253.OUTPUT_CHANNEL: shuffled}, initial)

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
        xnor = b253.CODE_BITS - np.count_nonzero(bundle["target"][candidate_ids] != source_bits, axis=1)
        return {candidate: int(value) for candidate, value in zip(candidates, xnor)}

    frequency_order = sorted(vocabulary, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}

    def nearby(target):
        index = rank[target]
        return [word for word in frequency_order[max(0, index - c06.창):index + c06.창 + 1] if word != target]

    seen_pairs = {(source, target) for source, targets in counts.items() for target in targets}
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
    queries = queries[:(400 if limit == 60_000 else 3000)]

    shuffle_direct_arms = [f"출발뒤섞기코드직접_{seed}" for seed in SHUFFLE_SEEDS]
    shuffle_lane_arms = [f"출발뒤섞기분리차선_{seed}" for seed in SHUFFLE_SEEDS]
    model_arms = [
        "오른쪽1정확윤곽",
        "오른쪽1대조코드직접",
        "양의전용코드직접",
        *shuffle_direct_arms,
        "오른쪽1대조분리차선",
        "양의전용분리차선",
        *shuffle_lane_arms,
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
            positive_scores = code_scores(positive_codes, source, candidates)
            shuffled_scores = {
                seed: code_scores(shuffled_codes[seed], source, candidates) for seed in SHUFFLE_SEEDS
            }
            order_changes += int(
                tuple(sorted(candidates, key=lambda word: (-main[word], word)))
                != tuple(sorted(candidates, key=lambda word: (-positive_scores[word], word)))
            )
            exact_choice = b253.unique_choice(exact, candidates)
            exact_abstentions += int(exact_choice is None)
            scores = {
                "오른쪽1정확윤곽": exact,
                "오른쪽1대조코드직접": main,
                "양의전용코드직접": positive_scores,
                "오른쪽1대조분리차선": exact if exact_choice is not None else main,
                "양의전용분리차선": exact if exact_choice is not None else positive_scores,
            }
            for seed, arm in zip(SHUFFLE_SEEDS, shuffle_direct_arms):
                scores[arm] = shuffled_scores[seed]
            for seed, arm in zip(SHUFFLE_SEEDS, shuffle_lane_arms):
                scores[arm] = exact if exact_choice is not None else shuffled_scores[seed]
        else:
            common = loan(global_block_neighbors(source), candidates)
            scores = {arm: common for arm in model_arms}
        scores["글림없음"] = scores["오른쪽1정확윤곽"] if registered else {candidate: 0 for candidate in candidates}
        scores["진입차수"] = {candidate: incoming[candidate] for candidate in candidates}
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
        "positive_entries": int(positive.nnz),
        "contrastive_entries": int(contrastive.nnz),
        "code_health": health,
        "registered_order_change_rate_vs_positive": order_changes / registered_count if registered_count else 0.0,
        "registered_exact_abstention_rate": exact_abstentions / registered_count if registered_count else 0.0,
        "negative_fixed_points": negative_fixed,
        "shuffle_fixed_points": fixed_points,
        "q8_worst_error": q8_error,
        "saturation": saturation,
    }
    smoke = limit == 60_000
    if smoke:
        gates = {
            "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
            "G2_sample": count >= 400 and registered_count >= 120 and len(unregistered_indices) >= 80,
            "G3_activation": audit["registered_order_change_rate_vs_positive"] >= 0.20,
            "G4_balance": health["row_ones_min"] == b253.CODE_ONES and health["row_ones_max"] == b253.CODE_ONES,
            "G5_diversity": health["unique_rate"] >= 0.95 and health["column_rate_min"] >= 0.25 and health["column_rate_max"] <= 0.75,
            "G6_execution": max([negative_fixed, *fixed_points.values()]) / max(1, size) <= 0.01 and saturation == 0 and q8_error <= 1 / 128,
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
    strongest_shuffle_direct = max(shuffle_direct_arms, key=lambda arm: subset[arm]["등록"])
    strongest_shuffle_lane = max(shuffle_lane_arms, key=lambda arm: subset[arm]["등록"])
    comparisons = [
        ("오른쪽1대조코드직접", strongest_shuffle_direct),
        ("오른쪽1대조분리차선", "오른쪽1정확윤곽"),
        ("오른쪽1대조분리차선", strongest_shuffle_lane),
    ]
    bootstrap_registered = {
        f"{main}__vs__{control}": g244.sentence_bootstrap(
            registered_outcomes, registered_groups, main, control, 255_700 + index
        )
        for index, (main, control) in enumerate(comparisons)
    }
    direct_delta = subset["오른쪽1대조코드직접"]["등록"] - subset[strongest_shuffle_direct]["등록"]
    overall_lane_delta = accuracy["오른쪽1대조분리차선"] - accuracy["오른쪽1정확윤곽"]
    registered_lane_delta = subset["오른쪽1대조분리차선"]["등록"] - subset["오른쪽1정확윤곽"]["등록"]
    shuffle_lane_delta = subset["오른쪽1대조분리차선"]["등록"] - subset[strongest_shuffle_lane]["등록"]
    oov_exact = all(
        outcomes[arm][index] == outcomes["오른쪽1대조분리차선"][index]
        for arm in model_arms
        for index in unregistered_indices
    )
    gates = {
        "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
        "G2_sample": count >= 3000 and registered_count >= 1200 and len(unregistered_indices) >= 1000,
        "G3_activation": audit["registered_order_change_rate_vs_positive"] >= 0.20,
        "G4_direct_learning": direct_delta >= 2.0 and bootstrap_registered[f"오른쪽1대조코드직접__vs__{strongest_shuffle_direct}"]["ci95"][0] > 0,
        "G5_downstream": overall_lane_delta >= 0.5 and registered_lane_delta >= 1.0 and bootstrap_registered["오른쪽1대조분리차선__vs__오른쪽1정확윤곽"]["ci95"][0] > 0,
        "G6_deranged": shuffle_lane_delta >= 0.5 and bootstrap_registered[f"오른쪽1대조분리차선__vs__{strongest_shuffle_lane}"]["ci95"][0] > 0,
        "G7_oov_exact": oov_exact,
        "G8_state_health": health["row_ones_min"] == b253.CODE_ONES and health["row_ones_max"] == b253.CODE_ONES and health["unique_rate"] >= 0.95 and health["column_rate_min"] >= 0.25 and health["column_rate_max"] <= 0.75,
        "G9_execution": max([negative_fixed, *fixed_points.values()]) / max(1, size) <= 0.01 and saturation == 0 and q8_error <= 1 / 128,
    }
    return {
        **audit,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "strongest_shuffle_direct": strongest_shuffle_direct,
        "strongest_shuffle_lane": strongest_shuffle_lane,
        "delta_percent_points": {
            "direct_registered_vs_shuffle": direct_delta,
            "lane_overall_vs_exact": overall_lane_delta,
            "lane_registered_vs_exact": registered_lane_delta,
            "lane_registered_vs_shuffle": shuffle_lane_delta,
        },
        "bootstrap_registered": bootstrap_registered,
        "oov_exact": oov_exact,
        "gates": gates,
        "verdict": "GLIM3_255A_R1_CONTRASTIVE_CODE_INDEPENDENT_PASS" if all(gates.values()) else "FAIL",
        "claim_boundary": "외부 게시 독립 새 SHA 겹에서 오른쪽1 대조균형 코드가 정확윤곽 보류자리의 자연 미본 연결을 늘리는지",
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
