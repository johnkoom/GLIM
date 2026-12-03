#!/usr/bin/env python3
"""GLIM3 253A: Q8 관계를 한 왕복 균형 이진 예측코드로 학습한다."""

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

import GLIM3_클로드_06_UNIFIED as c06
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio, q8_selftest


CODE_VERSION = "GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5_V1"
ARCHIVE = Path(r"D:\COPURS_말뭉치\NIKL_Online_Posting_Materials_Corpus_2025_v1.0.zip")
OFFSET = 1_600_000
SMOKE = Path("glim3_253a_balanced_binary_predictive_code_external5_smoke.json")
RESULTS = Path("glim3_253a_balanced_binary_predictive_code_external5_400000_results.json")
QUERY_SEED = 253_001
SHUFFLE_SEEDS = (253_501, 253_502, 253_503)
CHANNELS = (("왼쪽2", -2), ("왼쪽1", -1), ("오른쪽1", 1), ("오른쪽2", 2))
OUTPUT_CHANNEL = "오른쪽1"
CODE_BITS = 256
CODE_ONES = 128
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


def exact_glim_payload(word: str) -> bytes:
    payload = bytearray()
    for character in word:
        bits = c06.음절비트(character)
        if bits is None:
            raw = character.encode("utf-8")
            payload.extend((255, len(raw)))
            payload.extend(raw)
        else:
            payload.extend((0, 58))
            payload.extend(np.packbits(bits, bitorder="big").tobytes())
    return bytes(payload)


def initial_balanced_codes(vocabulary):
    codes = np.zeros((len(vocabulary), CODE_BITS), dtype=np.uint8)
    for row, word in enumerate(vocabulary):
        key = exact_glim_payload(word)
        priorities = np.empty(CODE_BITS, dtype=np.uint32)
        for block in range(4):
            digest = hashlib.blake2b(
                key + block.to_bytes(1, "big"), digest_size=64, person=b"GLIM253A"
            ).digest()
            priorities[block * 64:(block + 1) * 64] = np.frombuffer(digest, dtype=np.uint8).astype(np.uint32) * 257 + np.arange(64, dtype=np.uint32)
        chosen = np.argpartition(priorities, -CODE_ONES)[-CODE_ONES:]
        codes[row, chosen] = 1
    return codes


def signed(bits):
    return bits.astype(np.int8) * 2 - 1


def balanced_rows(scores, active, fallback):
    result = fallback.copy()
    active_indices = np.flatnonzero(active)
    for start in range(0, len(active_indices), 2048):
        rows = active_indices[start:start + 2048]
        # 초기 글림 산란 한 비트를 동점깨기로만 더한다. 관계합의 크기 순서는 보존된다.
        ranked = scores[rows].astype(np.int64) * 2 + fallback[rows].astype(np.int64)
        chosen = np.argpartition(ranked, -CODE_ONES, axis=1)[:, -CODE_ONES:]
        result[rows] = 0
        result[rows[:, None], chosen] = 1
    return result


def learn_codes(matrices, initial):
    initial_signed = signed(initial)
    predictor_by_channel = {}
    predictor_signed_by_channel = {}
    for channel, matrix in matrices.items():
        active = np.asarray(matrix.getnnz(axis=1)).ravel() > 0
        scores = matrix @ initial_signed
        predictor = balanced_rows(np.asarray(scores), active, initial)
        predictor_by_channel[channel] = predictor
        predictor_signed_by_channel[channel] = signed(predictor)

    target_scores = np.zeros((initial.shape[0], CODE_BITS), dtype=np.int64)
    target_active = np.zeros(initial.shape[0], dtype=bool)
    for channel, matrix in matrices.items():
        target_scores += np.asarray(matrix.transpose() @ predictor_signed_by_channel[channel], dtype=np.int64)
        target_active |= np.asarray(matrix.getnnz(axis=0)).ravel() > 0
    target = balanced_rows(target_scores, target_active, initial)

    output = matrices[OUTPUT_CHANNEL]
    output_active = np.asarray(output.getnnz(axis=1)).ravel() > 0
    final_scores = output @ signed(target)
    final_predictor = balanced_rows(np.asarray(final_scores), output_active, predictor_by_channel[OUTPUT_CHANNEL])
    return {
        "predictor": final_predictor,
        "target": target,
        "initial_predictor": predictor_by_channel[OUTPUT_CHANNEL],
        "initial_target": initial,
        "active": output_active,
    }


def frequency_matched_permutation(vocabulary, frequency, seed: int):
    bins = collections.defaultdict(list)
    for index, word in enumerate(vocabulary):
        bins[frequency[word].bit_length()].append(index)
    rng = random.Random(seed)
    permutation = np.arange(len(vocabulary), dtype=np.int32)
    fixed = 0
    for members in bins.values():
        rng.shuffle(members)
        if len(members) == 1:
            fixed += 1
        else:
            for position, index in enumerate(members):
                permutation[index] = members[(position + 1) % len(members)]
    return permutation, fixed


def take_nearest(distance, valid_indices, count: int):
    count = min(count, len(valid_indices))
    if count == 0:
        return []
    local = distance[valid_indices]
    chosen = np.argpartition(local, count - 1)[:count]
    chosen = chosen[np.argsort(local[chosen], kind="stable")]
    return valid_indices[chosen].tolist()


def unique_choice(values, candidates):
    maximum = max(values.values())
    leaders = [candidate for candidate in candidates if values[candidate] == maximum]
    return leaders[0] if maximum > 0 and len(leaders) == 1 else None


def code_health(bundle, active):
    rows = bundle[active]
    packed = np.packbits(rows, axis=1, bitorder="big")
    unique_rate = len({row.tobytes() for row in packed}) / max(1, len(rows))
    row_ones = rows.sum(axis=1)
    column_rate = rows.mean(axis=0)
    return {
        "rows": int(len(rows)),
        "row_ones_min": int(row_ones.min(initial=CODE_ONES)),
        "row_ones_max": int(row_ones.max(initial=CODE_ONES)),
        "unique_rate": unique_rate,
        "column_rate_min": float(column_rate.min(initial=0.5)),
        "column_rate_max": float(column_rate.max(initial=0.5)),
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

    counts = {name: collections.defaultdict(collections.Counter) for name, _offset in CHANNELS}
    incoming = {name: collections.Counter() for name, _offset in CHANNELS}
    row_sum = {name: collections.Counter() for name, _offset in CHANNELS}
    totals = collections.Counter()
    saturation = 0
    for sentence in train_sentences:
        length = len(sentence)
        for position, source in enumerate(sentence):
            source_index = word_id.get(source)
            if source_index is None:
                continue
            for channel, offset in CHANNELS:
                target_position = position + offset
                if target_position < 0 or target_position >= length:
                    continue
                target = sentence[target_position]
                if target not in word_id:
                    continue
                before = counts[channel][source][target]
                counts[channel][source][target] = min(UINT32_MAX, before + 1)
                saturation += int(before == UINT32_MAX)
                row_sum[channel][source] = min(UINT32_MAX, row_sum[channel][source] + 1)
                incoming[channel][target] = min(UINT32_MAX, incoming[channel][target] + 1)
                totals[channel] = min(UINT32_MAX, totals[channel] + 1)

    matrices = {}
    output_profiles = {}
    profile_entries = {}
    for channel, _offset in CHANNELS:
        rows = []
        columns = []
        values = []
        for source, targets in counts[channel].items():
            source_values = {}
            for target, count in targets.items():
                numerator = count * totals[channel]
                denominator = row_sum[channel][source] * incoming[channel][target]
                if numerator <= denominator:
                    continue
                value = q8_log2_ratio(numerator, denominator)
                rows.append(word_id[source])
                columns.append(word_id[target])
                values.append(value)
                if channel == OUTPUT_CHANNEL:
                    source_values[target] = value
            if channel == OUTPUT_CHANNEL and source_values:
                output_profiles[source] = source_values
        matrices[channel] = sparse.csr_matrix(
            (np.asarray(values, dtype=np.int32), (rows, columns)), shape=(size, size), dtype=np.int32
        )
        profile_entries[channel] = len(values)

    initial = initial_balanced_codes(vocabulary)
    main_codes = learn_codes(matrices, initial)
    r1_codes = learn_codes({OUTPUT_CHANNEL: matrices[OUTPUT_CHANNEL]}, initial)

    deranged_codes = {}
    fixed_points = {}
    for seed in SHUFFLE_SEEDS:
        permutation, fixed = frequency_matched_permutation(vocabulary, frequency, seed)
        fixed_points[seed] = fixed
        deranged_matrices = {
            channel: (matrix if channel == OUTPUT_CHANNEL else matrix[permutation, :].tocsr())
            for channel, matrix in matrices.items()
        }
        deranged_codes[seed] = learn_codes(deranged_matrices, initial)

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
        return tuple(vocabulary[index] for index in take_nearest(distance, valid_output_indices, c06.이웃수))

    def loan(neighbors, candidates):
        scores = collections.Counter()
        for neighbor in neighbors:
            for target, value in output_profiles[neighbor].items():
                scores[target] += value
        return {candidate: scores[candidate] for candidate in candidates}

    def code_scores(bundle, source, candidates):
        source_bits = bundle["predictor"][word_id[source]]
        candidate_ids = np.asarray([word_id[candidate] for candidate in candidates], dtype=np.int32)
        values = CODE_BITS - np.count_nonzero(bundle["target"][candidate_ids] != source_bits, axis=1)
        return {candidate: int(value) for candidate, value in zip(candidates, values)}

    def initial_scores(source, candidates):
        source_bits = main_codes["initial_predictor"][word_id[source]]
        candidate_ids = np.asarray([word_id[candidate] for candidate in candidates], dtype=np.int32)
        values = CODE_BITS - np.count_nonzero(initial[candidate_ids] != source_bits, axis=1)
        return {candidate: int(value) for candidate, value in zip(candidates, values)}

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
            registered = source in output_profiles
            if registered and (source, target) in seen_pairs:
                continue
            queries.append((sentence_hash, source, target, registered))
    rng.shuffle(queries)
    queries = queries[:(300 if limit == 60_000 else 3000)]

    deranged_direct_arms = [f"뒤섞기코드직접_{seed}" for seed in SHUFFLE_SEEDS]
    deranged_lane_arms = [f"뒤섞기분리차선_{seed}" for seed in SHUFFLE_SEEDS]
    direct_arms = ["균형코드직접", "오른쪽1코드직접", "초기산란직접", *deranged_direct_arms]
    lane_arms = ["균형분리차선", "오른쪽1분리차선", *deranged_lane_arms]
    model_arms = ["오른쪽1정확윤곽", *direct_arms, *lane_arms]
    arms = [*model_arms, "글림없음", "진입차수", "빈도"]
    outcomes = {arm: [] for arm in arms}
    groups = []
    partitions = []
    learned_order_changes = 0
    exact_abstentions = 0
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
            main_direct = code_scores(main_codes, source, candidates)
            r1_direct = code_scores(r1_codes, source, candidates)
            initial_direct = initial_scores(source, candidates)
            deranged_direct = {
                seed: code_scores(deranged_codes[seed], source, candidates) for seed in SHUFFLE_SEEDS
            }
            learned_order_changes += int(
                tuple(sorted(candidates, key=lambda word: (-main_direct[word], word)))
                != tuple(sorted(candidates, key=lambda word: (-initial_direct[word], word)))
            )
            exact_choice = unique_choice(exact, candidates)
            exact_abstentions += int(exact_choice is None)
            scores = {
                "오른쪽1정확윤곽": exact,
                "균형코드직접": main_direct,
                "오른쪽1코드직접": r1_direct,
                "초기산란직접": initial_direct,
            }
            for seed, arm in zip(SHUFFLE_SEEDS, deranged_direct_arms):
                scores[arm] = deranged_direct[seed]
            scores["균형분리차선"] = exact if exact_choice is not None else main_direct
            scores["오른쪽1분리차선"] = exact if exact_choice is not None else r1_direct
            for seed, arm in zip(SHUFFLE_SEEDS, deranged_lane_arms):
                scores[arm] = exact if exact_choice is not None else deranged_direct[seed]
        else:
            common = loan(global_block_neighbors(source), candidates)
            scores = {arm: common for arm in model_arms}
        scores["글림없음"] = scores["오른쪽1정확윤곽"] if registered else {candidate: 0 for candidate in candidates}
        scores["진입차수"] = {candidate: incoming[OUTPUT_CHANNEL][candidate] for candidate in candidates}
        scores["빈도"] = {candidate: frequency[candidate] for candidate in candidates}
        for arm in arms:
            predicted = unique_choice(scores[arm], candidates)
            outcomes[arm].append(int(predicted == target))

    count = len(groups)
    registered_indices = [index for index, value in enumerate(partitions) if value == "등록"]
    unregistered_indices = [index for index, value in enumerate(partitions) if value == "미등록"]
    registered_count = len(registered_indices)
    health = code_health(main_codes["predictor"], main_codes["active"])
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
        "profile_entries": profile_entries,
        "code_health": health,
        "registered_learned_order_change_rate": learned_order_changes / registered_count if registered_count else 0.0,
        "registered_exact_abstention_rate": exact_abstentions / registered_count if registered_count else 0.0,
        "shuffle_fixed_points": fixed_points,
        "q8_worst_error": q8_error,
        "saturation": saturation,
    }
    smoke = limit == 60_000
    if smoke:
        gates = {
            "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
            "G2_sample": count >= 300 and registered_count >= 120 and len(unregistered_indices) >= 80,
            "G3_activation": audit["registered_learned_order_change_rate"] >= 0.20,
            "G4_balance": health["row_ones_min"] == CODE_ONES and health["row_ones_max"] == CODE_ONES,
            "G5_diversity": health["unique_rate"] >= 0.95 and health["column_rate_min"] >= 0.25 and health["column_rate_max"] <= 0.75,
            "G6_execution": max(fixed_points.values()) / max(1, size) <= 0.01 and saturation == 0 and q8_error <= 1 / 128,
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
    code_controls = ["오른쪽1코드직접", "초기산란직접", *deranged_direct_arms]
    strongest_code_control = max(code_controls, key=lambda arm: subset[arm]["등록"])
    strongest_deranged_lane = max(deranged_lane_arms, key=lambda arm: subset[arm]["등록"])
    comparisons = [
        ("균형코드직접", strongest_code_control),
        ("균형분리차선", "오른쪽1정확윤곽"),
        ("균형분리차선", strongest_deranged_lane),
    ]
    bootstrap_registered = {
        f"{main}__vs__{control}": g244.sentence_bootstrap(
            registered_outcomes, registered_groups, main, control, 253_700 + index
        )
        for index, (main, control) in enumerate(comparisons)
    }
    direct_delta = subset["균형코드직접"]["등록"] - subset[strongest_code_control]["등록"]
    overall_lane_delta = accuracy["균형분리차선"] - accuracy["오른쪽1정확윤곽"]
    registered_lane_delta = subset["균형분리차선"]["등록"] - subset["오른쪽1정확윤곽"]["등록"]
    deranged_lane_delta = subset["균형분리차선"]["등록"] - subset[strongest_deranged_lane]["등록"]
    oov_exact = all(
        outcomes[arm][index] == outcomes["균형분리차선"][index]
        for arm in model_arms
        for index in unregistered_indices
    )
    gates = {
        "G1_split": split_audit["exact_train_test_overlap"] == 0 and split_audit["exact_prior_overlap"] == 0,
        "G2_sample": count >= 3000 and registered_count >= 1200 and len(unregistered_indices) >= 1000,
        "G3_activation": audit["registered_learned_order_change_rate"] >= 0.20,
        "G4_code_learning": direct_delta >= 1.0 and bootstrap_registered[f"균형코드직접__vs__{strongest_code_control}"]["ci95"][0] > 0,
        "G5_downstream": overall_lane_delta >= 0.5 and registered_lane_delta >= 1.0 and bootstrap_registered["균형분리차선__vs__오른쪽1정확윤곽"]["ci95"][0] > 0,
        "G6_deranged": deranged_lane_delta >= 0.5 and bootstrap_registered[f"균형분리차선__vs__{strongest_deranged_lane}"]["ci95"][0] > 0,
        "G7_oov_exact": oov_exact,
        "G8_state_health": health["row_ones_min"] == CODE_ONES and health["row_ones_max"] == CODE_ONES and health["unique_rate"] >= 0.95 and health["column_rate_min"] >= 0.25 and health["column_rate_max"] <= 0.75,
        "G9_execution": max(fixed_points.values()) / max(1, size) <= 0.01 and saturation == 0 and q8_error <= 1 / 128,
    }
    return {
        **audit,
        "accuracy_percent": accuracy,
        "subset_accuracy_percent": subset,
        "strongest_code_control": strongest_code_control,
        "strongest_deranged_lane": strongest_deranged_lane,
        "delta_percent_points": {
            "direct_registered_vs_strongest_code_control": direct_delta,
            "lane_overall_vs_exact": overall_lane_delta,
            "lane_registered_vs_exact": registered_lane_delta,
            "lane_registered_vs_strongest_deranged": deranged_lane_delta,
        },
        "bootstrap_registered": bootstrap_registered,
        "oov_exact": oov_exact,
        "gates": gates,
        "verdict": "GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_PASS" if all(gates.values()) else "FAIL",
        "claim_boundary": "외부 게시 독립 SHA 겹에서 한 왕복 균형 이진 낱말코드의 미본 연결 직접학습과 정확윤곽 보류자리 환류",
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
            "registered_learned_order_change_rate": payload["registered_learned_order_change_rate"],
            "registered_exact_abstention_rate": payload["registered_exact_abstention_rate"],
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
