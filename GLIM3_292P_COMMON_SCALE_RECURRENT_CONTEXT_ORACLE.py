#!/usr/bin/env python3
"""GLIM3 292P: int8 저차원 공통눈금의 인과 문맥상태 외부상한을 잰다."""

from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np

import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_270P_INT8_LOWRANK_CCTC_FAIR_EXTERNAL8 as g270
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_EXTERNAL8 as g281
import GLIM3_클로드_06_UNIFIED as c06


RESULTS = Path("glim3_292p_common_scale_recurrent_context_oracle_results.json")
QUERY_SEED = 266_001
REBUILD_SEED = 279_001


def make_records(test_rows, graph, nearby, word_id):
    rng = random.Random(QUERY_SEED)
    queries = []
    for digest, sentence in test_rows:
        for index, (source, target) in enumerate(zip(sentence, sentence[1:])):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in graph["profiles"]
            if registered and (source, target) in graph["seen_pairs"]:
                continue
            history = tuple(sentence[:index+1])
            queries.append((digest, history, source, target, registered))
    rng.shuffle(queries)
    queries = queries[:g271.TEST_QUERY_LIMIT]
    registered = []
    for digest, history, source, target, is_registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        old = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(old)
        if is_registered:
            registered.append((digest, history, source, target))
    rebuild = random.Random(REBUILD_SEED)
    records = []
    for digest, history, source, target in registered:
        pool = [
            word for word in nearby(target)
            if word != target and (source, word) not in graph["seen_pairs"]
        ]
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rebuild.sample(pool, c06.후보수 - 1)
        rebuild.shuffle(candidates)
        records.append((digest, history, source, target, candidates))
    return records


def trunc_half(values):
    return np.where(values >= 0, values >> 1, -((-values) >> 1))


def context_scores(left8, right8, records, word_id):
    outputs = []
    current_outputs = []
    for _digest, history, source, _target, candidates in records:
        state = np.zeros(left8.shape[1], dtype=np.int32)
        for word in history:
            index = word_id.get(word)
            if index is None:
                continue
            state = trunc_half(state) + left8[index].astype(np.int32)
        candidate_ids = np.asarray([word_id[word] for word in candidates], dtype=np.int32)
        outputs.append((right8[candidate_ids].astype(np.int32) @ state).tolist())
        current = left8[word_id[source]].astype(np.int32)
        current_outputs.append(
            (right8[candidate_ids].astype(np.int32) @ current).tolist()
        )
    return outputs, current_outputs


def choose(scores, candidates):
    maximum = max(scores)
    leaders = [index for index, value in enumerate(scores) if value == maximum]
    return candidates[leaders[0]] if len(leaders) == 1 else None


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    records = make_records(test_rows, graph, nearby, word_id)
    q8, matrix_vocabulary, matrix_word_id, _matrix_frequency = g270.build_q8_matrix(train_rows)
    if vocabulary != matrix_vocabulary or word_id != matrix_word_id:
        raise AssertionError("저차원표 어휘순서 불일치")
    left8, right8, left_scale, right_scale = g270.int8_lowrank(q8)
    context_values, current_values = context_scores(left8, right8, records, word_id)

    raw_records = [
        (digest, source, target, candidates)
        for digest, _history, source, target, candidates in records
    ]
    channels = g281.build_channel_profiles(train_rows, word_id)
    output_profiles = channels[g281.OUTPUT_CHANNEL]
    output = g281.output_matrix(output_profiles, word_id)
    state = g281.state_matrix(channels, output_profiles, word_id, output_only=True)
    base_outcomes, _base_scores = g281.evaluate_matrix(state, output, raw_records, word_id)

    outcomes = {"낱말기준": base_outcomes, "현재저차원": [], "되먹임문맥": []}
    groups = []
    for index, record in enumerate(records):
        digest, _history, _source, target, candidates = record
        outcomes["현재저차원"].append(
            int(choose(current_values[index], candidates) == target)
        )
        outcomes["되먹임문맥"].append(
            int(choose(context_values[index], candidates) == target)
        )
        groups.append(digest)
    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    gain = accuracies["되먹임문맥"] - accuracies["낱말기준"]
    early_stop = gain < 1.0
    direct_leaks = sum(
        int((record[2], candidate) in graph["seen_pairs"])
        for record in records for candidate in record[4]
    )
    payload = {
        "code_version": "GLIM3_292P_COMMON_SCALE_RECURRENT_CONTEXT_ORACLE_V1",
        "verdict": (
            "GLIM3_292P_EXTERNAL_ORACLE_STAGE1_FAIL"
            if early_stop else "GLIM3_292P_EXTERNAL_ORACLE_CONTROLS_REQUIRED"
        ),
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "queries": len(records),
        "dimension": left8.shape[1],
        "storage_bytes": left8.nbytes + right8.nbytes,
        "left_scale": left_scale,
        "right_scale": right_scale,
        "direct_candidate_leaks": direct_leaks,
        "accuracy_percent": accuracies,
        "delta_percent_points": {"context_vs_base": gain},
        "early_stop_before_controls": early_stop,
        "stage1_gates": {
            "G1_base_exact_and_direct_leak_zero": (
                abs(accuracies["낱말기준"] - 53.20388349514563) < 1e-12
                and direct_leaks == 0
            ),
            "G2_context_gain_ge_1pp_for_controls": gain >= 1.0,
        },
        "claim_boundary": [
            "float SVD로 만든 int8 외부상한이며 GLIM 학습성과가 아님",
            "오른쪽 미래문맥 0",
            "통과해도 GLIM58 국소학습 번역 전 승격 아님",
        ],
    }
    RESULTS.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        "verdict": result["verdict"],
        "accuracy_percent": result["accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "stage1_gates": result["stage1_gates"],
    }, ensure_ascii=False))
