#!/usr/bin/env python3
"""GLIM3 290P: 다뜻 이진결을 연결쌍 국소 대조오류로 학습한다."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_EXTERNAL8 as g281
import GLIM3_283P_EXACT_CONTEXT_STATE_CCTC_EXTERNAL8 as g283
import GLIM3_289P_JOINT_CONTEXT_CONNECTION_LEARNING as g289


RESULTS = Path("glim3_290p_local_competitive_binary_semantics_results.json")
BITS = 128
SENSES = 2
SATURATION = 7
QUERY_SEED = 266_001


def key_bytes(key):
    payload = bytearray(len(key).to_bytes(2, "big"))
    for frame in key:
        payload.extend(int(frame).to_bytes(8, "big"))
    return bytes(payload)


def balanced_initial(vocabulary, role: bytes):
    output = np.empty((len(vocabulary), BITS), dtype=np.int8)
    for row, key in enumerate(vocabulary):
        payload = key_bytes(key)
        priorities = np.empty(BITS, dtype=np.uint16)
        for block in range(2):
            digest = hashlib.blake2b(
                payload + bytes((block,)), digest_size=64,
                person=role[:16],
            ).digest()
            values = np.frombuffer(digest, dtype=np.uint8).astype(np.uint16)
            priorities[block*64:(block+1)*64] = values * 257 + np.arange(64, dtype=np.uint16)
        chosen = np.argpartition(priorities, -(BITS//2))[-(BITS//2):]
        output[row] = -1
        output[row, chosen] = 1
    return output


def edge_order_and_negatives(matrix, vocabulary, frequency, seed=290_001):
    rows, columns = matrix.nonzero()
    priorities = np.empty(len(rows), dtype=np.uint64)
    for index, (source, target) in enumerate(zip(rows, columns)):
        digest = hashlib.blake2b(
            key_bytes(vocabulary[int(source)]) + key_bytes(vocabulary[int(target)]),
            digest_size=8, person=b"GLIM290EDGE",
        ).digest()
        priorities[index] = int.from_bytes(digest, "big")
    order = np.argsort(priorities, kind="stable")
    rows = rows[order].astype(np.int32)
    columns = columns[order].astype(np.int32)

    bins = {}
    for index, key in enumerate(vocabulary):
        bins.setdefault(frequency[key].bit_length(), []).append(index)
    rng = np.random.default_rng(seed)
    negatives = np.empty(len(rows), dtype=np.int32)
    indptr, indices = matrix.indptr, matrix.indices
    for edge, (source, target) in enumerate(zip(rows, columns)):
        members = bins[frequency[vocabulary[int(target)]].bit_length()]
        seen = indices[indptr[source]:indptr[source+1]]
        candidate = int(members[int(rng.integers(len(members)))])
        attempts = 0
        while (candidate == target or np.searchsorted(seen, candidate) < len(seen)
               and seen[np.searchsorted(seen, candidate)] == candidate):
            candidate = int(members[int(rng.integers(len(members)))])
            attempts += 1
            if attempts >= 32:
                candidate = int(members[(members.index(int(target)) + 1) % len(members)])
                break
        negatives[edge] = candidate
    return rows, columns, negatives


@njit(cache=True)
def train_local(source_initial, target_initial, rows, positives, negatives):
    source = np.empty((source_initial.shape[0], SENSES, BITS), dtype=np.int8)
    target = target_initial.copy()
    support = np.zeros((source_initial.shape[0], SENSES), dtype=np.uint32)
    for word in range(source_initial.shape[0]):
        source[word, 0] = source_initial[word]
        source[word, 1] = -source_initial[word]
    updates = 0
    for edge in range(len(rows)):
        s = rows[edge]
        positive = positives[edge]
        negative = negatives[edge]
        best_sense = 0
        best_value = -10**9
        for sense in range(SENSES):
            value = 0
            for bit in range(BITS):
                sb = 1 if source[s, sense, bit] >= 0 else -1
                tb = 1 if target[positive, bit] >= 0 else -1
                value += sb * tb
            if value > best_value:
                best_value = value
                best_sense = sense
        support[s, best_sense] += 1
        negative_value = 0
        for bit in range(BITS):
            sb = 1 if source[s, best_sense, bit] >= 0 else -1
            nb = 1 if target[negative, bit] >= 0 else -1
            negative_value += sb * nb
        if best_value <= negative_value:
            updates += 1
            for bit in range(BITS):
                old_source = 1 if source[s, best_sense, bit] >= 0 else -1
                positive_bit = 1 if target[positive, bit] >= 0 else -1
                negative_bit = 1 if target[negative, bit] >= 0 else -1
                value = source[s, best_sense, bit] + positive_bit - negative_bit
                if value > SATURATION:
                    value = SATURATION
                elif value < -SATURATION:
                    value = -SATURATION
                source[s, best_sense, bit] = value
                value = target[positive, bit] + old_source
                if value > SATURATION:
                    value = SATURATION
                elif value < -SATURATION:
                    value = -SATURATION
                target[positive, bit] = value
                value = target[negative, bit] - old_source
                if value > SATURATION:
                    value = SATURATION
                elif value < -SATURATION:
                    value = -SATURATION
                target[negative, bit] = value
    return source, target, support, updates


def learned_scores(source, target, support, records, word_id):
    scores = []
    fires = []
    for _digest, _previous, source_word, _answer, candidates in records:
        source_key = g289.g288.word_key(source_word)
        candidate_keys = [g289.g288.word_key(word) for word in candidates]
        if source_key not in word_id or any(key not in word_id for key in candidate_keys):
            scores.append([0] * len(candidates))
            fires.append(False)
            continue
        sid = word_id[source_key]
        if np.any(support[sid] == 0):
            scores.append([0] * len(candidates))
            fires.append(False)
            continue
        candidate_ids = np.asarray([word_id[key] for key in candidate_keys], dtype=np.int32)
        target_sign = np.where(target[candidate_ids] >= 0, 1, -1).astype(np.int16)
        winners = []
        accumulated = np.zeros(len(candidates), dtype=np.int32)
        for sense in range(SENSES):
            source_sign = np.where(source[sid, sense] >= 0, 1, -1).astype(np.int16)
            values = target_sign @ source_sign
            accumulated += values
            maximum = int(values.max())
            leaders = np.flatnonzero(values == maximum)
            winners.append(int(leaders[0]) if len(leaders) == 1 else -1)
        fire = winners[0] >= 0 and winners[0] == winners[1]
        scores.append(accumulated.tolist() if fire else [0] * len(candidates))
        fires.append(fire)
    return scores, fires


def choose(scores, candidates):
    maximum = max(scores)
    leaders = [index for index, value in enumerate(scores) if value == maximum]
    return candidates[leaders[0]] if maximum > 0 and len(leaders) == 1 else None


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    raw_vocabulary, raw_word_id, raw_frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(raw_vocabulary, raw_frequency)
    raw_graph = g271.build_graph(train_rows, raw_word_id)
    records = g283.make_queries(test_rows, raw_graph, nearby, raw_word_id)
    raw_records = [
        (digest, source_word, target_word, candidates)
        for digest, _previous, source_word, target_word, candidates in records
    ]
    channels = g281.build_channel_profiles(train_rows, raw_word_id)
    output_profiles = channels[g281.OUTPUT_CHANNEL]
    raw_output = g281.output_matrix(output_profiles, raw_word_id)
    raw_state = g281.state_matrix(
        channels, output_profiles, raw_word_id, output_only=True
    )
    base_outcomes, base_scores = g281.evaluate_matrix(
        raw_state, raw_output, raw_records, raw_word_id
    )

    vocabulary, word_id, frequency, matrix, events = g289.build_bit_graph(train_rows)
    source_initial = balanced_initial(vocabulary, b"GLIM290SOURCE")
    target_initial = balanced_initial(vocabulary, b"GLIM290TARGET")
    rows, positives, negatives = edge_order_and_negatives(
        matrix, vocabulary, frequency
    )
    source, target, support, updates = train_local(
        source_initial, target_initial, rows, positives, negatives
    )
    model_scores, eligible = learned_scores(source, target, support, records, word_id)

    outcomes = {"낱말기준": base_outcomes, "다뜻이진결": []}
    active_model = []
    active_base = []
    groups = []
    fires = 0
    for index, record in enumerate(records):
        digest, _previous, _source, answer, candidates = record
        base_prediction = choose(base_scores[index], candidates)
        model_prediction = choose(model_scores[index], candidates) if eligible[index] else None
        fire = model_prediction is not None
        fires += int(fire)
        prediction = model_prediction if fire else base_prediction
        outcomes["다뜻이진결"].append(int(prediction == answer))
        if fire:
            active_model.append(int(model_prediction == answer))
            active_base.append(int(base_prediction == answer))
        groups.append(digest)

    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    gain = accuracies["다뜻이진결"] - accuracies["낱말기준"]
    early_stop = gain < 1.0
    direct_leaks = sum(
        int((record[2], candidate) in raw_graph["seen_pairs"])
        for record in records for candidate in record[4]
    )
    payload = {
        "code_version": "GLIM3_290P_LOCAL_COMPETITIVE_BINARY_SEMANTICS_V1",
        "verdict": (
            "GLIM3_290P_STAGE1_DEVELOPMENT_FAIL"
            if early_stop else "GLIM3_290P_STAGE1_CONTROL_REQUIRED"
        ),
        "split_audit": split_audit,
        "raw_vocabulary": len(raw_vocabulary),
        "glim_word_keys": len(vocabulary),
        "connection_events": events,
        "positive_edges": len(rows),
        "updates": int(updates),
        "update_rate": float(updates / max(1, len(rows))),
        "both_senses_used_words": int(np.sum(np.all(support > 0, axis=1))),
        "queries": len(records),
        "fires": fires,
        "fire_rate": fires / len(records),
        "direct_candidate_leaks": direct_leaks,
        "accuracy_percent": accuracies,
        "active_accuracy_percent": {
            "낱말기준": accuracy(active_base) if active_base else 0.0,
            "다뜻이진결": accuracy(active_model) if active_model else 0.0,
        },
        "delta_percent_points": {"main_vs_base": gain},
        "early_stop_before_controls": early_stop,
        "stage1_gates": {
            "G1_base_exact_and_direct_leak_zero": (
                abs(accuracies["낱말기준"] - 53.20388349514563) < 1e-12
                and direct_leaks == 0
            ),
            "G2_fire_rate_ge_10pct": fires / len(records) >= 0.10,
            "G3_gain_ge_1pp_for_controls": gain >= 1.0,
        },
        "claim_boundary": [
            "외부8 개발판 1단계의 국소 다뜻 이진 파라미터",
            "뒤섞기 미실행이면 기전 인과주장도 하지 않음",
            "자유생성·101·packed-XNOR 주장이 아님",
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
        "updates": result["updates"],
        "both_senses_used_words": result["both_senses_used_words"],
        "accuracy_percent": result["accuracy_percent"],
        "active_accuracy_percent": result["active_accuracy_percent"],
        "fire_rate": result["fire_rate"],
        "delta_percent_points": result["delta_percent_points"],
        "stage1_gates": result["stage1_gates"],
    }, ensure_ascii=False))
