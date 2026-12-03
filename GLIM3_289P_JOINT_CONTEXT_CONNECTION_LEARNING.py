#!/usr/bin/env python3
"""GLIM3 289P: 두 GLIM58 낱말눈을 같은 대여자 칸에서 공동학습한다."""

from __future__ import annotations

import collections
import json
from pathlib import Path
import random

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_EXTERNAL8 as g281
import GLIM3_283P_EXACT_CONTEXT_STATE_CCTC_EXTERNAL8 as g283
import GLIM3_288P_CONTINUOUS_BITS_DISTANCE2_LEARNING as g288
import GLIM3_클로드_06_UNIFIED as c06
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


RESULTS = Path("glim3_289p_joint_context_connection_learning_results.json")
CONTROL_SEEDS = (289_501, 289_502, 289_503)
Q_SHIFT = 8
BATCH = 64


def q8_sparse(matrix):
    matrix = matrix.tocsr()
    matrix.data = matrix.data >> Q_SHIFT
    matrix.eliminate_zeros()
    return matrix


def build_bit_graph(rows):
    frequency = collections.Counter()
    keyed_rows = []
    for digest, sentence in rows:
        keys = [g288.word_key(word) for word in sentence]
        keyed_rows.append((digest, keys))
        frequency.update(key for key in keys if key is not None)
    vocabulary = [key for key, _count in frequency.most_common(c06.어휘상한)]
    word_id = {key: index for index, key in enumerate(vocabulary)}
    counts = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    row_sum = collections.Counter()
    total = 0
    for _digest, sentence in keyed_rows:
        for source, target in zip(sentence, sentence[1:]):
            if source in word_id and target in word_id:
                counts[source][target] += 1
                row_sum[source] += 1
                incoming[target] += 1
                total += 1
    rr, cc, vv = [], [], []
    for source, targets in counts.items():
        for target, count in targets.items():
            numerator = count * total
            denominator = row_sum[source] * incoming[target]
            if numerator > denominator:
                rr.append(word_id[source])
                cc.append(word_id[target])
                vv.append(q8_log2_ratio(numerator, denominator))
    matrix = coo_matrix(
        (np.asarray(vv, dtype=np.int64),
         (np.asarray(rr, dtype=np.int32), np.asarray(cc, dtype=np.int32))),
        shape=(len(vocabulary), len(vocabulary)), dtype=np.int64,
    ).tocsr()
    return vocabulary, word_id, frequency, matrix, total


def frequency_derangement(vocabulary, frequency, seed):
    bins = collections.defaultdict(list)
    for index, key in enumerate(vocabulary):
        bins[frequency[key].bit_length()].append(index)
    rng = random.Random(seed)
    mapping = np.arange(len(vocabulary), dtype=np.int32)
    fixed = 0
    for members in bins.values():
        rng.shuffle(members)
        if len(members) < 2:
            fixed += len(members)
            continue
        for position, index in enumerate(members):
            mapping[index] = members[(position + 1) % len(members)]
    return mapping, fixed


def remove_self(similarity, row_ids):
    values = np.asarray(
        similarity[np.arange(len(row_ids)), row_ids]
    ).reshape(-1)
    if np.any(values):
        similarity = similarity - csr_matrix(
            (values,
             (np.arange(len(row_ids), dtype=np.int32), row_ids)),
            shape=similarity.shape,
        )
    return similarity


def score_joint(matrix, records, word_id, previous_mapping=None):
    outputs = [[0] * len(record[4]) for record in records]
    active = []
    for index, record in enumerate(records):
        _digest, previous, source, _target, candidates = record
        previous_key = g288.word_key(previous) if previous is not None else None
        source_key = g288.word_key(source)
        candidate_keys = [g288.word_key(word) for word in candidates]
        if previous is not None and previous in candidates:
            continue
        if (
            previous_key not in word_id or source_key not in word_id
            or any(key not in word_id for key in candidate_keys)
        ):
            continue
        previous_id = word_id[previous_key]
        if previous_mapping is not None:
            previous_id = int(previous_mapping[previous_id])
        active.append((index, previous_id, word_id[source_key],
                       [word_id[key] for key in candidate_keys]))

    transpose = matrix.transpose().tocsr()
    for start in range(0, len(active), BATCH):
        batch = active[start:start+BATCH]
        previous_ids = np.asarray([item[1] for item in batch], dtype=np.int32)
        source_ids = np.asarray([item[2] for item in batch], dtype=np.int32)
        candidate_union = sorted({value for item in batch for value in item[3]})
        candidate_pos = {value: index for index, value in enumerate(candidate_union)}

        donor_union = np.unique(matrix[:, candidate_union].nonzero()[0]).astype(np.int32)
        if donor_union.size == 0:
            continue
        previous_similarity = q8_sparse(matrix[previous_ids] @ transpose)
        previous_similarity = remove_self(previous_similarity, previous_ids)
        previous_prediction = (previous_similarity @ matrix[:, donor_union]).toarray()
        previous_prediction >>= Q_SHIFT

        current_similarity = q8_sparse(matrix[source_ids] @ transpose)
        current_similarity = remove_self(current_similarity, source_ids)
        current_values = current_similarity[:, donor_union].toarray()
        joint = (previous_prediction * current_values) >> Q_SHIFT
        score_union = joint @ matrix[donor_union][:, candidate_union]
        score_union >>= Q_SHIFT
        for row, item in enumerate(batch):
            record_index = item[0]
            outputs[record_index] = [
                int(score_union[row, candidate_pos[value]]) for value in item[3]
            ]
    return outputs, len(active)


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
        (digest, source, target, candidates)
        for digest, _previous, source, target, candidates in records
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

    vocabulary, word_id, frequency, matrix, events = build_bit_graph(train_rows)
    decoded = [g288.decode_key(key) for key in vocabulary]
    decode_failures = sum(g288.word_key(word) != key for word, key in zip(decoded, vocabulary))
    collision_count = len(vocabulary) - len(set(vocabulary))
    mappings = {}
    fixed = {}
    for seed in CONTROL_SEEDS:
        mappings[str(seed)], fixed[str(seed)] = frequency_derangement(
            vocabulary, frequency, seed
        )

    main_scores, eligible = score_joint(matrix, records, word_id)
    control_scores = {
        seed: score_joint(matrix, records, word_id, mapping)[0]
        for seed, mapping in mappings.items()
    }
    outcomes = {"낱말기준": base_outcomes, "두눈공동": []}
    controls = {seed: [] for seed in mappings}
    active_main = []
    active_base = []
    active_control = {seed: [] for seed in mappings}
    fires = 0
    control_fires = collections.Counter()
    groups = []
    for index, record in enumerate(records):
        digest, _previous, _source, target, candidates = record
        base_prediction = choose(base_scores[index], candidates)
        main_prediction = choose(main_scores[index], candidates)
        fire = main_prediction is not None
        fires += int(fire)
        final = main_prediction if fire else base_prediction
        outcomes["두눈공동"].append(int(final == target))
        if fire:
            active_main.append(int(main_prediction == target))
            active_base.append(int(base_prediction == target))
        for seed in mappings:
            control_prediction = choose(control_scores[seed][index], candidates)
            control_fires[seed] += int(control_prediction is not None)
            controls[seed].append(int(
                (control_prediction if control_prediction is not None else base_prediction)
                == target
            ))
            if fire:
                active_control[seed].append(int(control_prediction == target))
        groups.append(digest)

    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {seed: accuracy(values) for seed, values in controls.items()}
    strongest = max(control_accuracy, key=control_accuracy.get)
    active_accuracy = {
        "낱말기준": accuracy(active_base) if active_base else 0.0,
        "두눈공동": accuracy(active_main) if active_main else 0.0,
        **{
            f"뒤섞기_{seed}": accuracy(values) if values else 0.0
            for seed, values in active_control.items()
        },
    }
    main_gain = accuracies["두눈공동"] - accuracies["낱말기준"]
    control_gain = accuracies["두눈공동"] - control_accuracy[strongest]
    control_name = f"뒤섞기_{strongest}"
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "두눈공동", "낱말기준", 289_700
    )
    boot_control = g244.sentence_bootstrap(
        {"두눈공동": outcomes["두눈공동"], control_name: controls[strongest]},
        groups, "두눈공동", control_name, 289_701,
    )
    direct_leaks = sum(
        int((record[2], candidate) in raw_graph["seen_pairs"])
        for record in records for candidate in record[4]
    )
    fire_rate = fires / len(records)
    gates = {
        "G1_exact_bit_keys": collision_count == 0 and decode_failures == 0,
        "G2_base_exact_and_direct_leak_zero": (
            abs(accuracies["낱말기준"] - 53.20388349514563) < 1e-12
            and direct_leaks == 0
        ),
        "G3_fire_rate_ge_10pct": fire_rate >= 0.10,
        "G4_gain_over_base": main_gain >= 1.0 and boot_base["ci95"][0] > 0,
        "G5_gain_over_control": control_gain >= 1.0 and boot_control["ci95"][0] > 0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_289P_JOINT_CONTEXT_CONNECTION_LEARNING_V1",
        "verdict": (
            "GLIM3_289P_JOINT_CONTEXT_CONNECTION_DEVELOPMENT_PASS"
            if passed else "GLIM3_289P_JOINT_CONTEXT_CONNECTION_DEVELOPMENT_FAIL"
        ),
        "split_audit": split_audit,
        "raw_vocabulary": len(raw_vocabulary),
        "glim_word_keys": len(vocabulary),
        "bit_key_collisions": collision_count,
        "bit_key_decode_failures": decode_failures,
        "connection_events": events,
        "connection_nonzero": int(matrix.nnz),
        "queries": len(records),
        "eligible_queries": eligible,
        "direct_candidate_leaks": direct_leaks,
        "accuracy_percent": accuracies,
        "active_accuracy_percent": active_accuracy,
        "control_accuracy_percent": control_accuracy,
        "strongest_control": strongest,
        "activation": {
            "main_fires": fires,
            "main_rate": fire_rate,
            "control_fires": dict(control_fires),
            "control_rates": {
                seed: count / len(records) for seed, count in control_fires.items()
            },
        },
        "delta_percent_points": {
            "main_vs_base": main_gain,
            "main_vs_strongest_control": control_gain,
        },
        "bootstrap_vs_base": boot_base,
        "bootstrap_vs_control": boot_control,
        "control_fixed_points": fixed,
        "gates": gates,
        "claim_boundary": [
            "외부8 전 후보 직접미본 개발판의 GLIM58 두 낱말 공동연결",
            "외부9 독립 재현 전 승격 아님",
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
        "accuracy_percent": result["accuracy_percent"],
        "active_accuracy_percent": result["active_accuracy_percent"],
        "activation": result["activation"],
        "delta_percent_points": result["delta_percent_points"],
        "gates": result["gates"],
    }, ensure_ascii=False))
