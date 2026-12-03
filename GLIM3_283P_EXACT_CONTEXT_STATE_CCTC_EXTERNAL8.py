#!/usr/bin/env python3
"""GLIM3 283P: (앞낱말,현재낱말) 정확 사용상태 위에서 무손실 CCTC를 실행한다."""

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
import GLIM3_클로드_06_UNIFIED as c06
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


RESULTS = Path("glim3_283p_exact_context_state_cctc_external8_results.json")
CONTROL_SEEDS = (283_501, 283_502, 283_503)
QUERY_SEED = 266_001
REBUILD_SEED = 279_001


def build_context_state(rows, word_id):
    counts = collections.defaultdict(collections.Counter)
    incoming = collections.Counter()
    row_sum = collections.Counter()
    total = 0
    for _digest, sentence in rows:
        for index in range(1, len(sentence) - 1):
            previous, current, target = sentence[index-1:index+2]
            if previous not in word_id or current not in word_id or target not in word_id:
                continue
            state = (previous, current)
            counts[state][target] += 1
            row_sum[state] += 1
            incoming[target] += 1
            total += 1
    profiles = {}
    for state, targets in counts.items():
        profile = {}
        for target, count in targets.items():
            numerator = count * total
            denominator = row_sum[state] * incoming[target]
            if numerator > denominator:
                profile[target] = q8_log2_ratio(numerator, denominator)
        if profile:
            profiles[state] = profile
    states = sorted(profiles)
    state_id = {state: index for index, state in enumerate(states)}
    rows_i = []
    cols_i = []
    values = []
    for state, profile in profiles.items():
        row = state_id[state]
        for target, value in profile.items():
            rows_i.append(row)
            cols_i.append(word_id[target])
            values.append(value)
    rows_i = np.asarray(rows_i, dtype=np.int32)
    cols_i = np.asarray(cols_i, dtype=np.int32)
    values = np.asarray(values, dtype=np.int64)
    output = coo_matrix(
        (values, (rows_i, cols_i)),
        shape=(len(states), len(word_id)), dtype=np.int64,
    ).tocsr()
    column_counts = np.bincount(cols_i, minlength=len(word_id))
    keep = column_counts[cols_i] <= 3_000
    similarity = coo_matrix(
        (values[keep], (rows_i[keep], cols_i[keep])),
        shape=(len(states), len(word_id)), dtype=np.int64,
    ).tocsr()
    return profiles, states, state_id, similarity, output


def make_queries(test_rows, graph, nearby, word_id):
    rng = random.Random(QUERY_SEED)
    queries = []
    for sentence_hash, sentence in test_rows:
        for index, (source, target) in enumerate(zip(sentence, sentence[1:])):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in graph["profiles"]
            if registered and (source, target) in graph["seen_pairs"]:
                continue
            previous = sentence[index-1] if index > 0 else None
            queries.append((sentence_hash, previous, source, target, registered))
    rng.shuffle(queries)
    queries = queries[:g271.TEST_QUERY_LIMIT]
    registered_rows = []
    for sentence_hash, previous, source, target, registered in queries:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        old_candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(old_candidates)
        if registered:
            registered_rows.append((sentence_hash, previous, source, target))

    rebuild = random.Random(REBUILD_SEED)
    records = []
    for sentence_hash, previous, source, target in registered_rows:
        pool = [
            word for word in nearby(target)
            if word != target and (source, word) not in graph["seen_pairs"]
        ]
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rebuild.sample(pool, c06.후보수 - 1)
        rebuild.shuffle(candidates)
        records.append((sentence_hash, previous, source, target, candidates))
    return records


def context_scores(similarity, output, qids, records, word_id, batch_size=96):
    scores_all = [[0] * len(record[4]) for record in records]
    active_indices = [index for index, qid in enumerate(qids) if qid is not None]
    transpose = similarity.transpose().tocsr()
    for start in range(0, len(active_indices), batch_size):
        indices = active_indices[start:start + batch_size]
        state_rows = np.asarray([qids[index] for index in indices], dtype=np.int32)
        candidate_union = sorted({
            word_id[word] for index in indices for word in records[index][4]
        })
        union_pos = {value: pos for pos, value in enumerate(candidate_union)}
        shared = similarity[state_rows] @ transpose
        self_values = np.asarray(
            shared[np.arange(len(indices)), state_rows]
        ).reshape(-1)
        if np.any(self_values):
            shared = shared - csr_matrix(
                (self_values,
                 (np.arange(len(indices), dtype=np.int32), state_rows)),
                shape=shared.shape,
            )
        values = (shared @ output[:, candidate_union]).toarray()
        for row, index in enumerate(indices):
            scores_all[index] = [
                int(values[row, union_pos[word_id[word]]])
                for word in records[index][4]
            ]
    return scores_all


def choose(scores, candidates):
    maximum = max(scores)
    leaders = [index for index, value in enumerate(scores) if value == maximum]
    return candidates[leaders[0]] if maximum > 0 and len(leaders) == 1 else None


def state_permutations(states, seeds):
    groups = collections.defaultdict(list)
    for index, (_previous, current) in enumerate(states):
        groups[current].append(index)
    outputs = {}
    fixed = {}
    for seed in seeds:
        rng = random.Random(seed)
        mapping = list(range(len(states)))
        count = 0
        for members in groups.values():
            if len(members) < 2:
                count += len(members)
                continue
            order = members.copy()
            rng.shuffle(order)
            for position, index in enumerate(order):
                mapping[index] = order[(position + 1) % len(order)]
        outputs[str(seed)] = mapping
        fixed[str(seed)] = count
    return outputs, fixed


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    records = make_queries(test_rows, graph, nearby, word_id)
    word_records = [
        (sentence_hash, source, target, candidates)
        for sentence_hash, _previous, source, target, candidates in records
    ]
    channel_profiles = g281.build_channel_profiles(train_rows, word_id)
    output_profiles = channel_profiles[g281.OUTPUT_CHANNEL]
    word_output = g281.output_matrix(output_profiles, word_id)
    word_state = g281.state_matrix(
        channel_profiles, output_profiles, word_id, output_only=True
    )
    base_outcomes, base_scores = g281.evaluate_matrix(
        word_state, word_output, word_records, word_id
    )

    profiles, states, state_id, similarity, state_output = build_context_state(
        train_rows, word_id
    )
    qids = [
        state_id.get((previous, source)) if previous is not None else None
        for _hash, previous, source, _target, _candidates in records
    ]
    direct_leaks = 0
    for qid, record in zip(qids, records):
        if qid is None:
            continue
        for candidate in record[4]:
            direct_leaks += int(state_output[qid, word_id[candidate]] != 0)
    if direct_leaks:
        raise AssertionError(("문맥상태 직접쌍 누출", direct_leaks))

    main_scores = context_scores(similarity, state_output, qids, records, word_id)
    mappings, fixed_points = state_permutations(states, CONTROL_SEEDS)
    control_scores = {
        seed: context_scores(
            similarity, state_output,
            [mapping[qid] if qid is not None else None for qid in qids],
            records, word_id,
        )
        for seed, mapping in mappings.items()
    }

    outcomes = {"낱말기준": base_outcomes, "문맥상태복귀": []}
    controls = {seed: [] for seed in mappings}
    main_active = []
    base_active = []
    control_active_hits = {seed: [] for seed in mappings}
    main_fires = 0
    control_fires = collections.Counter()
    groups = []
    active_groups = []
    for index, record in enumerate(records):
        _hash, _previous, _source, target, candidates = record
        base_prediction = choose(base_scores[index], candidates)
        main_prediction = choose(main_scores[index], candidates)
        fire = main_prediction is not None
        main_fires += int(fire)
        final = main_prediction if fire else base_prediction
        outcomes["문맥상태복귀"].append(int(final == target))
        if fire:
            main_active.append(int(main_prediction == target))
            base_active.append(int(base_prediction == target))
            active_groups.append(record[0])
        for seed in mappings:
            prediction = choose(control_scores[seed][index], candidates)
            control_fires[seed] += int(prediction is not None)
            controls[seed].append(
                int((prediction if prediction is not None else base_prediction) == target)
            )
            if fire:
                control_active_hits[seed].append(int(prediction == target))
        groups.append(record[0])

    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {seed: accuracy(values) for seed, values in controls.items()}
    strongest = max(control_accuracy, key=control_accuracy.get)
    active_accuracy = {
        "낱말기준": accuracy(base_active),
        "문맥상태": accuracy(main_active),
        **{f"뒤섞기_{seed}": accuracy(values) for seed, values in control_active_hits.items()},
    }
    gain_base = accuracies["문맥상태복귀"] - accuracies["낱말기준"]
    active_gain = active_accuracy["문맥상태"] - active_accuracy["낱말기준"]
    gain_control = accuracies["문맥상태복귀"] - control_accuracy[strongest]
    active_control_gain = (
        active_accuracy["문맥상태"] - active_accuracy[f"뒤섞기_{strongest}"]
    )
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "문맥상태복귀", "낱말기준", 283_700
    )
    control_name = f"문맥귀속뒤섞기_{strongest}"
    boot_control = g244.sentence_bootstrap(
        {"문맥상태복귀": outcomes["문맥상태복귀"],
         control_name: controls[strongest]},
        groups, "문맥상태복귀", control_name, 283_701,
    )
    main_rate = main_fires / len(records)
    strongest_rate = control_fires[strongest] / len(records)
    gates = {
        "G1_base_exact_and_no_leak": (
            abs(accuracies["낱말기준"] - 53.20388349514563) < 1e-12
            and direct_leaks == 0
        ),
        "G2_context_fire_rate_ge_20pct": main_rate >= 0.20,
        "G3_gain_over_base": (
            gain_base >= 1.0 and active_gain >= 3.0
            and boot_base["ci95"][0] > 0
        ),
        "G4_gain_over_control": (
            gain_control >= 1.0 and active_control_gain >= 2.0
            and boot_control["ci95"][0] > 0
        ),
        "G5_control_fire_rate_matched": abs(main_rate - strongest_rate) <= 0.05,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_283P_EXACT_CONTEXT_STATE_CCTC_EXTERNAL8_V1",
        "verdict": (
            "GLIM3_283P_EXACT_CONTEXT_STATE_CCTC_DEVELOPMENT_PASS"
            if passed else "GLIM3_283P_EXACT_CONTEXT_STATE_CCTC_DEVELOPMENT_FAIL"
        ),
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "context_states": len(states),
        "context_edges": int(state_output.nnz),
        "queries": len(records),
        "direct_context_candidate_leaks": direct_leaks,
        "accuracy_percent": accuracies,
        "active_accuracy_percent": active_accuracy,
        "control_accuracy_percent": control_accuracy,
        "strongest_control": strongest,
        "activation": {
            "main_fires": main_fires,
            "main_rate": main_rate,
            "control_fires": dict(control_fires),
            "control_rates": {
                seed: count / len(records) for seed, count in control_fires.items()
            },
        },
        "delta_percent_points": {
            "main_vs_base": gain_base,
            "active_main_vs_base": active_gain,
            "main_vs_strongest_control": gain_control,
            "active_main_vs_strongest_control": active_control_gain,
        },
        "bootstrap_vs_base": boot_base,
        "bootstrap_vs_control": boot_control,
        "state_shuffle_fixed_singletons": fixed_points,
        "gates": gates,
        "claim_boundary": [
            "외부8 전 후보 직접미본 개발판의 정확 앞문맥 사용상태 연결",
            "외부10 독립 재현 전 승격 아님",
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
        "context_states": result["context_states"],
        "accuracy_percent": result["accuracy_percent"],
        "active_accuracy_percent": result["active_accuracy_percent"],
        "activation": result["activation"],
        "delta_percent_points": result["delta_percent_points"],
        "gates": result["gates"],
    }, ensure_ascii=False))
