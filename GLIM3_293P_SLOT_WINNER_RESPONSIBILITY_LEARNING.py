#!/usr/bin/env python3
"""GLIM3 293P: 여덟 GLIM58 슬롯 중 승자에게만 목표연결 책임을 학습한다."""

from __future__ import annotations

import collections
import json
from pathlib import Path
import random

import numpy as np
from numba import njit

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_EXTERNAL8 as g281
import GLIM3_292P_COMMON_SCALE_RECURRENT_CONTEXT_ORACLE as g292
import GLIM3_288P_CONTINUOUS_BITS_DISTANCE2_LEARNING as g288


RESULTS = Path("glim3_293p_slot_winner_responsibility_learning_results.json")
SLOTS = 8
CONTROL_SEEDS = (293_501, 293_502, 293_503)


def key_corpus(rows):
    frequency = collections.Counter()
    keyed = []
    for digest, sentence in rows:
        words = [g288.word_key(word) for word in sentence]
        keyed.append((digest, words))
        frequency.update(word for word in words if word is not None)
    vocabulary = [word for word, _ in frequency.most_common(30_000)]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    flat = []
    for _digest, sentence in keyed:
        flat.extend(word_id.get(word, -2) if word is not None else -2 for word in sentence)
        flat.append(-1)
    return vocabulary, word_id, frequency, np.asarray(flat, dtype=np.int32)


@njit(cache=True)
def window_pair_keys(flat, size):
    output = np.empty(len(flat) * SLOTS, dtype=np.uint64)
    recent = np.full(SLOTS, -1, dtype=np.int32)
    used = 0
    count = 0
    for target in flat:
        if target == -1:
            recent[:] = -1
            used = 0
            continue
        if target < 0:
            recent[:] = -1
            used = 0
            continue
        for position in range(used):
            source = recent[position]
            if source >= 0 and source != target:
                output[count] = np.uint64(source) * np.uint64(size) + np.uint64(target)
                count += 1
        if used < SLOTS:
            for position in range(used, 0, -1):
                recent[position] = recent[position-1]
            used += 1
        else:
            for position in range(SLOTS-1, 0, -1):
                recent[position] = recent[position-1]
        recent[0] = target
    return output[:count]


@njit(cache=True)
def find_key(keys, value):
    left = 0
    right = len(keys)
    while left < right:
        middle = (left + right) // 2
        if keys[middle] < value:
            left = middle + 1
        else:
            right = middle
    if left < len(keys) and keys[left] == value:
        return left
    return -1


@njit(cache=True)
def responsibility_keys(flat, size, pair_keys, pair_counts, row_sum):
    output = np.empty(len(flat), dtype=np.uint64)
    recent = np.full(SLOTS, -1, dtype=np.int32)
    used = 0
    out_count = 0
    for target in flat:
        if target == -1 or target < 0:
            recent[:] = -1
            used = 0
            continue
        best_source = -1
        best_count = 0
        best_row = 1
        tied = False
        for position in range(used):
            source = recent[position]
            if source < 0 or source == target:
                continue
            key = np.uint64(source) * np.uint64(size) + np.uint64(target)
            index = find_key(pair_keys, key)
            if index < 0:
                continue
            count = int(pair_counts[index])
            row = int(row_sum[source])
            left = count * best_row
            right = best_count * row
            if best_source < 0 or left > right:
                best_source = source
                best_count = count
                best_row = row
                tied = False
            elif left == right:
                tied = True
        if best_source >= 0 and not tied:
            output[out_count] = np.uint64(best_source) * np.uint64(size) + np.uint64(target)
            out_count += 1
        if used < SLOTS:
            for position in range(used, 0, -1):
                recent[position] = recent[position-1]
            used += 1
        else:
            for position in range(SLOTS-1, 0, -1):
                recent[position] = recent[position-1]
        recent[0] = target
    return output[:out_count]


def count_table(keys, size):
    unique, counts = np.unique(keys, return_counts=True)
    counts = counts.astype(np.uint32)
    sources = (unique // np.uint64(size)).astype(np.int32)
    targets = (unique % np.uint64(size)).astype(np.int32)
    row_sum = np.bincount(sources, weights=counts, minlength=size).astype(np.uint64)
    incoming = np.bincount(targets, weights=counts, minlength=size).astype(np.uint64)
    return unique, counts, row_sum, incoming, int(counts.astype(np.uint64).sum())


def rational_candidate_scores(history, candidates, word_id, keys, counts, row_sum, incoming, total):
    source_ids = []
    candidate_set = set(candidates)
    for word in history[-SLOTS:]:
        if word in candidate_set:
            continue
        key = g288.word_key(word)
        index = word_id.get(key)
        if index is not None and index not in source_ids:
            source_ids.append(index)
    scores = []
    for candidate in candidates:
        target_id = word_id.get(g288.word_key(candidate))
        best = None
        if target_id is not None and incoming[target_id] > 0:
            for source_id in source_ids:
                key = np.uint64(source_id) * np.uint64(len(word_id)) + np.uint64(target_id)
                index = int(np.searchsorted(keys, key))
                if index >= len(keys) or keys[index] != key:
                    continue
                numerator = int(counts[index]) * total
                denominator = int(row_sum[source_id]) * int(incoming[target_id])
                if numerator <= denominator:
                    continue
                if best is None or numerator * best[1] > best[0] * denominator:
                    best = (numerator, denominator)
        scores.append(best)
    return scores


def choose_rational(scores, candidates):
    best_index = -1
    best = None
    tied = False
    for index, value in enumerate(scores):
        if value is None:
            continue
        if best is None or value[0] * best[1] > best[0] * value[1]:
            best = value
            best_index = index
            tied = False
        elif value[0] * best[1] == best[0] * value[1]:
            tied = True
    return candidates[best_index] if best_index >= 0 and not tied else None


def history_derangement(records, seed):
    bins = collections.defaultdict(list)
    for index, record in enumerate(records):
        bins[min(SLOTS, len(record[1]))].append(index)
    rng = random.Random(seed)
    mapping = list(range(len(records)))
    fixed = 0
    for members in bins.values():
        rng.shuffle(members)
        if len(members) < 2:
            fixed += len(members)
            continue
        for position, index in enumerate(members):
            mapping[index] = members[(position + 1) % len(members)]
    return mapping, fixed


def choose_base(scores, candidates):
    maximum = max(scores)
    leaders = [index for index, value in enumerate(scores) if value == maximum]
    return candidates[leaders[0]] if maximum > 0 and len(leaders) == 1 else None


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency, flat = key_corpus(train_rows)
    pair_events = window_pair_keys(flat, len(vocabulary))
    pair_keys, pair_counts, pair_row_sum, _pair_incoming, pair_total = count_table(
        pair_events, len(vocabulary)
    )
    responsibility_events = responsibility_keys(
        flat, len(vocabulary), pair_keys, pair_counts, pair_row_sum
    )
    resp_keys, resp_counts, resp_row_sum, resp_incoming, resp_total = count_table(
        responsibility_events, len(vocabulary)
    )

    raw_vocabulary, raw_word_id, raw_frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(raw_vocabulary, raw_frequency)
    raw_graph = g271.build_graph(train_rows, raw_word_id)
    records = g292.make_records(test_rows, raw_graph, nearby, raw_word_id)
    raw_records = [
        (digest, source, target, candidates)
        for digest, _history, source, target, candidates in records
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

    mappings = {}
    fixed = {}
    for seed in CONTROL_SEEDS:
        mappings[str(seed)], fixed[str(seed)] = history_derangement(records, seed)

    outcomes = {"낱말기준": base_outcomes, "승자책임": []}
    controls = {seed: [] for seed in mappings}
    active_main = []
    active_base = []
    active_control = {seed: [] for seed in mappings}
    fires = 0
    control_fires = collections.Counter()
    groups = []
    for index, record in enumerate(records):
        digest, history, _source, target, candidates = record
        base_prediction = choose_base(base_scores[index], candidates)
        scores = rational_candidate_scores(
            history[:-1], candidates, word_id, resp_keys, resp_counts,
            resp_row_sum, resp_incoming, resp_total,
        )
        main_prediction = choose_rational(scores, candidates)
        fire = main_prediction is not None
        fires += int(fire)
        outcomes["승자책임"].append(int(
            (main_prediction if fire else base_prediction) == target
        ))
        if fire:
            active_main.append(int(main_prediction == target))
            active_base.append(int(base_prediction == target))
        for seed, mapping in mappings.items():
            wrong_history = records[mapping[index]][1][:-1]
            wrong_scores = rational_candidate_scores(
                wrong_history, candidates, word_id, resp_keys, resp_counts,
                resp_row_sum, resp_incoming, resp_total,
            )
            prediction = choose_rational(wrong_scores, candidates)
            control_fires[seed] += int(prediction is not None)
            controls[seed].append(int(
                (prediction if prediction is not None else base_prediction) == target
            ))
            if fire:
                active_control[seed].append(int(prediction == target))
        groups.append(digest)

    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {seed: accuracy(values) for seed, values in controls.items()}
    strongest = max(control_accuracy, key=control_accuracy.get)
    main_gain = accuracies["승자책임"] - accuracies["낱말기준"]
    control_gain = accuracies["승자책임"] - control_accuracy[strongest]
    control_name = f"문맥뒤섞기_{strongest}"
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "승자책임", "낱말기준", 293_700
    )
    boot_control = g244.sentence_bootstrap(
        {"승자책임": outcomes["승자책임"], control_name: controls[strongest]},
        groups, "승자책임", control_name, 293_701,
    )
    direct_leaks = sum(
        int((record[2], candidate) in raw_graph["seen_pairs"])
        for record in records for candidate in record[4]
    )
    decoded = [g288.decode_key(key) for key in vocabulary]
    decode_failures = sum(g288.word_key(word) != key for word, key in zip(decoded, vocabulary))
    fire_rate = fires / len(records)
    gates = {
        "G1_exact_keys_and_direct_leak_zero": (
            len(vocabulary) == len(set(vocabulary)) and decode_failures == 0
            and direct_leaks == 0
        ),
        "G2_base_exact": abs(accuracies["낱말기준"] - 53.20388349514563) < 1e-12,
        "G3_fire_rate_ge_20pct": fire_rate >= 0.20,
        "G4_gain_over_base": main_gain >= 1.0 and boot_base["ci95"][0] > 0,
        "G5_gain_over_control": control_gain >= 1.0 and boot_control["ci95"][0] > 0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_293P_SLOT_WINNER_RESPONSIBILITY_LEARNING_V1",
        "verdict": (
            "GLIM3_293P_SLOT_WINNER_RESPONSIBILITY_DEVELOPMENT_PASS"
            if passed else "GLIM3_293P_SLOT_WINNER_RESPONSIBILITY_DEVELOPMENT_FAIL"
        ),
        "split_audit": split_audit,
        "glim_vocabulary": len(vocabulary),
        "pair_events": int(len(pair_events)),
        "pair_unique": int(len(pair_keys)),
        "responsibility_events": int(len(responsibility_events)),
        "responsibility_unique": int(len(resp_keys)),
        "queries": len(records),
        "direct_candidate_leaks": direct_leaks,
        "decode_failures": decode_failures,
        "accuracy_percent": accuracies,
        "active_accuracy_percent": {
            "낱말기준": accuracy(active_base) if active_base else 0.0,
            "승자책임": accuracy(active_main) if active_main else 0.0,
            **{
                f"문맥뒤섞기_{seed}": accuracy(values) if values else 0.0
                for seed, values in active_control.items()
            },
        },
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
            "외부8 전 후보 직접미본 개발판의 여덟 GLIM58 슬롯 승자책임 학습",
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
        "pair_events": result["pair_events"],
        "responsibility_events": result["responsibility_events"],
        "accuracy_percent": result["accuracy_percent"],
        "active_accuracy_percent": result["active_accuracy_percent"],
        "activation": result["activation"],
        "delta_percent_points": result["delta_percent_points"],
        "gates": result["gates"],
    }, ensure_ascii=False))
