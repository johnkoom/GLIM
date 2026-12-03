#!/usr/bin/env python3
"""GLIM3 288P: 연속 GLIM58 낱말주소 위에서 두 칸 문맥연결을 학습한다."""

from __future__ import annotations

import collections
import json
from pathlib import Path

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_EXTERNAL8 as g281
import GLIM3_283P_EXACT_CONTEXT_STATE_CCTC_EXTERNAL8 as g283
import GLIM3_클로드_06_UNIFIED as c06
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio
from glim_encoder import decode_syllable, encode_syllable


RESULTS = Path("glim3_288p_continuous_bits_distance2_learning_results.json")
CONTROL_SEEDS = (288_501, 288_502, 288_503)


def word_key(word: str):
    """한글 낱말을 길이·순서가 보존된 GLIM58 정수열로 바꾼다."""
    if not word:
        return None
    frames = []
    for character in word:
        try:
            bits = encode_syllable(character)
        except (TypeError, ValueError):
            return None
        if bits is None or len(bits) != 58:
            return None
        frames.append(int(bits, 2))
    return tuple(frames)


def decode_key(key):
    return "".join(decode_syllable(format(frame, "058b")) for frame in key)


def build_distance2(rows, vocabulary):
    allowed = set(vocabulary)
    counts = collections.defaultdict(collections.Counter)
    row_sum = collections.Counter()
    incoming = collections.Counter()
    total = 0
    for _digest, sentence in rows:
        for source, target in zip(sentence, sentence[2:]):
            if source not in allowed or target not in allowed:
                continue
            source_key = word_key(source)
            target_key = word_key(target)
            if source_key is None or target_key is None:
                continue
            counts[source_key][target_key] += 1
            row_sum[source_key] += 1
            incoming[target_key] += 1
            total += 1
    profiles = {}
    for source, targets in counts.items():
        profile = {}
        for target, count in targets.items():
            numerator = count * total
            denominator = row_sum[source] * incoming[target]
            if numerator > denominator:
                profile[target] = q8_log2_ratio(numerator, denominator)
        if profile:
            profiles[source] = profile
    return profiles, row_sum, total


def unique_positive(scores, candidates):
    maximum = max(scores)
    leaders = [index for index, value in enumerate(scores) if value == maximum]
    return candidates[leaders[0]] if maximum > 0 and len(leaders) == 1 else None


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    records = g283.make_queries(test_rows, graph, nearby, word_id)

    word_records = [
        (sentence_hash, source, target, candidates)
        for sentence_hash, _previous, source, target, candidates in records
    ]
    channels = g281.build_channel_profiles(train_rows, word_id)
    output_profiles = channels[g281.OUTPUT_CHANNEL]
    output = g281.output_matrix(output_profiles, word_id)
    state = g281.state_matrix(channels, output_profiles, word_id, output_only=True)
    base_outcomes, base_scores = g281.evaluate_matrix(
        state, output, word_records, word_id
    )

    profiles, row_sum, distance2_events = build_distance2(train_rows, vocabulary)
    pure_words = [word for word in vocabulary if word_key(word) is not None]
    key_to_word = {word_key(word): word for word in pure_words}
    collision_count = len(pure_words) - len(key_to_word)
    decode_failures = sum(decode_key(word_key(word)) != word for word in pure_words)

    permutations = {}
    fixed_points = {}
    for seed in CONTROL_SEEDS:
        permutation, fixed = b253.frequency_matched_permutation(
            vocabulary, frequency, seed
        )
        permutations[str(seed)] = permutation
        fixed_points[str(seed)] = fixed

    outcomes = {"낱말기준": base_outcomes, "글몸열두칸": []}
    controls = {seed: [] for seed in permutations}
    active_main = []
    active_base = []
    active_control = {seed: [] for seed in permutations}
    active_groups = []
    groups = []
    fires = 0
    control_fires = collections.Counter()
    excluded_past_repeat = 0
    bit_key_queries = 0
    for index, record in enumerate(records):
        sentence_hash, previous, _source, target, candidates = record
        base_prediction = unique_positive(base_scores[index], candidates)
        previous_key = word_key(previous) if previous is not None else None
        candidate_keys = [word_key(word) for word in candidates]
        if previous is not None and previous in candidates:
            previous_key = None
            excluded_past_repeat += 1
        bit_key_queries += int(
            previous_key is not None and all(key is not None for key in candidate_keys)
        )
        row = profiles.get(previous_key, {}) if previous_key is not None else {}
        lane_scores = [row.get(key, 0) if key is not None else 0 for key in candidate_keys]
        lane_prediction = unique_positive(lane_scores, candidates)
        fire = lane_prediction is not None
        fires += int(fire)
        prediction = lane_prediction if fire else base_prediction
        outcomes["글몸열두칸"].append(int(prediction == target))
        if fire:
            active_main.append(int(lane_prediction == target))
            active_base.append(int(base_prediction == target))
            active_groups.append(sentence_hash)

        previous_index = word_id.get(previous) if previous is not None else None
        for seed, permutation in permutations.items():
            if previous_index is None or previous_key is None:
                control_prediction = None
            else:
                wrong_word = vocabulary[int(permutation[previous_index])]
                wrong_row = profiles.get(word_key(wrong_word), {})
                wrong_scores = [
                    wrong_row.get(key, 0) if key is not None else 0
                    for key in candidate_keys
                ]
                control_prediction = unique_positive(wrong_scores, candidates)
            control_fires[seed] += int(control_prediction is not None)
            controls[seed].append(
                int((control_prediction if control_prediction is not None else base_prediction) == target)
            )
            if fire:
                active_control[seed].append(int(control_prediction == target))
        groups.append(sentence_hash)

    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    control_accuracy = {seed: accuracy(values) for seed, values in controls.items()}
    strongest = max(control_accuracy, key=control_accuracy.get)
    active_accuracy = {
        "낱말기준": accuracy(active_base) if active_base else 0.0,
        "글몸열두칸": accuracy(active_main) if active_main else 0.0,
        **{
            f"뒤섞기_{seed}": accuracy(values) if values else 0.0
            for seed, values in active_control.items()
        },
    }
    main_gain = accuracies["글몸열두칸"] - accuracies["낱말기준"]
    control_gain = accuracies["글몸열두칸"] - control_accuracy[strongest]
    control_name = f"뒤섞기_{strongest}"
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "글몸열두칸", "낱말기준", 288_700
    )
    boot_control = g244.sentence_bootstrap(
        {"글몸열두칸": outcomes["글몸열두칸"], control_name: controls[strongest]},
        groups, "글몸열두칸", control_name, 288_701,
    )
    fire_rate = fires / len(records)
    direct_leaks = sum(
        int((record[2], candidate) in graph["seen_pairs"])
        for record in records for candidate in record[4]
    )
    gates = {
        "G1_exact_bit_key": collision_count == 0 and decode_failures == 0,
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
        "code_version": "GLIM3_288P_CONTINUOUS_BITS_DISTANCE2_LEARNING_V1",
        "verdict": (
            "GLIM3_288P_CONTINUOUS_BITS_DISTANCE2_DEVELOPMENT_PASS"
            if passed else "GLIM3_288P_CONTINUOUS_BITS_DISTANCE2_DEVELOPMENT_FAIL"
        ),
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "pure_glim_word_keys": len(pure_words),
        "bit_key_collisions": collision_count,
        "bit_key_decode_failures": decode_failures,
        "distance2_events": distance2_events,
        "distance2_profiles": len(profiles),
        "queries": len(records),
        "bit_key_queries": bit_key_queries,
        "excluded_past_repeat": excluded_past_repeat,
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
        "control_fixed_points": fixed_points,
        "gates": gates,
        "claim_boundary": [
            "외부8 전 후보 직접미본 개발판의 순수한글 GLIM58 낱말열 두 칸 연결학습",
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
