#!/usr/bin/env python3
"""GLIM3 286P: 두 가운데 증거의 공동재현을 겹치는 불 인자로 학습한다."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_EXTERNAL8 as g281
import GLIM3_283P_EXACT_CONTEXT_STATE_CCTC_EXTERNAL8 as g283
import GLIM3_285P_IDEMPOTENT_RECTANGLE_CLOSURE as g285


RESULTS = Path("glim3_286p_pair_evidence_overlap_factor_results.json")
CONTROL_SEEDS = (286_501, 286_502, 286_503)


def factor_scores(graph, source, candidates, permutation=None):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    source_profile = {
        bridge: value for bridge, value in profiles[source].items()
        if len(inverse[bridge]) <= 3_000
    }
    source_keys = set(source_profile)
    output = {}
    for candidate in candidates:
        best_by_factor = {}
        for donor in inverse.get(candidate, ()):
            if donor == source:
                continue
            witness_donor = permutation[donor] if permutation is not None else donor
            donor_profile = profiles.get(witness_donor, {})
            shared = sorted(
                word for word in source_keys.intersection(donor_profile)
                if word != candidate
            )
            if len(shared) < 2:
                continue
            output_strength = profiles[donor][candidate]
            for left, right in itertools.combinations(shared, 2):
                value = min(
                    source_profile[left], donor_profile[left],
                    source_profile[right], donor_profile[right],
                    output_strength,
                )
                key = (left, right)
                if value > best_by_factor.get(key, 0):
                    best_by_factor[key] = value
        output[candidate] = sum(best_by_factor.values())
    return output


def unique_positive(scores, candidates):
    maximum = max(scores[word] for word in candidates)
    leaders = [word for word in candidates if scores[word] == maximum]
    return leaders[0] if maximum > 0 and len(leaders) == 1 else None


def accuracy(values):
    return 100.0 * sum(values) / len(values)


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    records5 = g283.make_queries(test_rows, graph, nearby, word_id)
    records = [
        (digest, source, target, candidates)
        for digest, _previous, source, target, candidates in records5
    ]
    leaks = sum(
        (source, candidate) in graph["seen_pairs"]
        for _digest, source, _target, candidates in records
        for candidate in candidates
    )
    if leaks:
        raise AssertionError(("후보 직접쌍 누출", leaks))

    channels = g281.build_channel_profiles(train_rows, word_id)
    profiles = channels[g281.OUTPUT_CHANNEL]
    if profiles != graph["profiles"]:
        raise AssertionError("오른쪽1 연결표 불일치")
    state = g281.state_matrix(channels, profiles, word_id, output_only=True)
    base_output = g281.output_matrix(profiles, word_id)
    base_outcomes, base_scores = g281.evaluate_matrix(
        state, base_output, records, word_id
    )

    main_outcomes = []
    main_scores = []
    groups = []
    order_changes = 0
    unique_answers = 0
    for index, (digest, source, target, candidates) in enumerate(records):
        scores = factor_scores(graph, source, candidates)
        ordered = [scores[word] for word in candidates]
        main_scores.append(ordered)
        prediction = unique_positive(scores, candidates)
        main_outcomes.append(int(prediction == target))
        unique_answers += int(prediction is not None)
        order_changes += int(
            tuple(sorted(range(8), key=lambda i: (-ordered[i], i)))
            != tuple(sorted(range(8), key=lambda i: (-base_scores[index][i], i)))
        )
        groups.append(digest)

    outcomes = {"기준": base_outcomes, "쌍증거인자": main_outcomes}
    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "쌍증거인자", "기준", 286_700
    )
    gain_base = accuracies["쌍증거인자"] - accuracies["기준"]
    baseline_gate = gain_base >= 1.0 and boot_base["ci95"][0] > 0
    controls = {}
    control_accuracy = {}
    strongest = None
    gain_control = None
    single_accuracy = None
    boot_control = {"status": "NOT_RUN_BASELINE_GATE_FAILED"}
    if baseline_gate:
        profile_words = list(profiles)
        permutations = {}
        for seed in CONTROL_SEEDS:
            indices, _fixed = b253.frequency_matched_permutation(
                profile_words, frequency, seed
            )
            permutations[str(seed)] = {
                word: profile_words[int(indices[index])]
                for index, word in enumerate(profile_words)
            }
        single_outcomes = []
        controls = {seed: [] for seed in permutations}
        for _digest, source, target, candidates in records:
            single = g285.rectangle_scores(graph, source, candidates)
            single_outcomes.append(
                int(unique_positive(single, candidates) == target)
            )
            for seed, permutation in permutations.items():
                scores = factor_scores(
                    graph, source, candidates, permutation=permutation
                )
                controls[seed].append(
                    int(unique_positive(scores, candidates) == target)
                )
        single_accuracy = accuracy(single_outcomes)
        control_accuracy = {
            seed: accuracy(values) for seed, values in controls.items()
        }
        strongest = max(control_accuracy, key=control_accuracy.get)
        control_name = f"인자결속뒤섞기_{strongest}"
        boot_control = g244.sentence_bootstrap(
            {"쌍증거인자": main_outcomes, control_name: controls[strongest]},
            groups, "쌍증거인자", control_name, 286_701,
        )
        gain_control = accuracies["쌍증거인자"] - control_accuracy[strongest]

    order_change_rate = order_changes / len(records)
    answer_rate = unique_answers / len(records)
    gates = {
        "G1_base_exact_and_leak_zero": (
            abs(accuracies["기준"] - 53.20388349514563) < 1e-12 and leaks == 0
        ),
        "G2_gain_over_base": baseline_gate,
        "G3_gain_over_single": (
            single_accuracy is not None
            and accuracies["쌍증거인자"] - single_accuracy >= 1.0
        ),
        "G4_gain_over_control": (
            gain_control is not None and gain_control >= 5.0
            and boot_control["ci95"][0] > 0
        ),
        "G5_activation": order_change_rate >= 0.20 and answer_rate >= 0.80,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_286P_PAIR_EVIDENCE_OVERLAP_FACTOR_V1",
        "verdict": (
            "GLIM3_286P_PAIR_EVIDENCE_OVERLAP_FACTOR_DEVELOPMENT_PASS"
            if passed else
            "GLIM3_286P_PAIR_EVIDENCE_OVERLAP_FACTOR_DEVELOPMENT_FAIL"
        ),
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "queries": len(records),
        "candidate_pair_leaks": leaks,
        "accuracy_percent": accuracies,
        "single_evidence_accuracy_percent": single_accuracy,
        "control_accuracy_percent": control_accuracy,
        "strongest_control": strongest,
        "delta_percent_points": {
            "main_vs_base": gain_base,
            "main_vs_strongest_control": gain_control,
        },
        "bootstrap_vs_base": boot_base,
        "bootstrap_vs_control": boot_control,
        "order_change_rate": order_change_rate,
        "unique_answer_rate": answer_rate,
        "gates": gates,
        "claim_boundary": [
            "외부8 전 후보 직접미본 개발판의 정확 쌍증거 겹인자",
            "외부9 독립 재현 전 승격 아님",
            "자유생성·101·고정크기압축·packed-XNOR 주장이 아님",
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
        "single_evidence_accuracy_percent": result["single_evidence_accuracy_percent"],
        "control_accuracy_percent": result["control_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "order_change_rate": result["order_change_rate"],
        "unique_answer_rate": result["unique_answer_rate"],
        "gates": result["gates"],
    }, ensure_ascii=False))
