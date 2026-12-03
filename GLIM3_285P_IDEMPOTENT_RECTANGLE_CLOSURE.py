#!/usr/bin/env python3
"""GLIM3 285P: 같은 가운데 증거를 한 번만 세는 max-min 겹사각형 잇셈."""

from __future__ import annotations

import json
from pathlib import Path

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_EXTERNAL8 as g281
import GLIM3_283P_EXACT_CONTEXT_STATE_CCTC_EXTERNAL8 as g283


RESULTS = Path("glim3_285p_idempotent_rectangle_closure_results.json")
CONTROL_SEEDS = (285_501, 285_502, 285_503)


def rectangle_scores(graph, source, candidates, permutation=None):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    source_profile = {
        bridge: value for bridge, value in profiles[source].items()
        if len(inverse[bridge]) <= 3_000
    }
    output = {}
    # 주력은 y별 교집합으로 계산해 같은 식을 훨씬 적은 반복으로 얻는다.
    if permutation is None:
        candidate_donors = {
            candidate: set(inverse.get(candidate, ())) for candidate in candidates
        }
        for candidate in candidates:
            value = 0
            donors_t = candidate_donors[candidate]
            for bridge, source_strength in source_profile.items():
                if bridge == candidate:
                    continue
                donors_y = inverse[bridge]
                best = 0
                if len(donors_y) <= len(donors_t):
                    iterator = donors_y
                    membership = donors_t
                else:
                    iterator = donors_t
                    membership = set(donors_y)
                for donor in iterator:
                    if donor == source or donor not in membership:
                        continue
                    strength = min(
                        source_strength,
                        profiles[donor][bridge],
                        profiles[donor][candidate],
                    )
                    if strength > best:
                        best = strength
                value += best
            output[candidate] = value
        return output

    for candidate in candidates:
        best_by_bridge = {}
        for donor in inverse.get(candidate, ()):
            if donor == source:
                continue
            output_strength = profiles[donor][candidate]
            witness_donor = permutation[donor] if permutation is not None else donor
            donor_profile = profiles.get(witness_donor, {})
            for bridge, source_strength in source_profile.items():
                if bridge == candidate:
                    continue
                donor_strength = donor_profile.get(bridge, 0)
                if donor_strength <= 0:
                    continue
                value = min(source_strength, donor_strength, output_strength)
                if value > best_by_bridge.get(bridge, 0):
                    best_by_bridge[bridge] = value
        output[candidate] = sum(best_by_bridge.values())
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

    profile_words = list(profiles)
    permutations = {}
    fixed_points = {}
    for seed in CONTROL_SEEDS:
        indices, fixed = b253.frequency_matched_permutation(
            profile_words, frequency, seed
        )
        permutations[str(seed)] = {
            word: profile_words[int(indices[index])]
            for index, word in enumerate(profile_words)
        }
        fixed_points[str(seed)] = fixed

    main_outcomes = []
    main_scores = []
    controls = {seed: [] for seed in permutations}
    groups = []
    order_changes = 0
    unique_answers = 0
    for index, (digest, source, target, candidates) in enumerate(records):
        scores = rectangle_scores(graph, source, candidates)
        main_scores.append([scores[word] for word in candidates])
        prediction = unique_positive(scores, candidates)
        main_outcomes.append(int(prediction == target))
        unique_answers += int(prediction is not None)
        order_changes += int(
            tuple(sorted(candidates, key=lambda word: (-scores[word], word)))
            != tuple(sorted(
                candidates,
                key=lambda word: (-base_scores[index][candidates.index(word)], word),
            ))
        )
        groups.append(digest)

    outcomes = {"기준": base_outcomes, "중복불변": main_outcomes}
    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "중복불변", "기준", 285_700
    )
    gain_base = accuracies["중복불변"] - accuracies["기준"]
    order_change_rate = order_changes / len(records)
    answer_rate = unique_answers / len(records)
    baseline_gate = gain_base >= 1.0 and boot_base["ci95"][0] > 0
    if baseline_gate:
        for _digest, source, target, candidates in records:
            for seed, permutation in permutations.items():
                control_scores = rectangle_scores(
                    graph, source, candidates, permutation=permutation
                )
                controls[seed].append(
                    int(unique_positive(control_scores, candidates) == target)
                )
        control_accuracy = {
            seed: accuracy(values) for seed, values in controls.items()
        }
        strongest = max(control_accuracy, key=control_accuracy.get)
        control_name = f"접합뒤섞기_{strongest}"
        boot_control = g244.sentence_bootstrap(
            {"중복불변": main_outcomes, control_name: controls[strongest]},
            groups, "중복불변", control_name, 285_701,
        )
        gain_control = accuracies["중복불변"] - control_accuracy[strongest]
        control_gate = gain_control >= 5.0 and boot_control["ci95"][0] > 0
    else:
        control_accuracy = {}
        strongest = None
        boot_control = {"status": "NOT_RUN_BASELINE_GATE_FAILED"}
        gain_control = None
        control_gate = False
    gates = {
        "G1_base_exact_and_leak_zero": (
            abs(accuracies["기준"] - 53.20388349514563) < 1e-12 and leaks == 0
        ),
        "G2_gain_over_base": baseline_gate,
        "G3_gain_over_control": control_gate,
        "G4_activation": order_change_rate >= 0.20 and answer_rate >= 0.90,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_285P_IDEMPOTENT_RECTANGLE_CLOSURE_V1",
        "verdict": (
            "GLIM3_285P_IDEMPOTENT_RECTANGLE_CLOSURE_DEVELOPMENT_PASS"
            if passed else
            "GLIM3_285P_IDEMPOTENT_RECTANGLE_CLOSURE_DEVELOPMENT_FAIL"
        ),
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "queries": len(records),
        "candidate_pair_leaks": leaks,
        "accuracy_percent": accuracies,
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
        "shuffle_fixed_points": fixed_points,
        "gates": gates,
        "claim_boundary": [
            "외부8 전 후보 직접미본 개발판의 max-min 중복불변 연결대수",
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
        "control_accuracy_percent": result["control_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "order_change_rate": result["order_change_rate"],
        "unique_answer_rate": result["unique_answer_rate"],
        "gates": result["gates"],
    }, ensure_ascii=False))
