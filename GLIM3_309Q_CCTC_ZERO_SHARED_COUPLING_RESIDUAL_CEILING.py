#!/usr/bin/env python3
"""GLIM3 309Q: 307 공용결합기를 CCTC 0경로에만 쓰는 잔차상한을 부검한다."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import time

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300
import GLIM3_306A_CONTEXT_PROTOTYPE_EXTERNAL_REPLICATION as external_contract
import GLIM3_306P_FROZEN101_CONTEXT_STATE_WORD_PROTOTYPES as g306
import GLIM3_307P_SHARED_CONTEXT_GLYPH_LOCAL_COUPLING as core


카드 = Path("GLIM3_309Q_CCTC0경로_공유결합잔차상한카드.md")
결과 = Path("glim3_309q_cctc_zero_shared_coupling_residual_ceiling_results.json")
기초결과 = Path("glim3_309q_internal_307a_reexecution.json")
캐시 = Path("glim3_307a_external4k_exact_cache.json")
외부시작 = 3_200_000
씨앗 = 307_002


def 정확도(values):
    return 100.0 * sum(values) / max(1, len(values))


def 실행():
    started = time.perf_counter()
    expected_core_hash = "30758F8DB3DE1C3174467623366756E60940DA943F3F0B3BDA409F468CE9BE0A"
    actual_core_hash = core.파일해시(Path(core.__file__))
    if actual_core_hash != expected_core_hash:
        raise RuntimeError("307P 고정 핵심 실행기 해시 불일치")
    external_contract.외부시작 = 외부시작
    core.외부캐시 = 캐시

    captured = []
    original_select = core.결합선택

    def capture(*args, **kwargs):
        choice = original_select(*args, **kwargs)
        captured.append(choice)
        return choice

    core.결합선택 = capture
    try:
        base_args = argparse.Namespace(
            train_row_limit=0,
            test_row_limit=0,
            query_limit=core.시험질의수,
            batch_size=8,
            cpu=False,
            force_score_smoke=False,
            results=str(기초결과),
        )
        base = core.실행(base_args)
    finally:
        core.결합선택 = original_select

    train_words, test_words, split = core.외부4천저메모리()
    original_vocabulary, _original_id, original_frequency = g271.build_vocabulary(train_words)
    word_to_address = {word: g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    frequency = collections.Counter({
        word_to_address[word]: original_frequency[word] for word in original_vocabulary
    })
    train_rows = g300.주소자료(train_words, word_to_address)
    test_rows = g300.주소자료(test_words, word_to_address)
    graph = g271.build_graph(train_rows, word_id)
    test_seen = g300.직접쌍(test_rows, word_id)
    nearby = g300.주소가까이(vocabulary, original_vocabulary, frequency)
    queries, query_audit = g306.시험질의만들기(
        test_rows, graph, test_seen, nearby, word_id, core.시험질의수, 씨앗
    )
    if len(captured) != len(queries) * 4:
        raise AssertionError((len(captured), len(queries)))

    arm_names = ["주력", "문맥뒤섞기", "표지뒤섞기", "고정배선"]
    arm_choices = {
        name: captured[index::4] for index, name in enumerate(arm_names)
    }
    outcomes = {"CCTC": [], **{name: [] for name in arm_names}}
    groups = []
    zero_indices = []
    cctc_preservation_mismatches = 0
    zero_choice_differences = {name: 0 for name in arm_names[1:]}
    zero_activations = {name: 0 for name in arm_names}

    for index, (digest, _pair_index, source, target, candidates) in enumerate(queries):
        maps = g271.contribution_maps(graph, source, candidates)
        scores = g271.scores_from_maps(maps, candidates)
        baseline = g271.unique_positive(scores, candidates)
        all_zero = max(scores.values()) <= 0
        if all_zero:
            zero_indices.append(index)
        for name in arm_names:
            residual = arm_choices[name][index] if all_zero else baseline
            outcomes[name].append(int(residual == target))
            if all_zero:
                zero_activations[name] += int(arm_choices[name][index] is not None)
            else:
                cctc_preservation_mismatches += int(residual != baseline)
        outcomes["CCTC"].append(int(baseline == target))
        groups.append(digest)

    for name in arm_names[1:]:
        zero_choice_differences[name] = sum(
            arm_choices["주력"][index] != arm_choices[name][index]
            for index in zero_indices
        )

    total = len(queries)
    zero_count = len(zero_indices)
    accuracies = {name: 정확도(values) for name, values in outcomes.items()}
    original_main_accuracy = 정확도([
        int(choice == query[3]) for choice, query in zip(arm_choices["주력"], queries)
    ])
    exact_reproduction = (
        abs(original_main_accuracy - 13.666666666666666) < 1e-12
        and abs(accuracies["CCTC"] - 36.666666666666664) < 1e-12
    )
    control_names = arm_names[1:]
    strongest = max(control_names, key=lambda name: (accuracies[name], name))
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "주력", "CCTC", 309_701, reps=5_000
    )
    boot_control = g244.sentence_bootstrap(
        outcomes, groups, "주력", strongest, 309_702, reps=5_000
    )
    activation_rates = {
        name: zero_activations[name] / max(1, zero_count) for name in arm_names
    }
    difference_rates = {
        name: zero_choice_differences[name] / max(1, zero_count)
        for name in control_names
    }
    mechanism_gates = {
        "S1_integrity": (
            split["exact_prior_overlap"] == 0
            and split["exact_train_test_overlap"] == 0
            and query_audit["graph_pair_leaks"] == 0
            and query_audit["label_false_negatives"] == 0
        ),
        "S2_zero_path_queries_ge_30": zero_count >= 30,
        "S3_main_activation_on_zero_ge_30pct": activation_rates["주력"] >= 0.30,
        "S4_main_differs_each_control_ge_20pct": all(
            difference_rates[name] >= 0.20 for name in control_names
        ),
        "S5_exact_307a_reproduction": exact_reproduction,
        "S6_unique_cctc_preserved": cctc_preservation_mismatches == 0,
    }
    performance_gates = {
        "P1_gain_over_cctc_ge_5pp": accuracies["주력"] - accuracies["CCTC"] >= 5.0,
        "P2_gain_over_strongest_control_ge_5pp": accuracies["주력"] - accuracies[strongest] >= 5.0,
        "P3_cctc_bootstrap_low_gt_zero": boot_base["ci95"][0] > 0,
        "P4_control_bootstrap_low_gt_zero": boot_control["ci95"][0] > 0,
    }
    passed = all(mechanism_gates.values()) and all(performance_gates.values())
    payload = {
        "code_version": "GLIM3_309Q_CCTC_ZERO_SHARED_COUPLING_RESIDUAL_CEILING_V1",
        "verdict": (
            "GLIM3_309Q_CCTC_ZERO_RESIDUAL_INFORMATION_CEILING_PASS"
            if passed else "GLIM3_309Q_CCTC_ZERO_RESIDUAL_INFORMATION_CEILING_FAIL"
        ),
        "configuration": {
            "queries": total,
            "zero_path_queries": zero_count,
            "source_307p_code_sha256": actual_core_hash,
            "new_learning": False,
        },
        "accuracy_percent": accuracies,
        "original_307a_main_accuracy": original_main_accuracy,
        "strongest_residual_control": strongest,
        "mechanism": {
            "zero_path_activation_rates": activation_rates,
            "zero_path_choice_difference_rates": difference_rates,
            "gates": mechanism_gates,
        },
        "bootstrap": {
            "vs_cctc": boot_base,
            "vs_strongest_control": boot_control,
        },
        "performance_gates": performance_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "provenance": {
            "card_sha256": core.파일해시(카드),
            "code_sha256": core.파일해시(Path(__file__)),
            "cache_sha256": core.파일해시(캐시),
        },
        "claim_boundary": "같은 307A 결과의 잔차 역할부검이며 독립 성능승격이 아니다.",
    }
    core.원자저장(payload, 결과)
    return payload


if __name__ == "__main__":
    result = 실행()
    print(json.dumps({
        "verdict": result["verdict"],
        "zero_path_queries": result["configuration"]["zero_path_queries"],
        "accuracy_percent": result["accuracy_percent"],
        "activation": result["mechanism"]["zero_path_activation_rates"],
        "mechanism_gates": result["mechanism"]["gates"],
        "performance_gates": result["performance_gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False))
