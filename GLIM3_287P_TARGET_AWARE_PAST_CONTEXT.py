#!/usr/bin/env python3
"""GLIM3 287P: 후보마다 가장 강한 과거 낱말 연결을 고르는 대상맞춤 읽기."""

from __future__ import annotations

import json
from pathlib import Path
import random

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_275P_NONBACKTRACKING_CCTC as g275
import GLIM3_281P_LOSSLESS_MULTI_RELATION_CCTC_EXTERNAL8 as g281
import GLIM3_클로드_06_UNIFIED as c06


RESULTS = Path("glim3_287p_target_aware_past_context_results.json")
QUERY_SEED = 266_001
REBUILD_SEED = 279_001
CONTROL_SEEDS = (287_501, 287_502, 287_503)


def make_queries(test_rows, graph, nearby, word_id):
    """283P와 같은 후보 난수소비를 보존하고 왼쪽 문맥만 더 싣는다."""
    rng = random.Random(QUERY_SEED)
    pending = []
    for sentence_hash, sentence in test_rows:
        for index, (source, target) in enumerate(zip(sentence, sentence[1:])):
            if target not in word_id or c06.글몸펴기(source) is None:
                continue
            registered = source in graph["profiles"]
            if registered and (source, target) in graph["seen_pairs"]:
                continue
            pending.append((
                sentence_hash, tuple(sentence[:index]), source, target, registered
            ))
    rng.shuffle(pending)
    pending = pending[:g271.TEST_QUERY_LIMIT]
    registered_rows = []
    for digest, past, source, target, registered in pending:
        pool = nearby(target)
        if len(pool) < c06.후보수 - 1:
            continue
        old_candidates = [target] + rng.sample(pool, c06.후보수 - 1)
        rng.shuffle(old_candidates)
        if registered:
            registered_rows.append((digest, past, source, target))

    rebuild = random.Random(REBUILD_SEED)
    records = []
    for digest, past, source, target in registered_rows:
        pool = [
            word for word in nearby(target)
            if word != target and (source, word) not in graph["seen_pairs"]
        ]
        if len(pool) < c06.후보수 - 1:
            continue
        candidates = [target] + rebuild.sample(pool, c06.후보수 - 1)
        rebuild.shuffle(candidates)
        forbidden = set(candidates)
        usable_past = tuple(dict.fromkeys(
            word for word in past
            if word in graph["profiles"] and word not in forbidden
        ))
        records.append((digest, usable_past, source, target, candidates))
    return records


def raw_nonbacktracking_scores(graph, source, candidates):
    maps = g271.contribution_maps(graph, source, candidates)
    scores = g271.scores_from_maps(maps, candidates)
    return {
        candidate: scores[candidate] - g275.endpoint_echo(graph, source, candidate)
        for candidate in candidates
    }


def target_aware_scores(graph, past, source, candidates, permutation=None):
    base = raw_nonbacktracking_scores(graph, source, candidates)
    scores = dict(base)
    winners = {candidate: source for candidate in candidates}
    for word in past:
        context_word = permutation[word] if permutation is not None else word
        local = raw_nonbacktracking_scores(graph, context_word, candidates)
        for candidate in candidates:
            if local[candidate] > scores[candidate]:
                scores[candidate] = local[candidate]
                winners[candidate] = word
    return scores, winners, base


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
    records = make_queries(test_rows, graph, nearby, word_id)
    leaks = sum(
        (source, candidate) in graph["seen_pairs"]
        for _digest, _past, source, _target, candidates in records
        for candidate in candidates
    )
    if leaks:
        raise AssertionError(("현재낱말 후보 직접쌍 누출", leaks))

    base_outcomes = []
    main_outcomes = []
    groups = []
    order_changes = 0
    past_winner_queries = 0
    past_words_total = 0
    for digest, past, source, target, candidates in records:
        main, winners, base = target_aware_scores(
            graph, past, source, candidates
        )
        base_prediction = unique_positive(base, candidates)
        main_prediction = unique_positive(main, candidates)
        base_outcomes.append(int(base_prediction == target))
        main_outcomes.append(int(main_prediction == target))
        order_changes += int(
            tuple(sorted(candidates, key=lambda word: (-main[word], word)))
            != tuple(sorted(candidates, key=lambda word: (-base[word], word)))
        )
        if main_prediction is not None:
            past_winner_queries += int(winners[main_prediction] != source)
        past_words_total += len(past)
        groups.append(digest)

    outcomes = {"기준": base_outcomes, "후보맞춤과거": main_outcomes}
    accuracies = {name: accuracy(values) for name, values in outcomes.items()}
    boot_base = g244.sentence_bootstrap(
        outcomes, groups, "후보맞춤과거", "기준", 287_700
    )
    gain_base = accuracies["후보맞춤과거"] - accuracies["기준"]
    baseline_gate = gain_base >= 1.0 and boot_base["ci95"][0] > 0

    control_accuracy = {}
    strongest = None
    gain_control = None
    boot_control = {"status": "NOT_RUN_BASELINE_GATE_FAILED"}
    controls = {}
    fixed_points = {}
    if baseline_gate:
        profile_words = list(graph["profiles"])
        permutations = {}
        for seed in CONTROL_SEEDS:
            indices, fixed = b253.frequency_matched_permutation(
                profile_words, frequency, seed
            )
            permutations[str(seed)] = {
                word: profile_words[int(indices[index])]
                for index, word in enumerate(profile_words)
            }
            fixed_points[str(seed)] = fixed
        controls = {seed: [] for seed in permutations}
        for _digest, past, source, target, candidates in records:
            for seed, permutation in permutations.items():
                scores, _winners, _base = target_aware_scores(
                    graph, past, source, candidates, permutation=permutation
                )
                controls[seed].append(
                    int(unique_positive(scores, candidates) == target)
                )
        control_accuracy = {
            seed: accuracy(values) for seed, values in controls.items()
        }
        strongest = max(control_accuracy, key=control_accuracy.get)
        control_name = f"과거결속뒤섞기_{strongest}"
        boot_control = g244.sentence_bootstrap(
            {"후보맞춤과거": main_outcomes, control_name: controls[strongest]},
            groups, "후보맞춤과거", control_name, 287_701,
        )
        gain_control = accuracies["후보맞춤과거"] - control_accuracy[strongest]

    order_change_rate = order_changes / len(records)
    past_winner_rate = past_winner_queries / len(records)
    gates = {
        "G1_base_exact_and_leak_zero": (
            abs(accuracies["기준"] - 53.20388349514563) < 1e-12 and leaks == 0
        ),
        "G2_gain_over_base": baseline_gate,
        "G3_gain_over_control": (
            gain_control is not None and gain_control >= 1.0
            and boot_control["ci95"][0] > 0
        ),
        "G4_activation": order_change_rate >= 0.10 and past_winner_rate >= 0.10,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_287P_TARGET_AWARE_PAST_CONTEXT_V1",
        "verdict": (
            "GLIM3_287P_TARGET_AWARE_PAST_CONTEXT_DEVELOPMENT_PASS"
            if passed else
            "GLIM3_287P_TARGET_AWARE_PAST_CONTEXT_DEVELOPMENT_FAIL"
        ),
        "split_audit": split_audit,
        "vocabulary": len(vocabulary),
        "queries": len(records),
        "candidate_pair_leaks_from_current": leaks,
        "mean_usable_past_words": past_words_total / len(records),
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
        "past_winner_rate": past_winner_rate,
        "shuffle_fixed_points": fixed_points,
        "gates": gates,
        "claim_boundary": [
            "외부8 왼쪽문맥 전 후보 직접미본 개발판의 대상맞춤 읽기",
            "오른쪽 미래문맥은 사용하지 않음",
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
        "mean_usable_past_words": result["mean_usable_past_words"],
        "accuracy_percent": result["accuracy_percent"],
        "control_accuracy_percent": result["control_accuracy_percent"],
        "delta_percent_points": result["delta_percent_points"],
        "order_change_rate": result["order_change_rate"],
        "past_winner_rate": result["past_winner_rate"],
        "gates": result["gates"],
    }, ensure_ascii=False))
