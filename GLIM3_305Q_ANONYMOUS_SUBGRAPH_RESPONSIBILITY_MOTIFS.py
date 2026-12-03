#!/usr/bin/env python3
"""GLIM3 305Q: 익명 CCTC 부분그래프 WL 무늬의 자연 책임값을 학습한다."""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import time

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300
import GLIM3_303Q_LOCAL_SUBGRAPH_TEACHER_CEILING as g303
import GLIM3_304P_CONTEXT_MATCHED_DONOR_EPISODE_REPLAY as g304


코드판 = "GLIM3_305Q_ANONYMOUS_SUBGRAPH_RESPONSIBILITY_MOTIFS_V1"
카드 = Path("GLIM3_305Q_익명부분그래프_책임무늬학습카드.md")
결과 = Path("glim3_305q_anonymous_subgraph_responsibility_motifs_results.json")
씨앗 = 305_001
학습질의 = 300
시험질의 = 300
가짜이동 = (1, 2, 3)


def 파일해시(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def 경로부분그래프(graph, source, candidate):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    roles = collections.defaultdict(set)
    roles[source].add("S")
    roles[candidate].add("T")
    edges = set()
    paths = []
    for bridge, left in profiles.get(source, {}).items():
        owners = inverse[bridge]
        if len(owners) > 3_000:
            continue
        for donor in owners:
            if donor == source:
                continue
            tail = profiles[donor].get(candidate, 0)
            if tail <= 0:
                continue
            middle = profiles[donor][bridge]
            roles[bridge].add("Y")
            roles[donor].add("X")
            left_label = ("SY", int(left).bit_length())
            middle_label = ("XY", int(middle).bit_length())
            tail_label = ("XT", int(tail).bit_length())
            edges.add((source, bridge, left_label))
            edges.add((donor, bridge, middle_label))
            edges.add((donor, candidate, tail_label))
            paths.append((
                int(left).bit_length(), int(middle).bit_length(), int(tail).bit_length(),
                len(inverse[bridge]).bit_length(), len(profiles[donor]).bit_length(),
            ))
    return roles, edges, paths


def 후보무늬(graph, source, candidate):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    roles, edges, paths = 경로부분그래프(graph, source, candidate)
    motifs = set()
    motifs.add(("END", len(profiles.get(source, {})).bit_length(),
                len(inverse.get(candidate, ())).bit_length(), bool(paths)))
    for path in paths:
        motifs.add(("PATH", *path))
    incoming = collections.defaultdict(list)
    outgoing = collections.defaultdict(list)
    for left, right, label in edges:
        outgoing[left].append((label, right))
        incoming[right].append((label, left))
        motifs.add(("EDGE", label, "".join(sorted(roles[left])), "".join(sorted(roles[right]))))
    color0 = {
        node: (
            "N0", "".join(sorted(node_roles)),
            len(incoming[node]).bit_length(), len(outgoing[node]).bit_length(),
            len(profiles.get(node, {})).bit_length(), len(inverse.get(node, ())).bit_length(),
        )
        for node, node_roles in roles.items()
    }
    for node, base in color0.items():
        messages = collections.Counter()
        for label, neighbor in incoming[node]:
            messages[("I", label, color0[neighbor])] += 1
        for label, neighbor in outgoing[node]:
            messages[("O", label, color0[neighbor])] += 1
        neighborhood = tuple(sorted((message, count.bit_length()) for message, count in messages.items()))
        motifs.add(("WL1", base, neighborhood))
        motifs.add(("N0", base))
    return frozenset(motifs), len(paths)


def 질의특징들(graph, queries):
    output = []
    path_counts = []
    for sentence_hash, source, target, candidates in queries:
        candidate_features = []
        candidate_paths = []
        for candidate in candidates:
            features, paths = 후보무늬(graph, source, candidate)
            candidate_features.append(features)
            candidate_paths.append(paths)
        output.append((sentence_hash, target, candidates, candidate_features))
        path_counts.append(candidate_paths)
    return output, path_counts


def 책임장학습(feature_queries, pseudo_offset=0):
    positive = collections.Counter()
    negative = collections.Counter()
    positive_examples = 0
    negative_examples = 0
    for _sentence_hash, target, candidates, feature_sets in feature_queries:
        wanted = (candidates.index(target) + pseudo_offset) % len(candidates)
        for index, features in enumerate(feature_sets):
            if index == wanted:
                positive_examples += 1
                positive.update(features)
            else:
                negative_examples += 1
                negative.update(features)
    weights = {}
    for motif in positive.keys() | negative.keys():
        value = positive[motif] * negative_examples - negative[motif] * positive_examples
        if value:
            weights[motif] = int(value)
    return weights, {
        "positive_examples": positive_examples,
        "negative_examples": negative_examples,
        "nonzero_motifs": len(weights),
        "positive_weight_motifs": sum(value > 0 for value in weights.values()),
        "negative_weight_motifs": sum(value < 0 for value in weights.values()),
    }


def 무늬점수(weights, features):
    return sum(weights.get(motif, 0) for motif in features)


def 책임선택(weights, feature_sets, baseline, candidates):
    scores = [무늬점수(weights, features) for features in feature_sets]
    if len(set(scores)) <= 1:
        return g271.unique_positive(baseline, candidates), False, scores
    maximum = max(scores)
    leaders = [index for index, value in enumerate(scores) if value == maximum]
    if len(leaders) == 1:
        return candidates[leaders[0]], True, scores
    tied = [candidates[index] for index in leaders]
    best = max(baseline[word] for word in tied)
    baseline_leaders = [word for word in tied if baseline[word] == best]
    return (baseline_leaders[0] if best > 0 and len(baseline_leaders) == 1 else None), True, scores


def 실행():
    started = time.time()
    train_words, test_words, split = g303.일퍼센트자료()
    original_vocabulary, _original_id, original_frequency = g271.build_vocabulary(train_words)
    word_to_address = {word: g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    frequency = collections.Counter({word_to_address[word]: original_frequency[word] for word in original_vocabulary})
    train_rows = g300.주소자료(train_words, word_to_address)
    test_rows = g300.주소자료(test_words, word_to_address)
    rows_a, rows_b = g300.두겹나누기(train_rows)
    graph_a = g271.build_graph(rows_a, word_id)
    graph_b = g271.build_graph(rows_b, word_id)
    graph_full = g271.build_graph(train_rows, word_id)
    seen_a = g300.직접쌍(rows_a, word_id)
    seen_b = g300.직접쌍(rows_b, word_id)
    seen_test = g300.직접쌍(test_rows, word_id)
    nearby = g300.주소가까이(vocabulary, original_vocabulary, frequency)

    q_ab, audit_ab = g300.질의만들기(rows_b, graph_a, seen_b, nearby, word_id, 학습질의, 씨앗 + 11)
    q_ba, audit_ba = g300.질의만들기(rows_a, graph_b, seen_a, nearby, word_id, 학습질의, 씨앗 + 12)
    q_test_context, audit_test = g304.질의만들기(
        test_rows, graph_full, seen_test, nearby, word_id, 시험질의, 씨앗 + 13
    )
    q_test = [(digest, source, target, candidates)
              for digest, _prefix, source, target, candidates in q_test_context]

    features_ab, paths_ab = 질의특징들(graph_a, q_ab)
    features_ba, paths_ba = 질의특징들(graph_b, q_ba)
    train_features = features_ab + features_ba
    test_features, test_paths = 질의특징들(graph_full, q_test)

    models = {"주력": 책임장학습(train_features, 0)}
    for offset in 가짜이동:
        models[f"가짜표지_{offset}"] = 책임장학습(train_features, offset)

    all_train_motifs = {
        motif
        for _sentence_hash, _target, _candidates, feature_sets in train_features
        for features in feature_sets
        for motif in features
    }
    test_motif_occurrences = 0
    reused_motif_occurrences = 0
    choices = {"CCTC": []}
    active = {name: 0 for name in models}
    target_choices = []
    groups = []
    for name in models:
        choices[name] = []
    for (sentence_hash, target, candidates, feature_sets), (_digest, source, _target, _candidates) in zip(test_features, q_test):
        maps = g271.contribution_maps(graph_full, source, candidates)
        baseline = g271.scores_from_maps(maps, candidates)
        choices["CCTC"].append(g271.unique_positive(baseline, candidates))
        target_choices.append(target)
        groups.append(sentence_hash)
        for features in feature_sets:
            test_motif_occurrences += len(features)
            reused_motif_occurrences += sum(motif in all_train_motifs for motif in features)
        for name, (weights, _audit) in models.items():
            choice, fired, _scores = 책임선택(weights, feature_sets, baseline, candidates)
            choices[name].append(choice)
            active[name] += int(fired)

    control_names = [f"가짜표지_{offset}" for offset in 가짜이동]
    choice_difference = {
        name: sum(a != b for a, b in zip(choices["주력"], choices[name])) / max(1, len(q_test))
        for name in ["CCTC", *control_names]
    }
    model_audits = {name: audit for name, (_weights, audit) in models.items()}
    integrity = {
        "train_queries_each": [len(q_ab), len(q_ba)],
        "test_queries": len(q_test),
        "pair_leaks": audit_ab["graph_pair_leaks"] + audit_ba["graph_pair_leaks"] + audit_test["graph_pair_leaks"],
        "false_negatives": audit_ab["label_false_negatives"] + audit_ba["label_false_negatives"] + audit_test["label_false_negatives"],
        "endpoint_echoes": audit_test["endpoint_echoes"],
        "address_audit": g300.주소감사(vocabulary, original_vocabulary),
        "train_path_candidates": sum(sum(row) for row in paths_ab) + sum(sum(row) for row in paths_ba),
        "test_path_candidates": sum(sum(row) for row in test_paths),
    }
    reuse_rate = reused_motif_occurrences / max(1, test_motif_occurrences)
    mechanism_gates = {
        "S1_integrity": (
            min(integrity["train_queries_each"]) >= 250
            and integrity["test_queries"] >= 시험질의
            and integrity["pair_leaks"] == 0 and integrity["false_negatives"] == 0
            and integrity["endpoint_echoes"] == 0
            and integrity["address_audit"]["roundtrip_mismatches"] == 0
            and integrity["address_audit"]["address_collisions"] == 0
        ),
        "S2_test_motif_reuse_ge_50pct": reuse_rate >= 0.50,
        "S3_main_activation_ge_30pct": active["주력"] / max(1, len(q_test)) >= 0.30,
        "S4_main_differs_from_cctc_ge_20pct": choice_difference["CCTC"] >= 0.20,
        "S5_main_differs_from_each_fake_ge_20pct": all(choice_difference[name] >= 0.20 for name in control_names),
        "S6_positive_responsibility_motifs_ge_32": model_audits["주력"]["positive_weight_motifs"] >= 32,
    }
    answer_open = all(mechanism_gates.values())
    accuracy = strongest_control = boots = performance_gates = None
    if answer_open:
        outcomes = {
            name: [int(choice == target) for choice, target in zip(local, target_choices)]
            for name, local in choices.items()
        }
        accuracy = {name: 100.0 * sum(values) / len(values) for name, values in outcomes.items()}
        strongest_control = max(control_names, key=accuracy.get)
        boots = {
            "vs_cctc": g244.sentence_bootstrap(outcomes, groups, "주력", "CCTC", 씨앗 + 700),
            "vs_control": g244.sentence_bootstrap(outcomes, groups, "주력", strongest_control, 씨앗 + 701),
        }
        performance_gates = {
            "Q1_vs_cctc_ge_5pp": accuracy["주력"] - accuracy["CCTC"] >= 5.0 and boots["vs_cctc"]["ci95"][0] > 0,
            "Q2_vs_control_ge_10pp": accuracy["주력"] - accuracy[strongest_control] >= 10.0 and boots["vs_control"]["ci95"][0] > 0,
        }
    verdict = (
        "ANONYMOUS_SUBGRAPH_RESPONSIBILITY_1PCT_DEV_PASS"
        if answer_open and all(performance_gates.values())
        else ("CLOSE_LOCAL_SUBGRAPH_FAMILY_BEFORE_SCORE" if not answer_open else "CLOSE_LOCAL_SUBGRAPH_FAMILY_AFTER_SCORE")
    )
    payload = {
        "code_version": 코드판,
        "verdict": verdict,
        "split_audit": split,
        "integrity": integrity,
        "model_audits": model_audits,
        "test_motif_occurrences": test_motif_occurrences,
        "reused_motif_occurrences": reused_motif_occurrences,
        "test_motif_reuse_rate": reuse_rate,
        "active_queries": active,
        "choice_difference": choice_difference,
        "mechanism_gates": mechanism_gates,
        "answer_accuracy_opened": answer_open,
        "accuracy_percent": accuracy,
        "strongest_control": strongest_control,
        "bootstrap": boots,
        "performance_gates": performance_gates,
        "elapsed_seconds": time.time() - started,
        "hashes": {"card_sha256": 파일해시(카드), "code_sha256": 파일해시(Path(__file__))},
        "claim_boundary": ["1% 자연 개발판", "공식 상승 아님", "실패 시 국소부분그래프 계열 종료"],
    }
    결과.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = 실행()
    print(json.dumps({
        "verdict": result["verdict"],
        "mechanism_gates": result["mechanism_gates"],
        "accuracy_percent": result["accuracy_percent"],
        "performance_gates": result["performance_gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False))
