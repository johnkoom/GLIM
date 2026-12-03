#!/usr/bin/env python3
"""GLIM3 318Q: 독립 교사에서 배운 CCTC 확신문턱으로 101 분리차선을 연다."""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path
import time

import numpy as np

import GLIM3_315Q_CCTC_LOSSLESS_SELECTION_DISTILLATION_EVENT_CEILING as g315q
import GLIM3_317P_CCTC_TEACHER_SHARED_BINARY_RELATION_SELECTOR as g317


g312 = g317.g312
카드 = Path("GLIM3_318Q_CCTC확신분리출력차선카드.md")
결과 = Path("glim3_318q_cctc_confidence_split_output_lane_results.json")
씨앗 = 318_101


def 점수선택(scores, candidates):
    ordered = sorted(((int(scores[word]), word) for word in candidates), reverse=True)
    top, choice = ordered[0]
    second = ordered[1][0]
    unique = top > 0 and sum(value == top for value, _word in ordered) == 1
    confidence = 0 if not unique else min(4096, max(0, (top - second) * 4096 // max(1, abs(top))))
    return (choice if unique else None), confidence


def wilson(success, total, z=1.96):
    if total == 0:
        return 0.0
    p = success / total
    denominator = 1 + z*z/total
    centre = p + z*z/(2*total)
    radius = z * math.sqrt((p*(1-p) + z*z/(4*total))/total)
    return (centre - radius) / denominator


def 문턱고르기(confidences, correct):
    minimum = math.ceil(0.10 * len(confidences))
    candidates = sorted(set(int(value) for value in confidences if value > 0), reverse=True)
    rows = []
    for threshold in candidates:
        mask = confidences >= threshold
        count = int(mask.sum())
        if count < minimum:
            continue
        hits = int(correct[mask].sum())
        rows.append((wilson(hits, count), count, threshold, hits/count))
    if not rows:
        raise RuntimeError("교사문턱 후보 0")
    lower, count, threshold, precision = max(rows, key=lambda row: (row[0], row[1], -row[2]))
    return {"threshold_q12": threshold, "rows": count, "activation": count/len(confidences),
            "accuracy": precision, "wilson_low": lower, "candidate_thresholds": len(rows)}


def 붓스트랩(main, control, groups, repeats=5000):
    buckets = collections.defaultdict(list)
    for index, group in enumerate(groups):
        buckets[group].append(index)
    keys = list(buckets)
    rng = np.random.default_rng(씨앗)
    gaps = np.empty(repeats)
    for repeat in range(repeats):
        sampled = rng.integers(0, len(keys), len(keys))
        indices = [index for position in sampled for index in buckets[keys[position]]]
        gaps[repeat] = 100.0 * (main[indices].mean() - control[indices].mean())
    return {"groups": len(keys), "ci95": [float(np.quantile(gaps,.025)),
                                              float(np.quantile(gaps,.975))]}


def 실행():
    started = time.perf_counter()
    g312.external_contract.외부시작 = g312.외부시작
    g312.g307.외부캐시 = g312.캐시
    external_train, external_test, split = g312.g307.외부4천저메모리()
    discovery, teacher = [], []
    for row in external_train:
        (discovery if int(row[0][:2], 16) < 0xCC else teacher).append(row)

    disc_vocab, _disc_id, disc_frequency = g312.g271.build_vocabulary(discovery)
    disc_addr = {word: g312.g300.토큰주소(word) for word in disc_vocab}
    disc_vocabulary = [disc_addr[word] for word in disc_vocab]
    disc_word_id = {word:index for index,word in enumerate(disc_vocabulary)}
    disc_surface = dict(zip(disc_vocabulary, disc_vocab))
    disc_freq = collections.Counter({disc_addr[word]:disc_frequency[word] for word in disc_vocab})
    discovery_rows = g312.g300.주소자료(discovery, disc_addr)
    teacher_rows = g312.g300.주소자료(teacher, disc_addr)
    teacher_graph = g312.g271.build_graph(discovery_rows, disc_word_id)
    teacher_seen = g312.g300.직접쌍(teacher_rows, disc_word_id)
    teacher_near = g312.g300.주소가까이(disc_vocabulary, disc_vocab, disc_freq)
    teacher_queries, teacher_audit = g312.g306.시험질의만들기(
        teacher_rows, teacher_graph, teacher_seen, teacher_near, disc_word_id,
        5000, g315q.씨앗 + 1,
    )

    device = g312.k104.configure_device(False)
    base, probe, char2idx, idx2char, frame_table, anchor = g312.k104.load_anchor(
        str(g312.k104.DEFAULT_CHECKPOINT), device
    )
    del probe, frame_table
    teacher_conf, teacher_correct = [], []
    for _digest, _pair, source, target, candidates in teacher_queries:
        surfaces = [disc_surface[word] for word in candidates]
        if not all(g312.예측가능(word, char2idx) for word in surfaces):
            continue
        maps = g312.g271.contribution_maps(teacher_graph, source, candidates)
        scores = g312.g271.scores_from_maps(maps, candidates)
        choice, confidence = 점수선택(scores, candidates)
        teacher_conf.append(confidence)
        teacher_correct.append(int(choice == target))
    teacher_conf = np.asarray(teacher_conf, dtype=np.int32)
    teacher_correct = np.asarray(teacher_correct, dtype=np.int8)
    calibration = 문턱고르기(teacher_conf, teacher_correct)

    full_vocab, _full_id, full_frequency = g312.g271.build_vocabulary(external_train)
    full_addr = {word:g312.g300.토큰주소(word) for word in full_vocab}
    full_vocabulary = [full_addr[word] for word in full_vocab]
    full_word_id = {word:index for index,word in enumerate(full_vocabulary)}
    full_surface = dict(zip(full_vocabulary, full_vocab))
    full_freq = collections.Counter({full_addr[word]:full_frequency[word] for word in full_vocab})
    train_rows = g312.g300.주소자료(external_train, full_addr)
    test_rows = g312.g300.주소자료(external_test, full_addr)
    graph = g312.g271.build_graph(train_rows, full_word_id)
    test_seen = g312.g300.직접쌍(test_rows, full_word_id)
    nearby = g312.g300.주소가까이(full_vocabulary, full_vocab, full_freq)
    queries, query_audit = g312.g306.시험질의만들기(
        test_rows, graph, test_seen, nearby, full_word_id, 300, g315q.씨앗 + 101
    )
    labels, groups = g312.g306.빈도층들(full_vocabulary, full_freq)
    mapping, fixed = g312.g306.빈도층뒤섞기(groups, len(full_vocabulary), 씨앗 + 1)

    valid = []
    for query in queries:
        if all(g312.예측가능(full_surface[word], char2idx) for word in query[4]):
            valid.append(query)
    baseline_choices, targets, sentence_groups, baseline_audit = g312.시험선택(
        base, valid, external_test, full_surface, char2idx, device
    )
    main_choices, broken_choices = [], []
    cctc_choices, confidences = [], []
    broken_confidences = []
    threshold = calibration["threshold_q12"]
    for query, baseline in zip(valid, baseline_choices):
        _digest, _pair, source, _target, candidates = query
        maps = g312.g271.contribution_maps(graph, source, candidates)
        scores = g312.g271.scores_from_maps(maps, candidates)
        choice, confidence = 점수선택(scores, candidates)
        broken_source = full_vocabulary[int(mapping[full_word_id[source]])]
        broken_maps = g312.g271.contribution_maps(graph, broken_source, candidates)
        broken_scores = g312.g271.scores_from_maps(broken_maps, candidates)
        broken, broken_conf = 점수선택(broken_scores, candidates)
        cctc_choices.append(choice)
        confidences.append(confidence)
        broken_confidences.append(broken_conf)
        main_choices.append(choice if choice is not None and confidence >= threshold else baseline)
        broken_choices.append(broken if broken is not None and broken_conf >= threshold else baseline)

    outcomes = {
        "동결101": np.asarray([choice == target for choice,target in zip(baseline_choices, targets)]),
        "CCTC": np.asarray([choice == target for choice,target in zip(cctc_choices, targets)]),
        "주력혼합": np.asarray([choice == target for choice,target in zip(main_choices, targets)]),
        "파괴혼합": np.asarray([choice == target for choice,target in zip(broken_choices, targets)]),
    }
    accuracy = {name:100.0*float(values.mean()) for name,values in outcomes.items()}
    controls = ("동결101","CCTC","파괴혼합")
    strongest = max(controls, key=lambda name:(accuracy[name],name))
    bootstrap = 붓스트랩(outcomes["주력혼합"], outcomes[strongest], sentence_groups)
    test_activation = float(np.mean(np.asarray(confidences) >= threshold))
    broken_activation = float(np.mean(np.asarray(broken_confidences) >= threshold))
    gates = {
        "G1_integrity": split["exact_train_test_overlap"] == 0
        and teacher_audit["graph_pair_leaks"] == 0 and query_audit["graph_pair_leaks"] == 0,
        "G2_test_queries_ge_200": len(valid) >= 200,
        "G3_teacher_activation_ge_10pct": calibration["activation"] >= .10,
        "G4_teacher_precision_ge_50pct": calibration["accuracy"] >= .50,
        "G5_test_activation_ge_10pct": test_activation >= .10,
        "G6_gain_strongest_ge_3pp": accuracy["주력혼합"] - accuracy[strongest] >= 3.0,
        "G7_bootstrap_low_gt_zero": bootstrap["ci95"][0] > 0,
    }
    passed = all(gates.values())
    payload = {
        "verdict": "GLIM3_318Q_CCTC_CONFIDENCE_SPLIT_OUTPUT_LANE_PASS" if passed else
                   "GLIM3_318Q_CCTC_CONFIDENCE_SPLIT_OUTPUT_LANE_FAIL",
        "configuration": {"teacher_queries": len(teacher_conf), "test_queries": len(valid),
                          "confidence": "Q12 relative top1 margin", "backprop_used": False,
                          "packed_xnor_executed": 0},
        "calibration": calibration,
        "accuracy_percent": accuracy,
        "strongest_control": strongest,
        "test_activation": test_activation,
        "broken_activation": broken_activation,
        "bootstrap": bootstrap,
        "gates": gates,
        "generation": None,
        "audit": {"split": split, "teacher_query": teacher_audit,
                  "test_query": query_audit, "derangement_fixed": fixed,
                  "baseline": baseline_audit, "anchor": anchor},
        "elapsed_seconds": time.perf_counter()-started,
        "provenance": {"card_sha256": g312.g310.파일해시(카드),
                       "code_sha256": g312.g310.파일해시(Path(__file__)),
                       "checkpoint_sha256": g312.g310.파일해시(Path(g312.k104.DEFAULT_CHECKPOINT)),
                       "cache_sha256": g312.g310.파일해시(g312.캐시)},
    }
    g312.g307.원자저장(payload, 결과)
    return payload


if __name__ == "__main__":
    print(json.dumps(실행(), ensure_ascii=False, default=g312.g306.json기본))
