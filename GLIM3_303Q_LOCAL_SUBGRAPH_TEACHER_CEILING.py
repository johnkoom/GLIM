#!/usr/bin/env python3
"""GLIM3 303Q: 익명 CCTC 둘레특징의 비선형 외부교사 정보상한을 잰다."""

from __future__ import annotations

import collections
import hashlib
import io
import json
import math
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300
import GLIM3_클로드_06_UNIFIED as c06


코드판 = "GLIM3_303Q_LOCAL_SUBGRAPH_TEACHER_CEILING_V1"
카드 = Path("GLIM3_303Q_국소둘레무늬_학습정보상한카드.md")
결과 = Path("glim3_303q_local_subgraph_teacher_ceiling_results.json")
씨앗 = 303_001
가짜씨앗 = (303_501, 303_502, 303_503)
학습질의 = 300
시험질의 = 100


def 일퍼센트자료():
    rows = []
    seen = set()
    duplicates = 0
    with io.open(c06.본문경로, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            normalized = " ".join(line.split())
            words = normalized.split()
            if len(normalized) < 10 or len(words) < 2:
                continue
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            rows.append((digest, words))
            if len(rows) >= 4_000:
                break
    train = [row for row in rows if int(row[0][:16], 16) % 5 != 0]
    test = [row for row in rows if int(row[0][:16], 16) % 5 == 0]
    return train, test, {
        "source": str(c06.본문경로),
        "requested_unique": 4_000,
        "unique": len(rows),
        "duplicates_removed": duplicates,
        "train": len(train),
        "test": len(test),
        "exact_train_test_overlap": 0,
    }


def 파일해시(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def 엔트로피(values):
    total = sum(values)
    if total <= 0:
        return 0.0
    output = 0.0
    for value in values:
        if value > 0:
            p = value / total
            output -= p * math.log2(p)
    return output


def 경로자료(graph, source):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    donors = collections.defaultdict(list)
    for bridge, left in profiles.get(source, {}).items():
        owners = inverse[bridge]
        if len(owners) > 3_000:
            continue
        for donor in owners:
            if donor != source:
                donors[donor].append((bridge, int(left), int(profiles[donor][bridge])))
    return donors


def 단일후보특징(graph, source, candidate, donors, inverse_sets, reverse_cache):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    contributions = []
    donor_sums = collections.Counter()
    bridge_sums = collections.Counter()
    motifs = set()
    for donor in inverse.get(candidate, ()):
        paths = donors.get(donor)
        if not paths:
            continue
        tail = int(profiles[donor][candidate])
        for bridge, left, middle in paths:
            value = left * middle * tail
            contributions.append(value)
            donor_sums[donor] += value
            bridge_sums[bridge] += value
            motifs.add((left.bit_length(), middle.bit_length(), tail.bit_length(),
                        len(inverse[bridge]).bit_length(), len(profiles[donor]).bit_length()))
    contributions.sort(reverse=True)
    donor_values = sorted(donor_sums.values(), reverse=True)
    bridge_values = sorted(bridge_sums.values(), reverse=True)
    total = sum(contributions)
    source_out = set(profiles.get(source, {}))
    candidate_out = set(profiles.get(candidate, {}))
    source_in = inverse_sets.get(source, set())
    candidate_in = inverse_sets.get(candidate, set())

    reverse_donors = reverse_cache.get(candidate)
    if reverse_donors is None:
        reverse_donors = 경로자료(graph, candidate)
        reverse_cache[candidate] = reverse_donors
    reverse_total = 0
    for donor in inverse.get(source, ()):
        paths = reverse_donors.get(donor)
        if paths:
            tail = int(profiles[donor][source])
            reverse_total += sum(left * middle * tail for _bridge, left, middle in paths)

    def share(values, count):
        return sum(values[:count]) / total if total > 0 else 0.0

    return [
        math.log1p(total),
        math.log1p(len(contributions)),
        math.log1p(len(donor_sums)),
        math.log1p(len(bridge_sums)),
        math.log1p(contributions[0] if contributions else 0),
        share(contributions, 1),
        share(contributions, 2),
        share(contributions, 4),
        math.log1p(donor_values[0] if donor_values else 0),
        (sum(donor_values[:2]) / total if total > 0 else 0.0),
        엔트로피(donor_values),
        math.log1p(bridge_values[0] if bridge_values else 0),
        (sum(bridge_values[:2]) / total if total > 0 else 0.0),
        엔트로피(bridge_values),
        math.log1p(len(source_out)),
        math.log1p(len(source_in)),
        math.log1p(len(candidate_out)),
        math.log1p(len(candidate_in)),
        math.log1p(len(source_out & candidate_out)),
        math.log1p(len(source_in & candidate_in)),
        math.log1p(len(source_out & candidate_in)),
        math.log1p(len(source_in & candidate_out)),
        math.log1p(reverse_total),
        math.log1p(len(motifs)),
        엔트로피(collections.Counter(
            (left.bit_length(), middle.bit_length(), tail.bit_length())
            for donor in inverse.get(candidate, ())
            for _bridge, left, middle in donors.get(donor, ())
            for tail in [int(profiles[donor][candidate])]
        ).values()),
    ]


def 질의특징(graph, source, candidates, inverse_sets, reverse_cache):
    donors = 경로자료(graph, source)
    rows = [
        단일후보특징(graph, source, candidate, donors, inverse_sets, reverse_cache)
        for candidate in candidates
    ]
    array = np.asarray(rows, dtype=np.float64)
    # 후보 안 상대순위: 경로합, 경로수, 대여자수, 후보 진입차수 네 눈.
    for column in (0, 1, 2, 17):
        order = np.argsort(-array[:, column], kind="stable")
        rank = np.empty(len(candidates), dtype=np.float64)
        rank[order] = np.arange(len(candidates), dtype=np.float64)
        array = np.column_stack([array, rank])
    return array


def 자료행렬(graph, queries):
    inverse_sets = {word: set(owners) for word, owners in graph["inverse"].items()}
    reverse_cache = {}
    chunks = []
    labels = []
    groups = []
    baseline_choices = []
    for query_index, (sentence_hash, source, target, candidates) in enumerate(queries):
        features = 질의특징(graph, source, candidates, inverse_sets, reverse_cache)
        chunks.append(features)
        target_index = candidates.index(target)
        labels.extend(int(index == target_index) for index in range(len(candidates)))
        groups.extend([query_index] * len(candidates))
        baseline_choices.append(int(np.argmin(features[:, -4])))
    return np.vstack(chunks), np.asarray(labels, dtype=np.int8), np.asarray(groups, dtype=np.int32), baseline_choices


def 가짜표지(labels, groups, offset):
    output = np.zeros_like(labels)
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        target = int(np.flatnonzero(labels[indices])[0])
        output[indices[(target + offset) % len(indices)]] = 1
    return output


def 예측(model, matrix, groups):
    probabilities = model.predict_proba(matrix)[:, 1]
    choices = []
    for group in np.unique(groups):
        indices = np.flatnonzero(groups == group)
        local = probabilities[indices]
        choices.append(int(indices[int(np.argmax(local))] - indices[0]))
    return choices, probabilities


def 실행():
    started = time.time()
    train_words, test_words, split = 일퍼센트자료()
    original_vocabulary, _original_id, original_frequency = g271.build_vocabulary(train_words)
    word_to_address = {word: g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    frequency = collections.Counter({word_to_address[word]: original_frequency[word] for word in original_vocabulary})
    train_rows = g300.주소자료(train_words, word_to_address)
    test_rows = g300.주소자료(test_words, word_to_address)
    rows_a, rows_b = g300.두겹나누기(train_rows)
    nearby = g300.주소가까이(vocabulary, original_vocabulary, frequency)
    graph_a = g271.build_graph(rows_a, word_id)
    graph_b = g271.build_graph(rows_b, word_id)
    graph_full = g271.build_graph(train_rows, word_id)
    seen_a = g300.직접쌍(rows_a, word_id)
    seen_b = g300.직접쌍(rows_b, word_id)
    seen_test = g300.직접쌍(test_rows, word_id)
    q_ab, audit_ab = g300.질의만들기(rows_b, graph_a, seen_b, nearby, word_id, 학습질의, 씨앗 + 11)
    q_ba, audit_ba = g300.질의만들기(rows_a, graph_b, seen_a, nearby, word_id, 학습질의, 씨앗 + 12)
    q_test, audit_test = g300.질의만들기(
        test_rows, graph_full, seen_test, nearby, word_id, 시험질의, 280_001
    )

    xa, ya, ga, _ = 자료행렬(graph_a, q_ab)
    xb, yb, gb, _ = 자료행렬(graph_b, q_ba)
    gb = gb + (ga.max() + 1)
    x_train = np.vstack([xa, xb])
    y_train = np.concatenate([ya, yb])
    train_groups = np.concatenate([ga, gb])
    x_test, y_test, test_groups, baseline_choices = 자료행렬(graph_full, q_test)

    models = {}
    main = HistGradientBoostingClassifier(random_state=씨앗)
    main.fit(x_train, y_train)
    models["교사"] = main
    for index, seed in enumerate(가짜씨앗, start=1):
        control = HistGradientBoostingClassifier(random_state=seed)
        control.fit(x_train, 가짜표지(y_train, train_groups, index))
        models[f"가짜_{seed}"] = control

    choices = {"CCTC": baseline_choices}
    for name, model in models.items():
        choices[name], _probability = 예측(model, x_test, test_groups)
    fake_names = [name for name in models if name.startswith("가짜_")]
    choice_difference = {
        name: sum(a != b for a, b in zip(choices["교사"], choices[name])) / max(1, len(q_test))
        for name in ["CCTC", *fake_names]
    }
    integrity = {
        "train_queries_each": [len(q_ab), len(q_ba)],
        "test_queries": len(q_test),
        "pair_leaks": audit_ab["graph_pair_leaks"] + audit_ba["graph_pair_leaks"] + audit_test["graph_pair_leaks"],
        "false_negatives": audit_ab["label_false_negatives"] + audit_ba["label_false_negatives"],
        "finite_features": bool(np.isfinite(x_train).all() and np.isfinite(x_test).all()),
        "feature_columns": int(x_train.shape[1]),
        "address_audit": g300.주소감사(vocabulary, original_vocabulary),
    }
    mechanism_gates = {
        "S1_integrity": (
            min(integrity["train_queries_each"]) >= 200
            and integrity["test_queries"] >= 시험질의
            and integrity["pair_leaks"] == 0 and integrity["false_negatives"] == 0
            and integrity["finite_features"]
            and integrity["address_audit"]["roundtrip_mismatches"] == 0
            and integrity["address_audit"]["address_collisions"] == 0
        ),
        "S2_teacher_differs_from_cctc_ge_20pct": choice_difference["CCTC"] >= 0.20,
        "S3_teacher_differs_from_each_fake_ge_20pct": all(choice_difference[name] >= 0.20 for name in fake_names),
    }
    answer_open = all(mechanism_gates.values())
    accuracy = strongest_fake = boots = performance_gates = None
    if answer_open:
        target_choices = []
        groups = []
        for sentence_hash, _source, target, candidates in q_test:
            target_choices.append(candidates.index(target))
            groups.append(sentence_hash)
        outcomes = {
            name: [int(choice == target) for choice, target in zip(values, target_choices)]
            for name, values in choices.items()
        }
        accuracy = {name: 100.0 * sum(values) / len(values) for name, values in outcomes.items()}
        strongest_fake = max(fake_names, key=accuracy.get)
        boots = {
            "vs_cctc": g244.sentence_bootstrap(outcomes, groups, "교사", "CCTC", 씨앗 + 700),
            "vs_fake": g244.sentence_bootstrap(outcomes, groups, "교사", strongest_fake, 씨앗 + 701),
        }
        performance_gates = {
            "Q1_teacher_vs_cctc_ge_5pp": accuracy["교사"] - accuracy["CCTC"] >= 5.0 and boots["vs_cctc"]["ci95"][0] > 0,
            "Q2_teacher_vs_fake_ge_10pp": accuracy["교사"] - accuracy[strongest_fake] >= 10.0 and boots["vs_fake"]["ci95"][0] > 0,
        }
    verdict = (
        "LOCAL_SUBGRAPH_TEACHER_TRANSLATION_WORTHY"
        if answer_open and all(performance_gates.values())
        else ("CLOSE_LOCAL_SUBGRAPH_TEACHER_BEFORE_SCORE" if not answer_open else "CLOSE_LOCAL_SUBGRAPH_FEATURE_LEARNING")
    )
    payload = {
        "code_version": 코드판,
        "status": "EXTERNAL_FLOAT_TEACHER_RECON_ONLY",
        "verdict": verdict,
        "split_audit": split,
        "integrity": integrity,
        "choice_difference": choice_difference,
        "mechanism_gates": mechanism_gates,
        "answer_accuracy_opened": answer_open,
        "accuracy_percent": accuracy,
        "strongest_fake": strongest_fake,
        "bootstrap": boots,
        "performance_gates": performance_gates,
        "elapsed_seconds": time.time() - started,
        "hashes": {"card_sha256": 파일해시(카드), "code_sha256": 파일해시(Path(__file__))},
        "claim_boundary": ["GLIM 승격 아님", "부동소수 외부교사 정보상한", "통과해도 정수 번역 전 공식상승 0"],
    }
    결과.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = 실행()
    print(json.dumps({"verdict": result["verdict"], "accuracy_percent": result["accuracy_percent"],
                      "mechanism_gates": result["mechanism_gates"],
                      "performance_gates": result["performance_gates"],
                      "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False))
