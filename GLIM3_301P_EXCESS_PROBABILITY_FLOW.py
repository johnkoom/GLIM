#!/usr/bin/env python3
"""GLIM3 301P: 양의 PPMI CCTC를 국소 조건부확률의 3걸음으로 바꾼다."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import time

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_267A_LOSSLESS_CCTC_INDEPENDENT_EXTERNAL9 as ext9
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300


코드판 = "GLIM3_301P_EXCESS_PROBABILITY_FLOW_V1"
카드 = Path("GLIM3_301P_우연초과_확률흐름학습카드.md")
스모크결과 = Path("glim3_301p_excess_probability_flow_smoke.json")
개발결과 = Path("glim3_301p_excess_probability_flow_results.json")
씨앗 = 301_001
뒤섞기씨앗 = (301_501, 301_502, 301_503)
눈금 = 1 << 64
후보수 = 8


def 파일해시(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def 고유양수(scores, candidates):
    maximum = max(scores[word] for word in candidates)
    leaders = [word for word in candidates if scores[word] == maximum]
    return leaders[0] if maximum > 0 and len(leaders) == 1 else None


def 출발기여(graph, source):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    donors = collections.Counter()
    for bridge, source_value in profiles.get(source, {}).items():
        owners = inverse[bridge]
        if len(owners) > 3_000:
            continue
        for donor in owners:
            if donor != source:
                donors[donor] += int(source_value) * int(profiles[donor][bridge])
    return donors


def cctc점수(graph, source, candidates, permutation=None):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    dots = 출발기여(graph, source)
    if permutation is not None:
        dots = {permutation[word]: value for word, value in dots.items()}
    output = {}
    for candidate in candidates:
        value = 0
        for donor in inverse.get(candidate, ()):
            value += dots.get(donor, 0) * int(profiles[donor][candidate])
        output[candidate] = value
    return output


def 확률흐름준비(graph):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    row_sum = {word: sum(map(int, row.values())) for word, row in profiles.items()}
    column_sum = {
        word: sum(int(profiles[source][word]) for source in owners)
        for word, owners in inverse.items()
    }
    return row_sum, column_sum


def 확률흐름점수(graph, source, candidates, sums, permutation=None):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    row_sum, column_sum = sums
    output = {candidate: 0 for candidate in candidates}
    path_count = truncated = 0
    source_denominator = row_sum.get(source, 0)
    if source_denominator <= 0:
        return output, path_count, truncated
    candidate_set = set(candidates)
    for bridge, left in profiles.get(source, {}).items():
        owners = inverse[bridge]
        if len(owners) > 3_000:
            continue
        middle_denominator = column_sum[bridge]
        for donor in owners:
            if donor == source:
                continue
            mapped = permutation.get(donor, donor) if permutation is not None else donor
            mapped_row = profiles.get(mapped, {})
            donor_denominator = row_sum.get(mapped, 0)
            if donor_denominator <= 0:
                continue
            middle = int(profiles[donor][bridge])
            for candidate in candidate_set & mapped_row.keys():
                tail = int(mapped_row[candidate])
                numerator = int(left) * middle * tail * 눈금
                denominator = source_denominator * middle_denominator * donor_denominator
                contribution = numerator // denominator
                path_count += 1
                truncated += int(contribution == 0)
                output[candidate] += contribution
    return output, path_count, truncated


def 순서(scores, candidates):
    return tuple(sorted(candidates, key=lambda word: (-scores[word], word)))


def 준비(smoke):
    train_words, test_words, split = g300.자료준비(smoke)
    original_vocabulary, _original_id, original_frequency = g271.build_vocabulary(train_words)
    word_to_address = {word: g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    word_id = {address: index for index, address in enumerate(vocabulary)}
    frequency = collections.Counter({
        word_to_address[word]: original_frequency[word] for word in original_vocabulary
    })
    train_rows = g300.주소자료(train_words, word_to_address)
    test_rows = g300.주소자료(test_words, word_to_address)
    nearby = g300.주소가까이(vocabulary, original_vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    address_audit = g300.주소감사(vocabulary, original_vocabulary)
    return train_rows, test_rows, graph, vocabulary, word_id, frequency, nearby, address_audit, split


def 부트(outcomes, groups, left, right, seed):
    return g244.sentence_bootstrap(outcomes, groups, left, right, seed)


def 자기시험():
    profiles = {
        b"s": {b"y": 4},
        b"x": {b"y": 3, b"t": 2, b"u": 1},
    }
    inverse = collections.defaultdict(list)
    for source, row in profiles.items():
        for target in row:
            inverse[target].append(source)
    graph = {
        "profiles": profiles,
        "inverse": inverse,
        "seen_pairs": {(source, target) for source, row in profiles.items() for target in row},
    }
    candidates = [b"t", b"u"]
    base = cctc점수(graph, b"s", candidates)
    flow, paths, truncated = 확률흐름점수(
        graph, b"s", candidates, 확률흐름준비(graph)
    )
    if base != {b"t": 24, b"u": 12}:
        raise AssertionError(base)
    if not (flow[b"t"] > flow[b"u"] > 0) or paths != 2 or truncated:
        raise AssertionError((flow, paths, truncated))
    token = "글림!"
    if g300.토큰복원(g300.토큰주소(token)) != token:
        raise AssertionError("GLIM 토큰주소 왕복 실패")
    return {"cctc": {k.hex(): v for k, v in base.items()},
            "flow": {k.hex(): v for k, v in flow.items()},
            "paths": paths, "truncated": truncated, "address_roundtrip": True}


def 실행(smoke):
    started = time.time()
    train_rows, test_rows, graph, vocabulary, word_id, frequency, nearby, address_audit, split = 준비(smoke)
    query_limit = 300 if smoke else 3_000
    queries, query_audit = g300.질의만들기(
        test_rows, graph, set(), nearby, word_id, query_limit, 280_001
    )
    sums = 확률흐름준비(graph)
    profile_words = list(graph["profiles"])
    permutations = {}
    fixed = {}
    for seed in 뒤섞기씨앗:
        indices, fixed_count = b253.frequency_matched_permutation(profile_words, frequency, seed)
        permutations[seed] = {
            word: profile_words[int(indices[index])]
            for index, word in enumerate(profile_words)
        }
        fixed[str(seed)] = fixed_count

    names = ["확률흐름", "CCTC", *(f"뒤섞기_{seed}" for seed in 뒤섞기씨앗), "진입빈도"]
    choices = {name: [] for name in names}
    outcomes = {name: [] for name in names}
    groups = []
    order_changes = collections.Counter()
    positive_cctc = recovered_positive = total_paths = truncations = leaks = 0

    cached = []
    for sentence_hash, source, target, candidates in queries:
        leaks += sum((source, candidate) in graph["seen_pairs"] for candidate in candidates)
        base = cctc점수(graph, source, candidates)
        main, paths, truncated = 확률흐름점수(graph, source, candidates, sums)
        total_paths += paths
        truncations += truncated
        positive_cctc += sum(value > 0 for value in base.values())
        recovered_positive += sum(base[word] > 0 and main[word] > 0 for word in candidates)
        scores = {"확률흐름": main, "CCTC": base,
                  "진입빈도": {word: len(graph["inverse"].get(word, ())) for word in candidates}}
        for seed in 뒤섞기씨앗:
            values, paths2, truncated2 = 확률흐름점수(
                graph, source, candidates, sums, permutations[seed]
            )
            scores[f"뒤섞기_{seed}"] = values
            total_paths += paths2
            truncations += truncated2
        for name in names:
            choices[name].append(고유양수(scores[name], candidates))
        base_order = 순서(base, candidates)
        for name in names:
            if name != "CCTC":
                order_changes[name] += int(순서(scores[name], candidates) != base_order)
        cached.append((sentence_hash, target))

    n = len(queries)
    pre = {
        "queries": n,
        "candidate_pair_leaks": leaks,
        "positive_cctc_candidates": positive_cctc,
        "positive_flow_recovered": recovered_positive,
        "positive_recovery_rate": recovered_positive / max(1, positive_cctc),
        "path_count_including_controls": total_paths,
        "integer_path_truncations": truncations,
        "order_change_vs_cctc": {
            name: order_changes[name] / max(1, n) for name in order_changes
        },
        "choice_sha256": {
            name: g300.결과해시(values) for name, values in choices.items()
        },
    }
    mechanism_gates = {
        "S1_queries_and_integrity": (
            n >= 300 and leaks == 0 and query_audit["graph_pair_leaks"] == 0
            and address_audit["roundtrip_mismatches"] == 0
            and address_audit["address_collisions"] == 0
        ),
        "S2_positive_recovery_ge_99pct": pre["positive_recovery_rate"] >= 0.99,
        "S3_no_integer_truncation": truncations == 0,
        "S4_order_change_vs_cctc_ge_20pct": pre["order_change_vs_cctc"]["확률흐름"] >= 0.20,
        "S5_differs_from_each_shuffle_ge_30pct": all(
            sum(a != b for a, b in zip(choices["확률흐름"], choices[f"뒤섞기_{seed}"])) / max(1, n) >= 0.30
            for seed in 뒤섞기씨앗
        ),
    }
    answer_open = all(mechanism_gates.values())
    scored = performance_gates = None
    if answer_open:
        for index, (sentence_hash, target) in enumerate(cached):
            groups.append(sentence_hash)
            for name in names:
                outcomes[name].append(int(choices[name][index] == target))
        accuracy = {name: 100.0 * sum(values) / n for name, values in outcomes.items()}
        strongest_shuffle = max((f"뒤섞기_{seed}" for seed in 뒤섞기씨앗), key=accuracy.get)
        boots = {
            "vs_cctc": 부트(outcomes, groups, "확률흐름", "CCTC", 씨앗 + 700),
            "vs_shuffle": 부트(outcomes, groups, "확률흐름", strongest_shuffle, 씨앗 + 701),
        }
        scored = {"accuracy_percent": accuracy, "strongest_shuffle": strongest_shuffle, "bootstrap": boots}
        performance_gates = {
            "G1_vs_cctc_ge_2pp": accuracy["확률흐름"] - accuracy["CCTC"] >= 2.0 and boots["vs_cctc"]["ci95"][0] > 0,
            "G2_vs_shuffle_ge_10pp": accuracy["확률흐름"] - accuracy[strongest_shuffle] >= 10.0 and boots["vs_shuffle"]["ci95"][0] > 0,
        }
    verdict = (
        "GLIM3_301P_EXCESS_PROBABILITY_FLOW_DEVELOPMENT_PASS"
        if answer_open and all(performance_gates.values())
        else ("CLOSE_EXCESS_PROBABILITY_FLOW_BEFORE_SCORE" if not answer_open else "GLIM3_301P_EXCESS_PROBABILITY_FLOW_DEVELOPMENT_FAIL")
    )
    payload = {
        "code_version": 코드판,
        "mode": "smoke" if smoke else "development",
        "verdict": verdict,
        "split_audit": split,
        "vocabulary": len(vocabulary),
        "query_audit": query_audit,
        "address_audit": address_audit,
        "pre_score": pre,
        "mechanism_gates": mechanism_gates,
        "answer_accuracy_opened": answer_open,
        "scored": scored,
        "performance_gates": performance_gates,
        "permutation_fixed": fixed,
        "scale_bits": 64,
        "float_learning": False,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "elapsed_seconds": time.time() - started,
        "hashes": {"card_sha256": 파일해시(카드), "code_sha256": 파일해시(Path(__file__))},
    }
    path = 스모크결과 if smoke else 개발결과
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(자기시험(), ensure_ascii=False))
        raise SystemExit(0)
    result = 실행(args.smoke)
    print(json.dumps({
        "verdict": result["verdict"],
        "mechanism_gates": result["mechanism_gates"],
        "answer_accuracy_opened": result["answer_accuracy_opened"],
        "scored": result["scored"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False))
