#!/usr/bin/env python3
"""GLIM3 302P: 마지막 글몸의 초성×받침 비트로 PPMI 전문가를 무학습 배차한다."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import random
import time

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_267A_LOSSLESS_CCTC_INDEPENDENT_EXTERNAL9 as ext9
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio


코드판 = "GLIM3_302P_GLIM_END_BITS_DETERMINISTIC_EXPERTS_V1"
카드 = Path("GLIM3_302P_글몸끝비트_무학습전문가분업카드.md")
스모크결과 = Path("glim3_302p_glim_end_bits_deterministic_experts_smoke.json")
개발결과 = Path("glim3_302p_glim_end_bits_deterministic_experts_results.json")
씨앗 = 302_001
임의씨앗 = tuple(302_500 + index for index in range(8))
전문가수 = 38
후보수 = 8


def 파일해시(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def 표면배차(word: str) -> int:
    hangul = [char for char in word if "가" <= char <= "힣"]
    if not hangul:
        raise ValueError("한글틀 없는 어휘가 전문가 어휘에 들어왔다")
    value = ord(hangul[-1]) - 0xAC00
    onset = value // 588
    has_coda = int(value % 28 != 0)
    return 2 * onset + has_coda


def 주소배차(address: bytes) -> int:
    return 표면배차(g300.토큰복원(address))


def 임의배차(vocabulary, frequency, route, seed):
    bins = collections.defaultdict(list)
    for word in vocabulary:
        bins[frequency[word].bit_length()].append(word)
    rng = random.Random(seed)
    output = {}
    fixed = 0
    for words in bins.values():
        shuffled = words[:]
        rng.shuffle(shuffled)
        if len(words) == 1:
            fixed += 1
            output[words[0]] = route[words[0]]
            continue
        for index, word in enumerate(words):
            donor = shuffled[(index + 1) % len(shuffled)]
            output[word] = route[donor]
            fixed += int(output[word] == route[word])
    return output, fixed


def 배차그래프(rows, word_id, route):
    counts = [collections.defaultdict(collections.Counter) for _ in range(전문가수)]
    incoming = [collections.Counter() for _ in range(전문가수)]
    row_sum = [collections.Counter() for _ in range(전문가수)]
    total = [0] * 전문가수
    seen_pairs = set()
    for _digest, sentence in rows:
        for source, target in zip(sentence, sentence[1:]):
            if source not in word_id or target not in word_id:
                continue
            lane = route[source]
            counts[lane][source][target] += 1
            incoming[lane][target] += 1
            row_sum[lane][source] += 1
            total[lane] += 1
            seen_pairs.add((source, target))
    graphs = []
    active_edges = []
    for lane in range(전문가수):
        profiles = {}
        inverse = collections.defaultdict(list)
        edges = 0
        for source, targets in counts[lane].items():
            profile = {}
            for target, count in targets.items():
                numerator = count * total[lane]
                denominator = row_sum[lane][source] * incoming[lane][target]
                if numerator > denominator:
                    value = q8_log2_ratio(numerator, denominator)
                    profile[target] = value
                    inverse[target].append(source)
                    edges += 1
            if profile:
                profiles[source] = profile
        graphs.append({"profiles": profiles, "inverse": inverse, "seen_pairs": seen_pairs})
        active_edges.append(edges)
    return graphs, active_edges


def cctc(graph, source, candidates):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    donors = collections.Counter()
    for bridge, value in profiles.get(source, {}).items():
        owners = inverse[bridge]
        if len(owners) > 3_000:
            continue
        for donor in owners:
            if donor != source:
                donors[donor] += int(value) * int(profiles[donor][bridge])
    output = {}
    for candidate in candidates:
        score = 0
        for donor in inverse.get(candidate, ()):
            score += donors.get(donor, 0) * int(profiles[donor][candidate])
        output[candidate] = score
    return output


def 고유양수(scores, candidates):
    maximum = max(scores[word] for word in candidates)
    leaders = [word for word in candidates if scores[word] == maximum]
    return leaders[0] if maximum > 0 and len(leaders) == 1 else None


def 순서(scores, candidates):
    return tuple(sorted(candidates, key=lambda word: (-scores[word], word)))


def 준비(smoke):
    train_words, test_words, split = g300.자료준비(smoke)
    original_vocabulary, _original_id, original_frequency = g271.build_vocabulary(train_words)
    word_to_address = {word: g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    frequency = collections.Counter({
        word_to_address[word]: original_frequency[word] for word in original_vocabulary
    })
    train_rows = g300.주소자료(train_words, word_to_address)
    test_rows = g300.주소자료(test_words, word_to_address)
    nearby = g300.주소가까이(vocabulary, original_vocabulary, frequency)
    address_audit = g300.주소감사(vocabulary, original_vocabulary)
    route = {word_to_address[word]: 표면배차(word) for word in original_vocabulary}
    route_mismatches = sum(route[word] != 주소배차(word) for word in vocabulary)
    return train_rows, test_rows, vocabulary, word_id, frequency, nearby, route, address_audit, route_mismatches, split


def 자기시험():
    expected = {"가": 0, "각": 1, "나": 4, "난": 5}
    actual = {word: 표면배차(word) for word in expected}
    if actual != expected:
        raise AssertionError((expected, actual))
    for token in ("글림", "글림!", "AI-글림"):
        address = g300.토큰주소(token)
        if g300.토큰복원(address) != token:
            raise AssertionError(token)
        if 주소배차(address) != 표면배차(token):
            raise AssertionError((token, 주소배차(address), 표면배차(token)))
    vocabulary = [g300.토큰주소(word) for word in ("사과", "결과", "효과", "의미", "연결")]
    frequency = collections.Counter({word: index + 1 for index, word in enumerate(vocabulary)})
    route = {word: 주소배차(word) for word in vocabulary}
    shuffled, _fixed = 임의배차(vocabulary, frequency, route, 씨앗)
    if set(shuffled) != set(vocabulary) or any(not 0 <= lane < 전문가수 for lane in shuffled.values()):
        raise AssertionError(shuffled)
    return {"routes": actual, "roundtrip": True, "random_route_words": len(shuffled)}


def 실행(smoke):
    started = time.time()
    train_rows, test_rows, vocabulary, word_id, frequency, nearby, route, address_audit, route_mismatches, split = 준비(smoke)
    full_graph = g271.build_graph(train_rows, word_id)
    main_graphs, main_edges = 배차그래프(train_rows, word_id, route)
    controls = {}
    control_fixed = {}
    for seed in 임의씨앗:
        random_route, fixed = 임의배차(vocabulary, frequency, route, seed)
        graphs, edges = 배차그래프(train_rows, word_id, random_route)
        controls[seed] = (random_route, graphs, edges)
        control_fixed[str(seed)] = fixed

    limit = 300 if smoke else 3_000
    queries, query_audit = g300.질의만들기(
        test_rows, full_graph, set(), nearby, word_id, limit, 280_001
    )
    names = ["글몸분업", "CCTC", *(f"임의분업_{seed}" for seed in 임의씨앗), "진입빈도"]
    choices = {name: [] for name in names}
    outcomes = {name: [] for name in names}
    groups = []
    order_changes = collections.Counter()
    main_vs_control_changes = collections.Counter()
    positive_base = positive_main = leaks = 0
    cached = []

    for sentence_hash, source, target, candidates in queries:
        leaks += sum((source, candidate) in full_graph["seen_pairs"] for candidate in candidates)
        base = cctc(full_graph, source, candidates)
        main = cctc(main_graphs[route[source]], source, candidates)
        scores = {
            "글몸분업": main,
            "CCTC": base,
            "진입빈도": {word: len(full_graph["inverse"].get(word, ())) for word in candidates},
        }
        positive_base += sum(value > 0 for value in base.values())
        positive_main += sum(base[word] > 0 and main[word] > 0 for word in candidates)
        for seed in 임의씨앗:
            random_route, graphs, _edges = controls[seed]
            scores[f"임의분업_{seed}"] = cctc(graphs[random_route[source]], source, candidates)
        base_order = 순서(base, candidates)
        main_order = 순서(main, candidates)
        order_changes["글몸분업"] += int(main_order != base_order)
        for seed in 임의씨앗:
            name = f"임의분업_{seed}"
            control_order = 순서(scores[name], candidates)
            order_changes[name] += int(control_order != base_order)
            main_vs_control_changes[name] += int(main_order != control_order)
        for name in names:
            choices[name].append(고유양수(scores[name], candidates))
        cached.append((sentence_hash, target))

    n = len(queries)
    pre = {
        "queries": n,
        "candidate_pair_leaks": leaks,
        "active_experts": sum(edges > 0 for edges in main_edges),
        "expert_edge_counts": main_edges,
        "total_expert_edges": sum(main_edges),
        "full_graph_edges": sum(len(row) for row in full_graph["profiles"].values()),
        "positive_cctc_candidates": positive_base,
        "positive_expert_recovered": positive_main,
        "positive_recovery_rate": positive_main / max(1, positive_base),
        "order_change_vs_cctc": {name: order_changes[name] / max(1, n) for name in order_changes},
        "main_order_change_vs_random": {name: main_vs_control_changes[name] / max(1, n) for name in main_vs_control_changes},
        "choice_sha256": {name: g300.결과해시(values) for name, values in choices.items()},
    }
    mechanism_gates = {
        "S1_integrity": (
            n >= 300 and leaks == 0 and query_audit["graph_pair_leaks"] == 0
            and address_audit["roundtrip_mismatches"] == 0
            and address_audit["address_collisions"] == 0
            and route_mismatches == 0
        ),
        "S2_active_experts_ge_30": pre["active_experts"] >= 30,
        "S3_positive_recovery_ge_60pct": pre["positive_recovery_rate"] >= 0.60,
        "S4_order_change_vs_cctc_ge_20pct": pre["order_change_vs_cctc"]["글몸분업"] >= 0.20,
        "S5_differs_from_each_random_ge_20pct": all(value >= 0.20 for value in pre["main_order_change_vs_random"].values()),
    }
    answer_open = all(mechanism_gates.values())
    scored = performance_gates = None
    if answer_open:
        for index, (sentence_hash, target) in enumerate(cached):
            groups.append(sentence_hash)
            for name in names:
                outcomes[name].append(int(choices[name][index] == target))
        accuracy = {name: 100.0 * sum(values) / n for name, values in outcomes.items()}
        random_names = [f"임의분업_{seed}" for seed in 임의씨앗]
        strongest_random = max(random_names, key=accuracy.get)
        random_p95 = sorted(accuracy[name] for name in random_names)[-1]
        boots = {
            "vs_cctc": g244.sentence_bootstrap(outcomes, groups, "글몸분업", "CCTC", 씨앗 + 700),
            "vs_random": g244.sentence_bootstrap(outcomes, groups, "글몸분업", strongest_random, 씨앗 + 701),
        }
        scored = {"accuracy_percent": accuracy, "strongest_random": strongest_random,
                  "random_p95_percent": random_p95, "bootstrap": boots}
        performance_gates = {
            "G1_vs_cctc_ge_2pp": accuracy["글몸분업"] - accuracy["CCTC"] >= 2.0 and boots["vs_cctc"]["ci95"][0] > 0,
            "G2_vs_random_ge_5pp": accuracy["글몸분업"] - random_p95 >= 5.0 and boots["vs_random"]["ci95"][0] > 0,
        }
    verdict = (
        "GLIM3_302P_GLIM_END_BITS_EXPERTS_DEVELOPMENT_PASS"
        if answer_open and all(performance_gates.values())
        else ("CLOSE_GLIM_END_BITS_EXPERTS_BEFORE_SCORE" if not answer_open else "GLIM3_302P_GLIM_END_BITS_EXPERTS_DEVELOPMENT_FAIL")
    )
    payload = {
        "code_version": 코드판,
        "mode": "smoke" if smoke else "development",
        "verdict": verdict,
        "split_audit": split,
        "vocabulary": len(vocabulary),
        "query_audit": query_audit,
        "address_audit": address_audit,
        "route_mismatches": route_mismatches,
        "pre_score": pre,
        "mechanism_gates": mechanism_gates,
        "answer_accuracy_opened": answer_open,
        "scored": scored,
        "performance_gates": performance_gates,
        "random_route_fixed_points": control_fixed,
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
