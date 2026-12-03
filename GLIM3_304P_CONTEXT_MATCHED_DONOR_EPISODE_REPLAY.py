#!/usr/bin/env python3
"""GLIM3 304P: CCTC 대여자 기여를 그 대여자의 실제 앞문맥 사건으로 조건화한다."""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import random
import time

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300
import GLIM3_303Q_LOCAL_SUBGRAPH_TEACHER_CEILING as g303


코드판 = "GLIM3_304P_CONTEXT_MATCHED_DONOR_EPISODE_REPLAY_V1"
카드 = Path("GLIM3_304P_문맥맞춤대여자_사건재생카드.md")
결과 = Path("glim3_304p_context_matched_donor_episode_replay_results.json")
씨앗 = 304_001
뒤섞기씨앗 = (304_501, 304_502, 304_503)
질의수 = 300
후보수 = 8


def 파일해시(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def 사건앞낱말표(rows, graph, word_id):
    table = collections.defaultdict(list)
    profiles = graph["profiles"]
    for _digest, sentence in rows:
        for prefix, donor, target in zip(sentence, sentence[1:], sentence[2:]):
            if (
                prefix in word_id and donor in word_id and target in word_id
                and profiles.get(donor, {}).get(target, 0) > 0
            ):
                table[(donor, target)].append(prefix)
    return dict(table)


def 소유뒤섞기(table, seed):
    rng = random.Random(seed)
    buckets = collections.defaultdict(list)
    for edge, prefixes in table.items():
        buckets[len(prefixes)].append(edge)
    output = {}
    fixed_edges = 0
    for length, edges in buckets.items():
        edges = sorted(edges)
        if len(edges) < 2:
            for edge in edges:
                output[edge] = list(table[edge])
                fixed_edges += 1
            continue
        offset = rng.randrange(1, len(edges))
        owners = edges[offset:] + edges[:offset]
        for edge, owner in zip(edges, owners):
            output[edge] = list(table[owner])
    return output, {
        "edges": len(table),
        "fixed_edges": fixed_edges,
        "fixed_rate": fixed_edges / max(1, len(table)),
        "event_count_preserved": sum(map(len, output.values())) == sum(map(len, table.values())),
        "edge_lengths_preserved": all(len(output[edge]) == len(prefixes) for edge, prefixes in table.items()),
    }


def 질의만들기(test_rows, graph, test_seen, nearby, word_id, limit, seed):
    rng = random.Random(seed)
    raw = []
    for sentence_hash, sentence in test_rows:
        for index in range(2, len(sentence)):
            prefix, source, target = sentence[index - 2:index + 1]
            if (
                prefix in graph["profiles"]
                and source in graph["profiles"]
                and target in word_id
                and (source, target) not in graph["seen_pairs"]
            ):
                raw.append((sentence_hash, prefix, source, target))
    rng.shuffle(raw)
    output = []
    leaks = false_negatives = endpoint_echoes = 0
    for sentence_hash, prefix, source, target in raw:
        pool = [
            word for word in nearby(target)
            if word != target
            and (source, word) not in graph["seen_pairs"]
            and (source, word) not in test_seen
        ]
        if len(pool) < 후보수 - 1:
            continue
        candidates = [target] + rng.sample(pool, 후보수 - 1)
        rng.shuffle(candidates)
        leaks += sum((source, word) in graph["seen_pairs"] for word in candidates)
        false_negatives += sum(word != target and (source, word) in test_seen for word in candidates)
        endpoint_echoes += sum(graph["profiles"].get(source, {}).get(word, 0) > 0 for word in candidates)
        output.append((sentence_hash, prefix, source, target, candidates))
        if len(output) >= limit:
            break
    return output, {
        "queries": len(output),
        "graph_pair_leaks": leaks,
        "label_false_negatives": false_negatives,
        "endpoint_echoes": endpoint_echoes,
    }


def 고유사전식선택(context_scores, baseline_scores, candidates):
    maximum_context = max(context_scores.values())
    if maximum_context <= 0:
        return g271.unique_positive(baseline_scores, candidates), False
    keys = {word: (context_scores[word], baseline_scores[word]) for word in candidates}
    maximum = max(keys.values())
    leaders = [word for word in candidates if keys[word] == maximum]
    return (leaders[0] if len(leaders) == 1 else None), True


def 한질의점수(graph, table, prefix, source, candidates):
    profiles = graph["profiles"]
    inverse = graph["inverse"]
    source_dots = graph["shared_dots"](source)
    prefix_dots = graph["shared_dots"](prefix)
    baseline = {}
    contextual = {}
    support_paths = 0
    for candidate in candidates:
        base_total = 0
        context_total = 0
        for donor in inverse.get(candidate, ()):
            similarity = int(source_dots.get(donor, 0))
            if similarity <= 0:
                continue
            contribution = similarity * int(profiles[donor][candidate])
            base_total += contribution
            best = 0
            for episode_prefix in table.get((donor, candidate), ()):
                if episode_prefix == prefix:
                    continue
                best = max(best, int(prefix_dots.get(episode_prefix, 0)))
            if best > 0:
                context_total += contribution * best
                support_paths += 1
        baseline[candidate] = base_total
        contextual[candidate] = context_total
    return baseline, contextual, support_paths


def 정확도(outcomes):
    return 100.0 * sum(outcomes) / max(1, len(outcomes))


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
    graph = g271.build_graph(train_rows, word_id)
    nearby = g300.주소가까이(vocabulary, original_vocabulary, frequency)
    test_seen = g300.직접쌍(test_rows, word_id)
    queries, query_audit = 질의만들기(test_rows, graph, test_seen, nearby, word_id, 질의수, 씨앗)

    main_table = 사건앞낱말표(train_rows, graph, word_id)
    tables = {"사건재생": main_table}
    shuffle_audits = {}
    for seed in 뒤섞기씨앗:
        tables[f"소유뒤섞기_{seed}"], shuffle_audits[str(seed)] = 소유뒤섞기(main_table, seed)

    choices = {"CCTC": []}
    activated = {name: 0 for name in tables}
    support_paths = {name: 0 for name in tables}
    for name in tables:
        choices[name] = []
    target_choices = []
    groups = []
    for sentence_hash, prefix, source, target, candidates in queries:
        baseline, main_context, paths = 한질의점수(graph, main_table, prefix, source, candidates)
        baseline_choice = g271.unique_positive(baseline, candidates)
        choices["CCTC"].append(baseline_choice)
        target_choices.append(target)
        groups.append(sentence_hash)
        choice, active = 고유사전식선택(main_context, baseline, candidates)
        choices["사건재생"].append(choice)
        activated["사건재생"] += int(active)
        support_paths["사건재생"] += paths
        for seed in 뒤섞기씨앗:
            name = f"소유뒤섞기_{seed}"
            _same_baseline, context_scores, local_paths = 한질의점수(
                graph, tables[name], prefix, source, candidates
            )
            local_choice, local_active = 고유사전식선택(context_scores, baseline, candidates)
            choices[name].append(local_choice)
            activated[name] += int(local_active)
            support_paths[name] += local_paths

    control_names = [f"소유뒤섞기_{seed}" for seed in 뒤섞기씨앗]
    choice_difference = {
        name: sum(a != b for a, b in zip(choices["사건재생"], choices[name])) / max(1, len(queries))
        for name in ["CCTC", *control_names]
    }
    integrity = {
        "queries": len(queries),
        **query_audit,
        "address_audit": g300.주소감사(vocabulary, original_vocabulary),
        "episode_edges": len(main_table),
        "episode_occurrences": sum(map(len, main_table.values())),
        "shuffle_audits": shuffle_audits,
    }
    mechanism_gates = {
        "S1_integrity": (
            len(queries) >= 질의수
            and query_audit["graph_pair_leaks"] == 0
            and query_audit["label_false_negatives"] == 0
            and query_audit["endpoint_echoes"] == 0
            and integrity["address_audit"]["roundtrip_mismatches"] == 0
            and integrity["address_audit"]["address_collisions"] == 0
            and all(audit["event_count_preserved"] and audit["edge_lengths_preserved"] for audit in shuffle_audits.values())
            and all(audit["fixed_rate"] <= 0.05 for audit in shuffle_audits.values())
        ),
        "S2_main_activation_ge_30pct": activated["사건재생"] / max(1, len(queries)) >= 0.30,
        "S3_main_differs_from_cctc_ge_20pct": choice_difference["CCTC"] >= 0.20,
        "S4_main_differs_from_each_shuffle_ge_20pct": all(choice_difference[name] >= 0.20 for name in control_names),
        "S5_nonexact_context_support_paths_ge_300": support_paths["사건재생"] >= 300,
    }
    answer_open = all(mechanism_gates.values())
    accuracy = strongest_control = boots = performance_gates = None
    if answer_open:
        outcomes = {
            name: [int(choice == target) for choice, target in zip(local_choices, target_choices)]
            for name, local_choices in choices.items()
        }
        accuracy = {name: 정확도(values) for name, values in outcomes.items()}
        strongest_control = max(control_names, key=accuracy.get)
        boots = {
            "vs_cctc": g244.sentence_bootstrap(outcomes, groups, "사건재생", "CCTC", 씨앗 + 700),
            "vs_control": g244.sentence_bootstrap(outcomes, groups, "사건재생", strongest_control, 씨앗 + 701),
        }
        performance_gates = {
            "Q1_vs_cctc_ge_5pp": accuracy["사건재생"] - accuracy["CCTC"] >= 5.0 and boots["vs_cctc"]["ci95"][0] > 0,
            "Q2_vs_control_ge_10pp": accuracy["사건재생"] - accuracy[strongest_control] >= 10.0 and boots["vs_control"]["ci95"][0] > 0,
        }
    verdict = (
        "CONTEXT_MATCHED_DONOR_REPLAY_1PCT_DEV_PASS"
        if answer_open and all(performance_gates.values())
        else ("CLOSE_CONTEXT_MATCHED_DONOR_REPLAY_BEFORE_SCORE" if not answer_open else "CLOSE_CONTEXT_MATCHED_DONOR_REPLAY")
    )
    payload = {
        "code_version": 코드판,
        "verdict": verdict,
        "split_audit": split,
        "integrity": integrity,
        "activated_queries": activated,
        "support_paths": support_paths,
        "choice_difference": choice_difference,
        "mechanism_gates": mechanism_gates,
        "answer_accuracy_opened": answer_open,
        "accuracy_percent": accuracy,
        "strongest_control": strongest_control,
        "bootstrap": boots,
        "performance_gates": performance_gates,
        "elapsed_seconds": time.time() - started,
        "hashes": {"card_sha256": 파일해시(카드), "code_sha256": 파일해시(Path(__file__))},
        "claim_boundary": ["1% 자연 개발판", "공식 상승 아님", "통과해도 전체판과 외부독립재현 필요"],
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
