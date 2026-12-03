#!/usr/bin/env python3
"""GLIM3 311Q: 무손실 CCTC 연결분포의 512칸 6비트 GLIM 스케치 상한을 잰다."""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300
import GLIM3_306A_CONTEXT_PROTOTYPE_EXTERNAL_REPLICATION as external_contract
import GLIM3_306P_FROZEN101_CONTEXT_STATE_WORD_PROTOTYPES as g306
import GLIM3_307P_SHARED_CONTEXT_GLYPH_LOCAL_COUPLING as g307


카드 = Path("GLIM3_311Q_CCTC연결분포_512칸글림스케치상한카드.md")
결과 = Path("glim3_311q_cctc_distribution_512_glim_sketch_ceiling_results.json")
캐시 = Path("glim3_307a_external4k_exact_cache.json")
외부시작 = 3_200_000
상태폭 = 512
해시수 = 4
최대눈금 = 63
질의수 = 300
씨앗 = 307_002


def 주소위치(address: bytes, family: bytes) -> tuple[int, ...]:
    output = []
    for index in range(해시수):
        person = (family + bytes([index]))[:16].ljust(16, b"\0")
        digest = hashlib.blake2b(address, digest_size=8, person=person).digest()
        output.append(int.from_bytes(digest, "little") & (상태폭 - 1))
    return tuple(output)


def 안정무작위주소(surface: str) -> bytes:
    return hashlib.sha256(("GLIM311_RANDOM:" + surface).encode("utf-8")).digest()


def q3로그(value: int) -> int:
    if value <= 0:
        return 0
    exponent = value.bit_length() - 1
    base = 1 << exponent
    fraction = ((value - base) << 3) // base
    return (exponent << 3) + min(7, fraction)


def 눈금표(scores):
    positive = {word: value for word, value in scores.items() if value > 0}
    if not positive:
        return {}
    logs = {word: q3로그(value) for word, value in positive.items()}
    low = min(logs.values())
    high = max(logs.values())
    if high == low:
        return {word: 최대눈금 for word in logs}
    return {
        word: 1 + ((value - low) * (최대눈금 - 1) // (high - low))
        for word, value in logs.items()
    }


def 전체점수(graph, source):
    scores = collections.Counter()
    dots = graph["shared_dots"](source)
    for donor, similarity in dots.items():
        for target, edge in graph["profiles"].get(donor, {}).items():
            scores[target] += similarity * edge
    return scores


def 스케치쓰기(levels, address_of, family):
    state = np.zeros(상태폭, dtype=np.int16)
    collisions = 0
    occupied = set()
    for word, level in levels.items():
        for position in 주소위치(address_of(word), family):
            collisions += int(position in occupied)
            occupied.add(position)
            if level > state[position]:
                state[position] = level
    return state, collisions, len(occupied)


def 스케치읽기(state, address, family):
    return min(int(state[position]) for position in 주소위치(address, family))


def 고유선택(scores, candidates):
    maximum = max(scores[candidate] for candidate in candidates)
    leaders = [candidate for candidate in candidates if scores[candidate] == maximum]
    return leaders[0] if maximum > 0 and len(leaders) == 1 else None


def 실행():
    started = time.perf_counter()
    external_contract.외부시작 = 외부시작
    g307.외부캐시 = 캐시
    train_words, test_words, split = g307.외부4천저메모리()
    original_vocabulary, _original_id, original_frequency = g271.build_vocabulary(train_words)
    word_to_address = {word: g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    surface = dict(zip(vocabulary, original_vocabulary))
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
        test_rows, graph, test_seen, nearby, word_id, 질의수, 씨앗
    )
    _labels, groups = g306.빈도층들(vocabulary, frequency)
    write_map, write_fixed = g306.빈도층뒤섞기(groups, len(vocabulary), 씨앗 + 41)

    full_rows = {}
    exact_reproduced = True
    choices = {name: [] for name in ("CCTC", "GLIM스케치", "무작위스케치", "책임파괴")}
    targets = []
    sentence_groups = []
    audit_totals = collections.Counter()
    for digest, _pair_index, source, target, candidates in queries:
        if source not in full_rows:
            full_rows[source] = 전체점수(graph, source)
        scores = full_rows[source]
        direct_maps = g271.contribution_maps(graph, source, candidates)
        direct_scores = g271.scores_from_maps(direct_maps, candidates)
        exact_reproduced &= all(scores.get(word, 0) == direct_scores[word] for word in candidates)
        levels = 눈금표(scores)

        main_state, main_collisions, main_occupied = 스케치쓰기(
            levels, lambda word: word, b"GLIM311_MAIN"
        )
        random_state, random_collisions, random_occupied = 스케치쓰기(
            levels, lambda word: 안정무작위주소(surface[word]), b"GLIM311_RAND"
        )
        broken_state, broken_collisions, broken_occupied = 스케치쓰기(
            levels,
            lambda word: vocabulary[int(write_map[word_id[word]])],
            b"GLIM311_MAIN",
        )
        main_scores = {
            word: 스케치읽기(main_state, word, b"GLIM311_MAIN") for word in candidates
        }
        random_scores = {
            word: 스케치읽기(
                random_state, 안정무작위주소(surface[word]), b"GLIM311_RAND"
            ) for word in candidates
        }
        broken_scores = {
            word: 스케치읽기(broken_state, word, b"GLIM311_MAIN") for word in candidates
        }
        choices["CCTC"].append(g271.unique_positive(direct_scores, candidates))
        choices["GLIM스케치"].append(고유선택(main_scores, candidates))
        choices["무작위스케치"].append(고유선택(random_scores, candidates))
        choices["책임파괴"].append(고유선택(broken_scores, candidates))
        targets.append(target)
        sentence_groups.append(digest)
        audit_totals.update({
            "main_collisions": main_collisions,
            "random_collisions": random_collisions,
            "broken_collisions": broken_collisions,
            "main_occupied": main_occupied,
            "random_occupied": random_occupied,
            "broken_occupied": broken_occupied,
            "compiled_positive_words": len(levels),
            "state_out_of_range": int(main_state.min() < 0 or main_state.max() > 최대눈금),
        })

    outcomes = {
        name: [int(choice == target) for choice, target in zip(values, targets)]
        for name, values in choices.items()
    }
    accuracy = {
        name: 100.0 * sum(values) / len(values) for name, values in outcomes.items()
    }
    activation = {
        name: sum(choice is not None for choice in values) / len(values)
        for name, values in choices.items()
    }
    differences = {
        name: sum(a != b for a, b in zip(choices["GLIM스케치"], choices[name])) / len(targets)
        for name in ("CCTC", "무작위스케치", "책임파괴")
    }
    agreements = {
        name: sum(a == b for a, b in zip(choices["GLIM스케치"], choices[name])) / len(targets)
        for name in ("CCTC", "무작위스케치", "책임파괴")
    }
    bootstrap = g244.sentence_bootstrap(
        outcomes, sentence_groups, "GLIM스케치", "책임파괴", 씨앗 + 900, reps=5_000
    )
    mechanism_gates = {
        "S1_exact_cctc_reproduced": bool(exact_reproduced),
        "S2_integrity": (
            len(queries) == 질의수
            and split["exact_prior_overlap"] == 0
            and split["exact_train_test_overlap"] == 0
            and query_audit["graph_pair_leaks"] == 0
            and query_audit["label_false_negatives"] == 0
        ),
        "S3_main_activation_ge_30pct": activation["GLIM스케치"] >= 0.30,
        "S4_main_agrees_cctc_ge_70pct": agreements["CCTC"] >= 0.70,
        "S5_main_differs_broken_ge_20pct": differences["책임파괴"] >= 0.20,
        "S6_integer_q6_state": audit_totals["state_out_of_range"] == 0,
    }
    translation_gates = {
        "P1_within_5pp_of_cctc": accuracy["GLIM스케치"] >= accuracy["CCTC"] - 5.0,
        "P2_gain_over_broken_ge_10pp": accuracy["GLIM스케치"] - accuracy["책임파괴"] >= 10.0,
        "P3_bootstrap_vs_broken_low_gt_zero": bootstrap["ci95"][0] > 0,
        "P4_main_activation_ge_70pct": activation["GLIM스케치"] >= 0.70,
    }
    passed = all(mechanism_gates.values()) and all(translation_gates.values())
    payload = {
        "code_version": "GLIM3_311Q_CCTC_DISTRIBUTION_512_GLIM_SKETCH_CEILING_V1",
        "verdict": (
            "GLIM3_311Q_CCTC_DISTRIBUTION_GLIM_SKETCH_TRANSLATION_CEILING_PASS"
            if passed else "GLIM3_311Q_CCTC_DISTRIBUTION_GLIM_SKETCH_TRANSLATION_CEILING_FAIL"
        ),
        "configuration": {
            "train_rows": len(train_words),
            "test_rows": len(test_words),
            "queries": len(queries),
            "state_width": 상태폭,
            "levels_per_cell": 최대눈금 + 1,
            "hashes_per_word": 해시수,
            "learned_parameters": 0,
            "packed_xnor_executed": 0,
        },
        "accuracy_percent": accuracy,
        "activation_rates": activation,
        "choice_agreement_rates": agreements,
        "choice_difference_rates": differences,
        "bootstrap_vs_broken": bootstrap,
        "audit": {
            "split": split,
            "query": query_audit,
            "unique_sources": len(full_rows),
            "write_derangement_fixed_words": write_fixed,
            **{key: int(value) for key, value in audit_totals.items()},
        },
        "mechanism_gates": mechanism_gates,
        "translation_gates": translation_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "provenance": {
            "card_sha256": g307.파일해시(카드),
            "code_sha256": g307.파일해시(Path(__file__)),
            "cache_sha256": g307.파일해시(캐시),
        },
        "claim_boundary": "학습·생성 성능이 아니라 512칸 Q6 연결분포 번역상한만 측정했다.",
    }
    g307.원자저장(payload, 결과)
    return payload


if __name__ == "__main__":
    result = 실행()
    print(json.dumps({
        "verdict": result["verdict"],
        "accuracy_percent": result["accuracy_percent"],
        "activation_rates": result["activation_rates"],
        "choice_agreement_rates": result["choice_agreement_rates"],
        "choice_difference_rates": result["choice_difference_rates"],
        "mechanism_gates": result["mechanism_gates"],
        "translation_gates": result["translation_gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False))
