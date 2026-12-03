#!/usr/bin/env python3
"""GLIM3 315Q: CCTC 무손실 선택증류용 직접미본 학습사건 상한을 잰다."""

from __future__ import annotations

import collections
import json
from pathlib import Path
import time

import numpy as np

import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300
import GLIM3_306A_CONTEXT_PROTOTYPE_EXTERNAL_REPLICATION as external_contract
import GLIM3_306P_FROZEN101_CONTEXT_STATE_WORD_PROTOTYPES as g306
import GLIM3_307P_SHARED_CONTEXT_GLYPH_LOCAL_COUPLING as g307


카드 = Path("GLIM3_315Q_CCTC무손실선택증류_학습사건상한카드.md")
결과 = Path("glim3_315q_cctc_lossless_selection_distillation_event_ceiling_results.json")
사건파일 = Path("glim3_315q_cctc_teacher_events.json")
캐시 = Path("glim3_307a_external4k_exact_cache.json")
외부시작 = 3_200_000
원시질의상한 = 5_000
필요사건 = 512
씨앗 = 315_001
책임파괴씨앗들 = (315_501, 315_502, 315_503)


def 예측가능(word: str, char2idx) -> bool:
    return bool(word) and all(char2idx.get(char, 0) != 0 for char in word)


def 실행():
    started = time.perf_counter()
    external_contract.외부시작 = 외부시작
    g307.외부캐시 = 캐시
    external_train, external_test, split = g307.외부4천저메모리()
    discovery = []
    teacher_rows = []
    for row in external_train:
        byte = int(row[0][:2], 16)
        (discovery if byte < 0xCC else teacher_rows).append(row)
    discovery_hashes = {digest for digest, _words in discovery}
    teacher_hashes = {digest for digest, _words in teacher_rows}
    external_test_hashes = {digest for digest, _words in external_test}

    original_vocabulary, _original_id, original_frequency = g271.build_vocabulary(discovery)
    word_to_address = {word: g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    surface_by_address = dict(zip(vocabulary, original_vocabulary))
    word_id = {word: index for index, word in enumerate(vocabulary)}
    frequency = collections.Counter({
        word_to_address[word]: original_frequency[word] for word in original_vocabulary
    })
    discovery_address = g300.주소자료(discovery, word_to_address)
    teacher_address = g300.주소자료(teacher_rows, word_to_address)
    graph = g271.build_graph(discovery_address, word_id)
    teacher_seen = g300.직접쌍(teacher_address, word_id)
    nearby = g300.주소가까이(vocabulary, original_vocabulary, frequency)
    queries, query_audit = g306.시험질의만들기(
        teacher_address, graph, teacher_seen, nearby, word_id,
        원시질의상한, 씨앗 + 1,
    )

    device = k104.configure_device(False)
    model, probe, char2idx, _idx2char, frame_table, anchor = k104.load_anchor(
        str(k104.DEFAULT_CHECKPOINT), device
    )
    del model, probe, frame_table
    labels, groups = g306.빈도층들(vocabulary, frequency)
    source_maps = []
    source_fixed = []
    for seed in 책임파괴씨앗들:
        mapping, fixed = g306.빈도층뒤섞기(groups, len(vocabulary), seed)
        source_maps.append(mapping)
        source_fixed.append(fixed)

    names = ["주력", "출발책임파괴1", "출발책임파괴2", "출발책임파괴3"]
    choices = {name: [] for name in names}
    targets = []
    sentence_groups = []
    teacher_events = []
    predictable_queries = 0
    for digest, pair_index, source, target, candidates in queries:
        candidate_surfaces = [surface_by_address[word] for word in candidates]
        if not all(예측가능(word, char2idx) for word in candidate_surfaces):
            continue
        predictable_queries += 1
        maps = g271.contribution_maps(graph, source, candidates)
        scores = g271.scores_from_maps(maps, candidates)
        main_choice = g271.unique_positive(scores, candidates)
        choices["주력"].append(main_choice)
        for index, mapping in enumerate(source_maps, start=1):
            broken_source = vocabulary[int(mapping[word_id[source]])]
            broken_maps = g271.contribution_maps(graph, broken_source, candidates)
            broken_scores = g271.scores_from_maps(broken_maps, candidates)
            choices[f"출발책임파괴{index}"].append(
                g271.unique_positive(broken_scores, candidates)
            )
        targets.append(target)
        sentence_groups.append(digest)
        if main_choice == target:
            teacher_events.append({
                "digest": digest,
                "pair_index": int(pair_index),
                "source": surface_by_address[source],
                "target": surface_by_address[target],
                "candidates": candidate_surfaces,
            })

    outcomes = {
        name: [int(choice == target) for choice, target in zip(values, targets)]
        for name, values in choices.items()
    }
    accuracy = {
        name: 100.0 * sum(values) / max(1, len(values)) for name, values in outcomes.items()
    }
    activation = {
        name: sum(choice is not None for choice in values) / max(1, len(values))
        for name, values in choices.items()
    }
    controls = names[1:]
    strongest = max(controls, key=lambda name: (accuracy[name], name))
    bootstrap = g244.sentence_bootstrap(
        outcomes, sentence_groups, "주력", strongest, 씨앗 + 900, reps=5_000
    )
    differences = {
        name: sum(a != b for a, b in zip(choices["주력"], choices[name]))
              / max(1, len(targets))
        for name in controls
    }
    address_roundtrip = sum(
        g300.토큰복원(address) != word
        for address, word in zip(vocabulary, original_vocabulary)
    )
    address_collisions = len(vocabulary) - len(set(vocabulary))
    gates = {
        "G1_integrity": (
            not (discovery_hashes & teacher_hashes)
            and not ((discovery_hashes | teacher_hashes) & external_test_hashes)
            and split["exact_prior_overlap"] == 0
            and split["exact_train_test_overlap"] == 0
            and query_audit["graph_pair_leaks"] == 0
            and query_audit["label_false_negatives"] == 0
            and address_roundtrip == 0
            and address_collisions == 0
        ),
        "G2_raw_queries_ge_1000": len(queries) >= 1_000,
        "G3_predictable_queries_ge_800": predictable_queries >= 800,
        "G4_main_activation_ge_70pct": activation["주력"] >= 0.70,
        "G5_main_accuracy_ge_30pct": accuracy["주력"] >= 30.0,
        "G6_gain_over_strongest_control_ge_15pp": (
            accuracy["주력"] - accuracy[strongest] >= 15.0
        ),
        "G7_bootstrap_low_gt_zero": bootstrap["ci95"][0] > 0,
        "G8_teacher_events_ge_512": len(teacher_events) >= 필요사건,
    }
    passed = all(gates.values())
    selected_events = teacher_events[:필요사건] if passed else []
    event_payload = {
        "code_version": "GLIM3_315Q_CCTC_TEACHER_EVENTS_V1",
        "authorized_for_315p": passed,
        "events": selected_events,
        "event_count": len(selected_events),
        "source_query_count": len(queries),
        "predictable_query_count": predictable_queries,
    }
    g307.원자저장(event_payload, 사건파일)
    payload = {
        "code_version": "GLIM3_315Q_CCTC_LOSSLESS_SELECTION_DISTILLATION_EVENT_CEILING_V1",
        "verdict": (
            "GLIM3_315Q_CCTC_LOSSLESS_SELECTION_DISTILLATION_EVENT_CEILING_PASS"
            if passed else "GLIM3_315Q_CCTC_LOSSLESS_SELECTION_DISTILLATION_EVENT_CEILING_FAIL"
        ),
        "configuration": {
            "external_train_rows": len(external_train),
            "external_test_rows_held_out": len(external_test),
            "discovery_rows": len(discovery),
            "teacher_rows": len(teacher_rows),
            "vocabulary": len(vocabulary),
            "raw_queries": len(queries),
            "predictable_queries": predictable_queries,
            "teacher_events": len(teacher_events),
            "authorized_events": len(selected_events),
            "backprop_used": False,
            "packed_xnor_executed": 0,
        },
        "accuracy_percent": accuracy,
        "activation_rates": activation,
        "strongest_control": strongest,
        "choice_difference_rates": differences,
        "bootstrap_vs_strongest_control": bootstrap,
        "audit": {
            "split": split,
            "query": query_audit,
            "discovery_teacher_overlap": len(discovery_hashes & teacher_hashes),
            "train_external_test_overlap": len((discovery_hashes | teacher_hashes) & external_test_hashes),
            "source_derangement_fixed_words": source_fixed,
            "address_roundtrip_errors": address_roundtrip,
            "address_collisions": address_collisions,
            "checkpoint_anchor": anchor,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "provenance": {
            "card_sha256": g307.파일해시(카드),
            "code_sha256": g307.파일해시(Path(__file__)),
            "cache_sha256": g307.파일해시(캐시),
            "checkpoint_sha256": g307.파일해시(Path(k104.DEFAULT_CHECKPOINT)),
            "event_file": str(사건파일),
        },
        "claim_boundary": "몸통학습·생성성능이 아니라 CCTC 무손실 선택증류용 자기표지 사건상한만 측정했다.",
    }
    g307.원자저장(payload, 결과)
    return payload


if __name__ == "__main__":
    result = 실행()
    print(json.dumps({
        "verdict": result["verdict"],
        "configuration": result["configuration"],
        "accuracy_percent": result["accuracy_percent"],
        "activation_rates": result["activation_rates"],
        "strongest_control": result["strongest_control"],
        "choice_difference_rates": result["choice_difference_rates"],
        "gates": result["gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, default=g306.json기본))
