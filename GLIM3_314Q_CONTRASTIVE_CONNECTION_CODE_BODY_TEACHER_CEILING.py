#!/usr/bin/env python3
"""GLIM3 314Q: 대조균형 연결코드의 101 몸통 의미교사 정보상한을 잰다."""

from __future__ import annotations

import collections
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
from GLIM3_246A_INTEGER_EXCESS_RELATION_LEARNING import q8_log2_ratio, q8_selftest
import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_254A_CONTRASTIVE_BALANCED_BINARY_CODE_EXTERNAL5 as b254
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300
import GLIM3_306A_CONTEXT_PROTOTYPE_EXTERNAL_REPLICATION as external_contract
import GLIM3_306P_FROZEN101_CONTEXT_STATE_WORD_PROTOTYPES as g306
import GLIM3_307P_SHARED_CONTEXT_GLYPH_LOCAL_COUPLING as g307


카드 = Path("GLIM3_314Q_대조연결코드_몸통교사_정보상한카드.md")
결과 = Path("glim3_314q_contrastive_connection_code_body_teacher_ceiling_results.json")
캐시 = Path("glim3_307a_external4k_exact_cache.json")
외부시작 = 3_200_000
질의수 = 300
씨앗 = 314_001
행뒤섞기씨앗들 = (314_501, 314_502, 314_503)
목표뒤섞기씨앗 = 314_601


def 오른쪽1양의장(train_words, vocabulary, word_id):
    counts = collections.defaultdict(collections.Counter)
    row_sum = collections.Counter()
    incoming = collections.Counter()
    total = 0
    for _digest, words in train_words:
        for source, target in zip(words, words[1:]):
            if source not in word_id or target not in word_id:
                continue
            counts[source][target] += 1
            row_sum[source] += 1
            incoming[target] += 1
            total += 1
    rows = []
    columns = []
    values = []
    for source, targets in counts.items():
        for target, count in targets.items():
            value = q8_log2_ratio(count * total, row_sum[source] * incoming[target])
            if value <= 0:
                continue
            rows.append(word_id[source])
            columns.append(word_id[target])
            values.append(value)
    matrix = sparse.csr_matrix(
        (np.asarray(values, dtype=np.int32), (rows, columns)),
        shape=(len(vocabulary), len(vocabulary)), dtype=np.int32,
    )
    return matrix, {
        "raw_pairs": int(sum(len(targets) for targets in counts.values())),
        "positive_entries": int(matrix.nnz),
        "total_events": int(total),
    }


def 코드선택(bundle, source_id, candidate_ids):
    source_bits = bundle["predictor"][source_id]
    values = b253.CODE_BITS - np.count_nonzero(
        bundle["target"][candidate_ids] != source_bits, axis=1
    )
    maximum = int(values.max())
    leaders = np.flatnonzero(values == maximum)
    return int(candidate_ids[int(leaders[0])]) if maximum > 0 and len(leaders) == 1 else None


def 초기선택(initial, source_id, candidate_ids):
    values = b253.CODE_BITS - np.count_nonzero(initial[candidate_ids] != initial[source_id], axis=1)
    maximum = int(values.max())
    leaders = np.flatnonzero(values == maximum)
    return int(candidate_ids[int(leaders[0])]) if maximum > 0 and len(leaders) == 1 else None


def 목표책임파괴선택(bundle, target_map, source_id, candidate_ids):
    source_bits = bundle["predictor"][source_id]
    wrong_ids = target_map[candidate_ids]
    values = b253.CODE_BITS - np.count_nonzero(
        bundle["target"][wrong_ids] != source_bits, axis=1
    )
    maximum = int(values.max())
    leaders = np.flatnonzero(values == maximum)
    return int(candidate_ids[int(leaders[0])]) if maximum > 0 and len(leaders) == 1 else None


def 실행():
    started = time.perf_counter()
    external_contract.외부시작 = 외부시작
    g307.외부캐시 = 캐시
    train_words, test_words, split = g307.외부4천저메모리()
    original_vocabulary, _original_id, original_frequency = g271.build_vocabulary(train_words)
    word_to_address = {word: g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    address_id = {word: index for index, word in enumerate(vocabulary)}
    surface_id = {word: index for index, word in enumerate(original_vocabulary)}
    frequency_surface = collections.Counter(original_frequency)
    frequency_address = collections.Counter({
        word_to_address[word]: original_frequency[word] for word in original_vocabulary
    })
    address_roundtrip = sum(
        g300.토큰복원(address) != word
        for address, word in zip(vocabulary, original_vocabulary)
    )
    address_collisions = len(vocabulary) - len(set(vocabulary))

    positive, matrix_audit = 오른쪽1양의장(
        train_words, original_vocabulary, surface_id
    )
    _negative_perm, inverse_columns, negative_fixed = b254.column_derangement(
        original_vocabulary, frequency_surface, 씨앗 + 40
    )
    contrastive = b254.build_signed(positive, inverse_columns)
    initial = b253.initial_balanced_codes(original_vocabulary)
    main = b253.learn_codes({b253.OUTPUT_CHANNEL: contrastive}, initial)
    row_controls = {}
    row_fixed = {}
    for index, seed in enumerate(행뒤섞기씨앗들, start=1):
        permutation, fixed = b253.frequency_matched_permutation(
            original_vocabulary, frequency_surface, seed
        )
        row_controls[f"출발책임파괴{index}"] = b253.learn_codes(
            {b253.OUTPUT_CHANNEL: contrastive[permutation, :].tocsr()}, initial
        )
        row_fixed[f"출발책임파괴{index}"] = fixed
    target_map, target_fixed = b253.frequency_matched_permutation(
        original_vocabulary, frequency_surface, 목표뒤섞기씨앗
    )

    train_rows = g300.주소자료(train_words, word_to_address)
    test_rows = g300.주소자료(test_words, word_to_address)
    graph = g271.build_graph(train_rows, address_id)
    test_seen = g300.직접쌍(test_rows, address_id)
    nearby = g300.주소가까이(vocabulary, original_vocabulary, frequency_address)
    queries, query_audit = g306.시험질의만들기(
        test_rows, graph, test_seen, nearby, address_id, 질의수, 씨앗 + 1
    )

    names = ["주력", "초기GLIM주소", *row_controls.keys(), "목표책임파괴", "CCTC"]
    choices = {name: [] for name in names}
    targets = []
    sentence_groups = []
    for digest, _pair_index, source, target, candidates in queries:
        source_id = address_id[source]
        candidate_ids = np.asarray([address_id[word] for word in candidates], dtype=np.int32)
        target_id = address_id[target]
        choices["주력"].append(코드선택(main, source_id, candidate_ids))
        choices["초기GLIM주소"].append(초기선택(initial, source_id, candidate_ids))
        for name, bundle in row_controls.items():
            choices[name].append(코드선택(bundle, source_id, candidate_ids))
        choices["목표책임파괴"].append(
            목표책임파괴선택(main, target_map, source_id, candidate_ids)
        )
        maps = g271.contribution_maps(graph, source, candidates)
        scores = g271.scores_from_maps(maps, candidates)
        cctc_choice = g271.unique_positive(scores, candidates)
        choices["CCTC"].append(address_id[cctc_choice] if cctc_choice is not None else None)
        targets.append(target_id)
        sentence_groups.append(digest)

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
    responsibility_controls = [*row_controls.keys(), "목표책임파괴"]
    strongest = max(responsibility_controls, key=lambda name: (accuracy[name], name))
    bootstrap = g244.sentence_bootstrap(
        outcomes, sentence_groups, "주력", strongest, 씨앗 + 900, reps=5_000
    )
    differences = {
        name: sum(a != b for a, b in zip(choices["주력"], choices[name])) / len(targets)
        for name in ["초기GLIM주소", *responsibility_controls]
    }

    predictor_health = b253.code_health(main["predictor"], main["active"])
    target_active = np.asarray(contrastive.getnnz(axis=0)).ravel() > 0
    target_health = b253.code_health(main["target"], target_active)
    mechanism_gates = {
        "S1_integrity": (
            len(queries) == 질의수
            and split["exact_prior_overlap"] == 0
            and split["exact_train_test_overlap"] == 0
            and query_audit["graph_pair_leaks"] == 0
            and query_audit["label_false_negatives"] == 0
            and address_roundtrip == 0
            and address_collisions == 0
        ),
        "S2_nonzero_connection_and_codes": (
            positive.nnz > 0 and contrastive.nnz > 0
            and predictor_health["rows"] > 0 and target_health["rows"] > 0
        ),
        "S3_exact_row_balance": (
            predictor_health["row_ones_min"] == b253.CODE_ONES
            and predictor_health["row_ones_max"] == b253.CODE_ONES
            and target_health["row_ones_min"] == b253.CODE_ONES
            and target_health["row_ones_max"] == b253.CODE_ONES
        ),
        "S4_code_health": all(
            health["unique_rate"] >= 0.95
            and health["column_rate_min"] >= 0.25
            and health["column_rate_max"] <= 0.75
            for health in (predictor_health, target_health)
        ),
        "S5_main_activation_ge_70pct": activation["주력"] >= 0.70,
        "S6_main_differs_all_controls_ge_20pct": all(value >= 0.20 for value in differences.values()),
    }
    teacher_gates = {
        "P1_main_accuracy_ge_20pct": accuracy["주력"] >= 20.0,
        "P2_gain_over_strongest_responsibility_control_ge_10pp": (
            accuracy["주력"] - accuracy[strongest] >= 10.0
        ),
        "P3_bootstrap_low_gt_zero": bootstrap["ci95"][0] > 0,
        "P4_gain_over_initial_glim_ge_5pp": (
            accuracy["주력"] - accuracy["초기GLIM주소"] >= 5.0
        ),
    }
    passed = all(mechanism_gates.values()) and all(teacher_gates.values())
    payload = {
        "code_version": "GLIM3_314Q_CONTRASTIVE_CONNECTION_CODE_BODY_TEACHER_CEILING_V1",
        "verdict": (
            "GLIM3_314Q_CONTRASTIVE_CONNECTION_CODE_BODY_TEACHER_CEILING_PASS"
            if passed else "GLIM3_314Q_CONTRASTIVE_CONNECTION_CODE_BODY_TEACHER_CEILING_FAIL"
        ),
        "configuration": {
            "train_rows": len(train_words),
            "test_rows": len(test_words),
            "vocabulary": len(vocabulary),
            "queries": len(queries),
            "code_bits": b253.CODE_BITS,
            "code_ones": b253.CODE_ONES,
            "backprop_used": False,
            "learned_word_rows_in_body": 0,
            "packed_xnor_executed": 0,
        },
        "accuracy_percent": accuracy,
        "activation_rates": activation,
        "strongest_responsibility_control": strongest,
        "choice_difference_rates": differences,
        "bootstrap_vs_strongest_responsibility_control": bootstrap,
        "audit": {
            "split": split,
            "query": query_audit,
            "matrix": matrix_audit,
            "contrastive_entries": int(contrastive.nnz),
            "predictor_health": predictor_health,
            "target_health": target_health,
            "negative_fixed_words": negative_fixed,
            "row_derangement_fixed_words": row_fixed,
            "target_derangement_fixed_words": target_fixed,
            "address_roundtrip_errors": address_roundtrip,
            "address_collisions": address_collisions,
            "q8_worst_error": q8_selftest(),
        },
        "mechanism_gates": mechanism_gates,
        "teacher_gates": teacher_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "provenance": {
            "card_sha256": g307.파일해시(카드),
            "code_sha256": g307.파일해시(Path(__file__)),
            "cache_sha256": g307.파일해시(캐시),
        },
        "claim_boundary": "몸통학습·생성개선이 아니라 대조연결코드의 현 자연판 의미교사 정보상한만 측정했다.",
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
        "strongest_responsibility_control": result["strongest_responsibility_control"],
        "choice_difference_rates": result["choice_difference_rates"],
        "mechanism_gates": result["mechanism_gates"],
        "teacher_gates": result["teacher_gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, default=g306.json기본))
