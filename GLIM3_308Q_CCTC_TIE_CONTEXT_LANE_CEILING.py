#!/usr/bin/env python3
"""GLIM3 308Q: CCTC 양의 동점만 다루는 문맥책임차선의 정보상한을 센다."""

from __future__ import annotations

import collections
import json
from pathlib import Path
import time

import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300
import GLIM3_306A_CONTEXT_PROTOTYPE_EXTERNAL_REPLICATION as external_contract
import GLIM3_306P_FROZEN101_CONTEXT_STATE_WORD_PROTOTYPES as g306
import GLIM3_307P_SHARED_CONTEXT_GLYPH_LOCAL_COUPLING as g307


카드 = Path("GLIM3_308Q_CCTC동점_문맥책임차선_정보상한카드.md")
결과 = Path("glim3_308q_cctc_tie_context_lane_ceiling_results.json")
캐시 = Path("glim3_307a_external4k_exact_cache.json")
외부시작 = 3_200_000
질의수 = 300
# 307A가 실제로 사용한 307P 질의 씨앗(307_001 + 1)을 그대로 재사용한다.
씨앗 = 307_002


def 실행():
    started = time.perf_counter()
    external_contract.외부시작 = 외부시작
    g307.외부캐시 = 캐시
    train_words, test_words, split = g307.외부4천저메모리()
    original_vocabulary, _original_id, original_frequency = g271.build_vocabulary(train_words)
    word_to_address = {word: g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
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

    counts = collections.Counter()
    tie_sizes = collections.Counter()
    responsible_candidates = total_tied_candidates = 0
    per_sentence = collections.Counter()
    for digest, _pair_index, source, target, candidates in queries:
        maps = g271.contribution_maps(graph, source, candidates)
        scores = g271.scores_from_maps(maps, candidates)
        maximum = max(scores.values())
        leaders = [candidate for candidate in candidates if scores[candidate] == maximum]
        if maximum <= 0:
            counts["all_zero"] += 1
            continue
        if len(leaders) == 1:
            counts["unique_positive"] += 1
            counts["unique_positive_correct"] += int(leaders[0] == target)
            continue
        counts["positive_tie"] += 1
        tie_sizes[len(leaders)] += 1
        target_inside = target in leaders
        counts["target_inside_positive_tie"] += int(target_inside)
        per_sentence[digest] += int(target_inside)
        for candidate in leaders:
            total_tied_candidates += 1
            responsible_candidates += int(bool(maps[candidate]))

    total = len(queries)
    activation = counts["positive_tie"] / max(1, total)
    oracle_gain = counts["target_inside_positive_tie"] / max(1, total)
    responsibility = responsible_candidates / max(1, total_tied_candidates)
    gates = {
        "G1_queries_300": total == 질의수,
        "G2_integrity": (
            split["exact_prior_overlap"] == 0
            and split["exact_train_test_overlap"] == 0
            and query_audit["graph_pair_leaks"] == 0
            and query_audit["label_false_negatives"] == 0
        ),
        "G3_positive_tie_activation_ge_5pct": activation >= 0.05,
        "G4_target_in_tie_oracle_gain_ge_5pp": oracle_gain >= 0.05,
        "G5_tied_candidate_responsibility_100pct": responsibility == 1.0,
    }
    passed = all(gates.values())
    payload = {
        "code_version": "GLIM3_308Q_CCTC_TIE_CONTEXT_LANE_CEILING_V1",
        "verdict": (
            "GLIM3_308Q_TIE_CONTEXT_LANE_INFORMATION_CEILING_PASS"
            if passed else "GLIM3_308Q_TIE_CONTEXT_LANE_INFORMATION_CEILING_FAIL"
        ),
        "configuration": {
            "external_offset": 외부시작,
            "train_rows": len(train_words),
            "test_rows": len(test_words),
            "queries": total,
            "answer_algorithm_executed": False,
        },
        "audit": {
            "split": split,
            "query": query_audit,
            "counts": dict(counts),
            "positive_tie_sizes": {str(k): v for k, v in sorted(tie_sizes.items())},
            "tied_candidates": total_tied_candidates,
            "responsible_tied_candidates": responsible_candidates,
            "sentences_with_recoverable_tie": len(per_sentence),
        },
        "rates": {
            "positive_tie_activation": activation,
            "target_in_positive_tie_oracle_gain": oracle_gain,
            "tied_candidate_responsibility": responsibility,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "provenance": {
            "card_sha256": g307.파일해시(카드),
            "code_sha256": g307.파일해시(Path(__file__)),
            "cache_sha256": g307.파일해시(캐시),
        },
        "claim_boundary": "정보상한만 측정했으며 문맥책임 학습 성능은 아직 시험하지 않았다.",
    }
    g307.원자저장(payload, 결과)
    return payload


if __name__ == "__main__":
    result = 실행()
    print(json.dumps({
        "verdict": result["verdict"],
        "counts": result["audit"]["counts"],
        "rates": result["rates"],
        "gates": result["gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False))
