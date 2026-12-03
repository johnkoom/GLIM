#!/usr/bin/env python3
"""GLIM3 279P: 엄격미본 후보대칭과 source-only 정보상한을 감사한다."""

from __future__ import annotations

import collections
import json
from pathlib import Path
import random

import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_275P_NONBACKTRACKING_CCTC as g275


RESULTS = Path("glim3_279p_strict_unseen_symmetry_information_results.json")
REBUILD_SEED = 279_001


def accuracy(values):
    return 100.0 * sum(values) / len(values) if values else None


def nonbacktracking_scores(graph, source, candidates):
    maps = g271.contribution_maps(graph, source, candidates)
    raw = g271.scores_from_maps(maps, candidates)
    return {
        word: raw[word] - g275.endpoint_echo(graph, source, word)
        for word in candidates
    }


def unique_count_winner(counts, candidates):
    scores = {word: counts.get(word, 0) for word in candidates}
    return g271.unique_positive(scores, candidates)


def run():
    train_rows, test_rows, split_audit = ext8.read_external8(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    tests = g271.test_queries(test_rows, graph, nearby, word_id, 266_001)

    heldout = collections.defaultdict(collections.Counter)
    for _digest, sentence in test_rows:
        for source, target in zip(sentence, sentence[1:]):
            if source in graph["profiles"] and target in word_id:
                heldout[source][target] += 1

    original = []
    clean = []
    contaminated = []
    full_oracle = []
    leave_one_out_oracle = []
    seen_distractor_hist = collections.Counter()
    source_target_diversity = []
    source_majority_share = []
    rng = random.Random(REBUILD_SEED)
    rebuilt = []
    rebuild_skipped = 0

    for _sentence_hash, source, target, candidates in tests:
        scores = nonbacktracking_scores(graph, source, candidates)
        hit = int(g271.unique_positive(scores, candidates) == target)
        original.append(hit)

        seen_distractors = sum(
            (source, word) in graph["seen_pairs"]
            for word in candidates if word != target
        )
        seen_distractor_hist[seen_distractors] += 1
        (clean if seen_distractors == 0 else contaminated).append(hit)

        counts = heldout[source]
        full_oracle.append(int(unique_count_winner(counts, candidates) == target))
        loo = counts.copy()
        loo[target] -= 1
        if loo[target] <= 0:
            del loo[target]
        leave_one_out_oracle.append(
            int(unique_count_winner(loo, candidates) == target)
        )
        total = sum(counts.values())
        source_target_diversity.append(len(counts))
        source_majority_share.append(max(counts.values()) / total)

        pool = [
            word for word in nearby(target)
            if word != target and (source, word) not in graph["seen_pairs"]
        ]
        if len(pool) < 7:
            rebuild_skipped += 1
            continue
        new_candidates = [target] + rng.sample(pool, 7)
        rng.shuffle(new_candidates)
        new_scores = nonbacktracking_scores(graph, source, new_candidates)
        rebuilt.append(int(g271.unique_positive(new_scores, new_candidates) == target))

    contaminated_rate = len(contaminated) / len(tests)
    clean_accuracy = accuracy(clean)
    contaminated_accuracy = accuracy(contaminated)
    rebuilt_accuracy = accuracy(rebuilt)
    full_oracle_accuracy = accuracy(full_oracle)
    loo_oracle_accuracy = accuracy(leave_one_out_oracle)
    clean_gap = (
        clean_accuracy - contaminated_accuracy
        if clean_accuracy is not None and contaminated_accuracy is not None else None
    )
    symmetry_trigger = (
        contaminated_rate >= 0.10
        and clean_gap is not None
        and (clean_gap >= 5.0 or rebuilt_accuracy - contaminated_accuracy >= 5.0)
    )
    information_trigger = full_oracle_accuracy < 75.0
    if symmetry_trigger:
        direction = "전후보엄격미본_대칭후보판등록"
    elif information_trigger:
        direction = "앞낱말하나과제종료_문장문맥연결로전환"
    else:
        direction = "과제유지_다른정보원가설"

    payload = {
        "code_version": "GLIM3_279P_STRICT_UNSEEN_SYMMETRY_INFORMATION_V1",
        "verdict": "DIAGNOSIS_VALID",
        "split_audit": split_audit,
        "queries": len(tests),
        "original_nonbacktracking_accuracy_percent": accuracy(original),
        "candidate_asymmetry": {
            "queries_with_seen_distractor": len(contaminated),
            "rate": contaminated_rate,
            "seen_distractor_histogram": dict(sorted(seen_distractor_hist.items())),
            "clean_queries": len(clean),
            "clean_accuracy_percent": clean_accuracy,
            "contaminated_accuracy_percent": contaminated_accuracy,
            "clean_minus_contaminated_percent_points": clean_gap,
            "rebuilt_all_unseen_queries": len(rebuilt),
            "rebuilt_skipped": rebuild_skipped,
            "rebuilt_accuracy_percent": rebuilt_accuracy,
        },
        "source_only_information": {
            "mean_distinct_heldout_targets": (
                sum(source_target_diversity) / len(source_target_diversity)
            ),
            "mean_empirical_majority_share": (
                sum(source_majority_share) / len(source_majority_share)
            ),
            "full_test_count_oracle_accuracy_percent": full_oracle_accuracy,
            "leave_one_occurrence_out_oracle_accuracy_percent": loo_oracle_accuracy,
        },
        "direction_triggers": {
            "candidate_symmetry": symmetry_trigger,
            "source_only_information": information_trigger,
        },
        "next_direction": direction,
        "claim_boundary": [
            "진단판이며 새 의미 성능 PASS가 아님",
            "시험 전체 횟수 예언은 이론적 베이즈 상한이 아니라 유한 재표본 진단",
            "자유생성·101·packed-XNOR 주장이 아님",
        ],
        "progress_change": {"학습": 0, "추론": 0, "출력": 0},
    }
    RESULTS.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    result = run()
    print(json.dumps({
        "verdict": result["verdict"],
        "original": result["original_nonbacktracking_accuracy_percent"],
        "candidate_asymmetry": result["candidate_asymmetry"],
        "source_only_information": result["source_only_information"],
        "next_direction": result["next_direction"],
    }, ensure_ascii=False))
