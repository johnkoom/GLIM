#!/usr/bin/env python3
"""GLIM3 277P: 비후퇴 겹다리 뒤 남은 오답의 경로분포를 두 자연판에서 해부한다."""

from __future__ import annotations

import collections
import json
from pathlib import Path

import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_267A_LOSSLESS_CCTC_INDEPENDENT_EXTERNAL9 as a267
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_275P_NONBACKTRACKING_CCTC as g275


RESULTS = Path("glim3_277p_post_nonbacktrack_error_atlas_results.json")


def adjusted_contributions(graph, source, candidate, local):
    direct = graph["profiles"].get(source, {}).get(candidate, 0)
    adjusted = {}
    for donor, value in local.items():
        echo = 0
        if direct > 0 and len(graph["inverse"].get(candidate, ())) <= 3_000:
            echo = direct * graph["profiles"][donor][candidate] ** 2
        remaining = value - echo
        if remaining > 0:
            adjusted[donor] = remaining
    return adjusted


def path_stats(values):
    if not values:
        return {"donors": 0, "top_share": 1.0, "effective": 0.0}
    total = sum(values.values())
    square = sum(value * value for value in values.values())
    return {
        "donors": len(values),
        "top_share": max(values.values()) / total,
        "effective": total * total / square,
    }


def mean(values):
    return sum(values) / len(values) if values else None


def diagnose(read_rows, seed, expected):
    train_rows, test_rows, split = read_rows(400_000)
    vocabulary, word_id, frequency = g271.build_vocabulary(train_rows)
    nearby = g271.nearby_builder(vocabulary, frequency)
    graph = g271.build_graph(train_rows, word_id)
    tests = g271.test_queries(test_rows, graph, nearby, word_id, seed)
    correct = 0
    error_buckets = collections.Counter()
    target_more_donors = target_more_effective = target_less_concentrated = 0
    target_stats = collections.defaultdict(list)
    winner_stats = collections.defaultdict(list)
    self_donor_queries = self_donor_candidates = 0
    rank_recall = collections.Counter()

    for _sentence_hash, source, target, candidates in tests:
        maps = g271.contribution_maps(graph, source, candidates)
        base = g271.scores_from_maps(maps, candidates)
        echo = {word: g275.endpoint_echo(graph, source, word) for word in candidates}
        scores = {word: base[word] - echo[word] for word in candidates}
        prediction = g271.unique_positive(scores, candidates)
        correct += int(prediction == target)
        target_rank = 1 + sum(scores[word] > scores[target] for word in candidates)
        for k in (1, 2, 4, 8):
            rank_recall[k] += int(target_rank <= k)

        local_self = 0
        for candidate in candidates:
            adjusted = adjusted_contributions(
                graph, source, candidate, maps[candidate]
            )
            if adjusted.get(candidate, 0) > 0:
                local_self += 1
        self_donor_queries += int(local_self > 0)
        self_donor_candidates += local_self

        if prediction == target:
            continue
        if scores[target] <= 0:
            error_buckets["정답근거부족"] += 1
            continue
        error_buckets["양의경로오순위"] += 1
        maximum = max(scores[word] for word in candidates if word != target)
        winners = sorted(
            word for word in candidates if word != target and scores[word] == maximum
        )
        winner = winners[0]
        target_path = path_stats(adjusted_contributions(
            graph, source, target, maps[target]
        ))
        winner_path = path_stats(adjusted_contributions(
            graph, source, winner, maps[winner]
        ))
        for key in target_path:
            target_stats[key].append(target_path[key])
            winner_stats[key].append(winner_path[key])
        target_more_donors += int(target_path["donors"] > winner_path["donors"])
        target_more_effective += int(target_path["effective"] > winner_path["effective"])
        target_less_concentrated += int(target_path["top_share"] < winner_path["top_share"])

    total = len(tests)
    errors = total - correct
    accuracy = 100 * correct / total
    return {
        "split": split,
        "queries": total,
        "accuracy_percent": accuracy,
        "exact_reproduction": abs(accuracy - expected) < 1e-12,
        "error_counts": dict(error_buckets),
        "error_percent": {
            key: 100 * value / errors for key, value in error_buckets.items()
        },
        "target_rank_recall_percent": {
            f"top{k}": 100 * rank_recall[k] / total for k in (1, 2, 4, 8)
        },
        "positive_error_path_comparison_percent": {
            "target_more_donors": 100 * target_more_donors / max(1, error_buckets["양의경로오순위"]),
            "target_more_effective_donors": 100 * target_more_effective / max(1, error_buckets["양의경로오순위"]),
            "target_less_top1_concentrated": 100 * target_less_concentrated / max(1, error_buckets["양의경로오순위"]),
        },
        "path_stat_means": {
            "target": {key: mean(values) for key, values in target_stats.items()},
            "wrong_winner": {key: mean(values) for key, values in winner_stats.items()},
        },
        "self_donor": {
            "queries": self_donor_queries,
            "query_rate": self_donor_queries / total,
            "candidates": self_donor_candidates,
            "mean_candidates_per_query": self_donor_candidates / total,
        },
    }


def main():
    external8 = diagnose(ext8.read_external8, 266_001, 51.067961165048544)
    external9 = diagnose(a267.read_external9, 267_001, 51.81571815718157)
    valid = external8["exact_reproduction"] and external9["exact_reproduction"]
    self_donor = (
        external8["self_donor"]["query_rate"] >= 0.05
        and external9["self_donor"]["query_rate"] >= 0.05
    )
    diversity = all(
        report["error_percent"].get("양의경로오순위", 0) >= 90
        and report["positive_error_path_comparison_percent"]["target_more_effective_donors"] >= 55
        for report in (external8, external9)
    )
    if not valid:
        direction = "재현실패"
    elif self_donor:
        direction = "후보자기대여제거"
    elif diversity:
        direction = "독립경로합의"
    else:
        direction = "과제정보상한재검토"
    payload = {
        "code_version": "GLIM3_277P_POST_NONBACKTRACK_ERROR_ATLAS_V1",
        "verdict": "DIAGNOSIS_VALID" if valid else "DIAGNOSIS_INVALID",
        "external8": external8,
        "external9": external9,
        "next_direction": direction,
        "progress_change": {"학습": 0, "추론": 0, "출력": 0},
    }
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": payload["verdict"],
        "next_direction": direction,
        "external8_error": external8["error_percent"],
        "external9_error": external9["error_percent"],
        "external8_path": external8["positive_error_path_comparison_percent"],
        "external9_path": external9["positive_error_path_comparison_percent"],
        "self_donor_rates": [external8["self_donor"]["query_rate"], external9["self_donor"]["query_rate"]],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
