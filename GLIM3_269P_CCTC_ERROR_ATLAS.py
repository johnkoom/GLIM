#!/usr/bin/env python3
"""GLIM3 269P: 267A 무손실 겹다리의 오답을 병소별로 해부한다."""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np

import GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8 as ext8
import GLIM3_267A_LOSSLESS_CCTC_INDEPENDENT_EXTERNAL9 as a267
import GLIM3_268P_CCTC_FROZEN101_CONSENSUS_EXTERNAL8 as g268


RESULTS = Path("glim3_269p_cctc_error_atlas_results.json")


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if values else None


def diagnose(read_rows, query_seed, shuffle_seeds):
    rows, source_audit = g268.의미판만들기(
        read_rows, query_seed, shuffle_seeds, 3_000
    )
    buckets = collections.Counter()
    ranks = []
    positive_target = 0
    topk = collections.Counter()
    correct_margins = []
    wrong_margins = []
    wrong_winners = collections.Counter()
    source_rows = collections.Counter()
    source_correct = collections.Counter()

    for row in rows:
        scores = row["semantic"]
        candidates = row["candidates"]
        target = row["target"]
        target_score = scores[target]
        maximum = max(scores.values())
        leaders = [word for word in candidates if scores[word] == maximum]
        rank = 1 + sum(scores[word] > target_score for word in candidates)
        ranks.append(rank)
        positive_target += int(target_score > 0)
        for k in (1, 2, 4, 8):
            topk[k] += int(rank <= k)
        source_rows[row["source"]] += 1

        if maximum <= 0:
            bucket = "전부무근거"
        elif target_score <= 0:
            bucket = "정답만무근거"
        elif target_score == maximum and len(leaders) > 1:
            bucket = "정답최상동점"
        elif target_score < maximum:
            bucket = "정답근거오순위"
        else:
            bucket = "유일정답"
            source_correct[row["source"]] += 1
        buckets[bucket] += 1

        sorted_scores = sorted(scores.values(), reverse=True)
        margin = sorted_scores[0] - sorted_scores[1]
        if bucket == "유일정답":
            correct_margins.append(margin)
        else:
            wrong_margins.append(margin)
            if maximum > 0 and leaders:
                for winner in leaders:
                    if winner != target:
                        wrong_winners[winner] += 1 / len(leaders)

    total = len(rows)
    errors = total - buckets["유일정답"]
    shares = {key: 100 * value / total for key, value in buckets.items()}
    error_shares = {
        key: 100 * value / max(1, errors)
        for key, value in buckets.items() if key != "유일정답"
    }
    repeated_sources = [word for word, count in source_rows.items() if count >= 2]
    return {
        "source_audit": source_audit,
        "rows": total,
        "accuracy_percent": shares.get("유일정답", 0.0),
        "bucket_counts": dict(buckets),
        "bucket_percent": shares,
        "error_bucket_percent": error_shares,
        "target_positive_support_percent": 100 * positive_target / total,
        "target_rank_recall_percent": {
            f"top{k}": 100 * topk[k] / total for k in (1, 2, 4, 8)
        },
        "target_rank_median": percentile(ranks, 50),
        "margin": {
            "correct_median": percentile(correct_margins, 50),
            "wrong_median": percentile(wrong_margins, 50),
        },
        "wrong_winner_top10": wrong_winners.most_common(10),
        "sources": {
            "unique": len(source_rows),
            "repeated": len(repeated_sources),
            "repeated_query_share_percent": 100 * sum(source_rows[w] for w in repeated_sources) / total,
        },
    }


def main():
    external8 = diagnose(ext8.read_external8, 266_001, (266_501, 266_502, 266_503))
    external9 = diagnose(a267.read_external9, 267_001, (267_501, 267_502, 267_503))
    expected = {"external8": 49.64401294498382, "external9": 50.29810298102981}
    reproduction = {
        "external8": abs(external8["accuracy_percent"] - expected["external8"]) < 1e-12,
        "external9": abs(external9["accuracy_percent"] - expected["external9"]) < 1e-12,
    }

    def dominant(report):
        error = report["error_bucket_percent"]
        coverage = error.get("전부무근거", 0.0) + error.get("정답만무근거", 0.0)
        ranking = error.get("정답근거오순위", 0.0)
        tie = error.get("정답최상동점", 0.0)
        if coverage > 50:
            return "연결도달범위학습", coverage
        if ranking > 50:
            return "경로신뢰도_문맥분리학습", ranking
        if tie >= 20:
            return "동점해소", tie
        return "불명확", max(coverage, ranking, tie)

    decisions = {"external8": dominant(external8), "external9": dominant(external9)}
    same = decisions["external8"][0] == decisions["external9"][0] != "불명확"
    payload = {
        "code_version": "GLIM3_269P_CCTC_ERROR_ATLAS_V1",
        "reproduction": reproduction,
        "external8": external8,
        "external9": external9,
        "decision_by_partition": decisions,
        "stable_direction": decisions["external8"][0] if same and all(reproduction.values()) else "가설재검토",
        "verdict": "DIAGNOSIS_VALID" if same and all(reproduction.values()) else "DIAGNOSIS_INCONCLUSIVE",
        "progress_change": {"학습": 0, "추론": 0, "출력": 0},
    }
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": payload["verdict"],
        "reproduction": reproduction,
        "decision_by_partition": decisions,
        "external8_error": external8["error_bucket_percent"],
        "external9_error": external9["error_bucket_percent"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
