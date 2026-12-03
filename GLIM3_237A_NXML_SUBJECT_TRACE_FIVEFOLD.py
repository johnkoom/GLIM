#!/usr/bin/env python3
"""GLIM3 237A: 155의 NXML 주어 자격흔적을 다섯 문서겹에서 재현한다."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import GLIM3_155_FINITE_ELIGIBILITY_TRACE_BINDER as g155


CODE_VERSION = "GLIM3_237A_NXML_SUBJECT_TRACE_FIVEFOLD_V1"
CARD = Path("GLIM3_237A_신문주어_자격흔적_다섯겹재현_실험카드.md")
SMOKE = Path("glim3_237a_nxml_subject_trace_smoke.json")
RESULTS = Path("glim3_237a_nxml_subject_trace_fivefold_results.json")
MAIN_SUPPORT = 8
DISTANCE_SUPPORT = 32
SHUFFLE_SEEDS = tuple(237_100 + i for i in range(16))


def fold_for(document_id: str) -> int:
    raw = ("237A\x1f" + document_id).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % 5


def weighted_score(parts: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(row["queries"] for row in parts)
    present = sum(row["candidate_present"] for row in parts)
    correct = sum(row["correct"] for row in parts)
    return {
        "queries": total,
        "candidate_present": present,
        "candidate_coverage": present / total if total else 0.0,
        "correct": correct,
        "overall_accuracy": correct / total if total else 0.0,
        "conditional_accuracy": correct / present if present else 0.0,
    }


def run(smoke: bool) -> dict[str, Any]:
    queries, audit = g155.build_queries(g155.MEMBERS["nxml"])
    queries = [q for q in queries if q.role == g155.ROLE_SUBJECT]
    if smoke:
        # 문서 단위로 자른다. 끝단 배관 확인용이며 성능증거가 아니다.
        docs = sorted({q.document_id for q in queries})[:20]
        queries = [q for q in queries if q.document_id in set(docs)]

    fold_rows = []
    aggregate_queries = []
    aggregate_learned = []
    aggregate_latest = []
    aggregate_distance = []
    storage = []

    for fold in range(5):
        train = [q for q in queries if fold_for(q.document_id) != fold]
        test = [q for q in queries if fold_for(q.document_id) == fold]
        ledger = g155.train_ledger(train, False)
        distance_ledger = g155.train_ledger(train, True)
        learned = g155.predict_many(test, ledger, MAIN_SUPPORT, False)
        latest = g155.baseline_predictions(test, "latest")
        farthest = g155.baseline_predictions(test, "farthest")
        distance = g155.predict_many(test, distance_ledger, DISTANCE_SUPPORT, True)

        learned_score = g155.score(test, learned)
        latest_score = g155.score(test, latest)
        distance_score = g155.score(test, distance)
        control_accuracies = []
        for seed in SHUFFLE_SEEDS:
            override = g155.shuffled_targets(train, seed + fold * 100)
            shuffled_ledger = g155.train_ledger(train, False, override)
            pred = g155.predict_many(test, shuffled_ledger, MAIN_SUPPORT, False)
            control_accuracies.append(g155.score(test, pred)["conditional_accuracy"])
        shuffle_p95 = g155.percentile95(control_accuracies)

        unseen = {
            "learned": g155.subset_score(train, test, learned),
            "latest": g155.subset_score(train, test, latest),
        }
        fold_rows.append({
            "fold": fold,
            "train_queries": len(train),
            "test_queries": len(test),
            "learned": learned_score,
            "latest": latest_score,
            "farthest": g155.score(test, farthest),
            "distance_only": distance_score,
            "shuffle_p95": shuffle_p95,
            "delta_latest": learned_score["conditional_accuracy"] - latest_score["conditional_accuracy"],
            "delta_distance": learned_score["conditional_accuracy"] - distance_score["conditional_accuracy"],
            "delta_shuffle_p95": learned_score["conditional_accuracy"] - shuffle_p95,
            "unseen": unseen,
            "storage": g155.ledger_size(ledger),
        })
        storage.append(g155.ledger_size(ledger)["logical_total_bytes"])
        aggregate_queries.extend(test)
        aggregate_learned.extend(learned)
        aggregate_latest.extend(latest)
        aggregate_distance.extend(distance)

    learned_parts = [row["learned"] for row in fold_rows]
    latest_parts = [row["latest"] for row in fold_rows]
    distance_parts = [row["distance_only"] for row in fold_rows]
    aggregate = {
        "learned": weighted_score(learned_parts),
        "latest": weighted_score(latest_parts),
        "distance_only": weighted_score(distance_parts),
    }
    aggregate["delta_latest"] = aggregate["learned"]["conditional_accuracy"] - aggregate["latest"]["conditional_accuracy"]
    aggregate["delta_distance"] = aggregate["learned"]["conditional_accuracy"] - aggregate["distance_only"]["conditional_accuracy"]
    aggregate["paired_bootstrap"] = g155.paired_bootstrap(
        aggregate_queries, aggregate_learned, aggregate_latest, 237_777, 5000
    )

    deltas = sorted(row["delta_latest"] for row in fold_rows)
    unseen_ok = all(
        row["unseen"]["learned"][subset]["conditional_accuracy"]
        >= row["unseen"]["latest"][subset]["conditional_accuracy"]
        for row in fold_rows
        for subset in ("미본참여자", "미본술어")
        if row["unseen"]["learned"][subset]["candidate_present"] > 0
    )
    gates = {
        "G1_integrity": audit["address_collisions"] == 0 and audit["inverse_mismatches"] == 0 and audit["future_leaks"] == 0,
        "G2_sample": all(row["test_queries"] >= (1 if smoke else 1000) and row["learned"]["candidate_present"] >= (1 if smoke else 800) for row in fold_rows),
        "G3_all_folds_positive": all(row["delta_latest"] > 0 for row in fold_rows),
        "G4_median_delta_ge_010": deltas[2] >= 0.10,
        "G5_aggregate": aggregate["learned"]["conditional_accuracy"] >= 0.75 and aggregate["delta_latest"] >= 0.12,
        "G6_bootstrap_low_ge_010": aggregate["paired_bootstrap"]["ci95_low"] >= 0.10,
        "G7_distance": all(row["delta_distance"] >= 0.05 for row in fold_rows),
        "G8_shuffle": all(row["delta_shuffle_p95"] >= 0.08 for row in fold_rows),
        "G9_unseen": unseen_ok,
        "G10_storage": all(value <= 4 * 1024 * 1024 for value in storage),
    }
    if smoke:
        # 스모크는 성능 문턱을 판정하지 않고 끝단·무결성만 본다.
        gates = {"G1_integrity": gates["G1_integrity"], "G2_nonempty": all(row["test_queries"] > 0 for row in fold_rows)}

    return {
        "code_version": CODE_VERSION,
        "mode": "smoke" if smoke else "fivefold_natural_reproduction",
        "frozen_support": {"main": MAIN_SUPPORT, "distance": DISTANCE_SUPPORT},
        "dataset_audit": audit,
        "folds": fold_rows,
        "aggregate": aggregate,
        "gates": gates,
        "verdict": "SMOKE_PASS" if smoke and all(gates.values()) else (
            "GLIM3_237A_NXML_SUBJECT_TRACE_PASS" if not smoke and all(gates.values()) else "FAIL"
        ),
        "claim_boundary": "NXML 신문 자연문, 금표준 술어 도착 아래 명시 주어주소 결속 차선만 판정",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    result = run(args.smoke)
    path = SMOKE if args.smoke else RESULTS
    g155.atomic_json(result, path)
    print(json.dumps({"verdict": result["verdict"], "gates": result["gates"], "aggregate": result["aggregate"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
