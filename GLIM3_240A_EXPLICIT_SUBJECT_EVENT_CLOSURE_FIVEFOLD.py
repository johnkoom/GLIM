#!/usr/bin/env python3
"""GLIM3 240A: 자연 술어×주어후보 상태로 exact 사건닫힘을 국소 학습한다."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any
from fractions import Fraction

import numpy as np

import GLIM3_155_FINITE_ELIGIBILITY_TRACE_BINDER as g155
import GLIM3_157_FROZEN101_SURPRISE_BOUNDARY as g157
import GLIM3_238A_NXML_PREDICATE_SUFFIX_FIVEFOLD as g238
import GLIM3_239A_NXML_PREDICATE_SUBJECT_SERIAL_FIVEFOLD as g239


CODE_VERSION = "GLIM3_240A_EXPLICIT_SUBJECT_EVENT_CLOSURE_FIVEFOLD_V1"
SMOKE = Path("glim3_240a_explicit_subject_event_closure_smoke.json")
RESULTS = Path("glim3_240a_explicit_subject_event_closure_fivefold_results.json")
SUPPORT = 4
RATIO = (3, 4)
COUNT_LIMIT = 65_535
SHUFFLE_SEEDS = tuple(240_100 + i for i in range(8))


def fold_for(document_id: str) -> int:
    raw = ("240A\x1f" + document_id).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % 5


def closure_keys(p_row: g157.BoundaryRow, query: g155.TraceQuery, candidate: g155.TraceCandidate) -> list[tuple[Any, ...]]:
    pk = g157.keys(p_row, False)
    sk = g155.trace_keys(query, candidate, False)
    # 두 동결 후퇴사다리의 같은 깊이를 결합한다. 짧은 쪽 마지막 열쇠를 반복한다.
    depth = max(len(pk), len(sk))
    return [
        ("닫힘", i, pk[min(i, len(pk) - 1)], sk[min(i, len(sk) - 1)])
        for i in range(depth)
    ]


def inc(ledger, key, label):
    counts = ledger.setdefault(key, np.zeros(2, dtype=np.uint16))
    if counts[label] < COUNT_LIMIT:
        counts[label] += 1


def extract_groups(cases, p_ledger):
    """술어탐지와 후보/열쇠 생성을 한 번만 실행해 재사용한다."""
    groups_by_case = []
    examples = []
    for case in cases:
        case_groups = []
        for p_index in range(len(case.forms)):
            p_row = g239.boundary_row(case, p_index)
            if not g157.predict([p_row], p_ledger, g239.P_SUPPORT, g239.P_RATIO, False)[0]:
                continue
            candidates = g239.candidates_for(case, p_index)
            if not candidates:
                continue
            query = g239.trace_query(case, p_index, candidates)
            predicate_id = case.word_ids[p_index]
            candidate_rows = []
            for candidate in candidates:
                key_id = (case.sentence_id, predicate_id, candidate.word_id)
                label = int((predicate_id, candidate.word_id) in case.gold_events)
                keys = closure_keys(p_row, query, candidate)
                candidate_rows.append((candidate.word_id, key_id, label, keys))
                examples.append((key_id, label, len(candidates), len(case.forms), keys))
            case_groups.append((predicate_id, candidate_rows))
        groups_by_case.append(case_groups)
    return groups_by_case, examples


def train_from_examples(examples, labels_override: dict[tuple[str, int, int], int] | None = None):
    ledger = {}
    for key_id, label, _candidate_count, _sentence_length, keys in examples:
        if labels_override is not None:
            label = labels_override.get(key_id, label)
        for key in keys:
            inc(ledger, key, label)
    return ledger


def candidate_probability(p_row, query, candidate, ledger):
    for key in closure_keys(p_row, query, candidate):
        counts = ledger.get(key)
        if counts is None:
            continue
        total = int(counts.astype(np.uint64).sum())
        if total >= SUPPORT:
            return int(counts[1]) + 1, total + 2
    return 0, 1


def predict_groups(groups_by_case, closure_ledger):
    outputs = []
    for case_groups in groups_by_case:
        events = set()
        for predicate_id, candidate_rows in case_groups:
            scores = []
            for _word_id, _key_id, _label, keys in candidate_rows:
                score = (0, 1)
                for key in keys:
                    counts = closure_ledger.get(key)
                    if counts is None:
                        continue
                    total = int(counts.astype(np.uint64).sum())
                    if total >= SUPPORT:
                        score = (int(counts[1]) + 1, total + 2)
                        break
                scores.append(score)
            best = max(range(len(scores)), key=lambda i: (Fraction(scores[i][0], scores[i][1]), i))
            num, den = scores[best]
            tied = sum(a * den == num * b for a, b in scores) > 1
            if not tied and num * RATIO[1] >= RATIO[0] * den:
                events.add((predicate_id, candidate_rows[best][0]))
        outputs.append(events)
    return outputs


def shuffled_override(examples, seed):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for key_id, label, candidate_count, sentence_length, _keys in examples:
        buckets[(candidate_count, min(7, sentence_length // 5))].append((key_id, label))
    output = {}
    for rows in buckets.values():
        values = [label for _, label in rows]
        rng.shuffle(values)
        for (key_id, _), value in zip(rows, values):
            output[key_id] = value
    return output


def packed_size(ledger):
    # 주소 실길이 + 열쇠종류 enum 1바이트 + 작은 정수 2바이트 + 두 uint16.
    def value_size(value):
        if isinstance(value, bytes):
            return len(value)
        if isinstance(value, int):
            return 2
        if isinstance(value, str):
            return 1
        if isinstance(value, tuple):
            return sum(value_size(item) for item in value)
        raise TypeError(type(value))
    return sum(value_size(key) + 4 for key in ledger)


def run(smoke: bool) -> dict[str, Any]:
    cases, case_audit = g239.load_cases()
    p_rows, p_audit = g238.structural_rows()
    s_queries, s_audit = g155.build_queries(g155.MEMBERS["nxml"])
    s_queries = [q for q in s_queries if q.role == g155.ROLE_SUBJECT]
    if smoke:
        docs = sorted({c.document_id for c in cases})[:25]
        keep = set(docs)
        cases = [c for c in cases if c.document_id in keep]
        p_rows = [r for r in p_rows if r.document_id in keep]
        s_queries = [q for q in s_queries if q.document_id in keep]

    folds = []
    all_cases = []
    all_main = []
    all_serial = []
    all_rotated = []
    shuffle_deltas = []
    for fold in range(5):
        train_cases = [c for c in cases if fold_for(c.document_id) != fold]
        test_cases = [c for c in cases if fold_for(c.document_id) == fold]
        p_train = [r for r in p_rows if fold_for(r.document_id) != fold]
        p_ledger = g157.train_ledger(p_train, False)
        s_train = [q for q in s_queries if fold_for(q.document_id) != fold]
        s_ledger = g155.train_ledger(s_train, False)
        train_groups, examples = extract_groups(train_cases, p_ledger)
        test_groups, _ = extract_groups(test_cases, p_ledger)
        closure = train_from_examples(examples)
        main = predict_groups(test_groups, closure)
        serial = [g239.predict_events(c, p_ledger, s_ledger, "learned") for c in test_cases]
        latest = [g239.predict_events(c, p_ledger, s_ledger, "latest") for c in test_cases]
        rotated = g239.rotated_predictions(test_cases, main)
        main_score = g239.score_cases(test_cases, main)
        serial_score = g239.score_cases(test_cases, serial)
        controls = []
        for seed in SHUFFLE_SEEDS:
            override = shuffled_override(examples, seed + fold * 100)
            shuffled = train_from_examples(examples, override)
            pred = predict_groups(test_groups, shuffled)
            controls.append(g239.score_cases(test_cases, pred)["f1"])
        controls.sort()
        p95 = controls[int(0.95 * (len(controls) - 1))]
        size = g238.packed_size(p_ledger) + packed_size(closure)
        folds.append({
            "fold": fold,
            "main": main_score,
            "serial_239": serial_score,
            "latest": g239.score_cases(test_cases, latest),
            "rotated": g239.score_cases(test_cases, rotated),
            "shuffle_p95_f1": p95,
            "delta_serial_f1": main_score["f1"] - serial_score["f1"],
            "delta_shuffle_f1": main_score["f1"] - p95,
            "combined_logical_bytes": size,
            "closure_keys": len(closure),
        })
        all_cases.extend(test_cases)
        all_main.extend(main)
        all_serial.extend(serial)
        all_rotated.extend(rotated)
    aggregate = {
        "main": g239.score_cases(all_cases, all_main),
        "serial_239": g239.score_cases(all_cases, all_serial),
        "rotated": g239.score_cases(all_cases, all_rotated),
    }
    aggregate["delta_serial_f1"] = aggregate["main"]["f1"] - aggregate["serial_239"]["f1"]
    aggregate["delta_rotated_f1"] = aggregate["main"]["f1"] - aggregate["rotated"]["f1"]
    aggregate["bootstrap"] = g239.paired_bootstrap(all_cases, all_main, all_serial)
    gates = {
        "G1_integrity": p_audit["address_collisions"] == 0 and p_audit["inverse_errors"] == 0 and s_audit["address_collisions"] == 0 and s_audit["inverse_mismatches"] == 0 and s_audit["future_leaks"] == 0,
        "G2_sample": all(r["main"]["gold_events"] >= (1 if smoke else 1000) and r["main"]["predicted_events"] >= (1 if smoke else 300) for r in folds),
        "G3_precision": all(r["main"]["precision"] >= 0.55 for r in folds),
        "G4_recall": all(r["main"]["recall"] >= 0.30 for r in folds),
        "G5_f1": all(r["main"]["f1"] >= 0.40 for r in folds),
        "G6_all_positive": all(r["delta_serial_f1"] > 0 for r in folds),
        "G7_delta_serial": aggregate["delta_serial_f1"] >= 0.10,
        "G8_bootstrap": aggregate["bootstrap"]["ci95_low"] >= 0.08,
        "G9_both_metrics": aggregate["main"]["precision"] > aggregate["serial_239"]["precision"] and aggregate["main"]["recall"] > aggregate["serial_239"]["recall"],
        "G10_controls": all(r["delta_shuffle_f1"] >= 0.15 for r in folds) and aggregate["delta_rotated_f1"] >= 0.30,
        "G11_storage": all(r["combined_logical_bytes"] <= 8 * 1024 * 1024 for r in folds),
    }
    if smoke:
        gates = {"G1_integrity": gates["G1_integrity"], "G2_nonempty": all(r["main"]["gold_events"] > 0 for r in folds)}
    return {
        "code_version": CODE_VERSION,
        "mode": "smoke" if smoke else "fivefold_natural_event_closure",
        "case_audit": case_audit,
        "folds": folds,
        "aggregate": aggregate,
        "gates": gates,
        "verdict": "SMOKE_PASS" if smoke and all(gates.values()) else ("GLIM3_240A_EXPLICIT_SUBJECT_EVENT_CLOSURE_PASS" if not smoke and all(gates.values()) else "FAIL"),
        "claim_boundary": "NXML 자연 명시주어 exact 사건닫힘 학습",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    payload = run(args.smoke)
    path = SMOKE if args.smoke else RESULTS
    g157.atomic_json(payload, path)
    print(json.dumps({"verdict": payload["verdict"], "aggregate": payload["aggregate"], "gates": payload["gates"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
