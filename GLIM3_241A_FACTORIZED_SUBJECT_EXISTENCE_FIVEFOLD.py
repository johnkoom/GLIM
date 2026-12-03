#!/usr/bin/env python3
"""GLIM3 241A: 술어 단위 명시주어 존재문 뒤 237 주소선택을 실행한다."""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random

import numpy as np

import GLIM3_155_FINITE_ELIGIBILITY_TRACE_BINDER as g155
import GLIM3_157_FROZEN101_SURPRISE_BOUNDARY as g157
import GLIM3_238A_NXML_PREDICATE_SUFFIX_FIVEFOLD as g238
import GLIM3_239A_NXML_PREDICATE_SUBJECT_SERIAL_FIVEFOLD as g239
import GLIM3_240A_EXPLICIT_SUBJECT_EVENT_CLOSURE_FIVEFOLD as g240


CODE_VERSION = "GLIM3_241A_FACTORIZED_SUBJECT_EXISTENCE_FIVEFOLD_V1"
SMOKE = Path("glim3_241a_factorized_subject_existence_smoke.json")
RESULTS = Path("glim3_241a_factorized_subject_existence_fivefold_results.json")
SUPPORT = 4
RATIO = (3, 4)
S_SUPPORT = 8
COUNT_LIMIT = 65_535
SHUFFLE_SEEDS = tuple(241_100 + i for i in range(8))
PARTICLE_BITS = {"이": 1, "가": 2, "은": 4, "는": 8}


def fold_for(document_id: str) -> int:
    raw = ("241A\x1f" + document_id).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % 5


def group_summary(candidate_rows):
    mask = 0
    distances = []
    boundaries = []
    for _word_id, _key_id, _label, keys in candidate_rows:
        subject_full = keys[0][3]
        mask |= PARTICLE_BITS.get(subject_full[2], 0)
        distances.append(int(subject_full[3]))
        boundaries.append(int(subject_full[5]))
    return (min(8, len(candidate_rows)), mask, min(distances), max(boundaries))


def existence_keys(candidate_rows):
    summary = group_summary(candidate_rows)
    # pkeys는 후보와 무관하므로 첫 후보의 교차열쇠에서 복원한다.
    pkeys = [key[2] for key in candidate_rows[0][3]]
    count, mask, min_distance, max_boundary = summary
    return [
        ("존재전체", pkeys[0], count, mask, min_distance, max_boundary),
        ("존재두끝", pkeys[min(1, len(pkeys)-1)], count, mask, min_distance),
        ("존재한끝", pkeys[min(2, len(pkeys)-1)], count, mask),
        ("존재꼴", pkeys[-1], count, mask),
        ("후보무리", count, mask, min_distance, max_boundary),
    ]


def extract_existence_examples(groups_by_case):
    examples = []
    for case_groups in groups_by_case:
        for predicate_id, candidate_rows in case_groups:
            label = int(any(row[2] for row in candidate_rows))
            key_id = candidate_rows[0][1][:2]  # (sentence_id, predicate_id)
            examples.append((key_id, label, len(candidate_rows), existence_keys(candidate_rows)))
    return examples


def train_existence(examples, override=None):
    ledger = {}
    for key_id, label, _count, keys in examples:
        if override is not None:
            label = override.get(key_id, label)
        for key in keys:
            counts = ledger.setdefault(key, np.zeros(2, dtype=np.uint16))
            if counts[label] < COUNT_LIMIT:
                counts[label] += 1
    return ledger


def probability(keys, ledger):
    for key in keys:
        counts = ledger.get(key)
        if counts is None:
            continue
        total = int(counts.astype(np.uint64).sum())
        if total >= SUPPORT:
            return int(counts[1]) + 1, total + 2
    return 0, 1


def subject_score(candidate_row, s_ledger):
    for closure_key in candidate_row[3]:
        key = closure_key[3]
        counts = s_ledger.get(key)
        if counts is None:
            continue
        total = int(counts.astype(np.uint64).sum())
        if total >= S_SUPPORT:
            return int(counts[1]) + 1, total + 2
    return 1, 2


def predict_groups(groups_by_case, existence_ledger, s_ledger):
    output = []
    for case_groups in groups_by_case:
        events = set()
        for predicate_id, candidate_rows in case_groups:
            num, den = probability(existence_keys(candidate_rows), existence_ledger)
            if num * RATIO[1] < RATIO[0] * den:
                continue
            scores = [subject_score(row, s_ledger) for row in candidate_rows]
            best = max(range(len(scores)), key=lambda i: (Fraction(*scores[i]), i))
            events.add((predicate_id, candidate_rows[best][0]))
        output.append(events)
    return output


def shuffled_override(examples, seed):
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for key_id, label, count, _keys in examples:
        buckets[count].append((key_id, label))
    output = {}
    for rows in buckets.values():
        values = [label for _, label in rows]
        rng.shuffle(values)
        for (key_id, _), value in zip(rows, values):
            output[key_id] = value
    return output


def packed_size(ledger):
    def size(value):
        if isinstance(value, bytes): return len(value)
        if isinstance(value, int): return 2
        if isinstance(value, str): return 1
        if isinstance(value, tuple): return sum(size(x) for x in value)
        raise TypeError(type(value))
    return sum(size(key) + 4 for key in ledger)


def run(smoke: bool):
    cases, case_audit = g239.load_cases()
    p_rows, p_audit = g238.structural_rows()
    s_queries, s_audit = g155.build_queries(g155.MEMBERS["nxml"])
    s_queries = [q for q in s_queries if q.role == g155.ROLE_SUBJECT]
    if smoke:
        keep = set(sorted({c.document_id for c in cases})[:25])
        cases = [c for c in cases if c.document_id in keep]
        p_rows = [r for r in p_rows if r.document_id in keep]
        s_queries = [q for q in s_queries if q.document_id in keep]

    folds = []
    all_cases = []
    all_main = []
    all_serial = []
    all_rotated = []
    for fold in range(5):
        train_cases = [c for c in cases if fold_for(c.document_id) != fold]
        test_cases = [c for c in cases if fold_for(c.document_id) == fold]
        p_train = [r for r in p_rows if fold_for(r.document_id) != fold]
        p_ledger = g157.train_ledger(p_train, False)
        s_train = [q for q in s_queries if fold_for(q.document_id) != fold]
        s_ledger = g155.train_ledger(s_train, False)
        train_groups, _ = g240.extract_groups(train_cases, p_ledger)
        test_groups, _ = g240.extract_groups(test_cases, p_ledger)
        examples = extract_existence_examples(train_groups)
        ledger = train_existence(examples)
        main = predict_groups(test_groups, ledger, s_ledger)
        serial = [g239.predict_events(c, p_ledger, s_ledger, "learned") for c in test_cases]
        latest = [g239.predict_events(c, p_ledger, s_ledger, "latest") for c in test_cases]
        rotated = g239.rotated_predictions(test_cases, main)
        main_score = g239.score_cases(test_cases, main)
        serial_score = g239.score_cases(test_cases, serial)
        controls = []
        for seed in SHUFFLE_SEEDS:
            shuffled = train_existence(examples, shuffled_override(examples, seed + fold * 100))
            pred = predict_groups(test_groups, shuffled, s_ledger)
            controls.append(g239.score_cases(test_cases, pred)["f1"])
        controls.sort()
        p95 = controls[int(0.95 * (len(controls) - 1))]
        folds.append({
            "fold": fold,
            "main": main_score,
            "serial_239": serial_score,
            "latest": g239.score_cases(test_cases, latest),
            "rotated": g239.score_cases(test_cases, rotated),
            "shuffle_p95_f1": p95,
            "delta_serial_f1": main_score["f1"] - serial_score["f1"],
            "delta_shuffle_f1": main_score["f1"] - p95,
            "combined_logical_bytes": g238.packed_size(p_ledger) + packed_size(ledger) + g155.ledger_size(s_ledger)["logical_total_bytes"],
            "existence_keys": len(ledger),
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
        "G3_absolute": all(r["main"]["precision"] >= 0.50 and r["main"]["recall"] >= 0.30 and r["main"]["f1"] >= 0.40 for r in folds),
        "G4_all_positive": all(r["delta_serial_f1"] > 0 for r in folds),
        "G5_delta_serial": aggregate["delta_serial_f1"] >= 0.08,
        "G6_bootstrap": aggregate["bootstrap"]["ci95_low"] >= 0.05,
        "G7_both_metrics": aggregate["main"]["precision"] > aggregate["serial_239"]["precision"] and aggregate["main"]["recall"] > aggregate["serial_239"]["recall"],
        "G8_controls": all(r["delta_shuffle_f1"] >= 0.12 for r in folds) and aggregate["delta_rotated_f1"] >= 0.30,
        "G9_storage": all(r["combined_logical_bytes"] <= 8 * 1024 * 1024 for r in folds),
    }
    if smoke:
        gates = {"G1_integrity": gates["G1_integrity"], "G2_nonempty": all(r["main"]["gold_events"] > 0 for r in folds)}
    return {
        "code_version": CODE_VERSION,
        "mode": "smoke" if smoke else "fivefold_factorized_existence",
        "case_audit": case_audit,
        "folds": folds,
        "aggregate": aggregate,
        "gates": gates,
        "verdict": "SMOKE_PASS" if smoke and all(gates.values()) else ("GLIM3_241A_FACTORIZED_SUBJECT_EXISTENCE_PASS" if not smoke and all(gates.values()) else "FAIL"),
        "claim_boundary": "NXML 자연 명시주어 존재판정 뒤 exact 주소선택",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    payload = run(args.smoke)
    path = SMOKE if args.smoke else RESULTS
    g157.atomic_json(payload, path)
    print(json.dumps({"verdict": payload["verdict"], "aggregate": payload["aggregate"], "gates": payload["gates"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
