#!/usr/bin/env python3
"""GLIM3 238A: 157의 NXML exact 접미주소 술어경계를 다섯 겹 재현한다."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_153_LOCAL_BIT_DYNAMIC_WRITE_ACTIONS as g153
import GLIM3_157_FROZEN101_SURPRISE_BOUNDARY as g157


CODE_VERSION = "GLIM3_238A_NXML_PREDICATE_SUFFIX_FIVEFOLD_V1"
SMOKE = Path("glim3_238a_nxml_predicate_suffix_smoke.json")
RESULTS = Path("glim3_238a_nxml_predicate_suffix_fivefold_results.json")
SUPPORT = 4
RATIO = (3, 4)
SHUFFLE_SEEDS = tuple(238_100 + i for i in range(16))


def fold_for(document_id: str) -> int:
    raw = ("238A\x1f" + document_id).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") % 5


def structural_rows() -> tuple[list[g157.BoundaryRow], dict[str, Any]]:
    records, audit = g157.build_sentence_records()
    rows = []
    address_to_suffix: dict[bytes, str] = {}
    collisions = inverse_errors = 0
    for record in records:
        if record.corpus != "nxml":
            continue
        for index, (word, label) in enumerate(zip(record.word_forms, record.labels)):
            s1_text = g157.last_hangul(word, 1)
            s2_text = g157.last_hangul(word, 2)
            s1 = g137.word_address(s1_text) if s1_text else b""
            s2 = g137.word_address(s2_text) if s2_text else b""
            for addr, text in ((s1, s1_text), (s2, s2_text)):
                if not addr:
                    continue
                previous = address_to_suffix.setdefault(addr, text)
                collisions += int(previous != text)
                inverse_errors += int(g137.restore_word(addr) != text)
            rows.append(g157.BoundaryRow(
                corpus="nxml",
                document_id=record.document_id,
                sentence_id=record.sentence_id,
                split="fivefold",
                word=word,
                predicate=g153.hangul_only(word) if label else "",
                label=label,
                suffix1=s1,
                suffix2=s2,
                length_bucket=min(7, len(g153.hangul_only(word))),
                position_bucket=min(7, index * 8 // max(len(record.word_forms), 1)),
                coda_bucket=g157.final_coda_bucket(word),
                nll_bucket=0,
                delta_bucket=0,
                margin_bucket=0,
                flip_bucket=0,
            ))
    return rows, {
        "source": audit.get("nxml", {}),
        "rows": len(rows),
        "positives": sum(r.label for r in rows),
        "address_collisions": collisions,
        "inverse_errors": inverse_errors,
    }


def shape_key(row: g157.BoundaryRow) -> tuple[Any, ...]:
    return ("꼴", row.coda_bucket, row.length_bucket, row.position_bucket)


def train_shape(rows: list[g157.BoundaryRow], labels: list[int] | None = None) -> dict[tuple[Any, ...], np.ndarray]:
    ledger = {}
    for i, row in enumerate(rows):
        label = row.label if labels is None else labels[i]
        counts = ledger.setdefault(shape_key(row), np.zeros(2, dtype=np.uint16))
        if counts[label] < g157.COUNT_LIMIT:
            counts[label] += 1
    return ledger


def predict_shape(rows: list[g157.BoundaryRow], ledger: dict[tuple[Any, ...], np.ndarray]) -> list[int]:
    output = []
    for row in rows:
        counts = ledger.get(shape_key(row))
        if counts is None or int(counts.astype(np.uint64).sum()) < SUPPORT:
            output.append(0)
            continue
        num, den = int(counts[1]) + 1, int(counts.astype(np.uint64).sum()) + 2
        output.append(int(num * RATIO[1] >= RATIO[0] * den))
    return output


def unicode_ledger(rows: list[g157.BoundaryRow]) -> dict[tuple[Any, ...], np.ndarray]:
    ledger = {}
    for row in rows:
        for key in g157.keys(row, False, unicode_key=True):
            counts = ledger.setdefault(key, np.zeros(2, dtype=np.uint16))
            if counts[row.label] < g157.COUNT_LIMIT:
                counts[row.label] += 1
    return ledger


def shuffled_labels(rows: list[g157.BoundaryRow], seed: int) -> list[int]:
    rng = random.Random(seed)
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        buckets[(row.length_bucket, row.position_bucket)].append(i)
    labels = [r.label for r in rows]
    for indices in buckets.values():
        values = [labels[i] for i in indices]
        rng.shuffle(values)
        for i, value in zip(indices, values):
            labels[i] = value
    return labels


def packed_size(ledger: dict[tuple[Any, ...], np.ndarray]) -> int:
    """주소 실길이+고정 열쇠필드+두 uint16 셀의 논리량."""
    total = 0
    for key in ledger:
        tag = key[0]
        address_bytes = sum(len(item) for item in key[1:] if isinstance(item, bytes))
        integer_fields = sum(1 for item in key[1:] if isinstance(item, int))
        total += 1 + address_bytes + integer_fields + 4
    return total


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def paired_document_bootstrap(rows, main, control, seed=238_777, reps=5000) -> dict[str, float | int]:
    by_doc: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        by_doc[row.document_id].append(i)
    docs = sorted(by_doc)
    stats = []
    for doc in docs:
        indices = by_doc[doc]
        def counts(pred):
            tp = sum(rows[i].label == 1 and pred[i] == 1 for i in indices)
            fp = sum(rows[i].label == 0 and pred[i] == 1 for i in indices)
            fn = sum(rows[i].label == 1 and pred[i] == 0 for i in indices)
            return tp, fp, fn
        stats.append((counts(main), counts(control)))
    rng = random.Random(seed)
    samples = []
    for _ in range(reps):
        chosen = [rng.randrange(len(docs)) for _ in docs]
        sums = [[0, 0, 0], [0, 0, 0]]
        for idx in chosen:
            for arm in (0, 1):
                for j in range(3):
                    sums[arm][j] += stats[idx][arm][j]
        samples.append(f1_from_counts(*sums[0]) - f1_from_counts(*sums[1]))
    samples.sort()
    return {"documents": len(docs), "ci95_low": samples[int(0.025 * reps)], "ci95_high": samples[min(reps - 1, int(0.975 * reps))]}


def run(smoke: bool) -> dict[str, Any]:
    rows, audit = structural_rows()
    if smoke:
        docs = sorted({r.document_id for r in rows})[:25]
        rows = [r for r in rows if r.document_id in set(docs)]

    folds = []
    all_test = []
    all_main = []
    all_shape = []
    unseen_scores = []
    unicode_mismatches = 0
    for fold in range(5):
        train = [r for r in rows if fold_for(r.document_id) != fold]
        test = [r for r in rows if fold_for(r.document_id) == fold]
        ledger = g157.train_ledger(train, False)
        shape = train_shape(train)
        main_pred = g157.predict(test, ledger, SUPPORT, RATIO, False)
        shape_pred = predict_shape(test, shape)
        unicode_counts = unicode_ledger(train)
        unicode_pred = g157.predict(test, unicode_counts, SUPPORT, RATIO, False, unicode_key=True)
        unicode_mismatches += sum(a != b for a, b in zip(main_pred, unicode_pred))

        controls = []
        for seed in SHUFFLE_SEEDS:
            labels = shuffled_labels(train, seed + fold * 100)
            shuffled = g157.train_ledger(train, False, labels=labels)
            controls.append(g157.score(test, g157.predict(test, shuffled, SUPPORT, RATIO, False))["f1"])
        controls.sort()
        p95 = controls[int(0.95 * (len(controls) - 1))]
        main_score = g157.score(test, main_pred)
        shape_score = g157.score(test, shape_pred)
        train_predicates = {r.predicate for r in train if r.label and r.predicate}
        unseen_idx = [i for i, r in enumerate(test) if r.label and r.predicate not in train_predicates]
        unseen = g157.score([test[i] for i in unseen_idx], [main_pred[i] for i in unseen_idx])
        unseen_scores.append(unseen)
        folds.append({
            "fold": fold,
            "train_rows": len(train),
            "test_rows": len(test),
            "main": main_score,
            "shape": shape_score,
            "shuffle_p95_f1": p95,
            "delta_shape_f1": main_score["f1"] - shape_score["f1"],
            "delta_shuffle_f1": main_score["f1"] - p95,
            "unseen_predicate": unseen,
            "packed_logical_bytes": packed_size(ledger),
            "saturated_cells": g157.storage(ledger)["saturated_cells"],
        })
        all_test.extend(test)
        all_main.extend(main_pred)
        all_shape.extend(shape_pred)

    aggregate_main = g157.score(all_test, all_main)
    aggregate_shape = g157.score(all_test, all_shape)
    bootstrap = paired_document_bootstrap(all_test, all_main, all_shape)
    gates = {
        "G1_integrity": audit["address_collisions"] == 0 and audit["inverse_errors"] == 0,
        "G2_sample": all(row["test_rows"] >= (1 if smoke else 30_000) and row["main"]["positives"] >= (1 if smoke else 5_000) for row in folds),
        "G3_precision": all(row["main"]["precision"] >= 0.90 for row in folds),
        "G4_recall": all(row["main"]["recall"] >= 0.65 for row in folds),
        "G5_f1": all(row["main"]["f1"] >= 0.76 for row in folds),
        "G6_shape": aggregate_main["f1"] - aggregate_shape["f1"] >= 0.10,
        "G7_bootstrap": bootstrap["ci95_low"] >= 0.08,
        "G8_shuffle": all(row["delta_shuffle_f1"] >= 0.20 for row in folds),
        "G9_unseen": all(row["f1"] >= 0.72 for row in unseen_scores),
        "G10_storage": all(row["packed_logical_bytes"] <= 4 * 1024 * 1024 and row["saturated_cells"] == 0 for row in folds),
        "G11_unicode_exact": unicode_mismatches == 0,
    }
    if smoke:
        gates = {"G1_integrity": gates["G1_integrity"], "G2_nonempty": all(row["test_rows"] > 0 for row in folds), "G11_unicode_exact": gates["G11_unicode_exact"]}
    return {
        "code_version": CODE_VERSION,
        "mode": "smoke" if smoke else "fivefold_natural_reproduction",
        "frozen": {"support": SUPPORT, "ratio": RATIO},
        "audit": audit,
        "folds": folds,
        "aggregate": {"main": aggregate_main, "shape": aggregate_shape, "delta_f1": aggregate_main["f1"] - aggregate_shape["f1"], "bootstrap": bootstrap},
        "unicode_prediction_mismatches": unicode_mismatches,
        "gates": gates,
        "verdict": "SMOKE_PASS" if smoke and all(gates.values()) else ("GLIM3_238A_NXML_PREDICATE_SUFFIX_PASS" if not smoke and all(gates.values()) else "FAIL"),
        "claim_boundary": "NXML 신문형 자연문 명시 술어 낱말 탐지 차선",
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
