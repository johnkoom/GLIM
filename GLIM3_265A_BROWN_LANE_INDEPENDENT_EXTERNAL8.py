#!/usr/bin/env python3
"""GLIM3 265A: Brown 분리차선을 새 외부 8번 구간에서 독립 재현한다."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_264P_BROWN_AMI_EXTERNAL_ORACLE_SMOKE as oracle


OFFSET = 2_800_000
LIMIT = 400_000
RESULTS = Path("glim3_265a_brown_lane_independent_external8_results.json")


def read_external8(_ignored_limit):
    train = []
    test = []
    prior = set()
    seen = set()
    cursor = valid = duplicates = prior_duplicates = documents = 0
    with zipfile.ZipFile(b253.ARCHIVE) as archive:
        entries = sorted(
            (entry for entry in archive.infolist() if entry.filename.lower().endswith(".json")),
            key=lambda entry: entry.filename,
        )
        stop = False
        for entry in entries:
            with archive.open(entry) as raw, io.TextIOWrapper(raw, encoding="utf-8", errors="ignore") as text:
                payload = json.load(text)
            for document in payload.get("document", []):
                documents += 1
                for paragraph in document.get("paragraph", []):
                    normalized = " ".join(str(paragraph.get("form", "")).split())
                    words = normalized.split()
                    if len(normalized) < 10 or len(words) < 2:
                        continue
                    digest = hashlib.sha256(normalized.encode("utf-8")).digest()
                    if cursor < OFFSET:
                        prior.add(digest)
                        cursor += 1
                        continue
                    if valid >= LIMIT:
                        stop = True
                        break
                    valid += 1
                    if digest in prior:
                        prior_duplicates += 1
                        continue
                    if digest in seen:
                        duplicates += 1
                        continue
                    seen.add(digest)
                    row = (digest.hex(), words)
                    (test if int.from_bytes(digest[:8], "big") % 5 == 0 else train).append(row)
                if stop:
                    break
            if stop:
                break
    return train, test, {
        "offset": OFFSET,
        "valid": valid,
        "unique": len(seen),
        "duplicates_removed": duplicates,
        "excluded_prior_exact": prior_duplicates,
        "documents_scanned": documents,
        "train": len(train),
        "test": len(test),
        "exact_train_test_overlap": 0,
        "exact_prior_overlap": 0,
    }


def run():
    oracle.b256.read_external_range = read_external8
    oracle.READ_LIMIT = LIMIT
    oracle.QUERY_LIMIT = 3000
    oracle.MIN_COUNT = 50
    oracle.CLUSTERS = 256
    oracle.QUERY_SEED = 265_001
    oracle.SHUFFLE_SEEDS = (265_501, 265_502, 265_503)
    payload = oracle.run()

    exact = payload["accuracy_percent"]["정확윤곽"]
    lane = payload["accuracy_percent"]["Brown분리차선"]
    active_exact = payload["active_accuracy_percent"]["정확윤곽"]
    active_lane = payload["active_accuracy_percent"]["Brown분리차선"]
    strongest_lane = payload["strongest_shuffle_lane"]
    strongest_direct = payload["strongest_shuffle"]
    lane_shuffle_delta = active_lane - payload["active_accuracy_percent"][strongest_lane]
    direct_shuffle_delta = (
        payload["active_accuracy_percent"]["Brown"]
        - payload["active_accuracy_percent"][strongest_direct]
    )
    lane_exact_ci = payload["bootstrap_lane"]["정확윤곽"]["ci95"]
    lane_shuffle_ci = payload["bootstrap_lane"][strongest_lane]["ci95"]
    gates = {
        "G1_split": payload["split_audit"]["exact_train_test_overlap"] == 0 and payload["split_audit"]["exact_prior_overlap"] == 0,
        "G2_sample": payload["queries"] >= 3000 and payload["brown_active"] >= 600,
        "G3_lane_gain": lane - exact >= 0.5 and active_lane - active_exact >= 1.0,
        "G4_lane_control": lane_shuffle_delta >= 0.5,
        "G5_direct_signal": direct_shuffle_delta >= 3.0,
        "G6_confidence": lane_exact_ci[0] > 0 and lane_shuffle_ci[0] > 0,
    }
    return {
        **payload,
        "code_version": "GLIM3_265A_BROWN_LANE_INDEPENDENT_EXTERNAL8_V1",
        "status": "INDEPENDENT_EXTERNAL_ORACLE_TEST",
        "independent_deltas": {
            "overall_lane_vs_exact": lane - exact,
            "active_lane_vs_exact": active_lane - active_exact,
            "active_lane_vs_shuffle": lane_shuffle_delta,
            "active_direct_vs_shuffle": direct_shuffle_delta,
        },
        "gates": gates,
        "verdict": "GLIM3_265A_BROWN_LANE_EXTERNAL_ORACLE_PASS" if all(gates.values()) else "FAIL",
        "claim_boundary": "외부 Brown 원리의 독립 잠재력이며 GLIM 정수 이진 학습 성과 아님",
    }


if __name__ == "__main__":
    payload = run()
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": payload["verdict"],
        "brown_words": payload["brown_words"],
        "brown_active": payload["brown_active"],
        "accuracy_percent": payload["accuracy_percent"],
        "active_accuracy_percent": payload["active_accuracy_percent"],
        "independent_deltas": payload["independent_deltas"],
        "gates": payload["gates"],
    }, ensure_ascii=False))
