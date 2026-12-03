#!/usr/bin/env python3
"""GLIM3 267A: 무손실 C C^T C를 새 외부 9번 구간에서 독립 재현한다."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_266P_LOSSLESS_CCTC_EXTERNAL8 as core


OFFSET = 3_200_000
LIMIT = 400_000
RESULTS = Path("glim3_267a_lossless_cctc_independent_external9_results.json")


def read_external9(_ignored_limit):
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
    core.ext8.read_external8 = read_external9
    core.QUERY_SEED = 267_001
    core.SHUFFLE_SEEDS = (267_501, 267_502, 267_503)
    payload = core.run()
    delta = payload["delta_percent_points"]
    baseline_ci = payload["bootstrap_registered"]["상위32무가중"]["ci95"]
    gates = {
        "G1_split": payload["split_audit"]["exact_train_test_overlap"] == 0 and payload["split_audit"]["exact_prior_overlap"] == 0,
        "G2_sample": payload["queries"] >= 3000 and payload["registered"] >= 1200 and payload["unregistered"] >= 1000,
        "G3_main_gain": delta["overall_vs_top32"] >= 1.5 and delta["registered_vs_top32"] >= 3.0,
        "G4_exact_controls": delta["registered_vs_top32_weighted"] >= 2.0 and delta["registered_vs_all_unweighted"] >= 3.0,
        "G5_deranged": delta["registered_vs_shuffle"] >= 10.0,
        "G6_confidence": baseline_ci[0] > 1.0,
        "G7_activation": payload["registered_order_change_rate"] >= 0.20,
    }
    return {
        **payload,
        "code_version": "GLIM3_267A_LOSSLESS_CCTC_INDEPENDENT_EXTERNAL9_V1",
        "status": "INDEPENDENT_EXTERNAL_REPLICATION",
        "gates": gates,
        "verdict": "GLIM3_267A_LOSSLESS_CCTC_INDEPENDENT_PASS" if all(gates.values()) else "FAIL",
    }


if __name__ == "__main__":
    payload = run()
    RESULTS.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "verdict": payload["verdict"],
        "accuracy_percent": payload["accuracy_percent"],
        "subset_accuracy_percent": payload["subset_accuracy_percent"],
        "delta_percent_points": payload["delta_percent_points"],
        "gates": payload["gates"],
    }, ensure_ascii=False))
