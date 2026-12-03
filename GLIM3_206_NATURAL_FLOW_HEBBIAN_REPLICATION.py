#!/usr/bin/env python3
"""GLIM3 206: 자연 흐름 헤비안 독립 시간재현."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import GLIM3_205_NATURAL_FLOW_HEBBIAN_CONNECTION as v205


CODE_VERSION = "GLIM3_206_NATURAL_FLOW_HEBBIAN_REPLICATION_V1"
CARD_PATH = Path("GLIM3_206_자연흐름헤비안_독립시간재현_실험카드.md")
V205_SOURCE_PATH = Path("GLIM3_205_NATURAL_FLOW_HEBBIAN_CONNECTION.py")
DEFAULT_RESULTS_PATH = Path("glim3_206_natural_flow_hebbian_replication_results.json")
TRAIN_OFFSET = 256 * 1024 * 1024
EVAL_OFFSET = 320 * 1024 * 1024
V205_TRAIN_OFFSET = 64 * 1024 * 1024
V205_EVAL_OFFSET = 128 * 1024 * 1024


def raw_window(path: Path, offset: int, size: int) -> bytes:
    with path.open("rb") as handle:
        handle.seek(offset)
        return handle.read(size)


def line_hashes(payload: bytes) -> set[bytes]:
    return {
        hashlib.blake2b(line.strip(), digest_size=16).digest()
        for line in payload.splitlines()
        if line.strip()
    }


def independence_audit(corpus_path: Path) -> dict[str, Any]:
    offsets = {
        "v205_train": V205_TRAIN_OFFSET,
        "v205_eval": V205_EVAL_OFFSET,
        "v206_train": TRAIN_OFFSET,
        "v206_eval": EVAL_OFFSET,
    }
    payloads = {
        name: raw_window(corpus_path, offset, v205.WINDOW_BYTES)
        for name, offset in offsets.items()
    }
    digests = {
        name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()
    }
    hashes = {name: line_hashes(payload) for name, payload in payloads.items()}
    pairs = {}
    names = list(offsets)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            intersection = len(hashes[left] & hashes[right])
            denominator = max(min(len(hashes[left]), len(hashes[right])), 1)
            pairs[f"{left}__{right}"] = {
                "line_hash_intersection": intersection,
                "intersection_over_smaller": intersection / denominator,
            }
    return {
        "offsets": offsets,
        "window_sha256": digests,
        "all_window_sha256_unique": len(set(digests.values())) == len(digests),
        "unique_line_counts": {name: len(value) for name, value in hashes.items()},
        "pairwise_line_overlap": pairs,
    }


def run(corpus_path: Path, results_path: Path) -> dict[str, Any]:
    original_train = v205.TRAIN_OFFSET
    original_eval = v205.EVAL_OFFSET
    v205.TRAIN_OFFSET = TRAIN_OFFSET
    v205.EVAL_OFFSET = EVAL_OFFSET
    try:
        result = v205.run(corpus_path, results_path)
    finally:
        v205.TRAIN_OFFSET = original_train
        v205.EVAL_OFFSET = original_eval

    audit = independence_audit(corpus_path)
    result["code_version"] = CODE_VERSION
    result["question"] = "205 자연 흐름 헤비안 신호가 독립 시간구간에서 등록관문을 통과하는가"
    result["replication_of"] = "GLIM3_205_NATURAL_FLOW_HEBBIAN_FAIL"
    result["window_independence"] = audit
    result["gates"]["independent_window_payloads"] = audit[
        "all_window_sha256_unique"
    ]
    failed = [name for name, passed in result["gates"].items() if not passed]
    result["failed_gates"] = failed
    result["verdict"] = (
        "GLIM3_206_NATURAL_FLOW_HEBBIAN_REPLICATION_PASS__OPEN_207"
        if not failed
        else "GLIM3_206_NATURAL_FLOW_HEBBIAN_REPLICATION_FAIL__STOP_FAMILY"
    )
    result["claim_boundary"] = (
        "독립 자연 다음어절 후보선택 재현이며 사건삼항·의미합성·BPC·자유생성을 증명하지 않는다"
    )
    result["provenance"] = {
        "source_sha256": v205.sha256_file(Path(__file__)),
        "card_sha256": v205.sha256_file(CARD_PATH),
        "v205_source_sha256": v205.sha256_file(V205_SOURCE_PATH),
    }
    v205.atomic_json(result, results_path)
    return result


def print_summary(result: dict[str, Any]) -> None:
    print("[GLIM3-206]", json.dumps(result["config"], ensure_ascii=False))
    print("[WINDOWS]", json.dumps(result["window_independence"], ensure_ascii=False))
    print("[FIELD]", json.dumps(result["training_health"], ensure_ascii=False))
    print("[ACCURACY]", json.dumps(result["evaluation"]["accuracy"], ensure_ascii=False))
    print(
        "[CONTROL]",
        json.dumps(
            {
                "strongest": result["strongest_control"],
                "gap": result["control_gap"],
                "bootstrap": result["bootstrap"],
                "scatter_minus_random_hash": result["scatter_minus_random_hash"],
            },
            ensure_ascii=False,
        ),
    )
    print("[SUPPORT]", json.dumps({
        "counts": result["evaluation"]["support_counts"],
        "accuracy": result["evaluation"]["support_accuracy"],
    }, ensure_ascii=False))
    print("[GATES]", json.dumps(result["gates"], ensure_ascii=False))
    print("[VERDICT]", result["verdict"], "failed=", result["failed_gates"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=v205.DEFAULT_CORPUS_PATH)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run(args.corpus, args.results)
    print_summary(result)


if __name__ == "__main__":
    main()
