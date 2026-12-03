#!/usr/bin/env python3
"""GLIM3 114E: score-blind WS-353 Korean coverage preflight.

This program intentionally does not parse or report the human score values.
It freezes only source integrity, exact Hangul word bodies, corpus frequency
coverage, and overlap with the prior 114C primary evaluation pairs.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
from typing import Any

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104


CODE_VERSION = "GLIM3_114E_WS353_SCORE_BLIND_PREFLIGHT"
SELECTION_CHARS = 200_000_000
EXPECTED_COLUMNS = ("word 1", "word 2", "kor_score")
DEFAULT_PAIRS = (
    Path("external_eval") / "korean_ws353" / "WS353_korean.csv"
)
DEFAULT_CORPUS = (
    Path("..")
    / "AI경진대회(챔피언)"
    / "한글AI말평대회"
    / "korean_corpus.txt"
)
DEFAULT_PARENT = Path("glim3_114c_raw4_gleom_relation_scale_results.json")
DEFAULT_RESULTS = Path("glim3_114e_ws353_score_blind_preflight.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def canonical_pair(left: str, right: str) -> tuple[str, str]:
    return (left, right) if left <= right else (right, left)


def exact_hangul_body(word: str) -> bool:
    return (
        1 <= len(word) <= a104.MAX_WORD_CHARS
        and all("\uac00" <= char <= "\ud7a3" for char in word)
    )


def read_pairs_score_blind(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    score_cells_nonempty = 0
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = tuple(reader.fieldnames or ())
        if columns != EXPECTED_COLUMNS:
            raise AssertionError(
                f"unexpected WS353 columns: {columns!r} != {EXPECTED_COLUMNS!r}"
            )
        for row_id, row in enumerate(reader, start=1):
            left = (row["word 1"] or "").strip()
            right = (row["word 2"] or "").strip()
            if not left or not right:
                raise AssertionError(f"empty endpoint at data row {row_id}")
            # Deliberately inspect only presence, never the numeric value.
            score_present = bool((row["kor_score"] or "").strip())
            score_cells_nonempty += int(score_present)
            pairs.append(
                {
                    "row_id": row_id,
                    "left": left,
                    "right": right,
                    "score_present": score_present,
                }
            )
    return pairs, {
        "columns": list(EXPECTED_COLUMNS),
        "rows": len(pairs),
        "score_cells_nonempty": score_cells_nonempty,
        "score_values_parsed": 0,
        "score_min": "NOT_INSPECTED",
        "score_max": "NOT_INSPECTED",
        "score_distribution": "NOT_INSPECTED",
    }


def load_prior_primary_pairs(path: Path) -> tuple[set[tuple[str, str]], str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["selection"]["raw_valid_pairs"]
    pairs = {
        canonical_pair(str(row["left"]), str(row["right"])) for row in rows
    }
    return pairs, str(payload["verdict"])


def threshold_summary(
    pairs: list[dict[str, Any]],
    frequencies: Counter[str],
    prior_pairs: set[tuple[str, str]],
    minimum: int,
) -> dict[str, Any]:
    eligible = [
        pair
        for pair in pairs
        if pair["shape_valid"]
        and not pair["self_pair"]
        and not pair["duplicate_pair"]
        and not pair["prior_primary_overlap"]
        and frequencies.get(str(pair["left"]), 0) >= minimum
        and frequencies.get(str(pair["right"]), 0) >= minimum
    ]
    endpoints = {
        str(pair[side]) for pair in eligible for side in ("left", "right")
    }
    prior_endpoint_set = {word for pair in prior_pairs for word in pair}
    return {
        "minimum_endpoint_count": minimum,
        "eligible_pairs": len(eligible),
        "eligible_endpoints": len(endpoints),
        "eligible_pair_row_ids": [int(pair["row_id"]) for pair in eligible],
        "eligible_pairs_with_any_prior_primary_endpoint": sum(
            str(pair["left"]) in prior_endpoint_set
            or str(pair["right"]) in prior_endpoint_set
            for pair in eligible
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--parent-114c", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    pairs_path = args.pairs.resolve()
    corpus_path = args.corpus.resolve()
    parent_path = args.parent_114c.resolve()
    for path in (pairs_path, corpus_path, parent_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    pairs, schema = read_pairs_score_blind(pairs_path)
    prior_pairs, parent_verdict = load_prior_primary_pairs(parent_path)

    with corpus_path.open("r", encoding="utf-8") as source:
        prefix = source.read(SELECTION_CHARS)
    if len(prefix) != SELECTION_CHARS:
        raise RuntimeError(
            f"corpus too short: {len(prefix):,} < {SELECTION_CHARS:,}"
        )
    prefix_sha256 = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
    frequencies, word_events, boundary_events = a104.word_frequencies(prefix)
    del prefix
    top_vocabulary = set(a104.select_vocabulary(frequencies))

    seen_pairs: set[tuple[str, str]] = set()
    for pair in pairs:
        left = str(pair["left"])
        right = str(pair["right"])
        canonical = canonical_pair(left, right)
        pair["shape_valid"] = exact_hangul_body(left) and exact_hangul_body(right)
        pair["self_pair"] = left == right
        pair["duplicate_pair"] = canonical in seen_pairs
        pair["prior_primary_overlap"] = canonical in prior_pairs
        seen_pairs.add(canonical)

    shaped = [pair for pair in pairs if pair["shape_valid"]]
    endpoints = sorted(
        {str(pair[side]) for pair in shaped for side in ("left", "right")}
    )
    endpoint_counts = [frequencies.get(word, 0) for word in endpoints]

    thresholds = {
        str(minimum): threshold_summary(
            pairs, frequencies, prior_pairs, minimum
        )
        for minimum in (1, 2, 4, 8, 16)
    }
    eligible_min8_row_ids = set(
        thresholds["8"]["eligible_pair_row_ids"]
    )
    eligible_min8_manifest = [
        {
            "row_id": int(pair["row_id"]),
            "left": str(pair["left"]),
            "right": str(pair["right"]),
            "left_count_first_200m": frequencies.get(str(pair["left"]), 0),
            "right_count_first_200m": frequencies.get(str(pair["right"]), 0),
            "left_syllables": len(str(pair["left"])),
            "right_syllables": len(str(pair["right"])),
        }
        for pair in pairs
        if int(pair["row_id"]) in eligible_min8_row_ids
    ]
    eligible_min8_manifest_sha256 = hashlib.sha256(
        json.dumps(
            eligible_min8_manifest,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    clean_shaped = [
        pair
        for pair in pairs
        if pair["shape_valid"]
        and not pair["self_pair"]
        and not pair["duplicate_pair"]
        and not pair["prior_primary_overlap"]
    ]

    result = {
        "code_version": CODE_VERSION,
        "purpose": (
            "Score-blind coverage preflight only. Human score values are not "
            "parsed, summarized, filtered, or used to choose a threshold."
        ),
        "source": {
            "pairs": str(pairs_path),
            "pairs_sha256": sha256_file(pairs_path),
            "corpus": str(corpus_path),
            "corpus_bytes": corpus_path.stat().st_size,
            "corpus_prefix_chars": SELECTION_CHARS,
            "corpus_prefix_utf8_sha256": prefix_sha256,
            "parent_114c": str(parent_path),
            "parent_114c_sha256": sha256_file(parent_path),
            "parent_114c_verdict": parent_verdict,
        },
        "schema_audit": schema,
        "corpus_prefix": {
            "word_events": word_events,
            "boundary_events": boundary_events,
            "unique_words": len(frequencies),
            "unforced_top_vocabulary": len(top_vocabulary),
        },
        "pair_audit": {
            "registered_pairs": len(pairs),
            "pure_hangul_exact_body_pairs": len(shaped),
            "clean_pair_disjoint_pairs_before_frequency": len(clean_shaped),
            "self_pairs": sum(bool(pair["self_pair"]) for pair in pairs),
            "duplicate_canonical_pairs": sum(
                bool(pair["duplicate_pair"]) for pair in pairs
            ),
            "prior_114c_primary_pair_overlap": sum(
                bool(pair["prior_primary_overlap"]) for pair in pairs
            ),
            "unique_exact_body_endpoints": len(endpoints),
            "endpoint_frequency_median": (
                median(endpoint_counts) if endpoint_counts else 0
            ),
            "endpoint_frequency_max": max(endpoint_counts, default=0),
            "endpoints_in_unforced_top20k": sum(
                word in top_vocabulary for word in endpoints
            ),
            "thresholds": thresholds,
        },
        "score_blind_eligibility_min8": {
            "rows": eligible_min8_manifest,
            "rows_sha256": eligible_min8_manifest_sha256,
        },
        "selection_policy": {
            "allowed_inputs": [
                "endpoint string shape",
                "first-200M corpus frequency",
                "exact prior-114C primary-pair overlap",
            ],
            "forbidden_inputs": [
                "human score value",
                "GLIM raw4 score",
                "control score",
                "result-dependent threshold tuning",
            ],
        },
    }
    args.results.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "pairs_sha256": result["source"]["pairs_sha256"],
                "registered_pairs": result["pair_audit"]["registered_pairs"],
                "score_values_parsed": schema["score_values_parsed"],
                "prior_overlap": result["pair_audit"][
                    "prior_114c_primary_pair_overlap"
                ],
                "thresholds": {
                    key: {
                        name: value
                        for name, value in row.items()
                        if name != "eligible_pair_row_ids"
                    }
                    for key, row in thresholds.items()
                },
                "eligible_min8_manifest_sha256": (
                    eligible_min8_manifest_sha256
                ),
                "results": str(args.results.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
