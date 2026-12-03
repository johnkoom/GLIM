#!/usr/bin/env python3
"""GLIM3 114E preflight: label-blind coverage for an independent Korean pair set."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from statistics import median
from typing import Any

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104


CODE_VERSION = "GLIM3_114E_INDEPENDENT_MEDICAL_PAIR_PREFLIGHT"
SELECTION_CHARS = 200_000_000
HANGUL_WORD = re.compile(r"^[가-힣]+$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def canonical_pair(pair: dict[str, Any]) -> tuple[str, str]:
    left = str(pair["left"])
    right = str(pair["right"])
    return (left, right) if left <= right else (right, left)


def shape_valid(word: str) -> bool:
    return bool(HANGUL_WORD.fullmatch(word)) and 1 <= len(word) <= a104.MAX_WORD_CHARS


def task_coverage(
    pairs: list[dict[str, Any]],
    frequencies: Counter[str],
    top_vocabulary: set[str],
) -> dict[str, Any]:
    shaped = [
        pair
        for pair in pairs
        if shape_valid(str(pair["left"])) and shape_valid(str(pair["right"]))
    ]
    endpoints = sorted(
        {str(pair[side]) for pair in shaped for side in ("left", "right")}
    )
    endpoint_frequencies = [frequencies.get(word, 0) for word in endpoints]

    def supported(pair: dict[str, Any], minimum: int) -> bool:
        return (
            frequencies.get(str(pair["left"]), 0) >= minimum
            and frequencies.get(str(pair["right"]), 0) >= minimum
        )

    supported_by_threshold = {
        str(minimum): sum(supported(pair, minimum) for pair in shaped)
        for minimum in (1, 2, 4, 8)
    }
    top20k_pairs = sum(
        str(pair["left"]) in top_vocabulary
        and str(pair["right"]) in top_vocabulary
        for pair in shaped
    )
    endpoint_supported = {
        str(minimum): sum(value >= minimum for value in endpoint_frequencies)
        for minimum in (1, 2, 4, 8)
    }
    unsupported = sorted(
        (
            min(
                frequencies.get(str(pair["left"]), 0),
                frequencies.get(str(pair["right"]), 0),
            ),
            str(pair["left"]),
            str(pair["right"]),
        )
        for pair in shaped
        if not supported(pair, a104.MIN_WORD_COUNT)
    )
    return {
        "registered_pairs": len(pairs),
        "pure_hangul_exact_body_pairs": len(shaped),
        "unique_exact_body_endpoints": len(endpoints),
        "pair_support_both_endpoints": supported_by_threshold,
        "pair_support_both_in_unforced_top20k": top20k_pairs,
        "endpoint_support": endpoint_supported,
        "endpoint_frequency_median": median(endpoint_frequencies)
        if endpoint_frequencies
        else 0,
        "endpoint_frequency_max": max(endpoint_frequencies, default=0),
        "lowest_support_examples": [
            {"minimum_endpoint_count": count, "left": left, "right": right}
            for count, left, right in unsupported[:20]
        ],
        "canonical_pairs": sorted(canonical_pair(pair) for pair in shaped),
        "endpoints": endpoints,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs-json", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--similarity-xlsx", type=Path, required=True)
    parser.add_argument("--relatedness-xlsx", type=Path, required=True)
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("glim3_114e_independent_medical_pair_preflight.json"),
    )
    args = parser.parse_args()

    payload = json.loads(args.pairs_json.read_text(encoding="utf-8"))
    with args.corpus.open("r", encoding="utf-8") as source:
        prefix = source.read(SELECTION_CHARS)
    if len(prefix) != SELECTION_CHARS:
        raise RuntimeError(
            f"corpus too short: {len(prefix):,} < {SELECTION_CHARS:,}"
        )
    frequencies, words, boundaries = a104.word_frequencies(prefix)
    del prefix
    top_vocabulary = set(a104.select_vocabulary(frequencies))

    similarity = task_coverage(
        payload["similarity"], frequencies, top_vocabulary
    )
    relatedness = task_coverage(
        payload["relatedness"], frequencies, top_vocabulary
    )
    overlap = set(map(tuple, similarity.pop("canonical_pairs"))).intersection(
        map(tuple, relatedness.pop("canonical_pairs"))
    )
    all_endpoints = set(similarity.pop("endpoints")).union(
        relatedness.pop("endpoints")
    )
    supported_union = {
        word for word in all_endpoints if frequencies.get(word, 0) >= 2
    }

    result = {
        "code_version": CODE_VERSION,
        "purpose": (
            "Coverage-only preflight. No GLIM relation score is computed and "
            "no result threshold is tuned from the external pair membership."
        ),
        "source": {
            "pairs_json": str(args.pairs_json.resolve()),
            "pairs_json_sha256": sha256_file(args.pairs_json),
            "similarity_xlsx": str(args.similarity_xlsx.resolve()),
            "similarity_xlsx_sha256": sha256_file(args.similarity_xlsx),
            "relatedness_xlsx": str(args.relatedness_xlsx.resolve()),
            "relatedness_xlsx_sha256": sha256_file(args.relatedness_xlsx),
            "corpus": str(args.corpus.resolve()),
            "corpus_bytes": args.corpus.stat().st_size,
        },
        "configuration": {
            "selection_chars": SELECTION_CHARS,
            "max_word_chars": a104.MAX_WORD_CHARS,
            "existing_graph_min_word_count": a104.MIN_WORD_COUNT,
            "unforced_vocabulary_size": len(top_vocabulary),
        },
        "corpus_prefix": {
            "word_events": words,
            "boundary_events": boundaries,
            "unique_words": len(frequencies),
        },
        "similarity": similarity,
        "relatedness": relatedness,
        "cross_task": {
            "canonical_pair_overlap": len(overlap),
            "unique_exact_body_endpoints": len(all_endpoints),
            "endpoints_with_count_ge_2": len(supported_union),
            "endpoints_with_count_ge_2_not_in_unforced_top20k": sum(
                word not in top_vocabulary for word in supported_union
            ),
            "bounded_rows_if_supported_endpoints_are_appended": (
                len(top_vocabulary)
                + sum(word not in top_vocabulary for word in supported_union)
            ),
        },
    }
    args.results.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
