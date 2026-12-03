#!/usr/bin/env python3
"""GLIM3 116A: score-blind stable Korean SimLex transfer preflight."""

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
import GLIM3_115A_MULTIDISTANCE_GLEOM_COLLISION_FIELD_LOCAL as a115


CODE_VERSION = "GLIM3_116A_SIMLEX_SCORE_BLIND_PREFLIGHT"
SELECTION_CHARS = 200_000_000
DEFAULT_LCH = Path(
    "external_eval/Korlex-Embedding-model/fastText/python/"
    "fast_rm_new_korean_max_lch_human.tsv"
)
DEFAULT_SHP = Path(
    "external_eval/Korlex-Embedding-model/fastText/python/"
    "fast_rm_new_korean_max_shp_human.tsv"
)
DEFAULT_WUP = Path(
    "external_eval/Korlex-Embedding-model/fastText/python/"
    "fast_rm_new_korean_max_wup_human.tsv"
)
DEFAULT_WS353 = Path(
    "external_eval/korean_ws353/WS353_korean.csv"
)
DEFAULT_CORPUS = a115.DEFAULT_CORPUS
DEFAULT_RESULTS = Path(
    "glim3_116a_simlex_score_blind_preflight.json"
)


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


def read_tsv_score_blind(
    path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, delimiter="\t")
        for source_row, columns in enumerate(reader, start=1):
            if not columns or not any(cell.strip() for cell in columns):
                continue
            if len(columns) != 3:
                raise AssertionError(
                    f"{path.name}:{source_row} has {len(columns)} columns"
                )
            left = columns[0].strip()
            right = columns[1].strip()
            score_present = bool(columns[2].strip())
            if not left or not right or not score_present:
                raise AssertionError(
                    f"incomplete row at {path.name}:{source_row}"
                )
            rows.append(
                {
                    "source_row": source_row,
                    "left": left,
                    "right": right,
                    "score_present": score_present,
                }
            )
    return rows, {
        "rows": len(rows),
        "columns": 3,
        "score_cells_nonempty": sum(
            bool(row["score_present"]) for row in rows
        ),
        "score_values_parsed": 0,
        "score_distribution": "NOT_INSPECTED",
    }


def read_ws353_pairs_score_blind(path: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != (
            "word 1",
            "word 2",
            "kor_score",
        ):
            raise AssertionError("WS353 schema drifted")
        for row in reader:
            pairs.add(
                canonical_pair(
                    str(row["word 1"]).strip(),
                    str(row["word 2"]).strip(),
                )
            )
    return pairs


def canonical_set(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {
        canonical_pair(str(row["left"]), str(row["right"]))
        for row in rows
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lch", type=Path, default=DEFAULT_LCH)
    parser.add_argument("--shp", type=Path, default=DEFAULT_SHP)
    parser.add_argument("--wup", type=Path, default=DEFAULT_WUP)
    parser.add_argument("--ws353", type=Path, default=DEFAULT_WS353)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    paths = {
        "lch": args.lch.resolve(),
        "shp": args.shp.resolve(),
        "wup": args.wup.resolve(),
        "ws353": args.ws353.resolve(),
        "corpus": args.corpus.resolve(),
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    lch_rows, lch_schema = read_tsv_score_blind(paths["lch"])
    shp_rows, shp_schema = read_tsv_score_blind(paths["shp"])
    wup_rows, wup_schema = read_tsv_score_blind(paths["wup"])
    stable_pairs = (
        canonical_set(lch_rows)
        & canonical_set(shp_rows)
        & canonical_set(wup_rows)
    )
    ws353_pairs = read_ws353_pairs_score_blind(paths["ws353"])

    with paths["corpus"].open("r", encoding="utf-8") as source:
        prefix = source.read(SELECTION_CHARS)
    if len(prefix) != SELECTION_CHARS:
        raise RuntimeError("selection prefix is too short")
    prefix_sha256 = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
    frequencies, word_events, boundary_events = a104.word_frequencies(
        prefix
    )
    del prefix
    top_vocabulary = set(a104.select_vocabulary(frequencies))

    seen: set[tuple[str, str]] = set()
    audited: list[dict[str, Any]] = []
    for row in lch_rows:
        left = str(row["left"])
        right = str(row["right"])
        canonical = canonical_pair(left, right)
        audited.append(
            {
                "source_row": int(row["source_row"]),
                "left": left,
                "right": right,
                "stable_across_lch_shp_wup": canonical in stable_pairs,
                "shape_valid": (
                    exact_hangul_body(left)
                    and exact_hangul_body(right)
                ),
                "self_pair": left == right,
                "duplicate_pair": canonical in seen,
                "ws353_pair_overlap": canonical in ws353_pairs,
            }
        )
        seen.add(canonical)

    clean = [
        row
        for row in audited
        if row["stable_across_lch_shp_wup"]
        and row["shape_valid"]
        and not row["self_pair"]
        and not row["duplicate_pair"]
        and not row["ws353_pair_overlap"]
    ]
    eligible = [
        row
        for row in clean
        if frequencies.get(str(row["left"]), 0) >= 8
        and frequencies.get(str(row["right"]), 0) >= 8
    ]
    manifest = [
        {
            "row_id": index + 1,
            "source_row": int(row["source_row"]),
            "left": str(row["left"]),
            "right": str(row["right"]),
            "left_count_first_200m": frequencies.get(
                str(row["left"]), 0
            ),
            "right_count_first_200m": frequencies.get(
                str(row["right"]), 0
            ),
            "left_syllables": len(str(row["left"])),
            "right_syllables": len(str(row["right"])),
        }
        for index, row in enumerate(eligible)
    ]
    manifest_sha256 = hashlib.sha256(
        json.dumps(
            manifest,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    endpoints = sorted(
        {
            str(row[side])
            for row in manifest
            for side in ("left", "right")
        }
    )
    endpoint_counts = [
        frequencies.get(word, 0) for word in endpoints
    ]
    disjoint = [
        row
        for row in manifest
        if set(str(row["left"])).isdisjoint(str(row["right"]))
    ]

    result = {
        "code_version": CODE_VERSION,
        "purpose": (
            "Score-blind translated SimLex coverage preflight. "
            "Human values are present but never parsed."
        ),
        "claim_boundary": (
            "Original SimLex-999 human scores transferred through a "
            "KorLex-based Korean mapping; not native Korean ratings."
        ),
        "source": {
            name: str(path) for name, path in paths.items()
        }
        | {
            f"{name}_sha256": sha256_file(path)
            for name, path in paths.items()
        },
        "schema_audit": {
            "lch": lch_schema,
            "shp": shp_schema,
            "wup": wup_schema,
            "score_values_parsed_total": 0,
        },
        "corpus_prefix": {
            "chars": SELECTION_CHARS,
            "utf8_sha256": prefix_sha256,
            "word_events": word_events,
            "boundary_events": boundary_events,
            "unique_words": len(frequencies),
            "unforced_top_vocabulary": len(top_vocabulary),
        },
        "selection": {
            "lch_rows": len(lch_rows),
            "stable_mapping_pairs": len(stable_pairs),
            "clean_before_frequency": len(clean),
            "eligible_min8_pairs": len(manifest),
            "eligible_min8_endpoints": len(endpoints),
            "eligible_shared_syllable_disjoint_pairs": len(disjoint),
            "eligible_endpoints_in_unforced_top20k": sum(
                word in top_vocabulary for word in endpoints
            ),
            "endpoint_frequency_median": (
                median(endpoint_counts) if endpoint_counts else 0
            ),
            "endpoint_frequency_max": max(endpoint_counts, default=0),
            "stable_mapping_rejections": sum(
                not row["stable_across_lch_shp_wup"]
                for row in audited
            ),
            "shape_rejections": sum(
                not row["shape_valid"] for row in audited
            ),
            "self_pairs": sum(
                bool(row["self_pair"]) for row in audited
            ),
            "duplicate_pairs": sum(
                bool(row["duplicate_pair"]) for row in audited
            ),
            "ws353_pair_overlaps": sum(
                bool(row["ws353_pair_overlap"]) for row in audited
            ),
        },
        "score_blind_eligibility_min8": {
            "rows": manifest,
            "rows_sha256": manifest_sha256,
        },
        "gates": {
            "score_values_parsed_zero": True,
            "eligible_pairs_ge_256": len(manifest) >= 256,
            "eligible_endpoints_ge_256": len(endpoints) >= 256,
            "shared_syllable_disjoint_pairs_ge_192": (
                len(disjoint) >= 192
            ),
            "ws353_pair_overlap_excluded": all(
                canonical_pair(
                    str(row["left"]), str(row["right"])
                )
                not in ws353_pairs
                for row in manifest
            ),
        },
    }
    result["gates"]["passed"] = all(result["gates"].values())
    args.results.resolve().write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        "[116A-PREFLIGHT] "
        f"stable={len(stable_pairs)} clean={len(clean)} "
        f"eligible={len(manifest)} endpoints={len(endpoints)} "
        f"disjoint={len(disjoint)} "
        f"passed={result['gates']['passed']}"
    )


if __name__ == "__main__":
    main()
