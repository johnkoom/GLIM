#!/usr/bin/env python3
"""GLIM3 116A: freeze translated-SimLex rows and matched controls score-blind."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import GLIM3_114E_WS353_SCORE_BLIND_CONTROL_PREFLIGHT as c114
import GLIM3_116A_SIMLEX_SCORE_BLIND_PREFLIGHT as p116


CODE_VERSION = "GLIM3_116A_SIMLEX_SCORE_BLIND_CONTROL_PREFLIGHT"
CONTROL_COUNT = 64
CONTROL_SEED = 116_000
CONTROL_SEED_STRIDE = 10_007
DEFAULT_PREFLIGHT = Path("glim3_116a_simlex_score_blind_preflight.json")
DEFAULT_RESULTS = Path(
    "glim3_116a_simlex_score_blind_control_preflight.json"
)


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def stable_forbidden_pairs(payload: dict[str, Any]) -> set[tuple[str, str]]:
    source = payload["source"]
    lch, _ = p116.read_tsv_score_blind(Path(source["lch"]))
    shp, _ = p116.read_tsv_score_blind(Path(source["shp"]))
    wup, _ = p116.read_tsv_score_blind(Path(source["wup"]))
    stable = (
        p116.canonical_set(lch)
        & p116.canonical_set(shp)
        & p116.canonical_set(wup)
    )
    return stable | p116.read_ws353_pairs_score_blind(
        Path(source["ws353"])
    )


def one_clean_control(
    rows: list[dict[str, Any]],
    cells: dict[tuple[int, int], list[int]],
    forbidden_pairs: set[tuple[str, str]],
    seed: int,
) -> tuple[int, ...]:
    rng = random.Random(seed)
    mapping = [-1] * len(rows)

    for indices in cells.values():
        candidates: dict[int, list[int]] = {}
        for row_index in indices:
            left = str(rows[row_index]["left"])
            original_right = str(rows[row_index]["right"])
            candidates[row_index] = [
                column
                for column in indices
                if str(rows[column]["right"]) != original_right
                and c114.shared_syllable_disjoint(
                    left, str(rows[column]["right"])
                )
                and p116.canonical_pair(
                    left, str(rows[column]["right"])
                )
                not in forbidden_pairs
            ]
            rng.shuffle(candidates[row_index])
        if any(not columns for columns in candidates.values()):
            raise RuntimeError("control cell contains an empty candidate row")

        row_order = sorted(
            indices,
            key=lambda index: (
                len(candidates[index]),
                rng.getrandbits(64),
            ),
        )
        column_to_row = {column: -1 for column in indices}

        def augment(row_index: int, visited: set[int]) -> bool:
            for column in candidates[row_index]:
                if column in visited:
                    continue
                visited.add(column)
                owner = column_to_row[column]
                if owner < 0 or augment(owner, visited):
                    column_to_row[column] = row_index
                    return True
            return False

        for row_index in row_order:
            if not augment(row_index, set()):
                raise RuntimeError("control cell has no clean perfect matching")
        for column, row_index in column_to_row.items():
            mapping[row_index] = column

    if any(column < 0 for column in mapping):
        raise AssertionError("control mapping left an unmatched row")
    return tuple(mapping)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    preflight_path = args.preflight.resolve()
    payload = json.loads(preflight_path.read_text(encoding="utf-8"))
    if payload["schema_audit"]["score_values_parsed_total"] != 0:
        raise AssertionError("input preflight is not score blind")
    all_rows = payload["score_blind_eligibility_min8"]["rows"]
    expected_manifest_sha = payload["score_blind_eligibility_min8"][
        "rows_sha256"
    ]
    actual_manifest_sha = hashlib.sha256(
        json.dumps(
            all_rows,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if actual_manifest_sha != expected_manifest_sha:
        raise AssertionError("minimum-count-8 manifest hash mismatch")

    primary_rows = [
        row
        for row in all_rows
        if c114.shared_syllable_disjoint(
            str(row["left"]), str(row["right"])
        )
    ]
    forbidden_pairs = stable_forbidden_pairs(payload)
    cells = c114.build_cells(primary_rows)
    mappings: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    while len(mappings) < CONTROL_COUNT and attempts < CONTROL_COUNT * 100:
        mapping = one_clean_control(
            primary_rows,
            cells,
            forbidden_pairs,
            CONTROL_SEED + attempts * CONTROL_SEED_STRIDE,
        )
        attempts += 1
        if mapping in seen:
            continue
        seen.add(mapping)
        mappings.append(mapping)
    if len(mappings) != CONTROL_COUNT:
        raise RuntimeError(
            f"only built {len(mappings)}/{CONTROL_COUNT} controls"
        )

    right_reference = Counter(str(row["right"]) for row in primary_rows)
    fixed_points = 0
    shared_syllable_leaks = 0
    registered_pair_leaks = 0
    right_multiset_mismatches = 0
    maximum_length_bucket_delta = 0
    maximum_frequency_bin_delta = 0
    for mapping in mappings:
        right_multiset_mismatches += int(
            Counter(
                str(primary_rows[column]["right"]) for column in mapping
            )
            != right_reference
        )
        for row_index, column in enumerate(mapping):
            source = primary_rows[row_index]
            replacement = primary_rows[column]
            left = str(source["left"])
            right = str(replacement["right"])
            fixed_points += int(str(source["right"]) == right)
            shared_syllable_leaks += int(
                not c114.shared_syllable_disjoint(left, right)
            )
            registered_pair_leaks += int(
                p116.canonical_pair(left, right) in forbidden_pairs
            )
            source_cell = c114.base_cell(source)
            replacement_cell = c114.base_cell(replacement)
            maximum_length_bucket_delta = max(
                maximum_length_bucket_delta,
                abs(source_cell[0] - replacement_cell[0]),
            )
            maximum_frequency_bin_delta = max(
                maximum_frequency_bin_delta,
                abs(source_cell[1] - replacement_cell[1]),
            )

    components = c114.connected_components(primary_rows)
    result = {
        "code_version": CODE_VERSION,
        "purpose": (
            "Freeze shared-syllable-disjoint translated-SimLex rows and "
            "64 endpoint-matched controls before reading human or GLIM scores."
        ),
        "claim_boundary": payload["claim_boundary"],
        "source": {
            "preflight": str(preflight_path),
            "preflight_sha256": c114.sha256_file(preflight_path),
            "minimum_count_8_manifest_sha256": actual_manifest_sha,
            "stable_forbidden_pairs": len(forbidden_pairs),
        },
        "selection": {
            "input_minimum_count_8_pairs": len(all_rows),
            "shared_syllable_disjoint_primary_pairs": len(primary_rows),
            "primary_endpoints": len(
                {
                    str(row[side])
                    for row in primary_rows
                    for side in ("left", "right")
                }
            ),
            "primary_rows": primary_rows,
            "primary_rows_sha256": canonical_json_sha256(primary_rows),
            **components,
        },
        "control_design": {
            "base_cell": (
                "min(right_syllables,3), "
                "bit_length(right_count_first_200m)//3"
            ),
            "minimum_cell_rows": c114.MIN_CELL_ROWS,
            "small_cells_merge_to_nearest_non_small": True,
            "impossible_repeated_right_cells_merge_to_nearest": True,
            "exclude_all_stable_simlex_and_ws353_pairs": True,
            "cells": [
                {"key": list(cell), "rows": len(indices)}
                for cell, indices in cells.items()
            ],
            "controls": len(mappings),
            "attempts": attempts,
            "unique_mappings": len(seen),
            "fixed_right_word_points": fixed_points,
            "shared_syllable_leaks": shared_syllable_leaks,
            "registered_pair_leaks": registered_pair_leaks,
            "right_endpoint_multiset_mismatches": right_multiset_mismatches,
            "maximum_length_bucket_delta": maximum_length_bucket_delta,
            "maximum_frequency_bin_delta": maximum_frequency_bin_delta,
            "mappings": [list(mapping) for mapping in mappings],
            "mappings_sha256": canonical_json_sha256(mappings),
        },
        "score_blind": {
            "human_score_values_read": 0,
            "human_score_distribution_inspected": False,
            "glim_relation_scores_computed": 0,
            "result_threshold_tuning": False,
        },
        "gates": {
            "primary_pairs_ge_384": len(primary_rows) >= 384,
            "components_ge_50": components["components"] >= 50,
            "controls_64_unique": (
                len(mappings) == CONTROL_COUNT
                and len(seen) == CONTROL_COUNT
            ),
            "fixed_points_zero": fixed_points == 0,
            "shared_syllable_leaks_zero": shared_syllable_leaks == 0,
            "registered_pair_leaks_zero": registered_pair_leaks == 0,
            "right_endpoint_multiset_mismatches_zero": (
                right_multiset_mismatches == 0
            ),
            "length_bucket_delta_zero": maximum_length_bucket_delta == 0,
            "frequency_bin_delta_le_1": maximum_frequency_bin_delta <= 1,
        },
    }
    result["gates"]["passed"] = all(result["gates"].values())
    args.results.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "primary_pairs": len(primary_rows),
                "primary_endpoints": result["selection"][
                    "primary_endpoints"
                ],
                "components": components["components"],
                "controls": len(mappings),
                "fixed_points": fixed_points,
                "shared_syllable_leaks": shared_syllable_leaks,
                "registered_pair_leaks": registered_pair_leaks,
                "right_multiset_mismatches": right_multiset_mismatches,
                "max_length_bucket_delta": maximum_length_bucket_delta,
                "max_frequency_bin_delta": maximum_frequency_bin_delta,
                "mappings_sha256": result["control_design"][
                    "mappings_sha256"
                ],
                "passed": result["gates"]["passed"],
                "results": str(args.results.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
