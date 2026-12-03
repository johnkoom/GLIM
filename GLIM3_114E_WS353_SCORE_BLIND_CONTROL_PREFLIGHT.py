#!/usr/bin/env python3
"""GLIM3 114E: freeze score-blind WS-353 rows and matched controls."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any


CODE_VERSION = "GLIM3_114E_WS353_SCORE_BLIND_CONTROL_PREFLIGHT"
CONTROL_COUNT = 64
CONTROL_SEED = 114_500
CONTROL_SEED_STRIDE = 9_973
MIN_CELL_ROWS = 4
DEFAULT_PREFLIGHT = Path("glim3_114e_ws353_score_blind_preflight.json")
DEFAULT_RESULTS = Path(
    "glim3_114e_ws353_score_blind_control_preflight.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def shared_syllable_disjoint(left: str, right: str) -> bool:
    return bool(left) and bool(right) and set(left).isdisjoint(right)


def base_cell(row: dict[str, Any]) -> tuple[int, int]:
    length_bucket = min(int(row["right_syllables"]), 3)
    frequency_bin = int(row["right_count_first_200m"]).bit_length() // 3
    return length_bucket, frequency_bin


def cell_distance(
    left: tuple[int, int], right: tuple[int, int]
) -> tuple[int, int, int, tuple[int, int]]:
    length_delta = abs(left[0] - right[0])
    frequency_delta = abs(left[1] - right[1])
    return (
        length_delta + frequency_delta,
        length_delta,
        frequency_delta,
        right,
    )


def build_cells(rows: list[dict[str, Any]]) -> dict[tuple[int, int], list[int]]:
    base: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        base[base_cell(row)].append(index)

    large = sorted(
        cell for cell, indices in base.items() if len(indices) >= MIN_CELL_ROWS
    )
    if not large:
        raise RuntimeError("no control cell has enough rows")

    assigned: dict[tuple[int, int], tuple[int, int]] = {}
    for cell, indices in base.items():
        if len(indices) >= MIN_CELL_ROWS:
            assigned[cell] = cell
        else:
            assigned[cell] = min(
                large, key=lambda candidate: cell_distance(cell, candidate)
            )

    cells: dict[tuple[int, int], list[int]] = defaultdict(list)
    for cell, indices in base.items():
        cells[assigned[cell]].extend(indices)

    # A fixed-word derangement is impossible when one repeated right endpoint
    # occupies more than half a cell. Merge only such a cell into its nearest
    # score-blind neighbour.
    while True:
        impossible: list[tuple[int, int]] = []
        for cell, indices in cells.items():
            maximum = max(
                Counter(str(rows[index]["right"]) for index in indices).values()
            )
            if maximum * 2 > len(indices):
                impossible.append(cell)
        if not impossible:
            break
        source = min(impossible, key=lambda cell: (len(cells[cell]), cell))
        target = min(
            (cell for cell in cells if cell != source),
            key=lambda cell: (
                *cell_distance(source, cell)[:-1],
                -len(cells[cell]),
                cell,
            ),
        )
        cells[target].extend(cells.pop(source))
    return {cell: sorted(indices) for cell, indices in sorted(cells.items())}


def one_control(
    rows: list[dict[str, Any]],
    cells: dict[tuple[int, int], list[int]],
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
                and shared_syllable_disjoint(
                    left, str(rows[column]["right"])
                )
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
                raise RuntimeError("control cell has no perfect matching")
        for column, row_index in column_to_row.items():
            mapping[row_index] = column

    if any(column < 0 for column in mapping):
        raise AssertionError("control mapping left an unmatched row")
    return tuple(mapping)


def connected_components(rows: list[dict[str, Any]]) -> dict[str, Any]:
    words = sorted(
        {str(row[side]) for row in rows for side in ("left", "right")}
    )
    word_to_id = {word: index for index, word in enumerate(words)}
    parent = list(range(len(words)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for row in rows:
        left = find(word_to_id[str(row["left"])])
        right = find(word_to_id[str(row["right"])])
        if left != right:
            parent[right] = left
    sizes = Counter(
        find(word_to_id[str(row["left"])]) for row in rows
    )
    return {
        "components": len(sizes),
        "component_pair_sizes": sorted(sizes.values(), reverse=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()

    preflight_path = args.preflight.resolve()
    payload = json.loads(preflight_path.read_text(encoding="utf-8"))
    if payload["schema_audit"]["score_values_parsed"] != 0:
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
        if shared_syllable_disjoint(
            str(row["left"]), str(row["right"])
        )
    ]
    cells = build_cells(primary_rows)
    mappings: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    while len(mappings) < CONTROL_COUNT and attempts < CONTROL_COUNT * 100:
        mapping = one_control(
            primary_rows,
            cells,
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
    root_leaks = 0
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
            fixed_points += int(
                str(source["right"]) == str(replacement["right"])
            )
            root_leaks += int(
                not shared_syllable_disjoint(
                    str(source["left"]), str(replacement["right"])
                )
            )
            source_cell = base_cell(source)
            replacement_cell = base_cell(replacement)
            maximum_length_bucket_delta = max(
                maximum_length_bucket_delta,
                abs(source_cell[0] - replacement_cell[0]),
            )
            maximum_frequency_bin_delta = max(
                maximum_frequency_bin_delta,
                abs(source_cell[1] - replacement_cell[1]),
            )

    result = {
        "code_version": CODE_VERSION,
        "purpose": (
            "Freeze the shared-syllable-disjoint primary rows and 64 "
            "endpoint-matched control mappings without reading human scores "
            "or GLIM scores."
        ),
        "source": {
            "preflight": str(preflight_path),
            "preflight_sha256": sha256_file(preflight_path),
            "minimum_count_8_manifest_sha256": actual_manifest_sha,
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
            **connected_components(primary_rows),
        },
        "control_design": {
            "base_cell": (
                "min(right_syllables,3), "
                "bit_length(right_count_first_200m)//3"
            ),
            "minimum_cell_rows": MIN_CELL_ROWS,
            "small_cells_merge_to_nearest_non_small": True,
            "impossible_repeated_right_cells_merge_to_nearest": True,
            "cells": [
                {"key": list(cell), "rows": len(indices)}
                for cell, indices in cells.items()
            ],
            "controls": len(mappings),
            "attempts": attempts,
            "unique_mappings": len(seen),
            "fixed_right_word_points": fixed_points,
            "shared_syllable_leaks": root_leaks,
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
            "primary_pairs_ge_256": len(primary_rows) >= 256,
            "components_ge_50": connected_components(primary_rows)[
                "components"
            ]
            >= 50,
            "controls_64_unique": (
                len(mappings) == CONTROL_COUNT
                and len(seen) == CONTROL_COUNT
            ),
            "fixed_points_zero": fixed_points == 0,
            "shared_syllable_leaks_zero": root_leaks == 0,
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
                "primary_endpoints": result["selection"]["primary_endpoints"],
                "components": result["selection"]["components"],
                "cells": result["control_design"]["cells"],
                "controls": len(mappings),
                "unique_mappings": len(seen),
                "fixed_points": fixed_points,
                "shared_syllable_leaks": root_leaks,
                "right_endpoint_multiset_mismatches": (
                    right_multiset_mismatches
                ),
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
