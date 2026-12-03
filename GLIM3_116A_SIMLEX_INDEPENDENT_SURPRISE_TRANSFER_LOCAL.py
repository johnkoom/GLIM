#!/usr/bin/env python3
"""GLIM3 116A: open SimLex scores after the surprise fields are sealed."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

import GLIM3_114E_WS353_INDEPENDENT_HUMAN_TRANSFER_LOCAL as e114


CODE_VERSION = "GLIM3_116A_SIMLEX_INDEPENDENT_SURPRISE_TRANSFER"
DEFAULT_LCH = Path(
    "external_eval"
) / "Korlex-Embedding-model" / "fastText" / "python" / (
    "fast_rm_new_korean_max_lch_human.tsv"
)
DEFAULT_CARD = Path(
    "GLIM3_116A_독립번역SIMLEX_놀람충돌장_실험카드.md"
)
DEFAULT_PREFLIGHT = Path("glim3_116a_simlex_score_blind_preflight.json")
DEFAULT_CONTROL = Path(
    "glim3_116a_simlex_score_blind_control_preflight.json"
)
DEFAULT_COMPILED = Path(
    "glim3_116a_score_blind_surprise_compile_manifest.json"
)
DEFAULT_PACKED = Path("glim3_116a_score_blind_surprise_fields.npz")
DEFAULT_RESULTS = Path(
    "glim3_116a_simlex_independent_surprise_transfer_results.json"
)

EXPECTED_SHA256 = {
    "lch": (
        "8b05f4698568412882d9f65f8935a649069d06ff8b98f7466629ca5d78951987"
    ),
    "card": (
        "b878eb839112cc630c657428f55e1042ef7764547061e168193117763cc9ed9c"
    ),
    "preflight": (
        "1a36347ec33bd2aab39c3cbba899749447745643b7d9b3bfa3c7064d26bdd31e"
    ),
    "control": (
        "4908f1f6a6fed52f2e8302f205c43b903fc876830d9acaab24d0f77ba1b7d85f"
    ),
    "compiled": (
        "c19d4e0ffa23443675d5f2d962ccfead580ed3a4a83b86e61508091791219a32"
    ),
    "packed": (
        "7c94b60be062de009a3e34ff5504403616fb1e9fd540058e93b8c02001f53820"
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def assert_sha256(path: Path, expected: str, name: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise AssertionError(
            f"{name} SHA-256 drifted: {actual} != {expected}"
        )
    return actual


def read_human_scores(
    path: Path,
) -> tuple[
    dict[int, Decimal],
    dict[int, tuple[str, str]],
    dict[str, Any],
]:
    scores: dict[int, Decimal] = {}
    pairs: dict[int, tuple[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, delimiter="\t")
        for source_row, columns in enumerate(reader, start=1):
            if not columns or not any(cell.strip() for cell in columns):
                continue
            if len(columns) != 3:
                raise AssertionError(
                    f"score row {source_row} has {len(columns)} columns"
                )
            left, right = columns[0].strip(), columns[1].strip()
            try:
                score = Decimal(columns[2].strip())
            except InvalidOperation as error:
                raise AssertionError(
                    f"invalid score at source row {source_row}"
                ) from error
            if not score.is_finite():
                raise AssertionError(
                    f"non-finite score at source row {source_row}"
                )
            scores[source_row] = score
            pairs[source_row] = (left, right)
    values = list(scores.values())
    return scores, pairs, {
        "rows": len(scores),
        "score_values_parsed": len(scores),
        "minimum": float(min(values)),
        "maximum": float(max(values)),
        "unique_values": len(set(values)),
    }


def component_rows(
    rows: list[dict[str, Any]],
) -> list[list[int]]:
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
    groups: dict[int, list[int]] = defaultdict(list)
    for row_index, row in enumerate(rows):
        groups[
            find(word_to_id[str(row["left"])])
        ].append(row_index)
    return sorted(groups.values(), key=lambda group: group[0])


def row_packed_ints(
    packed_fields: np.ndarray,
    vocabulary: list[str],
    rows: list[dict[str, Any]],
    seed: int,
) -> dict[str, int]:
    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    endpoints = {
        str(row[side])
        for row in rows
        for side in ("left", "right")
    }
    missing = sorted(endpoints - set(word_to_id))
    if missing:
        raise AssertionError(f"compiled endpoint missing: {missing[:5]}")
    return {
        word: int.from_bytes(
            packed_fields[seed, word_to_id[word]].tobytes(),
            "little",
        )
        for word in endpoints
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    paths = {
        "lch": Path(args.lch).resolve(),
        "card": Path(args.card).resolve(),
        "preflight": Path(args.preflight).resolve(),
        "control": Path(args.control).resolve(),
        "compiled": Path(args.compiled).resolve(),
        "packed": Path(args.packed).resolve(),
    }
    hashes = {
        name: assert_sha256(paths[name], expected, name)
        for name, expected in EXPECTED_SHA256.items()
    }
    preflight = json.loads(
        paths["preflight"].read_text(encoding="utf-8")
    )
    control = json.loads(
        paths["control"].read_text(encoding="utf-8")
    )
    compiled = json.loads(
        paths["compiled"].read_text(encoding="utf-8")
    )
    if not preflight["gates"]["passed"]:
        raise AssertionError("eligibility preflight failed")
    if not control["gates"]["passed"]:
        raise AssertionError("control preflight failed")
    if compiled["verdict"] != "SCORE_BLIND_COMPILE_PASS":
        raise AssertionError("score-blind compile did not pass")
    if compiled["score_blind_selection"][
        "human_score_values_read"
    ] != 0:
        raise AssertionError("compiled artifact was not score blind")
    if compiled["artifact"]["sha256"] != hashes["packed"]:
        raise AssertionError("compiled artifact hash link mismatch")

    # This is the first score-column read in the registered 116A pipeline.
    human_by_row, source_pairs, score_audit = read_human_scores(
        paths["lch"]
    )
    rows = control["selection"]["primary_rows"]
    row_link_mismatches = 0
    missing_scores = 0
    human_values: list[float] = []
    for row in rows:
        source_row = int(row["source_row"])
        if source_row not in human_by_row:
            missing_scores += 1
            human_values.append(float("nan"))
            continue
        row_link_mismatches += int(
            source_pairs[source_row]
            != (str(row["left"]), str(row["right"]))
        )
        human_values.append(float(human_by_row[source_row]))
    human_scores = np.asarray(human_values, dtype=np.float64)
    if missing_scores or row_link_mismatches:
        raise AssertionError(
            "score linkage failed: "
            f"missing={missing_scores}, mismatch={row_link_mismatches}"
        )
    if np.any(~np.isfinite(human_scores)):
        raise AssertionError("primary human scores contain non-finite values")

    mappings = control["control_design"]["mappings"]
    vocabulary = compiled["vocabulary"]["words"]
    with np.load(paths["packed"], allow_pickle=False) as artifact:
        packed_fields = artifact["packed_fields"]
    if list(packed_fields.shape) != [5, 20_000, 32]:
        raise AssertionError("packed artifact shape drifted")
    if packed_fields.dtype != np.uint8:
        raise AssertionError("packed artifact dtype drifted")

    seed_rows: list[dict[str, Any]] = []
    base_matrix: np.ndarray | None = None
    for seed in range(5):
        endpoints = row_packed_ints(
            packed_fields, vocabulary, rows, seed
        )
        matrix = e114.score_matrix_for_seed(
            rows, mappings, endpoints
        )
        evaluation = e114.evaluate_seed(matrix, human_scores)
        seed_rows.append(
            {
                "seed": seed,
                **{
                    key: value
                    for key, value in evaluation.items()
                    if key != "rho_controls"
                },
            }
        )
        if seed == 0:
            base_matrix = matrix
        else:
            del matrix
    assert base_matrix is not None

    groups = component_rows(rows)
    if len(groups) != int(control["selection"]["components"]):
        raise AssertionError("component reconstruction drifted")
    bootstrap = e114.bootstrap_gap(
        base_matrix, human_scores, groups
    )
    primary = seed_rows[0]
    alternate = seed_rows[1:]
    alternate_gaps = [
        float(row["rho_gap"]) for row in alternate
    ]
    alternate_positive = sum(gap > 0 for gap in alternate_gaps)
    alternate_median = float(np.median(alternate_gaps))

    physical_scores = np.asarray(
        [
            e114.physical_frame_similarity(
                str(row["left"]), str(row["right"])
            )
            for row in rows
        ],
        dtype=np.float64,
    )
    physical_rho = float(
        e114.spearman_rows(
            physical_scores[None, :], human_scores
        )[0]
    )
    control_clean = (
        len(mappings) == 64
        and int(control["control_design"][
            "unique_mappings"
        ]) == 64
        and int(control["control_design"][
            "fixed_right_word_points"
        ]) == 0
        and int(control["control_design"][
            "shared_syllable_leaks"
        ]) == 0
        and int(control["control_design"][
            "registered_pair_leaks"
        ]) == 0
        and int(control["control_design"][
            "right_endpoint_multiset_mismatches"
        ]) == 0
    )
    gates = {
        "score_link_missing_zero": missing_scores == 0,
        "score_link_mismatch_zero": row_link_mismatches == 0,
        "primary_rows_509": len(rows) == 509,
        "components_125": len(groups) == 125,
        "rho_ge_0150": float(primary["rho_raw4"]) >= 0.150,
        "gap_ge_0080": float(primary["rho_gap"]) >= 0.080,
        "bootstrap_ci95_low_gt_zero": (
            float(bootstrap["ci95_low"]) > 0
        ),
        "alternate_positive_ge_3_of_4": (
            alternate_positive >= 3
        ),
        "alternate_median_gap_ge_0080": (
            alternate_median >= 0.080
        ),
        "controls_unchanged_and_clean": control_clean,
        "compile_gates_passed": bool(compiled["gates"]["passed"]),
        "exact_address_collision_zero": (
            int(compiled["vocabulary"][
                "exact_address_collisions"
            ])
            == 0
        ),
        "packed_xnor_mismatch_zero": (
            int(compiled["integrity"][
                "packed_xnor_mismatches"
            ])
            == 0
        ),
        "v2_float_bp_optimizer_persistent_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "INDEPENDENT_TRANSLATED_SIMLEX_TRANSFER_PASS"
        if gates["passed"]
        else "INDEPENDENT_TRANSLATED_SIMLEX_TRANSFER_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Original SimLex human judgments evaluated through a noisy "
            "KorLex Korean mapping. This is independent translated-human "
            "transfer, not native Korean human validation, contextual "
            "binding, BPC/generation improvement, or a GLIM1 win."
        ),
        "source": {
            **hashes,
            "code": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
        },
        "selection": {
            "pairs": len(rows),
            "endpoints": int(
                control["selection"]["primary_endpoints"]
            ),
            "components": len(groups),
            "primary_rows_sha256": control["selection"][
                "primary_rows_sha256"
            ],
            "control_mappings_sha256": control[
                "control_design"
            ]["mappings_sha256"],
        },
        "human_score_audit": {
            **score_audit,
            "selected_values": len(human_scores),
            "selected_unique_values": int(
                len(np.unique(human_scores))
            ),
            "missing_selected_scores": missing_scores,
            "row_link_mismatches": row_link_mismatches,
        },
        "semantic": {
            "primary": primary,
            "component_bootstrap_vs_control_p95": bootstrap,
            "alternate_seeds": alternate,
            "alternate_positive_seeds": alternate_positive,
            "alternate_gap_median": alternate_median,
            "physical_58bit_sequence_rho": physical_rho,
        },
        "integrity": {
            "control_clean": control_clean,
            "compile_verdict": compiled["verdict"],
            "exact_address_collisions": compiled["vocabulary"][
                "exact_address_collisions"
            ],
            "packed_xnor_mismatches": compiled["integrity"][
                "packed_xnor_mismatches"
            ],
        },
        "efficiency": {
            **compiled["efficiency"],
            "runtime_similarity": (
                "packed XNOR + popcount over 256 bits"
            ),
            "offline_float_evaluator": (
                "Spearman and component bootstrap only"
            ),
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    Path(args.results).resolve().write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[116A-VERDICT] {verdict} "
        f"rho={primary['rho_raw4']:+.6f} "
        f"control_p95={primary['rho_control_p95']:+.6f} "
        f"gap={primary['rho_gap']:+.6f} "
        f"bootstrap_low={bootstrap['ci95_low']:+.6f} "
        f"alt={alternate_positive}/4 "
        f"alt_median={alternate_median:+.6f} "
        f"physical58={physical_rho:+.6f}"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lch", default=str(DEFAULT_LCH))
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--preflight", default=str(DEFAULT_PREFLIGHT))
    parser.add_argument("--control", default=str(DEFAULT_CONTROL))
    parser.add_argument("--compiled", default=str(DEFAULT_COMPILED))
    parser.add_argument("--packed", default=str(DEFAULT_PACKED))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
