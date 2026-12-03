#!/usr/bin/env python3
"""Finalize the sealed blind write audit for GLIM3 119."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


CODE_VERSION = "GLIM3_119_FINALIZE_WRITE_AUDIT_V1"
EXPECTED_MANUAL_SHA256 = (
    "ea65165d4567188b07708c0de7248105391e83214db72f93299bce2614cdafed"
)

DEFAULT_PREFLIGHT = Path("glim3_119_recurrence_certified_preflight.json")
DEFAULT_MANUAL = Path("glim3_119_blind_manual_codes.tsv")
DEFAULT_RESULTS = Path("glim3_119_write_audit_results.json")
DEFAULT_UNBLINDED = Path("glim3_119_write_audit_unblinded.tsv")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_div(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [max(0.0, center - half), min(1.0, center + half)]


def fisher_greater(a: int, b: int, c: int, d: int) -> float:
    """One-sided Fisher exact p for first-row success rate > second-row."""
    first_total = a + b
    second_total = c + d
    successes = a + c
    population = first_total + second_total
    lower = max(0, successes - second_total)
    upper = min(first_total, successes)
    denominator = math.comb(population, first_total)

    def probability(x: int) -> float:
        return (
            math.comb(successes, x)
            * math.comb(population - successes, first_total - x)
            / denominator
        )

    return sum(probability(x) for x in range(max(a, lower), upper + 1))


def load_manual(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required = {
        "blind_id",
        "same_event_0_or_1",
        "actual_subject_0_or_1",
        "actual_object_0_or_1",
        "governing_finite_predicate_0_or_1",
        "address_inverse_0_or_1",
        "notes",
    }
    if not rows or set(rows[0]) != required:
        raise RuntimeError("manual audit schema drift")
    binary = required - {"blind_id", "notes"}
    by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        blind_id = row["blind_id"]
        if blind_id in by_id:
            raise RuntimeError(f"duplicate blind id: {blind_id}")
        if any(row[field] not in {"0", "1"} for field in binary):
            raise RuntimeError(f"invalid manual bit: {blind_id}")
        conjunction = (
            int(row["actual_subject_0_or_1"])
            * int(row["actual_object_0_or_1"])
            * int(row["governing_finite_predicate_0_or_1"])
        )
        if int(row["same_event_0_or_1"]) != conjunction:
            raise RuntimeError(f"same-event/component mismatch: {blind_id}")
        by_id[blind_id] = row
    return by_id


def score_arm(
    rows: list[dict[str, Any]],
    manual: dict[str, dict[str, str]],
) -> dict[str, Any]:
    n = len(rows)
    exact = sum(
        int(manual[str(row["blind_id"])]["same_event_0_or_1"])
        for row in rows
    )
    roles = {
        "subject": sum(
            int(manual[str(row["blind_id"])]["actual_subject_0_or_1"])
            for row in rows
        ),
        "object": sum(
            int(manual[str(row["blind_id"])]["actual_object_0_or_1"])
            for row in rows
        ),
        "predicate": sum(
            int(
                manual[str(row["blind_id"])][
                    "governing_finite_predicate_0_or_1"
                ]
            )
            for row in rows
        ),
    }
    inverse = sum(
        int(manual[str(row["blind_id"])]["address_inverse_0_or_1"])
        for row in rows
    )
    return {
        "rows": n,
        "auditable_rows": n,
        "auditable_ratio": 1.0 if n else 0.0,
        "exact_rows": exact,
        "exact_precision": safe_div(exact, n),
        "exact_precision_wilson_95": wilson(exact, n),
        "role_correct": roles,
        "role_precision": {
            role: safe_div(count, n) for role, count in roles.items()
        },
        "address_inverse_rows": inverse,
        "address_inverse_precision": safe_div(inverse, n),
    }


def write_unblinded(
    path: Path,
    manifest: list[dict[str, Any]],
    manual: dict[str, dict[str, str]],
) -> None:
    fields = (
        "blind_id",
        "arm",
        "sentence",
        "subject",
        "object",
        "predicate",
        "same_event",
        "actual_subject",
        "actual_object",
        "governing_predicate",
        "address_inverse",
        "subject_edge",
        "object_edge",
        "predicate_total",
        "predicate_distinct_subjects",
        "predicate_distinct_objects",
        "notes",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for row in sorted(manifest, key=lambda item: str(item["blind_id"])):
            event = row["event"]
            support = row["support"]
            gold = manual[str(row["blind_id"])]
            writer.writerow(
                {
                    "blind_id": row["blind_id"],
                    "arm": row["arm"],
                    "sentence": event["sentence"],
                    "subject": event["subject_surface"],
                    "object": event["object_surface"],
                    "predicate": event["predicate"],
                    "same_event": gold["same_event_0_or_1"],
                    "actual_subject": gold["actual_subject_0_or_1"],
                    "actual_object": gold["actual_object_0_or_1"],
                    "governing_predicate": gold[
                        "governing_finite_predicate_0_or_1"
                    ],
                    "address_inverse": gold["address_inverse_0_or_1"],
                    "subject_edge": support["subject_edge"],
                    "object_edge": support["object_edge"],
                    "predicate_total": support["predicate_total"],
                    "predicate_distinct_subjects": support[
                        "predicate_distinct_subjects"
                    ],
                    "predicate_distinct_objects": support[
                        "predicate_distinct_objects"
                    ],
                    "notes": gold["notes"],
                }
            )


def run(args: argparse.Namespace) -> dict[str, Any]:
    preflight_path = Path(args.preflight).resolve()
    manual_path = Path(args.manual).resolve()
    results_path = Path(args.results).resolve()
    unblinded_path = Path(args.unblinded).resolve()
    code_path = Path(__file__).resolve()
    for path in (preflight_path, manual_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    manual_sha = sha256_file(manual_path)
    if manual_sha != EXPECTED_MANUAL_SHA256:
        raise RuntimeError(
            f"manual seal mismatch: {manual_sha} != {EXPECTED_MANUAL_SHA256}"
        )
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight.get("status") != "BLIND_WRITE_AUDIT_PENDING":
        raise RuntimeError("preflight is not the sealed pending artifact")
    manifest = preflight["blind_audit"]["hidden_manifest"]
    manual = load_manual(manual_path)
    manifest_ids = {str(row["blind_id"]) for row in manifest}
    if len(manifest) != 256 or len(manifest_ids) != 256:
        raise RuntimeError("manifest size or uniqueness drift")
    if manifest_ids != set(manual):
        raise RuntimeError("manual/manifest blind id mismatch")

    by_arm = {
        arm: [row for row in manifest if row["arm"] == arm]
        for arm in ("CERTIFIED", "UNCERTIFIED_MATCHED")
    }
    arms = {
        "certified": score_arm(by_arm["CERTIFIED"], manual),
        "uncertified_matched": score_arm(
            by_arm["UNCERTIFIED_MATCHED"], manual
        ),
    }
    certified = arms["certified"]
    uncertified = arms["uncertified_matched"]
    precision_gap = (
        certified["exact_precision"] - uncertified["exact_precision"]
    )
    fisher_p = fisher_greater(
        certified["exact_rows"],
        certified["rows"] - certified["exact_rows"],
        uncertified["exact_rows"],
        uncertified["rows"] - uncertified["exact_rows"],
    )

    deranged = preflight["blind_audit"]["deranged_certified"]
    certified_by_event = {
        row["event"]["event_id"]: row["event"]
        for row in by_arm["CERTIFIED"]
    }
    if set(deranged) != set(certified_by_event):
        raise RuntimeError("deranged/certified event mismatch")
    deranged_impossible = 0
    for event_id, event in deranged.items():
        sentence = certified_by_event[event_id]["sentence"]
        subject_occurs = event["subject_entity"] in sentence
        object_occurs = event["object_entity"] in sentence
        deranged_impossible += int(not (subject_occurs and object_occurs))
    if deranged_impossible != len(deranged):
        raise RuntimeError(
            "deranged exact is not mechanically decidable for every row"
        )
    deranged_precision = 0.0
    deranged_gap = certified["exact_precision"] - deranged_precision

    structural = preflight["structural_gates"]
    verification = preflight["verification"]
    heldout = preflight["heldout"]
    capacity = preflight["read_capacity"]
    gates = {
        "arms_128_each_and_unique_256": (
            len(by_arm["CERTIFIED"]) == 128
            and len(by_arm["UNCERTIFIED_MATCHED"]) == 128
            and len(manifest_ids) == 256
        ),
        "auditable_ratio_each_at_least_0_95": (
            certified["auditable_ratio"] >= 0.95
            and uncertified["auditable_ratio"] >= 0.95
        ),
        "certified_precision_at_least_0_90": (
            certified["exact_precision"] >= 0.90
        ),
        "certified_wilson_low_above_0_85": (
            certified["exact_precision_wilson_95"][0] > 0.85
        ),
        "certified_role_precisions_each_at_least_0_90": all(
            value >= 0.90
            for value in certified["role_precision"].values()
        ),
        "certified_minus_uncertified_at_least_0_15": precision_gap >= 0.15,
        "fisher_one_sided_p_below_0_05": fisher_p < 0.05,
        "certified_minus_deranged_at_least_0_50": deranged_gap >= 0.50,
        "heldout_certified_at_least_512": heldout["certified"] >= 512,
        "training_and_support_exact": (
            structural[
                "training_exact_triple_zero_for_all_certified"
            ]
            and structural[
                "two_edges_and_predicate_support_for_all_certified"
            ]
        ),
        "read_capacity_roles_and_components": (
            structural["episodes_each_role_at_least_16"]
            and structural["component_union_at_least_8"]
            and capacity["component_count"] >= 8
        ),
        "address_and_forward_backward_exact": (
            certified["address_inverse_precision"] == 1.0
            and uncertified["address_inverse_precision"] == 1.0
            and verification["forward_backward_exact"]
        ),
        "raw4_101_105b_closed": (
            verification["raw4_scoring_calls"] == 0
            and verification["frozen_101_calls"] == 0
            and verification["trigger_105b_calls"] == 0
        ),
    }
    write_pass = all(gates.values())
    verdict = (
        "119_RECURRENCE_CERTIFIED_WRITE_PASS__READ_LAYER_MAY_OPEN"
        if write_pass
        else "119_RECURRENCE_CERTIFIED_WRITE_FAIL__STOP_BEFORE_READ"
    )

    topic_rows = [
        row for row in by_arm["CERTIFIED"] if row["event"]["topic_subject"]
    ]
    nominative_rows = [
        row for row in by_arm["CERTIFIED"] if not row["event"]["topic_subject"]
    ]
    diagnosis = {
        "certified_topic_subject": score_arm(topic_rows, manual),
        "certified_nominative_subject": score_arm(nominative_rows, manual),
        "registered_support_counts_failed_to_separate_arms": (
            precision_gap < 0.15
        ),
        "primary_measured_break": "subject_and_clause_governance",
    }

    write_unblinded(unblinded_path, manifest, manual)
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "write_layer_pass": write_pass,
        "provenance": {
            "preflight": str(preflight_path),
            "preflight_sha256": sha256_file(preflight_path),
            "manual": str(manual_path),
            "manual_sha256": manual_sha,
            "manual_expected_sha256": EXPECTED_MANUAL_SHA256,
            "finalizer": str(code_path),
            "finalizer_sha256": sha256_file(code_path),
            "unblinded": str(unblinded_path),
        },
        "arms": arms,
        "contrasts": {
            "certified_minus_uncertified_exact_precision": precision_gap,
            "fisher_exact_one_sided_greater_p": fisher_p,
            "deranged_exact_rows": 0,
            "deranged_exact_precision": deranged_precision,
            "deranged_rows_mechanically_impossible": deranged_impossible,
            "certified_minus_deranged_exact_precision": deranged_gap,
        },
        "registered_gates": gates,
        "post_unblind_diagnosis": diagnosis,
        "failure_attribution": (
            None
            if write_pass
            else (
                "Absolute recurrence support did not certify natural event "
                "identity. The measured break is subject extraction and clause "
                "governance; frozen 114D read and frozen 101 cash-in stayed "
                "closed and are not implicated."
            )
        ),
        "same_principle_fail_count": 0 if write_pass else 1,
        "next_action": (
            "Open frozen 114D natural-ledger read layer."
            if write_pass
            else (
                "Allow at most one independently audited recurrence-family "
                "revision. A second failure terminates recurrence certification."
            )
        ),
    }
    results_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[119-WRITE] {verdict} | certified="
        f"{certified['exact_rows']}/{certified['rows']}="
        f"{certified['exact_precision']:.4f} uncertified="
        f"{uncertified['exact_rows']}/{uncertified['rows']}="
        f"{uncertified['exact_precision']:.4f} gap={precision_gap:+.4f} "
        f"fisher_p={fisher_p:.6f}"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--manual", type=Path, default=DEFAULT_MANUAL)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--unblinded", type=Path, default=DEFAULT_UNBLINDED)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
