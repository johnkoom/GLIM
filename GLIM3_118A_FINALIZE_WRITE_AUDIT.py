#!/usr/bin/env python3
"""Finalize the sealed blind write audit for GLIM3 118A."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any


CODE_VERSION = "GLIM3_118A_FINALIZE_WRITE_AUDIT_V1"
EXPECTED_GOLD_SHA256 = (
    "33d747aa432847ee53d52e057a9b5971b7641d825303f7ea242ccf3cb00ba241"
)

DEFAULT_PREFLIGHT = Path("glim3_118a_predicate_first_ledger_preflight.json")
DEFAULT_GOLD = Path("glim3_118a_blind_gold_codes.tsv")
DEFAULT_RESULTS = Path("glim3_118a_write_audit_results.json")
DEFAULT_UNBLINDED = Path("glim3_118a_write_audit_unblinded.tsv")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = (
        z
        * math.sqrt(
            p * (1.0 - p) / total + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [max(0.0, center - half), min(1.0, center + half)]


def safe_div(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def f1_score(precision: float, recall: float) -> float:
    return (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )


def load_gold(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    required = {
        "blind_id",
        "auditable_0_or_1",
        "gold_complete_event_0_or_1",
        "gold_subject_surface",
        "gold_object_surface",
        "gold_predicate_surface",
        "notes",
    }
    if not rows or set(rows[0]) != required:
        raise RuntimeError("gold schema drift")
    by_id = {}
    for row in rows:
        blind_id = row["blind_id"]
        if blind_id in by_id:
            raise RuntimeError(f"duplicate blind id: {blind_id}")
        if row["auditable_0_or_1"] not in {"0", "1"}:
            raise RuntimeError(f"invalid auditable code: {blind_id}")
        if row["gold_complete_event_0_or_1"] not in {"0", "1"}:
            raise RuntimeError(f"invalid complete code: {blind_id}")
        complete = row["gold_complete_event_0_or_1"] == "1"
        role_values = (
            row["gold_subject_surface"],
            row["gold_object_surface"],
            row["gold_predicate_surface"],
        )
        if complete != all(role_values):
            raise RuntimeError(f"incomplete gold role fields: {blind_id}")
        by_id[blind_id] = row
    return by_id


def exact_match(prediction: dict[str, Any] | None, gold: dict[str, str]) -> bool:
    if prediction is None or gold["gold_complete_event_0_or_1"] != "1":
        return False
    return (
        str(prediction["subject_surface"]) == gold["gold_subject_surface"]
        and str(prediction["object_surface"]) == gold["gold_object_surface"]
        and str(prediction["predicate"]) == gold["gold_predicate_surface"]
    )


def score_arm(
    manifest: list[dict[str, Any]],
    gold: dict[str, dict[str, str]],
    field: str,
) -> dict[str, Any]:
    auditable_rows = [
        row for row in manifest
        if gold[str(row["blind_id"])]["auditable_0_or_1"] == "1"
    ]
    positives = [
        row for row in auditable_rows
        if gold[str(row["blind_id"])]["gold_complete_event_0_or_1"] == "1"
    ]
    predicted = [row for row in auditable_rows if row[field] is not None]
    exact = [
        row for row in predicted
        if exact_match(row[field], gold[str(row["blind_id"])])
    ]
    precision = safe_div(len(exact), len(predicted))
    recall = safe_div(len(exact), len(positives))

    role_correct = {"subject": 0, "object": 0, "predicate": 0}
    for row in predicted:
        prediction = row[field]
        target = gold[str(row["blind_id"])]
        if target["gold_complete_event_0_or_1"] != "1":
            continue
        role_correct["subject"] += int(
            str(prediction["subject_surface"]) == target["gold_subject_surface"]
        )
        role_correct["object"] += int(
            str(prediction["object_surface"]) == target["gold_object_surface"]
        )
        role_correct["predicate"] += int(
            str(prediction["predicate"]) == target["gold_predicate_surface"]
        )
    role_precision = {
        role: safe_div(value, len(predicted))
        for role, value in role_correct.items()
    }
    return {
        "auditable_rows": len(auditable_rows),
        "gold_positive_rows": len(positives),
        "predicted_rows": len(predicted),
        "exact_rows": len(exact),
        "precision": precision,
        "precision_wilson_95": wilson(len(exact), len(predicted)),
        "recall": recall,
        "recall_wilson_95": wilson(len(exact), len(positives)),
        "f1": f1_score(precision, recall),
        "role_correct": role_correct,
        "role_precision": role_precision,
    }


def write_unblinded(
    path: Path,
    manifest: list[dict[str, Any]],
    gold: dict[str, dict[str, str]],
) -> None:
    columns = (
        "blind_id",
        "sentence_id",
        "sentence",
        "auditable",
        "gold_complete",
        "gold_subject",
        "gold_object",
        "gold_predicate",
        "new_subject",
        "new_object",
        "new_predicate",
        "new_exact",
        "old_subject",
        "old_object",
        "old_predicate",
        "old_exact",
        "control_subject",
        "control_object",
        "control_predicate",
        "control_exact",
        "notes",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for row in sorted(manifest, key=lambda item: str(item["blind_id"])):
            target = gold[str(row["blind_id"])]
            new = row["new_target"]
            old = row["frozen_117e_target"]
            control = row["deranged_target"]

            def value(prediction: dict[str, Any] | None, key: str) -> str:
                return "" if prediction is None else str(prediction[key])

            writer.writerow(
                {
                    "blind_id": row["blind_id"],
                    "sentence_id": row["sentence_id"],
                    "sentence": row["sentence"],
                    "auditable": target["auditable_0_or_1"],
                    "gold_complete": target["gold_complete_event_0_or_1"],
                    "gold_subject": target["gold_subject_surface"],
                    "gold_object": target["gold_object_surface"],
                    "gold_predicate": target["gold_predicate_surface"],
                    "new_subject": value(new, "subject_surface"),
                    "new_object": value(new, "object_surface"),
                    "new_predicate": value(new, "predicate"),
                    "new_exact": int(exact_match(new, target)),
                    "old_subject": value(old, "subject_surface"),
                    "old_object": value(old, "object_surface"),
                    "old_predicate": value(old, "predicate"),
                    "old_exact": int(exact_match(old, target)),
                    "control_subject": value(control, "subject_surface"),
                    "control_object": value(control, "object_surface"),
                    "control_predicate": value(control, "predicate"),
                    "control_exact": int(exact_match(control, target)),
                    "notes": target["notes"],
                }
            )


def run(args: argparse.Namespace) -> dict[str, Any]:
    preflight_path = Path(args.preflight).resolve()
    gold_path = Path(args.gold).resolve()
    results_path = Path(args.results).resolve()
    unblinded_path = Path(args.unblinded).resolve()
    code_path = Path(__file__).resolve()

    for path in (preflight_path, gold_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    gold_sha = sha256_file(gold_path)
    if gold_sha != EXPECTED_GOLD_SHA256:
        raise RuntimeError(
            f"gold seal mismatch: {gold_sha} != {EXPECTED_GOLD_SHA256}"
        )

    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight.get("status") != "BLIND_WRITE_AUDIT_PENDING":
        raise RuntimeError("preflight is not the sealed pending artifact")
    manifest = preflight["blind_audit"]["hidden_manifest"]
    gold = load_gold(gold_path)
    manifest_ids = {str(row["blind_id"]) for row in manifest}
    if len(manifest) != 384 or len(manifest_ids) != 384:
        raise RuntimeError("manifest size or uniqueness drift")
    if manifest_ids != set(gold):
        raise RuntimeError("gold/manifest blind id mismatch")

    auditable = sum(
        row["auditable_0_or_1"] == "1" for row in gold.values()
    )
    positives = sum(
        row["auditable_0_or_1"] == "1"
        and row["gold_complete_event_0_or_1"] == "1"
        for row in gold.values()
    )
    arms = {
        "predicate_first": score_arm(manifest, gold, "new_target"),
        "frozen_117e": score_arm(manifest, gold, "frozen_117e_target"),
        "deranged": score_arm(manifest, gold, "deranged_target"),
    }
    new = arms["predicate_first"]
    old = arms["frozen_117e"]
    control = arms["deranged"]
    f1_gain_old = new["f1"] - old["f1"]
    f1_gain_control = new["f1"] - control["f1"]

    structural = preflight["structural_preflight"]
    gates = {
        "sample_384_unique_and_117g_overlap_zero": (
            len(manifest) == 384
            and len(manifest_ids) == 384
            and preflight["population"]["excluded_117g_occurrences"] == 384
        ),
        "auditable_ratio_at_least_0_95": auditable / 384 >= 0.95,
        "gold_complete_events_at_least_50": positives >= 50,
        "new_predictions_at_least_50": new["predicted_rows"] >= 50,
        "precision_point_at_least_0_90": new["precision"] >= 0.90,
        "precision_wilson_low_above_0_85": (
            new["precision_wilson_95"][0] > 0.85
        ),
        "role_precisions_each_at_least_0_90": all(
            value >= 0.90 for value in new["role_precision"].values()
        ),
        "recall_point_at_least_0_55": new["recall"] >= 0.55,
        "recall_wilson_low_above_0_45": (
            new["recall_wilson_95"][0] > 0.45
        ),
        "f1_gain_over_frozen_117e_at_least_0_20": f1_gain_old >= 0.20,
        "f1_gain_over_deranged_at_least_0_30": f1_gain_control >= 0.30,
        "exact_address_collision_and_inverse_zero": (
            structural["exact_address_collisions"] == 0
            and structural["inverse_mismatches"] == 0
        ),
        "raw4_101_105b_closed": (
            preflight["verification"]["raw4_scoring_calls"] == 0
            and preflight["verification"]["frozen_101_calls"] == 0
            and preflight["verification"]["trigger_105b_calls"] == 0
        ),
    }
    write_layer_pass = all(gates.values())
    verdict = (
        "PREDICATE_FIRST_WRITE_PASS__READ_LAYER_MAY_OPEN"
        if write_layer_pass
        else "118A_PREDICATE_FIRST_WRITE_FAIL__STOP_BEFORE_READ"
    )

    write_unblinded(unblinded_path, manifest, gold)
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "write_layer_pass": write_layer_pass,
        "provenance": {
            "preflight": str(preflight_path),
            "preflight_sha256": sha256_file(preflight_path),
            "gold": str(gold_path),
            "gold_sha256": gold_sha,
            "gold_expected_sha256": EXPECTED_GOLD_SHA256,
            "finalizer": str(code_path),
            "finalizer_sha256": sha256_file(code_path),
            "unblinded": str(unblinded_path),
        },
        "audit": {
            "rows": len(manifest),
            "auditable": auditable,
            "auditable_ratio": auditable / len(manifest),
            "gold_complete_events": positives,
        },
        "arms": arms,
        "contrasts": {
            "predicate_first_f1_minus_frozen_117e": f1_gain_old,
            "predicate_first_f1_minus_deranged": f1_gain_control,
        },
        "registered_gates": gates,
        "failure_attribution": (
            None
            if write_layer_pass
            else (
                "Predicate-first event addressing and role dominance failed "
                "the blind write gate. Frozen 114D read and frozen 101 cash-in "
                "were not opened and are not implicated."
            )
        ),
        "same_principle_fail_count": 0 if write_layer_pass else 1,
        "next_action": (
            "Open frozen 114D natural-ledger read layer."
            if write_layer_pass
            else (
                "Diagnose the sealed false positives and false negatives; "
                "one materially distinct predicate-first revision is allowed. "
                "A second failure ends this principle."
            )
        ),
    }
    results_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[118A-WRITE] {verdict} | auditable={auditable}/384 "
        f"gold={positives} predicted={new['predicted_rows']} "
        f"exact={new['exact_rows']} precision={new['precision']:.4f} "
        f"recall={new['recall']:.4f} f1={new['f1']:.4f} "
        f"old_f1={old['f1']:.4f} control_f1={control['f1']:.4f}"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--unblinded", type=Path, default=DEFAULT_UNBLINDED)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
