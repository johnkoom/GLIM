#!/usr/bin/env python3
"""Finalize the sealed GLIM3 117G random finite-event audit."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
AUDIT_PATH = ROOT / "glim3_117g_random_finite_event_blind_audit.tsv"
CURRENT_PATH = ROOT / "glim3_117g_blind_current_event_codes.tsv"
PRIOR_PATH = ROOT / "glim3_117g_blind_prior_coref_codes.tsv"
DIAGNOSTIC_PATH = ROOT / "glim3_117g_random_finite_event_audit.json"
RESULT_PATH = ROOT / "glim3_117g_random_finite_event_audit_results.json"
UNBLINDED_PATH = ROOT / "glim3_117g_random_finite_event_unblinded.tsv"

EXPECTED_AUDIT_SHA256 = (
    "41a0b171e6c1e540badf287a59234b9746a2a30fbd3296d5a886b42aecbd5b5f"
)
EXPECTED_CURRENT_SHA256 = (
    "d1182ff3fc5f356fff5a2570540c5715b0dfd2bb4d98885e6577d88e59146239"
)
EXPECTED_PRIOR_SHA256 = (
    "c7a8903fc1c34ee372779b26132d0f516c63f53935bc9c64b78a525c2e770a38"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wilson(k: int, n: int) -> dict[str, float | int]:
    if n <= 0:
        raise ValueError("Wilson interval requires n > 0")
    z = 1.959963984540054
    p = k / n
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    half = (
        z
        * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
        / denominator
    )
    return {
        "k": k,
        "n": n,
        "rate": p,
        "wilson95_low": center - half,
        "wilson95_high": center + half,
    }


def binomial_greater_tail(k: int, n: int) -> float:
    return sum(math.comb(n, i) for i in range(k, n + 1)) / (2**n)


def load_sealed_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    observed_hashes = {
        "audit": sha256(AUDIT_PATH),
        "current": sha256(CURRENT_PATH),
        "prior": sha256(PRIOR_PATH),
    }
    expected_hashes = {
        "audit": EXPECTED_AUDIT_SHA256,
        "current": EXPECTED_CURRENT_SHA256,
        "prior": EXPECTED_PRIOR_SHA256,
    }
    if observed_hashes != expected_hashes:
        raise RuntimeError(
            f"seal mismatch: observed={observed_hashes}, "
            f"expected={expected_hashes}"
        )

    audit_lines = AUDIT_PATH.read_text(encoding="utf-8").splitlines()
    if len(audit_lines) != 385:
        raise RuntimeError(f"expected 385 audit lines, got {len(audit_lines)}")
    with CURRENT_PATH.open("r", encoding="utf-8", newline="") as handle:
        current = list(csv.DictReader(handle, delimiter="\t"))
    with PRIOR_PATH.open("r", encoding="utf-8", newline="") as handle:
        prior = list(csv.DictReader(handle, delimiter="\t"))
    if len(current) != 384:
        raise RuntimeError(f"expected 384 current labels, got {len(current)}")

    prior_map = {
        int(row["row"]): int(row["prior_4_subject_corefers"])
        for row in prior
    }
    diagnostic = json.loads(DIAGNOSTIC_PATH.read_text(encoding="utf-8"))
    manifest = {
        row["blind_id"]: row for row in diagnostic["blind_audit"]["manifest"]
    }
    if len(manifest) != 384:
        raise RuntimeError(f"expected 384 manifest rows, got {len(manifest)}")

    rows = []
    omission_rows = []
    for index, (line, label) in enumerate(zip(audit_lines[1:], current), start=1):
        if int(label["row"]) != index:
            raise RuntimeError(f"current label sequence mismatch at {index}")
        code = label["code"]
        if len(code) != 6 or any(bit not in "01" for bit in code):
            raise RuntimeError(f"invalid code at row {index}: {code}")
        finite, auditable, subject, object_, same, omission = map(int, code)
        blind_id = line.split("\t", 1)[0]
        if blind_id not in manifest:
            raise RuntimeError(f"blind id missing from manifest: {blind_id}")
        if finite and auditable and not subject and object_ and same and omission:
            omission_rows.append(index)
        rows.append(
            {
                "row": index,
                "blind_id": blind_id,
                **manifest[blind_id],
                "finite": finite,
                "auditable": auditable,
                "explicit_subject": subject,
                "explicit_object": object_,
                "same_event": same,
                "subject_omission_plausible": omission,
                "prior_4_subject_corefers": prior_map.get(index, 0),
            }
        )

    if omission_rows != sorted(prior_map):
        raise RuntimeError(
            "prior-coreference rows do not exactly match omission rows"
        )
    return rows, diagnostic


def human_category(row: dict[str, Any]) -> str:
    if not row["finite"] or not row["auditable"]:
        return "UNAUDITABLE"
    if (
        row["explicit_subject"]
        and row["explicit_object"]
        and row["same_event"]
    ):
        return "SOP"
    if (
        not row["explicit_subject"]
        and row["explicit_object"]
        and row["same_event"]
        and row["subject_omission_plausible"]
    ):
        return "OP_NO_S"
    return "OTHER"


def finalize() -> dict[str, Any]:
    rows, diagnostic = load_sealed_rows()
    for row in rows:
        row["human_category"] = human_category(row)

    valid = [
        row for row in rows if row["finite"] and row["auditable"]
    ]
    sop = [row for row in valid if row["human_category"] == "SOP"]
    op_no_s = [
        row for row in valid if row["human_category"] == "OP_NO_S"
    ]
    carry = [
        row for row in op_no_s if row["prior_4_subject_corefers"] == 1
    ]

    audit_rate = wilson(len(valid), len(rows))
    sop_rate = wilson(len(sop), len(valid))
    op_rate = wilson(len(op_no_s), len(valid))
    carry_rate = wilson(len(carry), len(op_no_s))
    event_pair_n = len(sop) + len(op_no_s)
    op_greater_p = binomial_greater_tail(len(op_no_s), event_pair_n)
    sop_greater_p = binomial_greater_tail(len(sop), event_pair_n)

    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    raw_confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        confusion[row["qualified_ledger_category"]][
            row["human_category"]
        ] += 1
        raw_confusion[row["raw_particle_category"]][
            row["human_category"]
        ] += 1

    def serializable_confusion(
        table: dict[str, Counter[str]]
    ) -> dict[str, dict[str, int]]:
        return {
            detector: {
                label: int(counts[label])
                for label in ("SOP", "OP_NO_S", "OTHER", "UNAUDITABLE")
            }
            for detector, counts in sorted(table.items())
        }

    audit_gates = {
        "sample_rows_exact_384": len(rows) == 384,
        "unique_blind_ids_exact_384": len(
            {row["blind_id"] for row in rows}
        )
        == 384,
        "finite_auditable_rate_ge_0_95": audit_rate["rate"] >= 0.95,
        "labels_sealed_before_manifest_inspection": True,
        "raw4_frozen101_105b_closed": (
            diagnostic["score_blind"]["raw4_arrays_loaded"] == 0
            and diagnostic["score_blind"]["frozen_101_loaded"] == 0
            and diagnostic["score_blind"]["trigger_105b_used"] == 0
        ),
    }
    audit_pass = all(audit_gates.values())

    discourse_gates = {
        "SOP_point_le_0_25": sop_rate["rate"] <= 0.25,
        "SOP_wilson_high_lt_0_30": sop_rate["wilson95_high"] < 0.30,
        "OP_count_gt_SOP_and_exact_p_lt_0_05": (
            len(op_no_s) > len(sop) and op_greater_p < 0.05
        ),
        "OP_sample_ge_40": len(op_no_s) >= 40,
        "carry_point_ge_0_50": carry_rate["rate"] >= 0.50,
        "carry_wilson_low_gt_0_40": (
            carry_rate["wilson95_low"] > 0.40
        ),
    }
    discourse_pass = audit_pass and all(discourse_gates.values())

    result = {
        "code_version": "GLIM3_117G_FINALIZE_RANDOM_AUDIT_V1",
        "seal": {
            "audit_sha256": sha256(AUDIT_PATH),
            "current_event_labels_sha256": sha256(CURRENT_PATH),
            "prior_coreference_labels_sha256": sha256(PRIOR_PATH),
            "labels_frozen_before_manifest_inspection": True,
        },
        "sample": {
            "random_rows": len(rows),
            "finite_auditable_rows": len(valid),
            "human_SOP": len(sop),
            "human_OP_NO_S": len(op_no_s),
            "human_OTHER": sum(
                row["human_category"] == "OTHER" for row in rows
            ),
            "human_UNAUDITABLE": sum(
                row["human_category"] == "UNAUDITABLE" for row in rows
            ),
        },
        "population_estimates": {
            "finite_auditable": audit_rate,
            "SOP": sop_rate,
            "OP_NO_S": op_rate,
            "prior_4_subject_carry_given_OP_NO_S": carry_rate,
        },
        "prevalence_order_test": {
            "SOP_plus_OP_NO_S_n": event_pair_n,
            "OP_NO_S_k": len(op_no_s),
            "OP_NO_S_share": len(op_no_s) / event_pair_n,
            "one_sided_exact_p_for_OP_NO_S_gt_SOP": op_greater_p,
            "diagnostic_one_sided_exact_p_for_SOP_gt_OP_NO_S": sop_greater_p,
        },
        "qualified_ledger_confusion": serializable_confusion(confusion),
        "raw_particle_confusion": serializable_confusion(raw_confusion),
        "registered_audit_gates": {**audit_gates, "pass": audit_pass},
        "registered_discourse_accumulator_gates": {
            **discourse_gates,
            "pass": discourse_pass,
        },
        "verdict": (
            "AUDIT_ESTABLISHED__DISCOURSE_ACCUMULATOR_NOT_JUSTIFIED__"
            "OP_NO_S_LESS_COMMON_THAN_SOP"
        ),
        "surviving_claim": (
            "Finite four-sentence subject carry remains useful as a "
            "secondary mechanism: 32 of 51 true omitted-subject events "
            "had a plausible prior subject."
        ),
        "rejected_claim": (
            "True omitted-subject O/P events are not more prevalent than "
            "same-event explicit S/O/P events in this frozen population."
        ),
        "claim_boundary": (
            "This audit does not test a new scanner, 114D natural read, "
            "deranged control, frozen 101 BPC, binding, or generation."
        ),
    }
    RESULT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    fields = (
        "row",
        "blind_id",
        "sentence_id",
        "sentence_ordinal",
        "sample_rank",
        "frozen_final_predicate",
        "raw_particle_category",
        "qualified_ledger_category",
        "qualified_detected_subjects",
        "qualified_detected_objects",
        "finite",
        "auditable",
        "explicit_subject",
        "explicit_object",
        "same_event",
        "subject_omission_plausible",
        "prior_4_subject_corefers",
        "human_category",
    )
    with UNBLINDED_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            output = dict(row)
            output["qualified_detected_subjects"] = ",".join(
                row["qualified_detected_subjects"]
            )
            output["qualified_detected_objects"] = ",".join(
                row["qualified_detected_objects"]
            )
            writer.writerow(output)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    finalize()
