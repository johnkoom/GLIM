from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
AUDIT_PATH = ROOT / "glim3_117f_base_rate_blind_audit.tsv"
LABEL_PATH = ROOT / "glim3_117f_blind_manual_codes.tsv"
DIAGNOSTIC_PATH = ROOT / "glim3_117f_natural_event_base_rate_diagnostic.json"
RESULT_PATH = ROOT / "glim3_117f_blind_audit_results.json"
UNBLINDED_PATH = ROOT / "glim3_117f_blind_audit_unblinded.tsv"

EXPECTED_AUDIT_SHA256 = (
    "91b8d5311ed5cc8ec02d2575a92f240ce2f793fb17991ebbfe886bd778c1463b"
)
EXPECTED_LABEL_SHA256 = (
    "bf780f499d9320f93316c24531d98a0e0bb90e897089ec4950095564b150817c"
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


def load_rows() -> tuple[list[dict[str, object]], dict[str, object]]:
    audit_sha = sha256(AUDIT_PATH)
    label_sha = sha256(LABEL_PATH)
    if audit_sha != EXPECTED_AUDIT_SHA256:
        raise RuntimeError(f"audit SHA mismatch: {audit_sha}")
    if label_sha != EXPECTED_LABEL_SHA256:
        raise RuntimeError(f"label SHA mismatch: {label_sha}")

    audit_lines = AUDIT_PATH.read_text(encoding="utf-8").splitlines()
    if len(audit_lines) != 257:
        raise RuntimeError(f"expected 257 audit lines, got {len(audit_lines)}")

    with LABEL_PATH.open("r", encoding="utf-8", newline="") as handle:
        labels = list(csv.DictReader(handle, delimiter="\t"))
    if len(labels) != 256:
        raise RuntimeError(f"expected 256 labels, got {len(labels)}")

    diagnostic = json.loads(DIAGNOSTIC_PATH.read_text(encoding="utf-8"))
    manifest = {
        item["blind_id"]: item for item in diagnostic["blind_audit"]["manifest"]
    }
    if len(manifest) != 256:
        raise RuntimeError(f"expected 256 manifest rows, got {len(manifest)}")

    rows: list[dict[str, object]] = []
    binary_fields = (
        "finite",
        "explicit_subject",
        "explicit_object",
        "same_event",
        "subject_omission_plausible",
        "prior_subject_corefers",
    )
    for index, (line, label) in enumerate(zip(audit_lines[1:], labels), start=1):
        fields = line.split("\t")
        if len(fields) < 6:
            raise RuntimeError(f"audit row {index} has fewer than 6 fields")
        if int(label["row"]) != index:
            raise RuntimeError(f"label sequence mismatch at row {index}")
        blind_id = fields[0]
        if blind_id not in manifest:
            raise RuntimeError(f"blind id missing from manifest: {blind_id}")
        binary = {name: int(label[name]) for name in binary_fields}
        if any(value not in (0, 1) for value in binary.values()):
            raise RuntimeError(f"non-binary label at row {index}")
        rows.append(
            {
                "row": index,
                "blind_id": blind_id,
                "category": manifest[blind_id]["category"],
                "sentence_id": manifest[blind_id]["sentence_id"],
                **binary,
            }
        )
    return rows, diagnostic


def finalize() -> dict[str, object]:
    rows, diagnostic = load_rows()
    sop = [row for row in rows if row["category"] == "SOP"]
    op_no_s = [row for row in rows if row["category"] == "OP_NO_S"]
    if len(sop) != 128 or len(op_no_s) != 128:
        raise RuntimeError(
            f"category balance mismatch: SOP={len(sop)}, OP_NO_S={len(op_no_s)}"
        )

    sop_valid = [
        row
        for row in sop
        if row["finite"] == 1
        and row["explicit_subject"] == 1
        and row["explicit_object"] == 1
        and row["same_event"] == 1
    ]
    op_valid = [
        row
        for row in op_no_s
        if row["finite"] == 1
        and row["explicit_subject"] == 0
        and row["explicit_object"] == 1
        and row["same_event"] == 1
        and row["subject_omission_plausible"] == 1
    ]
    op_carry = [row for row in op_valid if row["prior_subject_corefers"] == 1]
    op_false_no_subject = [
        row for row in op_no_s if row["explicit_subject"] == 1
    ]
    sop_same_scope = [row for row in sop if row["same_event"] == 1]

    corpus = diagnostic["corpus_counts"]["qualified_nominal_ledger"]
    proxy_sop_rate = corpus["rates"]["SOP"]
    proxy_op_rate = corpus["rates"]["OP_NO_S"]

    sop_precision = wilson(len(sop_valid), len(sop))
    op_precision = wilson(len(op_valid), len(op_no_s))
    carry_rate = wilson(len(op_carry), len(op_valid))

    # This is a precision-only correction of the frozen detector's categories.
    # It does not estimate false negatives and therefore is not a recall-corrected
    # population prevalence estimate.
    corrected_sop = proxy_sop_rate * sop_precision["rate"]
    corrected_op = proxy_op_rate * op_precision["rate"]

    stage = diagnostic["stage_attrition"]
    general_explicit_subject_count = (
        corpus["counts"]["SOP"] + corpus["counts"]["SP_NO_O"]
    )
    over_pruning_gates = {
        "117D_has_subject_width8_or_episode": (
            stage["117D"]["roles"]["S"]["width8_cells"] > 0
            or stage["117D"]["roles"]["S"]["episodes"] > 0
        ),
        "117E_subject_episode_is_zero": (
            stage["117E"]["roles"]["S"]["episodes"] == 0
        ),
        "general_explicit_subject_nonzero": general_explicit_subject_count > 0,
    }
    over_pruning_pass = all(over_pruning_gates.values())

    discourse_gates = {
        "corrected_SOP_le_0_25": corrected_sop <= 0.25,
        "corrected_OP_ge_corrected_SOP": corrected_op >= corrected_sop,
        "carry_rate_ge_0_50": carry_rate["rate"] >= 0.50,
        "all_key_wilson_lowers_gt_0_40": all(
            metric["wilson95_low"] > 0.40
            for metric in (sop_precision, op_precision, carry_rate)
        ),
    }
    discourse_pass = all(discourse_gates.values())

    result: dict[str, object] = {
        "code_version": "GLIM3_117F_FINALIZE_BLIND_AUDIT_v1",
        "seal": {
            "audit_sha256": sha256(AUDIT_PATH),
            "manual_labels_sha256": sha256(LABEL_PATH),
            "labels_frozen_before_unblinding": True,
        },
        "sample": {"SOP": len(sop), "OP_NO_S": len(op_no_s)},
        "manual_audit": {
            "SOP_valid_same_event": sop_precision,
            "SOP_same_scope_any": wilson(len(sop_same_scope), len(sop)),
            "OP_NO_S_valid_omission": op_precision,
            "OP_NO_S_prior_subject_carry": carry_rate,
            "OP_NO_S_false_no_subject_due_explicit_subject": wilson(
                len(op_false_no_subject), len(op_no_s)
            ),
        },
        "corpus_proxy_rates": {
            "SOP": proxy_sop_rate,
            "OP_NO_S": proxy_op_rate,
            "OP_NO_S_prior_subject_surface_within_4": diagnostic[
                "corpus_counts"
            ]["OP_no_S_prior_subject_surface_rates"]["within_4"],
        },
        "precision_only_corrected_rates": {
            "SOP": corrected_sop,
            "OP_NO_S": corrected_op,
            "warning": (
                "Detector precision correction only; false negatives were not "
                "audited, so these are not recall-corrected prevalence estimates."
            ),
        },
        "registered_discourse_accumulator_gates": {
            **discourse_gates,
            "pass": discourse_pass,
        },
        "registered_scanner_over_pruning_gates": {
            **over_pruning_gates,
            "pass": over_pruning_pass,
            "117D_subject_width8_cells": stage["117D"]["roles"]["S"][
                "width8_cells"
            ],
            "117D_subject_episodes": stage["117D"]["roles"]["S"]["episodes"],
            "117E_subject_width8_cells": stage["117E"]["roles"]["S"][
                "width8_cells"
            ],
            "117E_subject_episodes": stage["117E"]["roles"]["S"]["episodes"],
            "general_explicit_subject_count": general_explicit_subject_count,
        },
        "verdict": (
            "SCANNER_OVER_PRUNING_CONFIRMED__"
            "DISCOURSE_ACCUMULATOR_NOT_YET_JUSTIFIED"
        ),
        "claim_boundary": (
            "The carry signal is conditional on 30 audited valid omission "
            "events. Natural-discourse coreference, 114D natural read, frozen "
            "101 BPC, binding, and generation remain untested."
        ),
    }

    RESULT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    fieldnames = [
        "row",
        "blind_id",
        "sentence_id",
        "category",
        "finite",
        "explicit_subject",
        "explicit_object",
        "same_event",
        "subject_omission_plausible",
        "prior_subject_corefers",
    ]
    with UNBLINDED_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    finalize()
