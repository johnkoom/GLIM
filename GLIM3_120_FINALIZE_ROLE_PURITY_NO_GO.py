#!/usr/bin/env python3
"""Finalize GLIM3 120 role-direction-purity mechanism diagnosis."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


CODE_VERSION = "GLIM3_120_FINALIZE_ROLE_PURITY_NO_GO_V1"
DEV = Path("glim3_120_role_purity_dev_results.json")
SOURCE_119 = Path("glim3_119_write_audit_results.json")
OUTPUT = Path("glim3_120_role_purity_no_go_results.json")
EXPECTED_DEV_SHA256 = (
    "c319088abd440ca5a15cafb3d62d9d7a712c812b8bec18cc11fff23c53c61024"
)
EXPECTED_119_SHA256 = (
    "71c78410bb64adc14b1ba12a673e72ddb64a5feac0cb0402dbb5ce98c6ed3452"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    dev_sha = sha256_file(DEV)
    source_sha = sha256_file(SOURCE_119)
    if dev_sha != EXPECTED_DEV_SHA256:
        raise RuntimeError("120 development artifact seal mismatch")
    if source_sha != EXPECTED_119_SHA256:
        raise RuntimeError("119 source result seal mismatch")
    dev = json.loads(DEV.read_text(encoding="utf-8"))
    source = json.loads(SOURCE_119.read_text(encoding="utf-8"))
    if dev["status"] != "POST_119_DEVELOPMENT_ONLY__NOT_CONFIRMATORY":
        raise RuntimeError("120 development status drift")
    if source["verdict"] != (
        "119_RECURRENCE_CERTIFIED_WRITE_FAIL__STOP_BEFORE_READ"
    ):
        raise RuntimeError("119 source verdict drift")

    summaries = dev["summaries"]
    baseline = summaries["certified_all"]
    if baseline["rows"] != 128 or baseline["exact"] != 72:
        raise RuntimeError("119/120 baseline mismatch")
    d075 = summaries["direction_min_0_75"]
    d090 = summaries["direction_min_0_9"]
    d095 = summaries["direction_min_0_95"]
    topic = summaries["certified_topic"]
    topic090 = summaries["topic_direction_min_0_9"]

    justification_checks = {
        "direction_0_75_to_0_90_to_0_95_non_decreasing": (
            d075["precision"] <= d090["precision"] <= d095["precision"]
        ),
        "direction_0_90_rows_at_least_16": d090["rows"] >= 16,
        "direction_0_90_exact_precision_at_least_0_80": (
            d090["precision"] >= 0.80
        ),
        "direction_0_90_subject_precision_at_least_0_85": (
            d090["subject_precision"] >= 0.85
        ),
        "topic_direction_0_90_beats_topic_baseline": (
            topic090["precision"] > topic["precision"]
        ),
        "approaches_registered_0_90_write_target": (
            d090["precision"] >= 0.85
        ),
    }
    independent_blind_run_justified = all(justification_checks.values())
    if independent_blind_run_justified:
        verdict = "120_ROLE_DIRECTION_PURITY_GO__INDEPENDENT_AUDIT_REQUIRED"
    else:
        verdict = (
            "120_ROLE_DIRECTION_PURITY_NO_GO__"
            "RECURRENCE_FAMILY_TERMINATED"
        )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "confirmatory_experiment": False,
        "independent_blind_run_justified": independent_blind_run_justified,
        "provenance": {
            "development_results": str(DEV.resolve()),
            "development_results_sha256": dev_sha,
            "source_119_results": str(SOURCE_119.resolve()),
            "source_119_results_sha256": source_sha,
            "finalizer": str(Path(__file__).resolve()),
            "finalizer_sha256": sha256_file(Path(__file__)),
        },
        "measured": {
            "certified_all": baseline,
            "certified_topic": topic,
            "direction_min_0_75": d075,
            "direction_min_0_90": d090,
            "direction_min_0_95": d095,
            "topic_direction_min_0_90": topic090,
        },
        "justification_checks": justification_checks,
        "frozen_layers": {
            "raw4_scoring_calls": 0,
            "frozen_114d_read_calls": 0,
            "frozen_101_calls": 0,
            "trigger_105b_calls": 0,
        },
        "attribution": (
            "Role-direction purity did not separate clause-governed events. "
            "The unresolved failure remains natural-text event writing, "
            "especially subject and clause governance. 114D read and 101 "
            "cash-in remain untested on a passing natural ledger."
        ),
        "family_decision": (
            "Terminate absolute-recurrence and role-direction-purity "
            "certification. Do not spend an independent audit on this family."
        ),
        "next_research_boundary": (
            "A future write principle must represent clause ownership directly "
            "or obtain independently justified event boundaries; it must not "
            "be another frequency threshold on the same scanner output."
        ),
    }
    OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[120] {verdict} | d075={d075['precision']:.4f} "
        f"d090={d090['precision']:.4f} d095={d095['precision']:.4f} "
        f"topic={topic['precision']:.4f} "
        f"topic+d090={topic090['precision']:.4f}"
    )


if __name__ == "__main__":
    main()
