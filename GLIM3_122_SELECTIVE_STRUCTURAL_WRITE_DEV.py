"""GLIM3 122: selective structural-write decision-rule diagnostic (development).

Transplants the 60G "abstain unless certain" rule into the 찾기층 write layer:
WRITE an event only when the frozen 117C particle ledger structurally detects a
subject (`qualified_detected_subjects` non-empty); ABSTAIN otherwise. Measures
whether the written subset has higher same-event subject-binding precision than
writing every auditable sentence.

Development diagnostic — reuses the already-unsealed 117G human labels
(like GLIM3_120 did). Not a confirmatory experiment: consumes no fresh sample,
claims no PASS/promotion. Result: NO-GO (selective write does not raise
same-event precision; reconfirms the 120 subject-binding wall).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

UNBLINDED = Path("glim3_117g_random_finite_event_unblinded.tsv")
DEFAULT_RESULTS = Path("glim3_122_selective_structural_write_dev_results.json")


def label(row: dict[str, str], key: str) -> int | None:
    value = (row.get(key) or "").strip()
    return int(value) if value in ("0", "1") else None


def detected_subjects(row: dict[str, str]) -> list[str]:
    raw = (row.get("qualified_detected_subjects") or "").strip()
    if not raw or raw in ("[]", "-"):
        return []
    try:
        return list(json.loads(raw))
    except json.JSONDecodeError:
        body = raw.strip("[]").replace("'", "")
        return [token.strip() for token in body.split(",") if token.strip()]


def precision(subset: list[dict[str, str]], needs: list[str]) -> dict[str, Any]:
    if not subset:
        return {"hits": 0, "n": 0, "precision": None}
    hits = sum(
        1 for row in subset if all(label(row, key) == 1 for key in needs)
    )
    return {"hits": hits, "n": len(subset), "precision": hits / len(subset)}


def run() -> dict[str, Any]:
    with UNBLINDED.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))

    auditable = [
        row for row in rows
        if label(row, "finite") == 1 and label(row, "auditable") == 1
    ]
    written = [row for row in auditable if detected_subjects(row)]
    abstained = [row for row in auditable if not detected_subjects(row)]

    metrics = {}
    for name, needs in {
        "explicit_subject": ["explicit_subject"],
        "explicit_subject_same_event": ["explicit_subject", "same_event"],
        "explicit_subject_object_same_event": [
            "explicit_subject", "explicit_object", "same_event",
        ],
    }.items():
        metrics[name] = {
            "written": precision(written, needs),
            "all_auditable": precision(auditable, needs),
        }

    abstain_truly_no_subject = sum(
        1 for row in abstained if label(row, "explicit_subject") == 0
    )
    abstain_missed_real_event = sum(
        1 for row in abstained
        if label(row, "explicit_subject") == 1
        and label(row, "same_event") == 1
    )

    same_event_written = metrics["explicit_subject_same_event"]["written"][
        "precision"
    ]
    same_event_all = metrics["explicit_subject_same_event"]["all_auditable"][
        "precision"
    ]
    no_go = (
        same_event_written is None
        or same_event_all is None
        or same_event_written <= same_event_all
    )

    payload = {
        "code_version": "GLIM3_122_SELECTIVE_STRUCTURAL_WRITE_DEV_V1",
        "verdict": (
            "122_SELECTIVE_STRUCTURAL_WRITE_NO_GO"
            if no_go
            else "122_SELECTIVE_STRUCTURAL_WRITE_SIGNAL"
        ),
        "development_diagnostic": True,
        "reused_labels": str(UNBLINDED),
        "auditable_rows": len(auditable),
        "write_rows": len(written),
        "abstain_rows": len(abstained),
        "write_coverage": len(written) / len(auditable) if auditable else None,
        "precision_metrics": metrics,
        "abstain_validity": {
            "abstained": len(abstained),
            "truly_no_subject": abstain_truly_no_subject,
            "missed_real_same_event": abstain_missed_real_event,
        },
        "claim_boundary": [
            "개발 진단(120식), 확증 아님, 새 표본 미소비",
            "selective write가 same-event 주어결속 정밀도를 못 올림 = NO-GO",
            "120 주어결속 벽을 결정규칙 각도에서 재확인",
        ],
    }
    DEFAULT_RESULTS.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    result = run()
    print(f"[122] {result['verdict']}")
    print(
        f"  write={result['write_rows']} abstain={result['abstain_rows']} "
        f"coverage={result['write_coverage']:.1%}"
    )
    se = result["precision_metrics"]["explicit_subject_same_event"]
    print(
        f"  same-event precision: WRITE {se['written']['precision']:.1%} "
        f"vs all {se['all_auditable']['precision']:.1%}"
    )
