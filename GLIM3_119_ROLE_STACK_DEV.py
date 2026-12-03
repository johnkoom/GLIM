#!/usr/bin/env python3
"""Development-only diagnosis for a nominal-ledger clause-local role stack."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import GLIM3_118A_PREDICATE_FIRST_LEDGER_PREFLIGHT as a118


CODE_VERSION = "GLIM3_119_ROLE_STACK_DEV_V1"
PREFLIGHT = Path("glim3_118a_predicate_first_ledger_preflight.json")
GOLD = Path("glim3_118a_blind_gold_codes.tsv")
NOMINALS = Path("glim3_117e_qualified_nominal_bases.json")
RESULTS = Path("glim3_119_role_stack_dev_results.json")


def nominal_mentions(sentence: str, qualified: set[str]) -> list[a118.Mention]:
    rows = []
    for row in a118.mentions(sentence):
        if row.entity in qualified:
            rows.append(row)
    return rows


def role_stack_frames(
    sentence: str,
    qualified: set[str],
) -> list[a118.EventFrame]:
    mentions = nominal_mentions(sentence, qualified)
    anchors = a118.predicate_anchors(sentence, mentions)
    if not anchors:
        return []
    attached: dict[int, dict[str, list[a118.Mention]]] = {
        anchor.start: {"S": [], "O": []}
        for anchor in anchors
    }
    topics = [row for row in mentions if row.role == "T"]
    for mention in mentions:
        if mention.role not in {"S", "O"}:
            continue
        anchor = a118.first_right_anchor(sentence, mention, anchors)
        if anchor is not None:
            attached[anchor.start][mention.role].append(mention)

    frames = []
    carried_subject: a118.Mention | None = None
    previous_anchor: a118.PredicateAnchor | None = None
    for anchor in anchors:
        if (
            previous_anchor is not None
            and a118.has_hard_boundary(
                sentence, previous_anchor.end, anchor.start
            )
        ):
            carried_subject = None
        local_subjects = attached[anchor.start]["S"]
        subject = local_subjects[-1] if local_subjects else None
        topic_fallback = False
        if subject is None:
            available_topics = [
                row for row in topics
                if row.end < anchor.start
                and not a118.has_hard_boundary(sentence, row.end, anchor.start)
            ]
            if available_topics:
                subject = available_topics[-1]
                topic_fallback = True
            elif carried_subject is not None:
                subject = carried_subject
        if local_subjects:
            carried_subject = subject
        object_rows = attached[anchor.start]["O"]
        object_ = object_rows[-1] if object_rows else None
        frames.append(
            a118.EventFrame(
                predicate=anchor.surface,
                predicate_start=anchor.start,
                predicate_kind=anchor.kind,
                subject_surface=None if subject is None else subject.surface,
                subject_entity=None if subject is None else subject.entity,
                object_surface=None if object_ is None else object_.surface,
                object_entity=None if object_ is None else object_.entity,
                topic_fallback=topic_fallback,
            )
        )
        previous_anchor = anchor
    return frames


def main() -> None:
    preflight = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    qualified = set(
        json.loads(NOMINALS.read_text(encoding="utf-8"))["bases"]
    )
    with GOLD.open("r", encoding="utf-8", newline="") as handle:
        gold = {
            row["blind_id"]: row
            for row in csv.DictReader(handle, delimiter="\t")
        }
    rows = preflight["blind_audit"]["hidden_manifest"]
    auditable = 0
    positives = 0
    predicted = 0
    exact = 0
    role_correct = {"subject": 0, "object": 0, "predicate": 0}
    details: list[dict[str, Any]] = []
    for row in rows:
        target = gold[row["blind_id"]]
        if target["auditable_0_or_1"] != "1":
            continue
        auditable += 1
        positives += int(target["gold_complete_event_0_or_1"] == "1")
        frame = a118.target_frame(
            role_stack_frames(row["sentence"], qualified)
        )
        if frame is None:
            continue
        predicted += 1
        checks = {
            "subject": frame.subject_surface
            == target["gold_subject_surface"],
            "object": frame.object_surface == target["gold_object_surface"],
            "predicate": frame.predicate
            == target["gold_predicate_surface"],
        }
        for role, passed in checks.items():
            role_correct[role] += int(
                target["gold_complete_event_0_or_1"] == "1" and passed
            )
        is_exact = (
            target["gold_complete_event_0_or_1"] == "1"
            and all(checks.values())
        )
        exact += int(is_exact)
        details.append(
            {
                "blind_id": row["blind_id"],
                "gold": {
                    "subject": target["gold_subject_surface"],
                    "object": target["gold_object_surface"],
                    "predicate": target["gold_predicate_surface"],
                },
                "predicted": {
                    "subject": frame.subject_surface,
                    "object": frame.object_surface,
                    "predicate": frame.predicate,
                },
                "exact": is_exact,
                "sentence": row["sentence"],
            }
        )
    precision = exact / predicted if predicted else 0.0
    recall = exact / positives if positives else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    result = {
        "code_version": CODE_VERSION,
        "status": "DEVELOPMENT_ONLY__NOT_A_VERDICT",
        "development_source": "unblinded 118A sample",
        "mechanism": {
            "nominal_evidence": "frozen 117C strict paradigm ledger",
            "role_attachment": "first predicate to the right",
            "subject_state": "explicit local subject, then local topic, then clause carry",
            "object_state": "explicit local object only",
            "target": "rightmost complete frame",
        },
        "counts": {
            "auditable": auditable,
            "gold_positive": positives,
            "predicted": predicted,
            "exact": exact,
        },
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "role_precision": {
            role: value / predicted if predicted else 0.0
            for role, value in role_correct.items()
        },
        "details": details,
    }
    RESULTS.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[119-DEV] predicted={predicted} exact={exact} "
        f"precision={precision:.4f} recall={recall:.4f} f1={f1:.4f}"
    )


if __name__ == "__main__":
    main()
