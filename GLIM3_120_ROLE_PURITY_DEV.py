#!/usr/bin/env python3
"""Post-119 development-only audit of recurrence direction and selectivity."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import re

import GLIM3_119_RECURRENCE_CERTIFIED_EVENT_LEDGER_PREFLIGHT as s119


DEFAULT_PREFLIGHT = Path("glim3_119_recurrence_certified_preflight.json")
DEFAULT_MANUAL = Path("glim3_119_blind_manual_codes.tsv")
DEFAULT_OUTPUT = Path("glim3_120_role_purity_dev_results.json")


def ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> None:
    preflight = json.loads(DEFAULT_PREFLIGHT.read_text(encoding="utf-8"))
    with DEFAULT_MANUAL.open("r", encoding="utf-8", newline="") as handle:
        manual = {
            row["blind_id"]: row
            for row in csv.DictReader(handle, delimiter="\t")
        }
    manifest = preflight["blind_audit"]["hidden_manifest"]
    entities = {
        value
        for row in manifest
        for value in (
            row["event"]["subject_entity"],
            row["event"]["object_entity"],
        )
    }
    nominals = json.loads(
        Path(s119.DEFAULT_NOMINALS).read_text(encoding="utf-8")
    )
    qualified = set(nominals["bases"])
    entity_pattern = re.compile(
        "|".join(
            re.escape(entity)
            for entity in sorted(entities, key=len, reverse=True)
        )
    )

    subject_total: Counter[str] = Counter()
    object_total: Counter[str] = Counter()
    subject_edge: Counter[tuple[str, str]] = Counter()
    object_edge: Counter[tuple[str, str]] = Counter()
    scanned = 0
    entity_hit_sentences = 0
    candidates = 0
    for sentence in s119.iter_sentences(
        Path(s119.DEFAULT_CORPUS), 0, s119.TRAIN_END
    ):
        scanned += 1
        if not entity_pattern.search(sentence):
            continue
        entity_hit_sentences += 1
        event = s119.structural_candidate(sentence, qualified)
        if event is None:
            continue
        candidates += 1
        if event.subject_entity in entities:
            subject_total[event.subject_entity] += 1
            subject_edge[event.subject_edge] += 1
        if event.object_entity in entities:
            object_total[event.object_entity] += 1
            object_edge[event.object_edge] += 1
        if event.subject_entity in entities:
            # Cross-role counts make direction purity exact for sample entities.
            object_edge[(event.subject_entity, event.predicate)] += 0
        if event.object_entity in entities:
            subject_edge[(event.object_entity, event.predicate)] += 0

    rows = []
    for hidden in manifest:
        event = hidden["event"]
        subject = event["subject_entity"]
        object_ = event["object_entity"]
        predicate = event["predicate"]
        s_edge = subject_edge[(subject, predicate)]
        s_cross = object_edge[(subject, predicate)]
        o_edge = object_edge[(object_, predicate)]
        o_cross = subject_edge[(object_, predicate)]
        label = manual[hidden["blind_id"]]
        rows.append(
            {
                "blind_id": hidden["blind_id"],
                "arm": hidden["arm"],
                "same_event": int(label["same_event_0_or_1"]),
                "subject_correct": int(label["actual_subject_0_or_1"]),
                "object_correct": int(label["actual_object_0_or_1"]),
                "predicate_correct": int(
                    label["governing_finite_predicate_0_or_1"]
                ),
                "topic_subject": bool(event["topic_subject"]),
                "sentence_length": len(event["sentence"]),
                "subject_edge": s_edge,
                "subject_cross_role_edge": s_cross,
                "subject_role_direction": ratio(s_edge, s_edge + s_cross),
                "subject_predicate_selectivity": ratio(
                    s_edge, subject_total[subject]
                ),
                "object_edge": o_edge,
                "object_cross_role_edge": o_cross,
                "object_role_direction": ratio(o_edge, o_edge + o_cross),
                "object_predicate_selectivity": ratio(
                    o_edge, object_total[object_]
                ),
            }
        )

    def summarize(predicate) -> dict[str, float | int]:
        selected = [row for row in rows if predicate(row)]
        n = len(selected)
        return {
            "rows": n,
            "exact": sum(row["same_event"] for row in selected),
            "precision": ratio(
                sum(row["same_event"] for row in selected), n
            ),
            "subject_precision": ratio(
                sum(row["subject_correct"] for row in selected), n
            ),
            "object_precision": ratio(
                sum(row["object_correct"] for row in selected), n
            ),
            "predicate_precision": ratio(
                sum(row["predicate_correct"] for row in selected), n
            ),
        }

    certified_only = lambda row: row["arm"] == "CERTIFIED"
    summaries = {
        "certified_all": summarize(certified_only),
        "certified_topic": summarize(
            lambda row: certified_only(row) and row["topic_subject"]
        ),
    }
    for threshold in (0.5, 0.75, 0.9, 0.95, 0.99):
        key = str(threshold).replace(".", "_")
        summaries[f"direction_min_{key}"] = summarize(
            lambda row, t=threshold: (
                certified_only(row)
                and min(
                    row["subject_role_direction"],
                    row["object_role_direction"],
                )
                >= t
            )
        )
        summaries[f"selectivity_min_{key}"] = summarize(
            lambda row, t=threshold: (
                certified_only(row)
                and min(
                    row["subject_predicate_selectivity"],
                    row["object_predicate_selectivity"],
                )
                >= t
            )
        )
        summaries[f"topic_direction_min_{key}"] = summarize(
            lambda row, t=threshold: (
                certified_only(row)
                and row["topic_subject"]
                and min(
                    row["subject_role_direction"],
                    row["object_role_direction"],
                )
                >= t
            )
        )

    result = {
        "status": "POST_119_DEVELOPMENT_ONLY__NOT_CONFIRMATORY",
        "source_preflight": str(DEFAULT_PREFLIGHT.resolve()),
        "source_manual": str(DEFAULT_MANUAL.resolve()),
        "training_sentences": scanned,
        "training_entity_hit_sentences": entity_hit_sentences,
        "training_relevant_structural_candidates": candidates,
        "sample_entities": len(entities),
        "summaries": summaries,
        "rows": rows,
    }
    DEFAULT_OUTPUT.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "[120-DEV] complete | "
        f"sentences={scanned:,} candidates={candidates:,} "
        f"entities={len(entities)}"
    )
    for key, value in summaries.items():
        print(
            f"{key}: n={value['rows']} "
            f"precision={value['precision']:.4f} "
            f"S={value['subject_precision']:.4f}"
        )


if __name__ == "__main__":
    main()
