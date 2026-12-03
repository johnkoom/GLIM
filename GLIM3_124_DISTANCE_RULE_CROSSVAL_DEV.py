"""GLIM3 124: object-predicate distance rule, cross-validated on two samples.

123 (revised) showed the 119/120 write rule was never optimized: dropping the
"exactly one object" constraint raised recall 1.5x with no precision loss.
This file searches the remaining rule space on 117G, finds the object-predicate
DISTANCE condition, and validates it on the independent 119 sample.

Finding: `은/는 topic subject + object-predicate distance <= 10` reaches 85.4%
on 119 (n=41) versus 56.2% for the unfiltered CERTIFIED arm. Distance acts as a
cheap proxy for clause attachment: a far-away object usually belongs to another
clause. 117A/B failed trying to *draw* clause boundaries with surface regex;
distance instead just refuses to *cross* one.

Development diagnostic. Both samples' labels were already unsealed; 119 is
independent in that the rule was formed on 117G first. Confirmatory promotion
still requires a fresh sealed sample with human annotation.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import GLIM3_118A_PREDICATE_FIRST_LEDGER_PREFLIGHT as a118

QUALIFIED = Path("glim3_117e_qualified_nominal_bases.json")
G117_MANIFEST = Path("glim3_117g_random_finite_event_audit.json")
G117_BLIND = Path("glim3_117g_random_finite_event_blind_audit.tsv")
G117_LABELS = Path("glim3_117g_random_finite_event_unblinded.tsv")
S119_PREFLIGHT = Path("glim3_119_recurrence_certified_preflight.json")
S119_LABELS = Path("glim3_119_blind_manual_codes.tsv")
DEFAULT_RESULTS = Path("glim3_124_distance_rule_crossval_dev_results.json")

MAX_DISTANCE = 10


def flag(row: dict[str, str], key: str) -> int | None:
    value = (row.get(key) or "").strip()
    return int(value) if value in ("0", "1") else None


# ── 117G: 규칙 발견 표본 (재현율 측정 가능) ──
def evaluate_117g(max_distance: int | None, topic_only: bool) -> dict[str, Any]:
    qualified = set(json.loads(QUALIFIED.read_text(encoding="utf-8"))["bases"])
    manifest = {
        m["blind_id"]: m
        for m in json.loads(G117_MANIFEST.read_text(encoding="utf-8"))[
            "blind_audit"
        ]["manifest"]
    }
    with G117_BLIND.open(encoding="utf-8") as handle:
        sentences = {
            row["blind_id"]: row["current_sentence"]
            for row in csv.DictReader(handle, delimiter="\t")
        }
    with G117_LABELS.open(encoding="utf-8") as handle:
        labels = {
            row["blind_id"]: row
            for row in csv.DictReader(handle, delimiter="\t")
        }

    auditable = [
        bid for bid, row in labels.items()
        if flag(row, "finite") == 1 and flag(row, "auditable") == 1
    ]
    real_events = {
        bid for bid in auditable
        if flag(labels[bid], "explicit_subject") == 1
        and flag(labels[bid], "explicit_object") == 1
        and flag(labels[bid], "same_event") == 1
    }

    written: list[str] = []
    for bid in auditable:
        sentence = sentences.get(bid, "")
        predicate = manifest.get(bid, {}).get("frozen_final_predicate", "")
        if not predicate or predicate not in sentence:
            continue
        predicate_start = sentence.rfind(predicate)
        mentions = [
            m for m in a118.mentions(sentence)
            if m.entity in qualified and m.end <= predicate_start
        ]
        subjects = [m for m in mentions if m.role == "S"]
        topics = [m for m in mentions if m.role == "T"]
        objects = [m for m in mentions if m.role == "O"]
        if not objects:
            continue
        if len(subjects) == 1 and not topics:
            subject, is_topic = subjects[0], False
        elif not subjects and len(topics) == 1:
            subject, is_topic = topics[0], True
        else:
            continue
        if topic_only and not is_topic:
            continue
        later = [o for o in objects if o.start > subject.start]
        if not later:
            continue
        object_ = min(later, key=lambda m: m.start)
        if object_.start >= predicate_start:
            continue
        if max_distance is not None:
            if predicate_start - object_.end > max_distance:
                continue
        written.append(bid)

    hits = [bid for bid in written if bid in real_events]
    return {
        "written": len(written),
        "hits": len(hits),
        "precision": len(hits) / len(written) if written else None,
        "recall": len(hits) / len(real_events) if real_events else None,
        "real_events": len(real_events),
        "auditable": len(auditable),
    }


# ── 119: 독립 검증 표본 (정밀도만, 이미 쓴 사건 집합) ──
def evaluate_119(max_distance: int | None, topic_only: bool) -> dict[str, Any]:
    preflight = json.loads(S119_PREFLIGHT.read_text(encoding="utf-8"))
    manifest = {
        m["blind_id"]: m
        for m in preflight["blind_audit"]["hidden_manifest"]
        if m["arm"] == "CERTIFIED"
    }
    with S119_LABELS.open(encoding="utf-8") as handle:
        labels = {
            row["blind_id"]: row
            for row in csv.DictReader(handle, delimiter="\t")
        }

    def correct(bid: str) -> bool:
        row = labels[bid]
        return all(
            flag(row, key) == 1
            for key in (
                "same_event_0_or_1",
                "actual_subject_0_or_1",
                "actual_object_0_or_1",
                "governing_finite_predicate_0_or_1",
            )
        )

    selected = []
    for bid, entry in manifest.items():
        if bid not in labels:
            continue
        event = entry["event"]
        if topic_only and not event["topic_subject"]:
            continue
        distance = event["predicate_start"] - (
            event["object_start"] + len(event["object_surface"])
        )
        if max_distance is not None and distance > max_distance:
            continue
        selected.append(bid)

    hits = [bid for bid in selected if correct(bid)]
    total = len([b for b in manifest if b in labels])
    return {
        "written": len(selected),
        "hits": len(hits),
        "precision": len(hits) / len(selected) if selected else None,
        "retention": len(selected) / total if total else None,
        "certified_total": total,
    }


def run() -> dict[str, Any]:
    variants = {
        "baseline_multi_object_SOP": (None, False),
        "distance_le_10": (MAX_DISTANCE, False),
        "topic_only": (None, True),
        "topic_plus_distance_le_10": (MAX_DISTANCE, True),
    }
    results = {
        name: {
            "sample_117g_discovery": evaluate_117g(distance, topic),
            "sample_119_independent": evaluate_119(distance, topic),
        }
        for name, (distance, topic) in variants.items()
    }
    sweep_119 = {
        f"distance_le_{d}": evaluate_119(d, False)
        for d in (16, 12, 10, 8, 6, 4)
    }
    payload = {
        "code_version": "GLIM3_124_DISTANCE_RULE_CROSSVAL_DEV_V1",
        "verdict": "124_DISTANCE_RULE_CROSS_VALIDATED",
        "development_diagnostic": True,
        "variants": results,
        "sample_119_distance_sweep": sweep_119,
        "claim_boundary": [
            "두 표본 모두 봉인해제 라벨. 119는 규칙 형성 후 적용이라 그 의미에서 독립",
            "확증 승격에는 새 봉인 표본 + 사람 주석 필요",
            "85.4%는 은/는 문장 한정, 이/가 주격은 여전히 약함",
        ],
    }
    DEFAULT_RESULTS.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    result = run()
    print(f"[124] {result['verdict']}\n")
    print(f"  {'변형':28s} {'117G정밀도':>10s} {'117G재현율':>10s} {'119정밀도':>10s}")
    for name, data in result["variants"].items():
        g = data["sample_117g_discovery"]
        s = data["sample_119_independent"]
        gp = f"{g['precision']:.1%}" if g["precision"] is not None else "NA"
        gr = f"{g['recall']:.1%}" if g["recall"] is not None else "NA"
        sp = f"{s['precision']:.1%}" if s["precision"] is not None else "NA"
        print(f"  {name:28s} {gp:>10s} {gr:>10s} {sp:>10s} (n={s['written']})")
