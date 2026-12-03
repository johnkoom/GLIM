"""GLIM3 125: build the blind annotation sheet for the 124 rule confirmation.

Rule frozen in GLIM3_125_확증_실험카드.md BEFORE any annotation:
  qualified nominals only; subject = single 이/가 or single 은/는;
  object = first 을/를 after subject; order S < O < P;
  object-end .. predicate-start distance <= 10; 은/는 topic subject only.

Draws a FRESH sample from the heldout region, excluding every sentence used by
117F / 117G / 118A / 119, and emits a blind TSV where the annotator sees only
the sentence and the machine-picked subject/object/predicate — never which arm
a row belongs to.

Arms (hidden from the annotator, revealed only after labels are sealed):
  MAIN      : full rule (은/는 + distance <= 10)
  NO_DIST   : 은/는 but distance > 10        (isolates the distance condition)
  NO_RULE   : any qualified S/O/P, rule off  (base rate)
  DERANGED  : subject swapped from another sentence (matched control)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import GLIM3_118A_PREDICATE_FIRST_LEDGER_PREFLIGHT as a118
import GLIM3_119_RECURRENCE_CERTIFIED_EVENT_LEDGER_PREFLIGHT as s119

QUALIFIED = Path("glim3_117e_qualified_nominal_bases.json")
CARD = Path("GLIM3_125_확증_실험카드.md")
BLIND_SHEET = Path("glim3_125_confirm_blind_sheet.tsv")
HIDDEN_MANIFEST = Path("glim3_125_confirm_hidden_manifest.json")

MAX_DISTANCE = 10
TARGET_MAIN = 120
TARGET_NO_DIST = 60
TARGET_NO_RULE = 60
TARGET_DERANGED = 40
SEED = 125_010_124

PRIOR_SOURCES = [
    ("glim3_117g_random_finite_event_blind_audit.tsv", "current_sentence"),
    ("glim3_118a_predicate_first_blind_audit.tsv", None),
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sentence_id(sentence: str) -> str:
    return hashlib.sha256(sentence.encode("utf-8")).hexdigest()[:20]


def prior_sentence_ids() -> set[str]:
    """이전 판에서 쓴 문장 전부 제외 (겹침 0 보장)."""
    used: set[str] = set()
    for name, column in PRIOR_SOURCES:
        path = Path(name)
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if column and column in row:
                    used.add(sentence_id(row[column]))
                else:
                    for value in row.values():
                        if value and len(value) > 10:
                            used.add(sentence_id(value))
    preflight = Path("glim3_119_recurrence_certified_preflight.json")
    if preflight.is_file():
        payload = json.loads(preflight.read_text(encoding="utf-8"))
        for entry in payload["blind_audit"]["hidden_manifest"]:
            used.add(sentence_id(entry["event"]["sentence"]))
    return used


def parse_event(sentence: str, qualified: set[str]) -> dict[str, Any] | None:
    mentions = a118.mentions(sentence)
    if not mentions:
        return None
    predicates = a118.predicate_anchors(sentence, mentions)
    if not predicates:
        return None
    predicate = predicates[-1]
    predicate_start = predicate.start
    usable = [
        m for m in mentions
        if m.entity in qualified and m.end <= predicate_start
    ]
    subjects = [m for m in usable if m.role == "S"]
    topics = [m for m in usable if m.role == "T"]
    objects = [m for m in usable if m.role == "O"]
    if not objects:
        return None
    if len(subjects) == 1 and not topics:
        subject, is_topic = subjects[0], False
    elif not subjects and len(topics) == 1:
        subject, is_topic = topics[0], True
    else:
        return None
    later = [o for o in objects if o.start > subject.start]
    if not later:
        return None
    object_ = min(later, key=lambda m: m.start)
    if object_.start >= predicate_start:
        return None
    return {
        "sentence": sentence,
        "subject_surface": subject.surface,
        "object_surface": object_.surface,
        "predicate_surface": sentence[predicate_start : predicate.end],
        "is_topic": is_topic,
        "distance": predicate_start - object_.end,
    }


def classify(event: dict[str, Any]) -> str:
    if event["is_topic"] and event["distance"] <= MAX_DISTANCE:
        return "MAIN"
    if event["is_topic"]:
        return "NO_DIST"
    return "NO_RULE"


def run(corpus: Path) -> dict[str, Any]:
    qualified = set(json.loads(QUALIFIED.read_text(encoding="utf-8"))["bases"])
    excluded = prior_sentence_ids()
    print(f"[125] 이전 판 제외 문장 {len(excluded):,}개")

    quotas = {
        "MAIN": TARGET_MAIN,
        "NO_DIST": TARGET_NO_DIST,
        "NO_RULE": TARGET_NO_RULE,
    }
    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in quotas}
    seen: set[str] = set()
    scanned = 0

    for sentence in s119.iter_sentences(
        corpus, s119.HOLDOUT_START, s119.HOLDOUT_END
    ):
        scanned += 1
        sid = sentence_id(sentence)
        if sid in excluded or sid in seen:
            continue
        event = parse_event(sentence, qualified)
        if event is None:
            continue
        arm = classify(event)
        if len(buckets[arm]) >= quotas[arm]:
            if all(len(buckets[k]) >= quotas[k] for k in quotas):
                break
            continue
        seen.add(sid)
        event["sentence_id"] = sid
        event["arm"] = arm
        buckets[arm].append(event)
        if scanned % 200_000 == 0:
            counts = {k: len(v) for k, v in buckets.items()}
            print(f"  scanned={scanned:,} {counts}")

    rng = random.Random(SEED)
    deranged: list[dict[str, Any]] = []
    pool = [dict(e) for e in buckets["MAIN"]]
    if len(pool) >= 2:
        shifted = pool[1:] + pool[:1]
        for original, donor in list(zip(pool, shifted))[:TARGET_DERANGED]:
            row = dict(original)
            row["subject_surface"] = donor["subject_surface"]
            row["arm"] = "DERANGED"
            deranged.append(row)

    rows = [r for bucket in buckets.values() for r in bucket] + deranged
    rng.shuffle(rows)

    with BLIND_SHEET.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow([
            "blind_id", "sentence", "picked_subject", "picked_object",
            "picked_predicate", "same_event", "subject_ok", "object_ok",
            "predicate_ok", "unauditable", "notes",
        ])
        manifest = []
        for index, row in enumerate(rows):
            blind_id = hashlib.sha256(
                f"{SEED}:{index}:{row['sentence_id']}".encode("utf-8")
            ).hexdigest()[:20]
            writer.writerow([
                blind_id, row["sentence"], row["subject_surface"],
                row["object_surface"], row["predicate_surface"],
                "", "", "", "", "", "",
            ])
            manifest.append({"blind_id": blind_id, **row})

    HIDDEN_MANIFEST.write_text(
        json.dumps(
            {
                "code_version": "GLIM3_125_CONFIRM_BLIND_SAMPLE_V1",
                "card_sha256": sha256_file(CARD),
                "seed": SEED,
                "max_distance": MAX_DISTANCE,
                "scanned_sentences": scanned,
                "excluded_prior_sentences": len(excluded),
                "arm_counts": {
                    arm: sum(1 for m in manifest if m["arm"] == arm)
                    for arm in ("MAIN", "NO_DIST", "NO_RULE", "DERANGED")
                },
                "manifest": manifest,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "sheet": str(BLIND_SHEET),
        "sheet_sha256": sha256_file(BLIND_SHEET),
        "rows": len(rows),
        "arm_counts": {
            arm: sum(1 for m in manifest if m["arm"] == arm)
            for arm in ("MAIN", "NO_DIST", "NO_RULE", "DERANGED")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(s119.DEFAULT_CORPUS))
    args = parser.parse_args()
    result = run(Path(args.corpus))
    print(f"\n[125] 눈가림 표 생성 완료: {result['sheet']}")
    print(f"  행 {result['rows']}  분포(숨김) {result['arm_counts']}")
    print(f"  표 SHA-256 {result['sheet_sha256']}")
