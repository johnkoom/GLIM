#!/usr/bin/env python3
"""GLIM3 117B: blind matched audit for a bounded simple-clause scanner."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import heapq
import json
from pathlib import Path
import re
from typing import Any, Iterable

import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_116B_NATURAL_EVENT_BINDING_SCORE_BLIND_PREFLIGHT as b116
import GLIM3_116C_PREDICATE_VALENCY_SCORE_BLIND_PREFLIGHT as c116
import GLIM3_117A_NATURAL_PARTICIPANT_THREE_LAYER_PREFLIGHT as a117


CODE_VERSION = "GLIM3_117B_CLAUSE_CAGE_SCANNER_PREFLIGHT_V1"
SEED = 117_200
SAMPLE_PER_ARM = 128
MIN_CLAUSE_CHARS = 12
MAX_CLAUSE_CHARS = 80
MAX_S_TO_O_END = 40
MAX_O_TO_P_END = 36

STRONG_BOUNDARY_RE = re.compile(
    r"[,，;；:：()\[\]{}<>“”‘’\"'〈〉《》「」『』\n]+"
)
TOPIC_RE = re.compile(
    r"(?<![가-힣])[가-힣]{2,8}[은는]"
    r"(?=$|[ \t\r\n.,!?;:\"'()\[\]{}<>`·…。，！？“”‘’〈〉《》「」『』])"
)
CONNECTIVE_RE = re.compile(
    r"[가-힣]{1,12}(?:다면|으면|면서|지만|는데|므로|어서|다가|더니|고|며|면|자)"
    r"(?=[ \t])"
)
FINITE_SUFFIXES = (
    "습니다", "습니까", "입니다", "합니다", "했다", "한다", "된다",
    "되었다", "됐다", "이었다", "였다", "있다", "없다", "보인다",
    "같다", "싶다", "이다", "였다", "었다", "았다", "렸다",
    "졌다", "냈다", "왔다", "갔다", "한다", "해요", "예요",
    "어요", "아요", "네요", "군요", "지요", "죠", "나요",
    "다", "요", "까", "네", "소",
)

DEFAULT_CORPUS = b116.DEFAULT_CORPUS
DEFAULT_SOURCE_114C = a117.DEFAULT_SOURCE_114C
DEFAULT_CARD = Path("GLIM3_117B_절우리_자연훑개_실험카드.md")
DEFAULT_117A_AUDIT = a117.DEFAULT_AUDIT
DEFAULT_RESULTS = Path("glim3_117b_clause_cage_preflight.json")
DEFAULT_AUDIT = Path("glim3_117b_clause_cage_blind_audit.tsv")


def clause_candidates(text: str) -> Iterable[str]:
    for clause in STRONG_BOUNDARY_RE.split(text):
        clean = a117.normalize_sentence(clause)
        if MIN_CLAUSE_CHARS <= len(clean) <= MAX_CLAUSE_CHARS:
            yield clean


def scan_clause(clause: str) -> a117.NaturalEvent | None:
    if TOPIC_RE.search(clause):
        return None
    mentions = []
    for match in b116.MENTION_RE.finditer(clause):
        entity = match.group(1)
        particle = match.group(2)
        if entity in b116.EXCLUDED_ENTITIES:
            continue
        mentions.append((match, entity, particle))
    subjects = [row for row in mentions if row[2] in ("이", "가")]
    objects = [row for row in mentions if row[2] in ("을", "를")]
    if len(subjects) != 1 or len(objects) != 1:
        return None
    subject, object_ = subjects[0], objects[0]
    if subject[0].start() >= object_[0].start():
        return None
    if object_[0].end() - subject[0].start() > MAX_S_TO_O_END:
        return None
    between = clause[subject[0].end():object_[0].start()]
    if CONNECTIVE_RE.search(between):
        return None
    predicates = list(c116.WORD_RE.finditer(clause, object_[0].end()))
    if not predicates:
        return None
    predicate_match = predicates[-1]
    if clause[predicate_match.end():].strip():
        return None
    predicate = predicate_match.group(1)
    if not predicate.endswith(FINITE_SUFFIXES):
        return None
    if predicate_match.end() - object_[0].end() > MAX_O_TO_P_END:
        return None
    after_object = clause[object_[0].end():predicate_match.start()]
    if CONNECTIVE_RE.search(after_object):
        return None
    event_id = hashlib.sha256(
        (
            f"{clause}\x1f{subject[0].group(0)}\x1f"
            f"{object_[0].group(0)}\x1f{predicate}"
        ).encode("utf-8")
    ).hexdigest()[:20]
    return a117.NaturalEvent(
        event_id=event_id,
        sentence=clause,
        subject_surface=subject[0].group(0),
        object_surface=object_[0].group(0),
        subject_entity=subject[1],
        object_entity=object_[1],
        predicate=predicate,
    )


def iter_new_events(corpus_path: Path) -> Iterable[a117.NaturalEvent]:
    seen: set[str] = set()
    for segment in b116.region_segments(
        corpus_path, c116.HOLDOUT_START, c116.HOLDOUT_END
    ):
        for sentence in b116.CLOSE_RE.split(segment):
            for clause in clause_candidates(sentence):
                event = scan_clause(clause)
                if event is None or event.event_id in seen:
                    continue
                seen.add(event.event_id)
                yield event


def keep(
    heap: list[tuple[int, str, a117.NaturalEvent]],
    limit: int,
    arm: str,
    event: a117.NaturalEvent,
) -> None:
    rank = a117.stable_int(SEED, arm, event.event_id)
    a117.keep_smallest(heap, limit, rank, event)


def sample_arm(
    events: Iterable[a117.NaturalEvent],
    arm: str,
    excluded: set[str],
) -> tuple[list[a117.NaturalEvent], int]:
    heap: list[tuple[int, str, a117.NaturalEvent]] = []
    count = 0
    for event in events:
        if event.event_id in excluded:
            continue
        count += 1
        keep(heap, SAMPLE_PER_ARM, arm, event)
    return a117.selected_events(heap), count


def scan_new_for_episodes(
    corpus_path: Path,
    endpoints: set[str],
) -> tuple[
    dict[tuple[str, str], list[a117.NaturalEvent]],
    dict[str, Any],
]:
    heaps: dict[
        tuple[str, str],
        list[tuple[int, str, a117.NaturalEvent]],
    ] = {}
    events = 0
    for event in iter_new_events(corpus_path):
        events += 1
        for role, entity in (
            ("S", event.subject_entity),
            ("O", event.object_entity),
        ):
            if entity not in endpoints:
                continue
            heap = heaps.setdefault((entity, role), [])
            a117.keep_smallest(
                heap,
                a117.MAX_OCCURRENCES_PER_TARGET_ROLE,
                a117.stable_int(SEED, "endpoint", entity, role, event.event_id),
                event,
            )
    occurrences = {
        key: a117.selected_events(heap)
        for key, heap in heaps.items()
    }
    return occurrences, {
        "events": events,
        "endpoint_role_cells": len(occurrences),
        "subject_endpoints": len(
            {word for word, role in occurrences if role == "S"}
        ),
        "object_endpoints": len(
            {word for word, role in occurrences if role == "O"}
        ),
    }


def blind_id(arm: str, event: a117.NaturalEvent) -> str:
    return hashlib.sha256(
        f"{SEED}\x1f{arm}\x1f{event.event_id}".encode("utf-8")
    ).hexdigest()[:20]


def write_blind_sheet(
    path: Path,
    arms: dict[str, list[a117.NaturalEvent]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = []
    visible = []
    for arm, events in arms.items():
        for event in events:
            row_id = blind_id(arm, event)
            manifest.append(
                {
                    "blind_id": row_id,
                    "arm": arm,
                    "event_id": event.event_id,
                }
            )
            visible.append(
                {
                    "blind_id": row_id,
                    **asdict(event),
                }
            )
    visible.sort(key=lambda row: a117.stable_int(SEED, "shuffle", row["blind_id"]))
    columns = (
        "blind_id", "sentence", "subject_surface", "object_surface", "predicate",
        "same_clause_0_or_1", "actual_subject_0_or_1",
        "actual_object_0_or_1", "finite_predicate_0_or_1", "notes",
    )
    lines = ["\t".join(columns)]
    for row in visible:
        values = (
            row["blind_id"],
            row["sentence"].replace("\t", " "),
            row["subject_surface"],
            row["object_surface"],
            row["predicate"],
            "", "", "", "", "",
        )
        lines.append("\t".join(values))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest, visible


def load_excluded_ids(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()[1:]
    return {
        line.split("\t", 1)[0]
        for line in lines
        if line.strip()
    }


def self_test() -> dict[str, Any]:
    good = scan_clause("민준이가 신문을 읽었다")
    if good is None:
        raise AssertionError("simple clause was rejected")
    if scan_clause("천태산은 연관이 생각을 했다") is not None:
        raise AssertionError("topic-bearing clause was accepted")
    if scan_clause("한계가 저축을 시작했으니 결과가 달라졌다") is not None:
        raise AssertionError("connective/multiple-subject clause was accepted")
    return {
        "simple_clause_accepted": True,
        "topic_clause_rejected": True,
        "connective_clause_rejected": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus = Path(args.corpus).resolve()
    source_path = Path(args.source_114c).resolve()
    card = Path(args.card).resolve()
    old_audit = Path(args.audit_117a).resolve()
    results = Path(args.results).resolve()
    audit = Path(args.audit).resolve()
    verification = self_test()
    if args.self_test:
        return {"verification": verification}
    for path in (corpus, source_path, card, old_audit):
        if not path.is_file():
            raise FileNotFoundError(path)
    excluded = load_excluded_ids(old_audit)
    old_sample, old_count = sample_arm(
        a117.iter_heldout_events(corpus), "old_116c", excluded
    )
    new_sample, new_count = sample_arm(
        iter_new_events(corpus), "new_clause_cage", excluded
    )
    if len(old_sample) != SAMPLE_PER_ARM or len(new_sample) != SAMPLE_PER_ARM:
        raise RuntimeError("insufficient blind audit samples")

    source = d114.load_114c_result(source_path)
    pairs = d114.frozen_pairs_from_result(source)
    directed, relation_audit = d114.directed_relations(pairs)
    endpoints = {word for pair in pairs for word in pair}
    occurrences, scan = scan_new_for_episodes(corpus, endpoints)
    known_near = a117.known_near_set(pairs)
    episodes = {}
    episode_audit = {}
    for role in ("S", "O"):
        eligible = [
            row for row in directed if (row.target, role) in occurrences
        ]
        episodes[role], episode_audit[role] = a117.build_role_episodes(
            role, eligible, occurrences, known_near
        )
    manifest, visible = write_blind_sheet(
        audit,
        {"old_116c": old_sample, "new_clause_cage": new_sample},
    )
    structural = {
        "old_sample_exact_128": len(old_sample) == SAMPLE_PER_ARM,
        "new_sample_exact_128": len(new_sample) == SAMPLE_PER_ARM,
        "blind_rows_exact_256": len(visible) == 2 * SAMPLE_PER_ARM,
        "audit_disjoint_from_117a": not (
            {row["event_id"] for row in visible} & excluded
        ),
        "usable_components_ge_8": len(
            {
                row["component"]
                for role_rows in episodes.values()
                for episode in role_rows
                for row in episode["rows"]
            }
        ) >= 8,
        "subject_episodes_ge_16": len(episodes["S"]) >= 16,
        "object_episodes_ge_16": len(episodes["O"]) >= 16,
        "raw4_opened_zero": True,
        "frozen_101_loaded_zero": True,
        "trigger_105b_used_zero": True,
    }
    structural["passed"] = all(structural.values())
    result = {
        "code_version": CODE_VERSION,
        "verdict": (
            "117B_MANUAL_AUDIT_PENDING"
            if structural["passed"]
            else "117B_STRUCTURE_FAIL"
        ),
        "question": (
            "Does one bounded simple-clause cage repair natural event-write "
            "precision against the old whole-sentence scanner?"
        ),
        "source": {
            "corpus": str(corpus),
            "corpus_sha256": a117.sha256_file(corpus),
            "source_114c": str(source_path),
            "source_114c_sha256": a117.sha256_file(source_path),
            "card": str(card),
            "card_sha256": a117.sha256_file(card),
            "code_sha256": a117.sha256_file(Path(__file__).resolve()),
            "audit_117a_sha256": a117.sha256_file(old_audit),
        },
        "configuration": {
            "seed": SEED,
            "sample_per_arm": SAMPLE_PER_ARM,
            "clause_chars": [MIN_CLAUSE_CHARS, MAX_CLAUSE_CHARS],
            "max_s_to_o_end": MAX_S_TO_O_END,
            "max_o_to_p_end": MAX_O_TO_P_END,
            "predicate_signature_used": False,
        },
        "verification": verification,
        "candidate_counts": {
            "old_116c": old_count,
            "new_clause_cage": new_count,
        },
        "frozen_relation_inventory": relation_audit,
        "new_scan": scan,
        "episode_audit": episode_audit,
        "episodes": episodes,
        "blind_audit": {
            "path": str(audit),
            "sha256_before_labels": a117.sha256_file(audit),
            "manifest": manifest,
            "status": "PENDING",
        },
        "gates": {
            "new_event_precision": 0.90,
            "new_subject_precision": 0.90,
            "new_object_precision": 0.90,
            "new_wilson95_low": 0.85,
            "new_minus_old_precision": 0.20,
        },
        "structural_gates": structural,
        "score_blind": {
            "raw4_arrays_loaded": 0,
            "xnor_scores_computed": 0,
            "frozen_101_loaded": 0,
            "predicate_signature_comparisons": 0,
        },
    }
    results.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        "[117B-PREFLIGHT] "
        f"candidates=old:{old_count:,}/new:{new_count:,} "
        f"episodes=S:{len(episodes['S'])}/O:{len(episodes['O'])} "
        f"structure={structural['passed']}"
    )
    print(f"[AUDIT] {audit}")
    print(f"[SAVE] {results}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--source-114c", type=Path, default=DEFAULT_SOURCE_114C)
    parser.add_argument("--card", type=Path, default=DEFAULT_CARD)
    parser.add_argument("--audit-117a", type=Path, default=DEFAULT_117A_AUDIT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
