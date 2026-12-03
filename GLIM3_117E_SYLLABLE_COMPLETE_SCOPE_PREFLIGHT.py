#!/usr/bin/env python3
"""GLIM3 117E: syllable-complete deterministic scope-state preflight."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable

import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_116B_NATURAL_EVENT_BINDING_SCORE_BLIND_PREFLIGHT as b116
import GLIM3_117A_NATURAL_PARTICIPANT_THREE_LAYER_PREFLIGHT as a117
import GLIM3_117B_CLAUSE_CAGE_SCANNER_PREFLIGHT as b117
import GLIM3_117C_NOMINAL_PARADIGM_LEDGER_PREFLIGHT as c117
import GLIM3_117D_SCOPE_GENERATION_SCANNER_PREFLIGHT as d117


CODE_VERSION = "GLIM3_117E_SYLLABLE_COMPLETE_SCOPE_PREFLIGHT_V1"
SEED = 117_500
SAMPLE_PER_ARM = 128

SCOPE_WORD_RE = re.compile(
    r"(?<![가-힣])([가-힣]{1,12})"
    r"(?=$|[ \t\r\n.,!?;:\"'()\[\]{}<>`·…。，！？“”‘’〈〉《》「」『』])"
)
COMPLETE_SUFFIXES = tuple(dict.fromkeys(
    d117.DEPENDENT_SUFFIXES
    + ("하여", "해", "아", "어", "여", "니")
))
DEPENDENCY_STEMS = (
    "것", "때", "경우", "후", "뒤", "바람", "점", "채",
)
DEPENDENCY_EXACT = {
    "전", "전에", "전까지", "전에도", "전부터",
}
NOMINALIZER_ENDS = ("기", "지")
CONNECTIVE_AMBIGUITY_ENDS = ("아", "어")

DEFAULT_CORPUS = b116.DEFAULT_CORPUS
DEFAULT_SOURCE_114C = a117.DEFAULT_SOURCE_114C
DEFAULT_CARD = Path("GLIM3_117E_음절완전절상태_자연훑개_실험카드.md")
DEFAULT_117A_AUDIT = a117.DEFAULT_AUDIT
DEFAULT_PRIOR_RESULTS = (
    b117.DEFAULT_RESULTS,
    c117.DEFAULT_RESULTS,
    d117.DEFAULT_RESULTS,
)
DEFAULT_RESULTS = Path("glim3_117e_syllable_complete_scope_preflight.json")
DEFAULT_AUDIT = Path("glim3_117e_syllable_complete_scope_blind_audit.tsv")
DEFAULT_LEDGER_CACHE = Path("glim3_117e_qualified_nominal_bases.json")


def dependency_gate(word: str) -> bool:
    if word in DEPENDENCY_EXACT:
        return True
    return word.startswith(DEPENDENCY_STEMS)


def is_complete_scope_gate(word: str) -> bool:
    if dependency_gate(word):
        return True
    if word.endswith(COMPLETE_SUFFIXES):
        return True
    return d117.final_jong_index(word) in (
        d117.JONG_NIEUN, d117.JONG_RIEUL
    )


def event_spans(event: a117.NaturalEvent) -> tuple[Any, Any, Any]:
    mentions = list(b116.MENTION_RE.finditer(event.sentence))
    subjects = [
        match for match in mentions
        if match.group(0) == event.subject_surface
        and match.group(1) == event.subject_entity
    ]
    objects = [
        match for match in mentions
        if match.group(0) == event.object_surface
        and match.group(1) == event.object_entity
    ]
    predicates = [
        match for match in SCOPE_WORD_RE.finditer(event.sentence)
        if match.group(1) == event.predicate
        and objects and match.start() >= objects[0].end()
    ]
    if len(subjects) != 1 or len(objects) != 1 or not predicates:
        raise AssertionError(f"frozen event span drift: {event.event_id}")
    return subjects[0], objects[0], predicates[-1]


def participant_form_audit(event: a117.NaturalEvent) -> dict[str, Any]:
    nominalized = {
        role: entity
        for role, entity in (
            ("S", event.subject_entity),
            ("O", event.object_entity),
        )
        if entity.endswith(NOMINALIZER_ENDS)
    }
    subject_connective_collision = (
        event.subject_surface.endswith("가")
        and event.subject_entity.endswith(CONNECTIVE_AMBIGUITY_ENDS)
    )
    return {
        "passed": not nominalized and not subject_connective_collision,
        "nominalized_participants": nominalized,
        "subject_connective_collision": subject_connective_collision,
    }


def complete_scope_audit(event: a117.NaturalEvent) -> dict[str, Any]:
    subject, object_, predicate = event_spans(event)
    between_s_o = [
        match.group(1)
        for match in SCOPE_WORD_RE.finditer(
            event.sentence, subject.end(), object_.start()
        )
    ]
    between_o_p = [
        match.group(1)
        for match in SCOPE_WORD_RE.finditer(
            event.sentence, object_.end(), predicate.start()
        )
    ]
    gates_s_o = [
        word for word in between_s_o if is_complete_scope_gate(word)
    ]
    gates_o_p = [
        word for word in between_o_p if is_complete_scope_gate(word)
    ]
    demoters = [
        word for word in between_o_p
        if word.endswith(d117.OBJECT_DEMOTERS)
    ]
    participant = participant_form_audit(event)
    return {
        "passed": (
            not gates_s_o and not gates_o_p and not demoters
            and participant["passed"]
        ),
        "gates_subject_to_object": gates_s_o,
        "gates_object_to_predicate": gates_o_p,
        "object_demoters": demoters,
        "participant_form": participant,
    }


def iter_complete_filtered(
    corpus: Path,
    qualified: dict[str, dict[str, int]],
) -> Iterable[a117.NaturalEvent]:
    for event in c117.iter_filtered(corpus, qualified):
        if complete_scope_audit(event)["passed"]:
            yield event


def load_prior_event_ids(
    audit_117a: Path,
    prior_results: tuple[Path, ...],
) -> set[str]:
    import csv

    with audit_117a.open("r", encoding="utf-8", newline="") as source:
        event_ids = {
            row["audit_id"]
            for row in csv.DictReader(source, delimiter="\t")
        }
    for path in prior_results:
        payload = json.loads(path.read_text(encoding="utf-8"))
        event_ids.update(
            row["event_id"]
            for row in payload["blind_audit"]["manifest"]
        )
    return event_ids


def sample(
    events: Iterable[a117.NaturalEvent],
    arm: str,
    excluded: set[str],
) -> tuple[list[a117.NaturalEvent], int]:
    heap = []
    count = 0
    for event in events:
        if event.event_id in excluded:
            continue
        count += 1
        a117.keep_smallest(
            heap,
            SAMPLE_PER_ARM,
            a117.stable_int(SEED, arm, event.event_id),
            event,
        )
    return a117.selected_events(heap), count


def blind_id(arm: str, event_id: str) -> str:
    return hashlib.sha256(
        f"{SEED}\x1f{arm}\x1f{event_id}".encode("utf-8")
    ).hexdigest()[:20]


def write_blind_sheet(
    path: Path,
    arms: dict[str, list[a117.NaturalEvent]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    manifest = []
    visible = []
    for arm, events in arms.items():
        for event in events:
            row_id = blind_id(arm, event.event_id)
            manifest.append(
                {"blind_id": row_id, "arm": arm, "event_id": event.event_id}
            )
            visible.append({"blind_id": row_id, **asdict(event)})
    visible.sort(
        key=lambda row: a117.stable_int(SEED, "shuffle", row["blind_id"])
    )
    columns = (
        "blind_id", "sentence", "subject_surface", "object_surface", "predicate",
        "same_clause_0_or_1", "actual_subject_0_or_1",
        "actual_object_0_or_1", "finite_predicate_0_or_1", "notes",
    )
    lines = ["\t".join(columns)]
    for row in visible:
        lines.append(
            "\t".join(
                (
                    row["blind_id"], row["sentence"].replace("\t", " "),
                    row["subject_surface"], row["object_surface"],
                    row["predicate"], "", "", "", "", "",
                )
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest, visible


def scan_occurrences(
    corpus: Path,
    qualified: dict[str, dict[str, int]],
    endpoints: set[str],
) -> tuple[dict[tuple[str, str], list[a117.NaturalEvent]], int]:
    heaps = {}
    total = 0
    for event in iter_complete_filtered(corpus, qualified):
        total += 1
        for role, entity in (
            ("S", event.subject_entity), ("O", event.object_entity)
        ):
            if entity not in endpoints:
                continue
            heap = heaps.setdefault((entity, role), [])
            a117.keep_smallest(
                heap, a117.MAX_OCCURRENCES_PER_TARGET_ROLE,
                a117.stable_int(SEED, "endpoint", entity, role, event.event_id),
                event,
            )
    return {
        key: a117.selected_events(heap) for key, heap in heaps.items()
    }, total


def save_ledger_cache(
    path: Path,
    corpus_sha256: str,
    qualified: dict[str, dict[str, int]],
) -> None:
    payload = {
        "format": "GLIM3_117C_QUALIFIED_NOMINAL_BASES_V1",
        "corpus_sha256": corpus_sha256,
        "thresholds": {
            "subject": c117.MIN_SUBJECT,
            "object": c117.MIN_OBJECT,
            "total": c117.MIN_TOTAL,
            "groups": c117.MIN_GROUPS,
        },
        "bases": sorted(qualified),
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def self_test() -> dict[str, Any]:
    for word in ("올", "된", "할", "방문하여", "숙여", "던져주니"):
        if not is_complete_scope_gate(word):
            raise AssertionError(f"scope gate missed: {word}")
    good = b117.scan_clause("민준이가 신문을 읽었다")
    short_gate = b117.scan_clause("사람이 인사를 할 때 다음과 같이 한다")
    nominalized = b117.scan_clause("목표가 어디에 있는지를 암시한다")
    connective = b117.scan_clause("집으로 돌아가 총알을 넣었다")
    if good is None or not complete_scope_audit(good)["passed"]:
        raise AssertionError("simple clause rejected")
    for event in (short_gate, nominalized, connective):
        if event is None or complete_scope_audit(event)["passed"]:
            raise AssertionError("registered failure class survived")
    return {
        "one_syllable_gates_seen": True,
        "general_connective_surfaces_seen": True,
        "nominalized_participant_rejected": True,
        "connective_particle_collision_rejected": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus = Path(args.corpus).resolve()
    source_path = Path(args.source_114c).resolve()
    card = Path(args.card).resolve()
    audit_a = Path(args.audit_117a).resolve()
    prior_results = tuple(Path(path).resolve() for path in args.prior_results)
    results = Path(args.results).resolve()
    audit = Path(args.audit).resolve()
    cache = Path(args.ledger_cache).resolve()
    verification = self_test()
    if args.self_test:
        return {"verification": verification}
    for path in (corpus, source_path, card, audit_a, *prior_results):
        if not path.is_file():
            raise FileNotFoundError(path)

    qualified, ledger_audit = c117.build_ledger(corpus)
    corpus_sha256 = a117.sha256_file(corpus)
    save_ledger_cache(cache, corpus_sha256, qualified)
    excluded = load_prior_event_ids(audit_a, prior_results)
    new_sample, new_count = sample(
        iter_complete_filtered(corpus, qualified),
        "new_syllable_complete_scope", excluded,
    )
    old_excluded = excluded | {event.event_id for event in new_sample}
    old_sample, old_count = sample(
        d117.iter_scope_filtered(corpus, qualified),
        "old_scope_generation", old_excluded,
    )
    if len(old_sample) != SAMPLE_PER_ARM or len(new_sample) != SAMPLE_PER_ARM:
        raise RuntimeError("insufficient matched audit rows")

    source = d114.load_114c_result(source_path)
    pairs = d114.frozen_pairs_from_result(source)
    directed, relation_audit = d114.directed_relations(pairs)
    endpoints = {word for pair in pairs for word in pair}
    occurrences, filtered_total = scan_occurrences(
        corpus, qualified, endpoints
    )
    episodes = {}
    episode_audit = {}
    known_near = a117.known_near_set(pairs)
    for role in ("S", "O"):
        eligible = [
            row for row in directed if (row.target, role) in occurrences
        ]
        episodes[role], episode_audit[role] = a117.build_role_episodes(
            role, eligible, occurrences, known_near
        )
    manifest, visible = write_blind_sheet(
        audit,
        {
            "old_scope_generation": old_sample,
            "new_syllable_complete_scope": new_sample,
        },
    )
    prior_overlap = {row["event_id"] for row in manifest} & excluded
    arm_overlap = (
        {event.event_id for event in old_sample}
        & {event.event_id for event in new_sample}
    )
    components = {
        row["component"]
        for role_rows in episodes.values()
        for episode in role_rows
        for row in episode["rows"]
    }
    structural = {
        "old_sample_exact_128": len(old_sample) == SAMPLE_PER_ARM,
        "new_sample_exact_128": len(new_sample) == SAMPLE_PER_ARM,
        "blind_rows_exact_256": len(visible) == 256,
        "prior_event_overlap_zero": not prior_overlap,
        "between_arm_event_overlap_zero": not arm_overlap,
        "usable_components_ge_8": len(components) >= 8,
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
            "117E_MANUAL_AUDIT_PENDING"
            if structural["passed"] else "117E_STRUCTURE_FAIL"
        ),
        "source": {
            "corpus": str(corpus),
            "corpus_sha256": corpus_sha256,
            "source_114c_sha256": a117.sha256_file(source_path),
            "card_sha256": a117.sha256_file(card),
            "code_sha256": a117.sha256_file(Path(__file__).resolve()),
            "prior_result_sha256": {
                path.name: a117.sha256_file(path) for path in prior_results
            },
            "ledger_cache": str(cache),
            "ledger_cache_sha256": a117.sha256_file(cache),
        },
        "configuration": {
            "seed": SEED,
            "sample_per_arm": SAMPLE_PER_ARM,
            "scope_token_syllables": [1, 12],
            "complete_suffixes": list(COMPLETE_SUFFIXES),
            "dependency_stems": list(DEPENDENCY_STEMS),
            "dependency_exact": sorted(DEPENDENCY_EXACT),
            "nominalizer_ends": list(NOMINALIZER_ENDS),
            "connective_ambiguity_ends": list(CONNECTIVE_AMBIGUITY_ENDS),
            "prior_excluded_event_ids": len(excluded),
        },
        "verification": verification,
        "ledger": ledger_audit,
        "candidates": {
            "old_scope_after_exclusion": old_count,
            "new_complete_after_exclusion": new_count,
            "new_total_before_audit_exclusion": filtered_total,
        },
        "frozen_relation_inventory": relation_audit,
        "endpoint_role_cells": len(occurrences),
        "episode_audit": episode_audit,
        "episodes": episodes,
        "blind_audit": {
            "path": str(audit),
            "sha256_before_labels": a117.sha256_file(audit),
            "manifest": manifest,
            "status": "PENDING",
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
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "[117E-PREFLIGHT] "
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
    parser.add_argument(
        "--prior-results", nargs="+", type=Path,
        default=list(DEFAULT_PRIOR_RESULTS),
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--ledger-cache", type=Path, default=DEFAULT_LEDGER_CACHE)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
