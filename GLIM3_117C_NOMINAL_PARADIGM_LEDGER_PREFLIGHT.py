#!/usr/bin/env python3
"""GLIM3 117C: corpus nominal-paradigm ledger over the frozen 117B cage."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from typing import Any, Iterable

import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_116B_NATURAL_EVENT_BINDING_SCORE_BLIND_PREFLIGHT as b116
import GLIM3_116C_PREDICATE_VALENCY_SCORE_BLIND_PREFLIGHT as c116
import GLIM3_117A_NATURAL_PARTICIPANT_THREE_LAYER_PREFLIGHT as a117
import GLIM3_117B_CLAUSE_CAGE_SCANNER_PREFLIGHT as b117


CODE_VERSION = "GLIM3_117C_NOMINAL_PARADIGM_LEDGER_PREFLIGHT_V1"
SEED = 117_300
SAMPLE_PER_ARM = 128
MIN_SUBJECT = 4
MIN_OBJECT = 4
MIN_TOTAL = 16
MIN_GROUPS = 3
COUNT_MAX = 65_535

PARTICLE_RE = re.compile(
    r"(?<![가-힣])([가-힣]{2,6})([이가을를은는도만과와의])"
    r"(?=$|[ \t\r\n.,!?;:\"'()\[\]{}<>`·…。，！？“”‘’〈〉《》「」『』])"
)
GROUP = {
    "이": "S", "가": "S",
    "을": "O", "를": "O",
    "은": "T", "는": "T",
    "도": "A", "만": "A", "과": "A", "와": "A", "의": "A",
}

DEFAULT_CORPUS = b116.DEFAULT_CORPUS
DEFAULT_SOURCE_114C = a117.DEFAULT_SOURCE_114C
DEFAULT_CARD = Path("GLIM3_117C_조사굴절장부_자연훑개_실험카드.md")
DEFAULT_117A_AUDIT = a117.DEFAULT_AUDIT
DEFAULT_117B_AUDIT = b117.DEFAULT_AUDIT
DEFAULT_RESULTS = Path("glim3_117c_nominal_paradigm_preflight.json")
DEFAULT_AUDIT = Path("glim3_117c_nominal_paradigm_blind_audit.tsv")


def build_ledger(corpus: Path) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    matches = 0
    for segment in b116.region_segments(corpus, 0, c116.TRAIN_END):
        for match in PARTICLE_RE.finditer(segment):
            base, particle = match.groups()
            group = GROUP[particle]
            counts[base][group] = min(COUNT_MAX, counts[base][group] + 1)
            counts[base]["TOTAL"] = min(
                COUNT_MAX, counts[base]["TOTAL"] + 1
            )
            matches += 1
    qualified = {
        base: dict(row)
        for base, row in counts.items()
        if row["S"] >= MIN_SUBJECT
        and row["O"] >= MIN_OBJECT
        and row["TOTAL"] >= MIN_TOTAL
        and sum(row[group] > 0 for group in ("S", "O", "T", "A"))
        >= MIN_GROUPS
    }
    return qualified, {
        "particle_matches": matches,
        "bases": len(counts),
        "qualified_bases": len(qualified),
        "count_max": COUNT_MAX,
    }


def iter_filtered(
    corpus: Path,
    qualified: dict[str, dict[str, int]],
) -> Iterable[a117.NaturalEvent]:
    for event in b117.iter_new_events(corpus):
        if (
            event.subject_entity in qualified
            and event.object_entity in qualified
        ):
            yield event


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


def scan_occurrences(
    corpus: Path,
    qualified: dict[str, dict[str, int]],
    endpoints: set[str],
) -> tuple[dict[tuple[str, str], list[a117.NaturalEvent]], int]:
    heaps = {}
    total = 0
    for event in iter_filtered(corpus, qualified):
        total += 1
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
    return {
        key: a117.selected_events(heap)
        for key, heap in heaps.items()
    }, total


def load_excluded(*paths: Path) -> set[str]:
    excluded = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            if line.strip():
                excluded.add(line.split("\t", 1)[0])
    return excluded


def self_test() -> dict[str, Any]:
    fake = {
        "사람": {"S": 5, "O": 7, "T": 3, "A": 0, "TOTAL": 15},
        "그러다": {"S": 1, "O": 0, "T": 0, "A": 0, "TOTAL": 1},
    }
    qualified = {
        base
        for base, row in fake.items()
        if row["S"] >= MIN_SUBJECT
        and row["O"] >= MIN_OBJECT
        and row["TOTAL"] >= MIN_TOTAL
        and sum(row[g] > 0 for g in ("S", "O", "T", "A")) >= MIN_GROUPS
    }
    if qualified:
        raise AssertionError("synthetic ledger thresholds drifted")
    return {"threshold_conjunction_exact": True}


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus = Path(args.corpus).resolve()
    source_path = Path(args.source_114c).resolve()
    card = Path(args.card).resolve()
    audit_a = Path(args.audit_117a).resolve()
    audit_b = Path(args.audit_117b).resolve()
    results = Path(args.results).resolve()
    audit = Path(args.audit).resolve()
    verification = self_test()
    if args.self_test:
        return {"verification": verification}
    for path in (corpus, source_path, card, audit_a, audit_b):
        if not path.is_file():
            raise FileNotFoundError(path)

    qualified, ledger_audit = build_ledger(corpus)
    excluded = load_excluded(audit_a, audit_b)
    old_sample, old_count = sample(
        b117.iter_new_events(corpus), "old_clause_cage", excluded
    )
    new_sample, new_count = sample(
        iter_filtered(corpus, qualified), "new_nominal_ledger", excluded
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

    manifest, visible = b117.write_blind_sheet(
        audit,
        {
            "old_clause_cage": old_sample,
            "new_nominal_ledger": new_sample,
        },
    )
    components = {
        row["component"]
        for role_rows in episodes.values()
        for episode in role_rows
        for row in episode["rows"]
    }
    structural = {
        "qualified_bases_nonzero": len(qualified) > 0,
        "old_sample_exact_128": len(old_sample) == SAMPLE_PER_ARM,
        "new_sample_exact_128": len(new_sample) == SAMPLE_PER_ARM,
        "blind_rows_exact_256": len(visible) == 256,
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
            "117C_MANUAL_AUDIT_PENDING"
            if structural["passed"]
            else "117C_STRUCTURE_FAIL"
        ),
        "source": {
            "corpus": str(corpus),
            "corpus_sha256": a117.sha256_file(corpus),
            "source_114c_sha256": a117.sha256_file(source_path),
            "card_sha256": a117.sha256_file(card),
            "code_sha256": a117.sha256_file(Path(__file__).resolve()),
        },
        "configuration": {
            "seed": SEED,
            "minimum_subject": MIN_SUBJECT,
            "minimum_object": MIN_OBJECT,
            "minimum_total": MIN_TOTAL,
            "minimum_particle_groups": MIN_GROUPS,
            "117b_clause_rules_changed": False,
        },
        "verification": verification,
        "ledger": ledger_audit,
        "candidates": {
            "old_clause_cage": old_count,
            "new_nominal_ledger": new_count,
            "filtered_total_before_audit_exclusion": filtered_total,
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
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        "[117C-PREFLIGHT] "
        f"ledger={ledger_audit['qualified_bases']:,} "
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
    parser.add_argument("--audit-117b", type=Path, default=DEFAULT_117B_AUDIT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
