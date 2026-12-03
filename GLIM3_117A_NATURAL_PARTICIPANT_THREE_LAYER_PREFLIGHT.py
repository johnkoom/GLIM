#!/usr/bin/env python3
"""GLIM3 117A: score-blind natural participant-event preflight.

This stage opens neither raw4 signatures nor frozen-101 logits.  It freezes
natural S/O event candidates, same-role participant episodes, deranged
controls, and a manual write-precision audit sheet.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import heapq
import json
from pathlib import Path
import random
import re
import time
from typing import Any, Iterable

import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_116B_NATURAL_EVENT_BINDING_SCORE_BLIND_PREFLIGHT as b116
import GLIM3_116C_PREDICATE_VALENCY_SCORE_BLIND_PREFLIGHT as c116


CODE_VERSION = "GLIM3_117A_NATURAL_PARTICIPANT_THREE_LAYER_PREFLIGHT_V1"
SEED = 117_100
EPISODE_WIDTH = 8
CONTROL_COUNT = 32
AUDIT_SAMPLE_SIZE = 256
MAX_OCCURRENCES_PER_TARGET_ROLE = 8
MIN_COMPONENTS = 8
MIN_EPISODES_PER_ROLE = 16

DEFAULT_CORPUS = b116.DEFAULT_CORPUS
DEFAULT_SOURCE_114C = Path(
    "glim3_114c_raw4_gleom_relation_scale_results.json"
)
DEFAULT_CARD = Path("GLIM3_117A_자연참여자_3층환류_실험카드.md")
DEFAULT_RESULTS = Path(
    "glim3_117a_natural_participant_three_layer_preflight.json"
)
DEFAULT_AUDIT = Path(
    "glim3_117a_write_precision_manual_audit.tsv"
)


@dataclass(frozen=True)
class NaturalEvent:
    event_id: str
    sentence: str
    subject_surface: str
    object_surface: str
    subject_entity: str
    object_entity: str
    predicate: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def stable_int(*parts: object) -> int:
    payload = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")


def normalize_sentence(sentence: str) -> str:
    return re.sub(r"\s+", " ", sentence).strip()


def scan_sentence(sentence: str) -> NaturalEvent | None:
    """Reuse the 116C particle/terminal-word rule while retaining source text."""
    subject: tuple[str, str, int] | None = None
    object_: tuple[str, str, int] | None = None
    for match in b116.MENTION_RE.finditer(sentence):
        entity = match.group(1)
        particle = match.group(2)
        if entity in b116.EXCLUDED_ENTITIES:
            continue
        payload = (entity + particle, entity, match.end())
        if particle in ("이", "가"):
            subject = payload
        else:
            object_ = payload
    if subject is None or object_ is None:
        return None
    tail_start = max(subject[2], object_[2])
    predicates = [
        match.group(1)
        for match in c116.WORD_RE.finditer(sentence, tail_start)
    ]
    if not predicates:
        return None
    predicate = predicates[-1]
    if predicate in (
        subject[0],
        object_[0],
        subject[1],
        object_[1],
    ):
        return None
    clean = normalize_sentence(sentence)
    event_id = hashlib.sha256(
        (
            f"{clean}\x1f{subject[0]}\x1f{object_[0]}"
            f"\x1f{predicate}"
        ).encode("utf-8")
    ).hexdigest()[:20]
    return NaturalEvent(
        event_id=event_id,
        sentence=clean,
        subject_surface=subject[0],
        object_surface=object_[0],
        subject_entity=subject[1],
        object_entity=object_[1],
        predicate=predicate,
    )


def iter_heldout_events(corpus_path: Path) -> Iterable[NaturalEvent]:
    seen: set[str] = set()
    for segment in b116.region_segments(
        corpus_path, c116.HOLDOUT_START, c116.HOLDOUT_END
    ):
        for sentence in b116.CLOSE_RE.split(segment):
            event = scan_sentence(sentence)
            if event is None or event.event_id in seen:
                continue
            seen.add(event.event_id)
            yield event


def keep_smallest(
    heap: list[tuple[int, str, NaturalEvent]],
    limit: int,
    rank: int,
    event: NaturalEvent,
) -> None:
    """Keep the deterministically smallest ranks in a max-heap."""
    item = (-rank, event.event_id, event)
    if len(heap) < limit:
        heapq.heappush(heap, item)
        return
    if item > heap[0]:
        heapq.heapreplace(heap, item)


def selected_events(
    heap: list[tuple[int, str, NaturalEvent]],
) -> list[NaturalEvent]:
    return [
        item[2]
        for item in sorted(
            heap,
            key=lambda item: (-item[0], item[1]),
        )
    ]


def scan_natural_events(
    corpus_path: Path,
    endpoints: set[str],
) -> tuple[
    list[NaturalEvent],
    dict[tuple[str, str], list[NaturalEvent]],
    dict[str, Any],
]:
    audit_heap: list[tuple[int, str, NaturalEvent]] = []
    occurrence_heaps: dict[
        tuple[str, str], list[tuple[int, str, NaturalEvent]]
    ] = {}
    events_seen = 0
    endpoint_role_occurrences = 0
    unique_predicates: set[str] = set()
    for event in iter_heldout_events(corpus_path):
        events_seen += 1
        unique_predicates.add(event.predicate)
        keep_smallest(
            audit_heap,
            AUDIT_SAMPLE_SIZE,
            stable_int(SEED, "audit", event.event_id),
            event,
        )
        for role, entity in (
            ("S", event.subject_entity),
            ("O", event.object_entity),
        ):
            if entity not in endpoints:
                continue
            endpoint_role_occurrences += 1
            heap = occurrence_heaps.setdefault((entity, role), [])
            keep_smallest(
                heap,
                MAX_OCCURRENCES_PER_TARGET_ROLE,
                stable_int(SEED, "occurrence", entity, role, event.event_id),
                event,
            )
    occurrences = {
        key: selected_events(heap)
        for key, heap in occurrence_heaps.items()
    }
    return selected_events(audit_heap), occurrences, {
        "events_seen": events_seen,
        "unique_predicates": len(unique_predicates),
        "endpoint_role_occurrences": endpoint_role_occurrences,
        "endpoint_role_cells": len(occurrences),
        "endpoints_with_subject_occurrence": len(
            {endpoint for endpoint, role in occurrences if role == "S"}
        ),
        "endpoints_with_object_occurrence": len(
            {endpoint for endpoint, role in occurrences if role == "O"}
        ),
    }


def known_near_set(
    pairs: list[tuple[str, str]],
) -> set[frozenset[str]]:
    return {frozenset(pair) for pair in pairs}


def build_role_episodes(
    role: str,
    eligible: list[d114.DirectedRelation],
    occurrences: dict[tuple[str, str], list[NaturalEvent]],
    known_near: set[frozenset[str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    episodes: list[dict[str, Any]] = []
    skipped_anchors: list[int] = []
    used_keys: set[tuple[int, ...]] = set()
    for anchor in eligible:
        built: list[d114.DirectedRelation] | None = None
        for attempt in range(10_000):
            rng = random.Random(
                SEED
                + (0 if role == "S" else 1_000_000_007)
                + anchor.directed_id * 1_000_003
                + attempt * 9_973
            )
            pool = [
                row
                for row in eligible
                if row.directed_id != anchor.directed_id
            ]
            rng.shuffle(pool)
            selected = [anchor]
            for candidate in pool:
                if d114.compatible_episode_row(
                    selected, candidate, known_near
                ):
                    selected.append(candidate)
                    if len(selected) == EPISODE_WIDTH:
                        break
            if len(selected) != EPISODE_WIDTH:
                continue
            rng.shuffle(selected)
            key = tuple(row.directed_id for row in selected)
            if key in used_keys:
                continue
            built = selected
            used_keys.add(key)
            break
        if built is None:
            skipped_anchors.append(anchor.directed_id)
            continue
        rows: list[dict[str, Any]] = []
        for row in built:
            options = occurrences[(row.target, role)]
            occurrence = options[
                stable_int(
                    SEED,
                    "episode-occurrence",
                    role,
                    anchor.directed_id,
                    row.directed_id,
                )
                % len(options)
            ]
            rows.append(
                {
                    "directed_id": row.directed_id,
                    "query": row.query,
                    "target": row.target,
                    "component": row.component,
                    "role": role,
                    "event": asdict(occurrence),
                }
            )
        controls = d114.build_derangements(
            EPISODE_WIDTH,
            CONTROL_COUNT,
            SEED
            + 70_000
            + (0 if role == "S" else 10_000_000)
            + anchor.directed_id * 131,
        )
        episodes.append(
            {
                "episode_id": len(episodes),
                "anchor_id": anchor.directed_id,
                "role": role,
                "rows": rows,
                "controls": [list(control) for control in controls],
            }
        )
    components = {
        row.component
        for row in eligible
    }
    fixed_points = sum(
        index == mapped
        for episode in episodes
        for control in episode["controls"]
        for index, mapped in enumerate(control)
    )
    return episodes, {
        "eligible_directed_pairs": len(eligible),
        "eligible_components": len(components),
        "episodes": len(episodes),
        "queries": len(episodes) * EPISODE_WIDTH,
        "skipped_anchor_ids": skipped_anchors,
        "control_fixed_points": fixed_points,
        "manifest_sha256": canonical_json_sha256(episodes),
    }


def write_manual_audit(
    path: Path,
    events: list[NaturalEvent],
) -> None:
    columns = (
        "audit_id",
        "sentence",
        "subject_surface",
        "object_surface",
        "predicate",
        "same_clause_0_or_1",
        "actual_subject_0_or_1",
        "actual_object_0_or_1",
        "predicate_closes_event_0_or_1",
        "notes",
    )
    rows = ["\t".join(columns)]
    for event in events:
        values = (
            event.event_id,
            event.sentence.replace("\t", " "),
            event.subject_surface,
            event.object_surface,
            event.predicate,
            "",
            "",
            "",
            "",
            "",
        )
        rows.append("\t".join(values))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def self_test() -> dict[str, Any]:
    good = scan_sentence("민준이가 신문을 읽었다")
    if good is None:
        raise AssertionError("natural scanner missed synthetic S/O/P event")
    if (
        good.subject_surface,
        good.object_surface,
        good.predicate,
    ) != ("민준이가", "신문을", "읽었다"):
        raise AssertionError(f"scanner drifted: {good}")
    if scan_sentence("민준이는 신문을 읽었다") is not None:
        raise AssertionError("unsupported topic particle entered S/O scanner")
    controls = d114.build_derangements(8, 32, SEED)
    if any(
        index == mapped
        for control in controls
        for index, mapped in enumerate(control)
    ):
        raise AssertionError("derangement self-test has a fixed point")
    return {
        "synthetic_event_exact": True,
        "unsupported_topic_particle_rejected": True,
        "derangement_fixed_points": 0,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    corpus_path = Path(args.corpus).resolve()
    source_path = Path(args.source_114c).resolve()
    card_path = Path(args.card).resolve()
    results_path = Path(args.results).resolve()
    audit_path = Path(args.audit).resolve()
    verification = self_test()
    if args.self_test:
        return {"verification": verification}
    for path in (corpus_path, source_path, card_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    source = d114.load_114c_result(source_path)
    pairs = d114.frozen_pairs_from_result(source)
    directed, relation_audit = d114.directed_relations(pairs)
    endpoints = {word for pair in pairs for word in pair}

    audit_events, occurrences, scan_audit = scan_natural_events(
        corpus_path, endpoints
    )
    known_near = known_near_set(pairs)
    episodes: dict[str, list[dict[str, Any]]] = {}
    episode_audit: dict[str, dict[str, Any]] = {}
    for role in ("S", "O"):
        eligible = [
            row
            for row in directed
            if (row.target, role) in occurrences
        ]
        episodes[role], episode_audit[role] = build_role_episodes(
            role, eligible, occurrences, known_near
        )

    write_manual_audit(audit_path, audit_events)
    eligible_components = {
        row["component"]
        for role_episodes in episodes.values()
        for episode in role_episodes
        for row in episode["rows"]
    }
    structural_gates = {
        "source_114c_pass": (
            source.get("verdict") == "RAW4_GLEOM_RELATION_SCALE_PASS"
        ),
        "pair_list_hash_exact": (
            d114.canonical_pair_hash(pairs)
            == d114.EXPECTED_PAIR_LIST_SHA256
        ),
        "audit_sample_exact_256": len(audit_events) == AUDIT_SAMPLE_SIZE,
        "usable_components_ge_8": len(eligible_components) >= MIN_COMPONENTS,
        "subject_episodes_ge_16": (
            len(episodes["S"]) >= MIN_EPISODES_PER_ROLE
        ),
        "object_episodes_ge_16": (
            len(episodes["O"]) >= MIN_EPISODES_PER_ROLE
        ),
        "episode_width_exact_8": all(
            len(episode["rows"]) == EPISODE_WIDTH
            for role_episodes in episodes.values()
            for episode in role_episodes
        ),
        "controls_exact_32": all(
            len(episode["controls"]) == CONTROL_COUNT
            for role_episodes in episodes.values()
            for episode in role_episodes
        ),
        "control_fixed_points_zero": all(
            episode_audit[role]["control_fixed_points"] == 0
            for role in ("S", "O")
        ),
        "predicate_excluded_from_relation_score": True,
        "raw4_scores_opened_zero": True,
        "frozen_101_loaded_zero": True,
        "trigger_105b_used_zero": True,
    }
    structural_gates["passed"] = all(structural_gates.values())
    manual_gate = {
        "status": "PENDING",
        "required_rows": AUDIT_SAMPLE_SIZE,
        "required_fields": [
            "same_clause_0_or_1",
            "actual_subject_0_or_1",
            "actual_object_0_or_1",
            "predicate_closes_event_0_or_1",
        ],
        "event_precision_gate": 0.90,
        "subject_precision_gate": 0.90,
        "object_precision_gate": 0.90,
        "wilson_95_low_gate": 0.85,
    }
    result = {
        "code_version": CODE_VERSION,
        "verdict": (
            "WRITE_AUDIT_PENDING"
            if structural_gates["passed"]
            else "WRITE_PREFLIGHT_STRUCTURE_FAIL"
        ),
        "purpose": (
            "Freeze natural participant event writes and same-role "
            "114D evaluation episodes without opening meaning scores."
        ),
        "three_layer_boundary": {
            "write": (
                "Predicate brackets the event and assigns S/O drawers."
            ),
            "read": (
                "Participant noun signatures compare only with the same "
                "role drawer; predicate signatures are forbidden."
            ),
            "cash_in": (
                "Frozen-101 BPC/generation remains locked until write and "
                "read pass."
            ),
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "source_114c": str(source_path),
            "source_114c_sha256": sha256_file(source_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "preflight_code_sha256": sha256_file(Path(__file__).resolve()),
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "heldout_region": [c116.HOLDOUT_START, c116.HOLDOUT_END],
            "episode_width": EPISODE_WIDTH,
            "controls": CONTROL_COUNT,
            "audit_sample_size": AUDIT_SAMPLE_SIZE,
            "maximum_occurrences_per_target_role": (
                MAX_OCCURRENCES_PER_TARGET_ROLE
            ),
            "relation_marker": "participant noun raw4 signature",
            "predicate_role": "event bracket only",
        },
        "verification": verification,
        "frozen_relation_inventory": relation_audit,
        "scan": scan_audit,
        "episode_audit": episode_audit,
        "episodes": episodes,
        "manual_write_audit": {
            "path": str(audit_path),
            "sha256_before_labels": sha256_file(audit_path),
            **manual_gate,
        },
        "structural_gates": structural_gates,
        "score_blind": {
            "raw4_signature_arrays_loaded": 0,
            "xnor_scores_computed": 0,
            "frozen_101_checkpoint_loaded": 0,
            "bpc_or_generation_measured": 0,
            "predicate_signature_comparisons": 0,
        },
        "elapsed_seconds": time.time() - started,
    }
    results_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        "[117A-PREFLIGHT] "
        f"events={scan_audit['events_seen']:,} "
        f"endpoint-cells={scan_audit['endpoint_role_cells']:,} "
        f"episodes=S:{len(episodes['S'])}/O:{len(episodes['O'])} "
        f"components={len(eligible_components)} "
        f"structural-pass={structural_gates['passed']}"
    )
    print(f"[WRITE-AUDIT] pending={audit_path}")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument(
        "--source-114c", type=Path, default=DEFAULT_SOURCE_114C
    )
    parser.add_argument("--card", type=Path, default=DEFAULT_CARD)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
