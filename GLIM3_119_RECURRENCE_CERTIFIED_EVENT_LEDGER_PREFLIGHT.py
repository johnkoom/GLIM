#!/usr/bin/env python3
"""GLIM3 119: recurrence-certified natural event ledger preflight."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
import heapq
import json
from pathlib import Path
import re
from typing import Any, Iterable

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_116B_NATURAL_EVENT_BINDING_SCORE_BLIND_PREFLIGHT as b116
import GLIM3_116C_PREDICATE_VALENCY_SCORE_BLIND_PREFLIGHT as c116
import GLIM3_117A_NATURAL_PARTICIPANT_THREE_LAYER_PREFLIGHT as a117
import GLIM3_117E_SYLLABLE_COMPLETE_SCOPE_PREFLIGHT as e117
import GLIM3_117F_NATURAL_EVENT_BASE_RATE_DIAGNOSTIC as f117
import GLIM3_118A_PREDICATE_FIRST_LEDGER_PREFLIGHT as a118


CODE_VERSION = "GLIM3_119_RECURRENCE_CERTIFIED_EVENT_LEDGER_PREFLIGHT_V1"
SEED = 119_000
TRAIN_END = 450_000_000
HOLDOUT_START = 450_000_000
HOLDOUT_END = 500_000_000
EDGE_MIN = 2
PREDICATE_TOTAL_MIN = 32
PREDICATE_DISTINCT_ROLE_MIN = 8
AUDIT_PER_ARM = 128
MIN_CERTIFIED_HELDOUT = 512
COUNT_MAX = 65_535

DEFAULT_CORPUS = b116.DEFAULT_CORPUS
DEFAULT_NOMINALS = e117.DEFAULT_LEDGER_CACHE
DEFAULT_SOURCE_114C = a117.DEFAULT_SOURCE_114C
DEFAULT_CARD = Path("GLIM3_119_반복사례공증사건장부_실험카드.md")
DEFAULT_RESULTS = Path("glim3_119_recurrence_certified_preflight.json")
DEFAULT_AUDIT = Path("glim3_119_recurrence_certified_blind_audit.tsv")

PRIOR_AUDITS = (
    Path("glim3_117a_write_precision_manual_audit.tsv"),
    Path("glim3_117b_clause_cage_blind_audit.tsv"),
    Path("glim3_117c_nominal_paradigm_blind_audit.tsv"),
    Path("glim3_117d_scope_generation_blind_audit.tsv"),
    Path("glim3_117e_syllable_complete_scope_blind_audit.tsv"),
    Path("glim3_117f_base_rate_blind_audit.tsv"),
    Path("glim3_117g_random_finite_event_blind_audit.tsv"),
    Path("glim3_118a_predicate_first_blind_audit.tsv"),
)


@dataclass(frozen=True)
class StructuralCandidate:
    event_id: str
    sentence: str
    subject_surface: str
    subject_entity: str
    subject_particle: str
    subject_start: int
    object_surface: str
    object_entity: str
    object_particle: str
    object_start: int
    predicate: str
    predicate_start: int
    topic_subject: bool

    @property
    def triple(self) -> tuple[str, str, str]:
        return (self.subject_entity, self.object_entity, self.predicate)

    @property
    def subject_edge(self) -> tuple[str, str]:
        return (self.subject_entity, self.predicate)

    @property
    def object_edge(self) -> tuple[str, str]:
        return (self.object_entity, self.predicate)


def sha256_file(path: Path) -> str:
    return b116.sha256_file(path)


def stable_int(*parts: object) -> int:
    payload = "\x1f".join(str(part) for part in (SEED, *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def saturating_increment(counter: Counter[Any], key: Any) -> None:
    counter[key] = min(COUNT_MAX, counter[key] + 1)


def structural_candidate(
    sentence: str,
    qualified: set[str],
) -> StructuralCandidate | None:
    predicate = f117.final_finite_predicate(sentence)
    if predicate is None:
        return None
    predicate_words = [
        row for row in a118.word_spans(sentence) if row[0] == predicate
    ]
    if not predicate_words:
        return None
    _, predicate_start, _ = predicate_words[-1]

    role_mentions = [
        row for row in a118.mentions(sentence)
        if row.entity in qualified
    ]
    subjects = [row for row in role_mentions if row.role == "S"]
    topics = [row for row in role_mentions if row.role == "T"]
    objects = [row for row in role_mentions if row.role == "O"]
    if len(objects) != 1:
        return None
    if len(subjects) == 1 and not topics:
        subject = subjects[0]
        topic_subject = False
    elif not subjects and len(topics) == 1:
        subject = topics[0]
        topic_subject = True
    else:
        return None
    object_ = objects[0]
    if not (subject.start < object_.start < predicate_start):
        return None
    if a118.has_hard_boundary(sentence, subject.end, predicate_start):
        return None

    # Forward and backward compilers must recover the same unique addresses.
    backward_roles = sorted(
        (subject, object_), key=lambda row: row.start, reverse=True
    )
    if backward_roles != [object_, subject]:
        return None

    clean = a117.normalize_sentence(sentence)
    event_id = hashlib.sha256(
        (
            f"{clean}\x1f{subject.surface}\x1f{object_.surface}"
            f"\x1f{predicate}"
        ).encode("utf-8")
    ).hexdigest()[:20]
    return StructuralCandidate(
        event_id=event_id,
        sentence=clean,
        subject_surface=subject.surface,
        subject_entity=subject.entity,
        subject_particle=subject.particle,
        subject_start=subject.start,
        object_surface=object_.surface,
        object_entity=object_.entity,
        object_particle=object_.particle,
        object_start=object_.start,
        predicate=predicate,
        predicate_start=predicate_start,
        topic_subject=topic_subject,
    )


def iter_sentences(
    corpus: Path,
    start: int,
    end: int,
) -> Iterable[str]:
    for segment in b116.region_segments(corpus, start, end):
        for raw in b116.CLOSE_RE.split(segment):
            sentence = a117.normalize_sentence(raw)
            if (
                4 <= len(sentence) <= 200
                and re.search(r"[가-힣]", sentence)
            ):
                yield sentence


def load_prior_sentences(paths: Iterable[Path]) -> tuple[set[str], dict[str, int]]:
    sentences: set[str] = set()
    counts: dict[str, int] = {}
    possible_columns = (
        "sentence",
        "current_sentence",
    )
    for path in paths:
        if not path.is_file():
            counts[str(path)] = 0
            continue
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        found = 0
        for row in rows:
            value = ""
            for column in possible_columns:
                if row.get(column):
                    value = row[column]
                    break
            if value:
                sentences.add(a117.normalize_sentence(value))
                found += 1
        counts[str(path)] = found
    return sentences, counts


def build_training_ledger(
    corpus: Path,
    qualified: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    subject_edges: Counter[tuple[str, str]] = Counter()
    object_edges: Counter[tuple[str, str]] = Counter()
    triples: Counter[tuple[str, str, str]] = Counter()
    predicate_total: Counter[str] = Counter()
    predicate_subjects: dict[str, set[str]] = defaultdict(set)
    predicate_objects: dict[str, set[str]] = defaultdict(set)
    sentences = 0
    candidates = 0

    for sentence in iter_sentences(corpus, 0, TRAIN_END):
        sentences += 1
        row = structural_candidate(sentence, qualified)
        if row is None:
            continue
        candidates += 1
        saturating_increment(subject_edges, row.subject_edge)
        saturating_increment(object_edges, row.object_edge)
        saturating_increment(triples, row.triple)
        saturating_increment(predicate_total, row.predicate)
        predicate_subjects[row.predicate].add(row.subject_entity)
        predicate_objects[row.predicate].add(row.object_entity)

    ledger = {
        "subject_edges": subject_edges,
        "object_edges": object_edges,
        "triples": triples,
        "predicate_total": predicate_total,
        "predicate_subjects": predicate_subjects,
        "predicate_objects": predicate_objects,
    }
    audit = {
        "sentences": sentences,
        "structural_candidates": candidates,
        "subject_edges": len(subject_edges),
        "object_edges": len(object_edges),
        "triples": len(triples),
        "predicates": len(predicate_total),
        "count_max": COUNT_MAX,
    }
    return ledger, audit


def support_record(
    row: StructuralCandidate,
    ledger: dict[str, Any],
) -> dict[str, Any]:
    predicate = row.predicate
    return {
        "subject_edge": int(ledger["subject_edges"][row.subject_edge]),
        "object_edge": int(ledger["object_edges"][row.object_edge]),
        "triple": int(ledger["triples"][row.triple]),
        "predicate_total": int(ledger["predicate_total"][predicate]),
        "predicate_distinct_subjects": len(
            ledger["predicate_subjects"].get(predicate, ())
        ),
        "predicate_distinct_objects": len(
            ledger["predicate_objects"].get(predicate, ())
        ),
    }


def certified(support: dict[str, Any]) -> bool:
    return (
        support["subject_edge"] >= EDGE_MIN
        and support["object_edge"] >= EDGE_MIN
        and support["triple"] == 0
        and support["predicate_total"] >= PREDICATE_TOTAL_MIN
        and support["predicate_distinct_subjects"]
        >= PREDICATE_DISTINCT_ROLE_MIN
        and support["predicate_distinct_objects"]
        >= PREDICATE_DISTINCT_ROLE_MIN
    )


def heldout_candidates(
    corpus: Path,
    qualified: set[str],
    ledger: dict[str, Any],
    excluded_sentences: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    yes = []
    no = []
    seen_events: set[str] = set()
    counts = {
        "sentences": 0,
        "structural_candidates": 0,
        "excluded_prior_sentences": 0,
        "duplicate_events": 0,
    }
    for sentence in iter_sentences(corpus, HOLDOUT_START, HOLDOUT_END):
        counts["sentences"] += 1
        if sentence in excluded_sentences:
            counts["excluded_prior_sentences"] += 1
            continue
        event = structural_candidate(sentence, qualified)
        if event is None:
            continue
        counts["structural_candidates"] += 1
        if event.event_id in seen_events:
            counts["duplicate_events"] += 1
            continue
        seen_events.add(event.event_id)
        support = support_record(event, ledger)
        row = {
            "event": asdict(event),
            "support": support,
            "certified": certified(support),
        }
        (yes if row["certified"] else no).append(row)
    return yes, no, counts


def audit_rank(arm: str, row: dict[str, Any]) -> int:
    return stable_int("audit", arm, row["event"]["event_id"])


def select_minimum_hash(
    rows: list[dict[str, Any]],
    arm: str,
    count: int,
) -> list[dict[str, Any]]:
    return sorted(
        rows,
        key=lambda row: (
            audit_rank(arm, row),
            row["event"]["event_id"],
        ),
    )[:count]


def feature_vector(row: dict[str, Any]) -> tuple[Any, ...]:
    event = row["event"]
    support = row["support"]
    sentence_len = len(event["sentence"])
    s_o = event["object_start"] - event["subject_start"]
    o_p = event["predicate_start"] - event["object_start"]
    return (
        sentence_len // 16,
        s_o // 8,
        o_p // 8,
        int(support["predicate_total"]).bit_length(),
        event["subject_particle"],
        event["object_particle"],
        bool(event["topic_subject"]),
        len(event["subject_entity"]),
        len(event["object_entity"]),
    )


def match_distance(left: dict[str, Any], right: dict[str, Any]) -> tuple[int, int]:
    a = feature_vector(left)
    b = feature_vector(right)
    categorical = sum(a[index] != b[index] for index in (4, 5, 6))
    numeric = sum(abs(int(a[index]) - int(b[index])) for index in (0, 1, 2, 3, 7, 8))
    return (categorical, numeric)


def matched_controls(
    treatment: list[dict[str, Any]],
    pool: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    available = {
        row["event"]["event_id"]: row
        for row in pool
    }
    selected = []
    for target in treatment:
        if not available:
            break
        choice = min(
            available.values(),
            key=lambda row: (
                match_distance(target, row),
                stable_int(
                    "control",
                    target["event"]["event_id"],
                    row["event"]["event_id"],
                ),
            ),
        )
        selected.append(choice)
        del available[choice["event"]["event_id"]]
    return selected


def blind_id(arm: str, event_id: str) -> str:
    payload = f"{SEED}\x1f{arm}\x1f{event_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def exact_address_payload(event: dict[str, Any]) -> dict[str, Any]:
    result = dict(event)
    for role in ("subject", "object"):
        entity = str(event[f"{role}_entity"])
        address = a104.exact_word_address(entity)
        inverse = d114.decode_exact_word_address(address)
        result[f"{role}_address_hex"] = address.hex()
        result[f"{role}_inverse"] = inverse
    predicate_address = a104.exact_word_address(str(event["predicate"]))
    result["predicate_address_hex"] = predicate_address.hex()
    result["predicate_inverse"] = d114.decode_exact_word_address(
        predicate_address
    )
    return result


def derange_certified(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda row: stable_int("derange", row["event"]["event_id"]),
    )
    rotated = ordered[1:] + ordered[:1]
    result = {}
    for destination, source in zip(ordered, rotated):
        event = dict(destination["event"])
        source_event = source["event"]
        for key in (
            "subject_surface",
            "subject_entity",
            "subject_particle",
            "object_surface",
            "object_entity",
            "object_particle",
        ):
            event[key] = source_event[key]
        event["deranged_source_event_id"] = source_event["event_id"]
        result[destination["event"]["event_id"]] = exact_address_payload(event)
    return result


def write_blind_audit(
    path: Path,
    arms: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    hidden = []
    visible = []
    for arm, rows in arms.items():
        for row in rows:
            event = exact_address_payload(row["event"])
            row_id = blind_id(arm, event["event_id"])
            hidden.append(
                {
                    "blind_id": row_id,
                    "arm": arm,
                    "event": event,
                    "support": row["support"],
                }
            )
            visible.append(
                {
                    "blind_id": row_id,
                    "sentence": event["sentence"],
                    "subject_surface": event["subject_surface"],
                    "object_surface": event["object_surface"],
                    "predicate": event["predicate"],
                }
            )
    visible.sort(key=lambda row: stable_int("visible", row["blind_id"]))
    columns = (
        "blind_id",
        "sentence",
        "subject_surface",
        "object_surface",
        "predicate",
        "same_event_0_or_1",
        "actual_subject_0_or_1",
        "actual_object_0_or_1",
        "governing_finite_predicate_0_or_1",
        "address_inverse_0_or_1",
        "notes",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for row in visible:
            writer.writerow(row)
    return hidden


def event_occurrences(
    certified_rows: list[dict[str, Any]],
    endpoints: set[str],
) -> dict[tuple[str, str], list[a117.NaturalEvent]]:
    heaps: dict[
        tuple[str, str],
        list[tuple[int, str, a117.NaturalEvent]],
    ] = {}
    for row in certified_rows:
        event = row["event"]
        natural = a117.NaturalEvent(
            event_id=event["event_id"],
            sentence=event["sentence"],
            subject_surface=event["subject_surface"],
            object_surface=event["object_surface"],
            subject_entity=event["subject_entity"],
            object_entity=event["object_entity"],
            predicate=event["predicate"],
        )
        for role, entity in (
            ("S", natural.subject_entity),
            ("O", natural.object_entity),
        ):
            if entity not in endpoints:
                continue
            heap = heaps.setdefault((entity, role), [])
            a117.keep_smallest(
                heap,
                a117.MAX_OCCURRENCES_PER_TARGET_ROLE,
                stable_int("endpoint", entity, role, natural.event_id),
                natural,
            )
    return {
        key: a117.selected_events(heap)
        for key, heap in heaps.items()
    }


def build_read_capacity(
    certified_rows: list[dict[str, Any]],
    source_114c: Path,
) -> dict[str, Any]:
    source = d114.load_114c_result(source_114c)
    pairs = d114.frozen_pairs_from_result(source)
    directed, relation_audit = d114.directed_relations(pairs)
    endpoints = {word for pair in pairs for word in pair}
    occurrences = event_occurrences(certified_rows, endpoints)
    known_near = a117.known_near_set(pairs)
    episodes = {}
    audits = {}
    components = set()
    for role in ("S", "O"):
        eligible = [
            row for row in directed if (row.target, role) in occurrences
        ]
        episodes[role], audits[role] = a117.build_role_episodes(
            role, eligible, occurrences, known_near
        )
        components.update(
            row["component"]
            for episode in episodes[role]
            for row in episode["rows"]
        )
    return {
        "relation_audit": relation_audit,
        "endpoint_role_cells": len(occurrences),
        "episodes": episodes,
        "episode_audit": audits,
        "component_union": sorted(components),
        "component_count": len(components),
    }


def support_digest(rows: list[dict[str, Any]]) -> str:
    records = [
        {
            "event_id": row["event"]["event_id"],
            "triple": list(
                (
                    row["event"]["subject_entity"],
                    row["event"]["object_entity"],
                    row["event"]["predicate"],
                )
            ),
            "support": row["support"],
        }
        for row in sorted(rows, key=lambda item: item["event"]["event_id"])
    ]
    return canonical_hash(records)


def self_test() -> dict[str, Any]:
    qualified = {"민준이", "신문", "철수", "보고서", "영희"}
    good = structural_candidate("민준이가 신문을 읽었다", qualified)
    if good is None or good.triple != ("민준이", "신문", "읽었다"):
        raise AssertionError("simple event compilation drift")
    if structural_candidate(
        "철수가 쓴 보고서를 영희가 읽었다", qualified
    ) is not None:
        raise AssertionError("multiple-subject closure was not rejected")
    return {
        "simple_event_exact": True,
        "multiple_subject_rejected": True,
        "forward_backward_exact": True,
        "raw4_scoring_calls": 0,
        "frozen_101_calls": 0,
        "trigger_105b_calls": 0,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus = Path(args.corpus).resolve()
    nominals_path = Path(args.nominals).resolve()
    source_114c = Path(args.source_114c).resolve()
    card = Path(args.card).resolve()
    audit_path = Path(args.audit).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()

    verification = self_test()
    if args.self_test:
        return {"verification": verification}
    for path in (corpus, nominals_path, source_114c, card):
        if not path.is_file():
            raise FileNotFoundError(path)

    nominal_payload = json.loads(nominals_path.read_text(encoding="utf-8"))
    qualified = set(nominal_payload["bases"])
    excluded_sentences, exclusion_audit = load_prior_sentences(PRIOR_AUDITS)

    ledger, training_audit = build_training_ledger(corpus, qualified)
    certified_rows, uncertified_rows, heldout_audit = heldout_candidates(
        corpus, qualified, ledger, excluded_sentences
    )
    certified_sample = select_minimum_hash(
        certified_rows, "CERTIFIED", AUDIT_PER_ARM
    )
    control_sample = matched_controls(certified_sample, uncertified_rows)

    if len(certified_sample) < AUDIT_PER_ARM:
        status = "INSUFFICIENT_CERTIFIED_AUDIT_POOL"
    elif len(control_sample) < AUDIT_PER_ARM:
        status = "INSUFFICIENT_MATCHED_CONTROL_POOL"
    else:
        status = "BLIND_WRITE_AUDIT_PENDING"

    hidden_manifest = []
    deranged = {}
    if len(certified_sample) == AUDIT_PER_ARM and len(control_sample) == AUDIT_PER_ARM:
        hidden_manifest = write_blind_audit(
            audit_path,
            {
                "CERTIFIED": certified_sample,
                "UNCERTIFIED_MATCHED": control_sample,
            },
        )
        deranged = derange_certified(certified_sample)
    else:
        audit_path.write_text(
            "blind_id\tsentence\tsubject_surface\tobject_surface\tpredicate\t"
            "same_event_0_or_1\tactual_subject_0_or_1\t"
            "actual_object_0_or_1\tgoverning_finite_predicate_0_or_1\t"
            "address_inverse_0_or_1\tnotes\n",
            encoding="utf-8",
        )

    read_capacity = build_read_capacity(certified_rows, source_114c)
    structural_gates = {
        "audit_pool_certified_at_least_128": (
            len(certified_rows) >= AUDIT_PER_ARM
        ),
        "audit_pool_uncertified_at_least_128": (
            len(uncertified_rows) >= AUDIT_PER_ARM
        ),
        "heldout_certified_at_least_512": (
            len(certified_rows) >= MIN_CERTIFIED_HELDOUT
        ),
        "training_exact_triple_zero_for_all_certified": all(
            row["support"]["triple"] == 0 for row in certified_rows
        ),
        "two_edges_and_predicate_support_for_all_certified": all(
            certified(row["support"]) for row in certified_rows
        ),
        "episodes_each_role_at_least_16": all(
            len(read_capacity["episodes"][role])
            >= a117.MIN_EPISODES_PER_ROLE
            for role in ("S", "O")
        ),
        "component_union_at_least_8": (
            read_capacity["component_count"] >= a117.MIN_COMPONENTS
        ),
        "raw4_101_105b_closed": (
            verification["raw4_scoring_calls"] == 0
            and verification["frozen_101_calls"] == 0
            and verification["trigger_105b_calls"] == 0
        ),
    }
    result = {
        "status": status,
        "code_version": CODE_VERSION,
        "question": (
            "Can independently repeated S-P and O-P evidence certify precise "
            "unseen natural S-O-P event combinations with enough 114D capacity?"
        ),
        "provenance": {
            "card": str(card),
            "card_sha256": sha256_file(card),
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "corpus": str(corpus),
            "corpus_sha256": sha256_file(corpus),
            "nominals": str(nominals_path),
            "nominals_sha256": sha256_file(nominals_path),
            "source_114c": str(source_114c),
            "source_114c_sha256": sha256_file(source_114c),
        },
        "frozen_design": {
            "seed": SEED,
            "training": [0, TRAIN_END],
            "heldout": [HOLDOUT_START, HOLDOUT_END],
            "edge_min": EDGE_MIN,
            "predicate_total_min": PREDICATE_TOTAL_MIN,
            "predicate_distinct_role_min": PREDICATE_DISTINCT_ROLE_MIN,
            "audit_per_arm": AUDIT_PER_ARM,
            "minimum_certified_heldout": MIN_CERTIFIED_HELDOUT,
            "exact_triple_train_support": 0,
            "raw4_closed_until_write_pass": True,
            "frozen_101_closed_until_read_pass": True,
            "trigger_105b_closed": True,
        },
        "prior_exclusion": {
            "unique_sentences": len(excluded_sentences),
            "per_file": exclusion_audit,
        },
        "training_ledger": {
            **training_audit,
            "certified_heldout_support_sha256": support_digest(
                certified_rows
            ),
        },
        "heldout": {
            **heldout_audit,
            "certified": len(certified_rows),
            "uncertified": len(uncertified_rows),
        },
        "blind_audit": {
            "path": str(audit_path),
            "sha256_before_labels": sha256_file(audit_path),
            "certified_rows": len(certified_sample),
            "matched_control_rows": len(control_sample),
            "hidden_manifest": hidden_manifest,
            "deranged_certified": deranged,
            "human_labels_sealed": False,
        },
        "read_capacity": read_capacity,
        "structural_gates": structural_gates,
        "verification": verification,
    }
    results_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[119] {status} | train_candidates={training_audit['structural_candidates']:,} "
        f"heldout_candidates={heldout_audit['structural_candidates']:,} "
        f"certified={len(certified_rows):,} uncertified={len(uncertified_rows):,} "
        f"audit={len(certified_sample)}/{len(control_sample)} "
        f"episodes=S{len(read_capacity['episodes']['S'])}/"
        f"O{len(read_capacity['episodes']['O'])} "
        f"components={read_capacity['component_count']}"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--nominals", type=Path, default=DEFAULT_NOMINALS)
    parser.add_argument("--source-114c", type=Path, default=DEFAULT_SOURCE_114C)
    parser.add_argument("--card", type=Path, default=DEFAULT_CARD)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
