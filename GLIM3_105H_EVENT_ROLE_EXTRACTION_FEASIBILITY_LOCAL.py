#!/usr/bin/env python3
"""GLIM3 105H feasibility: bounded Korean role-event extraction.

This is a representation-source feasibility audit, not a semantic result.  It
opens only the registered corpus train region and the already-open train
relation families.  It measures whether a deterministic particle/clause rule
produces enough subject-object-predicate events and enough bounded predicate
atom coverage to justify an RCEG64 experiment card.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import GLIM3_105B_FROZEN_RELATION_SIGNAL_PROBE_LADDER_LOCAL as relations
import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as base


CODE_VERSION = "GLIM3_105H_EVENT_ROLE_EXTRACTION_FEASIBILITY_LOCAL"
DEFAULT_RESULTS = Path("glim3_105h_event_role_extraction_feasibility_results.json")
TRAIN_CHARS = 25_000_000
MIN_EVENT_COUNT = 50_000
MIN_PREDICATE_TYPES_GE4 = 2_000
MAX_ROLE_DISTANCE = 16
MAX_SENTENCE_TOKENS = 80
PREDICATE_ENDINGS = ("다", "요", "죠", "네", "군", "까", "라", "자", "임", "음")
SUBJECT_PARTICLES = ("께서는", "께서", "에게서는", "한테서는", "은", "는", "이", "가")
OBJECT_PARTICLES = ("에게를", "한테를", "을", "를")
BOUNDARY = frozenset(".!?。！？\n")
TOKEN_PATTERN = re.compile(r"[가-힣]+|[.!?。！？\n]+")


def strip_particle(word: str, particles: tuple[str, ...]) -> str | None:
    for particle in particles:
        if len(word) > len(particle) and word.endswith(particle):
            stem = word[: -len(particle)]
            if 1 <= len(stem) <= 16:
                return stem
    return None


def predicate_index(sentence: list[str]) -> int | None:
    for index in range(len(sentence) - 1, -1, -1):
        word = sentence[index]
        if 2 <= len(word) <= 24 and word.endswith(PREDICATE_ENDINGS):
            return index
    return None


def relation_phrase_atom_coverage(
    phrase: str,
    atom_support: Counter[bytes],
    minimum_support: int = base.MIN_SUPPORT,
) -> dict[str, Any]:
    specs = []
    for word in base.phrase_words(phrase):
        specs.extend(base.atom_candidates(word))
    addresses = tuple(dict.fromkeys(atom.address for atom in specs))
    covered = [address for address in addresses if atom_support[address] >= minimum_support]
    return {
        "phrase": phrase,
        "raw_atoms": len(addresses),
        "covered_atoms": len(covered),
        "coverage": len(covered) / max(1, len(addresses)),
        "valid_two_atoms": len(covered) >= 2,
    }


def strip_relation_query_template(query: str) -> str:
    words = base.phrase_words(query.strip())
    if len(words) < 2 or not words[-1].endswith(("은", "는")):
        raise ValueError(f"unknown registered relation-query template: {query!r}")
    return " ".join(words[:-1])


def extract(text: str) -> dict[str, Any]:
    sentence: list[str] = []
    sentences = 0
    long_sentences = 0
    predicate_sentences = 0
    any_role_events = 0
    events = 0
    predicate_counts: Counter[str] = Counter()
    subject_counts: Counter[str] = Counter()
    object_counts: Counter[str] = Counter()
    distance_counts: Counter[tuple[int, int]] = Counter()
    predicate_atom_support: Counter[bytes] = Counter()
    exact_event_addresses: set[bytes] = set()
    exact_event_address_collisions = 0
    event_address_to_tuple: dict[bytes, tuple[str, str, str]] = {}

    def flush() -> None:
        nonlocal sentences, long_sentences, predicate_sentences
        nonlocal any_role_events, events, exact_event_address_collisions
        if not sentence:
            return
        sentences += 1
        if len(sentence) > MAX_SENTENCE_TOKENS:
            long_sentences += 1
            return
        pred_index = predicate_index(sentence)
        if pred_index is None:
            return
        predicate_sentences += 1
        subjects = []
        objects = []
        for index, word in enumerate(sentence[:pred_index]):
            subject = strip_particle(word, SUBJECT_PARTICLES)
            object_ = strip_particle(word, OBJECT_PARTICLES)
            if subject is not None:
                subjects.append((index, subject))
            if object_ is not None:
                objects.append((index, object_))
        if subjects or objects:
            any_role_events += 1
        if not subjects or not objects:
            return
        subject_index, subject = subjects[-1]
        object_index, object_ = objects[-1]
        if (
            pred_index - subject_index > MAX_ROLE_DISTANCE
            or pred_index - object_index > MAX_ROLE_DISTANCE
        ):
            return
        predicate = sentence[pred_index]
        events += 1
        predicate_counts[predicate] += 1
        subject_counts[subject] += 1
        object_counts[object_] += 1
        distance_counts[(pred_index - subject_index, pred_index - object_index)] += 1
        for atom in base.atom_candidates(predicate):
            predicate_atom_support[atom.address] += 1
        event_tuple = (subject, object_, predicate)
        event_address = base.exact_sequence_address(" ".join(event_tuple))
        prior = event_address_to_tuple.get(event_address)
        if prior is not None and prior != event_tuple:
            exact_event_address_collisions += 1
        else:
            event_address_to_tuple[event_address] = event_tuple
        exact_event_addresses.add(event_address)

    for match in TOKEN_PATTERN.finditer(text):
        token = match.group(0)
        if token[0] in BOUNDARY:
            flush()
            sentence.clear()
        elif len(token) <= 24:
            sentence.append(token)
        else:
            flush()
            sentence.clear()
    flush()

    family_rows = []
    valid_active = 0
    valid_passive = 0
    valid_queries = 0
    query_total = 0
    for family in relations.TRAIN_FAMILIES:
        active = relation_phrase_atom_coverage(
            family.active_predicate, predicate_atom_support
        )
        passive = relation_phrase_atom_coverage(
            family.passive_predicate, predicate_atom_support
        )
        query_rows = [
            relation_phrase_atom_coverage(
                strip_relation_query_template(query), predicate_atom_support
            )
            for query in family.actor_queries + family.patient_queries
        ]
        valid_active += int(active["valid_two_atoms"])
        valid_passive += int(passive["valid_two_atoms"])
        valid_queries += sum(row["valid_two_atoms"] for row in query_rows)
        query_total += len(query_rows)
        family_rows.append(
            {
                "family": family.name,
                "active": active,
                "passive": passive,
                "queries": query_rows,
            }
        )

    subject_max = max(subject_counts.values(), default=0)
    object_max = max(object_counts.values(), default=0)
    return {
        "sentences": sentences,
        "long_sentences_skipped": long_sentences,
        "predicate_sentences": predicate_sentences,
        "any_role_events": any_role_events,
        "subject_object_predicate_events": events,
        "event_rate_per_sentence": events / max(1, sentences),
        "predicate_types": len(predicate_counts),
        "predicate_types_ge4": sum(count >= 4 for count in predicate_counts.values()),
        "predicate_types_ge16": sum(count >= 16 for count in predicate_counts.values()),
        "subject_types": len(subject_counts),
        "object_types": len(object_counts),
        "predicate_atom_types": len(predicate_atom_support),
        "predicate_atom_types_ge4": sum(
            count >= base.MIN_SUPPORT for count in predicate_atom_support.values()
        ),
        "subject_max_fraction": subject_max / max(1, events),
        "object_max_fraction": object_max / max(1, events),
        "role_endpoint_derangement_theoretically_possible": subject_max <= events / 2
        and object_max <= events / 2,
        "exact_event_unique_addresses": len(exact_event_addresses),
        "exact_event_address_collisions": exact_event_address_collisions,
        "top_predicates": predicate_counts.most_common(64),
        "top_subjects": subject_counts.most_common(32),
        "top_objects": object_counts.most_common(32),
        "top_role_distances": [
            {"subject_distance": pair[0], "object_distance": pair[1], "count": count}
            for pair, count in distance_counts.most_common(32)
        ],
        "train_relation_atom_coverage": {
            "families": len(relations.TRAIN_FAMILIES),
            "active_valid_rate": valid_active / max(1, len(relations.TRAIN_FAMILIES)),
            "passive_valid_rate": valid_passive / max(1, len(relations.TRAIN_FAMILIES)),
            "query_valid_rate": valid_queries / max(1, query_total),
            "rows": family_rows,
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()
    started = time.perf_counter()
    text = base.read_train_region(corpus_path, args.train_chars)
    audit = extract(text)
    coverage = audit["train_relation_atom_coverage"]
    gates = {
        "event_count_ge_50000": audit["subject_object_predicate_events"] >= MIN_EVENT_COUNT,
        "predicate_types_ge4_ge_2000": audit["predicate_types_ge4"] >= MIN_PREDICATE_TYPES_GE4,
        "role_endpoint_derangement_possible": audit[
            "role_endpoint_derangement_theoretically_possible"
        ],
        "exact_event_address_collision_zero": audit["exact_event_address_collisions"] == 0,
        "train_active_atom_valid_ge_090": coverage["active_valid_rate"] >= 0.90,
        "train_passive_atom_valid_ge_080": coverage["passive_valid_rate"] >= 0.80,
        "train_query_atom_valid_ge_060": coverage["query_valid_rate"] >= 0.60,
    }
    verdict = (
        "EVENT_ROLE_GRAPH_SOURCE_FEASIBLE"
        if all(gates.values())
        else "EVENT_ROLE_GRAPH_SOURCE_NOT_FEASIBLE"
    )
    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Feasibility only. No semantic key, relation MATCH, dev/fresh sealed, "
            "BPC, binding, or generation claim."
        ),
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": base.sha256_file(corpus_path),
            "code": str(code_path),
            "code_sha256": base.sha256_file(code_path),
        },
        "configuration": {
            "train_chars": args.train_chars,
            "max_role_distance": MAX_ROLE_DISTANCE,
            "max_sentence_tokens": MAX_SENTENCE_TOKENS,
            "subject_particles": SUBJECT_PARTICLES,
            "object_particles": OBJECT_PARTICLES,
            "predicate_endings": PREDICATE_ENDINGS,
            "train_families_only": True,
        },
        "audit": audit,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "pre-register RCEG64 role-conditioned event graph"
            if verdict == "EVENT_ROLE_GRAPH_SOURCE_FEASIBLE"
            else "reject event-role source before representation learning"
        ),
    }
    base.atomic_json_dump(payload, results_path)
    print(f"[105H-EVENTS] {audit['subject_object_predicate_events']:,}")
    print(f"[105H-PREDICATES-GE4] {audit['predicate_types_ge4']:,}")
    print(
        "[105H-COVERAGE] "
        f"active={coverage['active_valid_rate']:.3f} "
        f"passive={coverage['passive_valid_rate']:.3f} "
        f"query={coverage['query_valid_rate']:.3f}"
    )
    print(f"[105H-VERDICT] {verdict}")
    print(f"[105H-RESULTS] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(base.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
