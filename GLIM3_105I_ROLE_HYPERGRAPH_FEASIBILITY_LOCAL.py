#!/usr/bin/env python3
"""GLIM3 105I feasibility: all-participant role-event hypergraph.

Extends the rejected 105H predicate-only node policy without learning a key.
Every exact atom appearing in subject, object, or predicate position can become
a node.  Only the corpus train region and already-open train relation families
are inspected.  Passing this audit authorizes an RCEG64 card, not a semantic
claim.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path
from typing import Any

import GLIM3_105B_FROZEN_RELATION_SIGNAL_PROBE_LADDER_LOCAL as relations
import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as base
import GLIM3_105H_EVENT_ROLE_EXTRACTION_FEASIBILITY_LOCAL as h105


CODE_VERSION = "GLIM3_105I_ROLE_HYPERGRAPH_FEASIBILITY_LOCAL"
DEFAULT_RESULTS = Path("glim3_105i_role_hypergraph_feasibility_results.json")
TRAIN_CHARS = 25_000_000
MIN_SUPPORT = 4
MIN_QUERY_VALID = 0.90
MIN_LIVE_EVENT_RATE = 0.80
ROLE_NAMES = ("subject", "object", "predicate")


def unique_atom_addresses(word: str) -> tuple[bytes, ...]:
    return tuple(dict.fromkeys(atom.address for atom in base.atom_candidates(word)))


def extract_events_and_support(
    text: str,
) -> tuple[list[tuple[str, str, str]], dict[str, Counter[bytes]], dict[str, Any]]:
    sentence: list[str] = []
    events: list[tuple[str, str, str]] = []
    role_support = {role: Counter() for role in ROLE_NAMES}
    sentences = 0
    predicate_sentences = 0
    any_role_events = 0

    def flush() -> None:
        nonlocal sentences, predicate_sentences, any_role_events
        if not sentence:
            return
        sentences += 1
        if len(sentence) > h105.MAX_SENTENCE_TOKENS:
            return
        pred_index = h105.predicate_index(sentence)
        if pred_index is None:
            return
        predicate_sentences += 1
        subjects = []
        objects = []
        for index, word in enumerate(sentence[:pred_index]):
            subject = h105.strip_particle(word, h105.SUBJECT_PARTICLES)
            object_ = h105.strip_particle(word, h105.OBJECT_PARTICLES)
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
            pred_index - subject_index > h105.MAX_ROLE_DISTANCE
            or pred_index - object_index > h105.MAX_ROLE_DISTANCE
        ):
            return
        predicate = sentence[pred_index]
        event = (subject, object_, predicate)
        events.append(event)
        for role, word in zip(ROLE_NAMES, event):
            role_support[role].update(unique_atom_addresses(word))

    for match in h105.TOKEN_PATTERN.finditer(text):
        token = match.group(0)
        if token[0] in h105.BOUNDARY:
            flush()
            sentence.clear()
        elif len(token) <= 24:
            sentence.append(token)
        else:
            flush()
            sentence.clear()
    flush()
    return events, role_support, {
        "sentences": sentences,
        "predicate_sentences": predicate_sentences,
        "any_role_events": any_role_events,
        "events": len(events),
    }


def coverage_row(
    phrase: str,
    union_support: Counter[bytes],
    role_support: dict[str, Counter[bytes]],
) -> dict[str, Any]:
    addresses = []
    for word in base.phrase_words(phrase):
        addresses.extend(unique_atom_addresses(word))
    addresses = list(dict.fromkeys(addresses))
    covered = [address for address in addresses if union_support[address] >= MIN_SUPPORT]
    role_covered = {
        role: sum(role_support[role][address] >= MIN_SUPPORT for address in addresses)
        for role in ROLE_NAMES
    }
    return {
        "phrase": phrase,
        "raw_atoms": len(addresses),
        "covered_atoms": len(covered),
        "coverage": len(covered) / max(1, len(addresses)),
        "valid_two_atoms": len(covered) >= 2,
        "covered_by_role": role_covered,
    }


def audit(text: str) -> dict[str, Any]:
    events, role_support, extraction = extract_events_and_support(text)
    union_support: Counter[bytes] = Counter()
    for support in role_support.values():
        union_support.update(support)
    eligible = {address for address, count in union_support.items() if count >= MIN_SUPPORT}
    live_events = 0
    full_events = 0
    cross_role_feature_updates = 0
    for event in events:
        role_atoms = [
            [address for address in unique_atom_addresses(word) if address in eligible]
            for word in event
        ]
        if all(role_atoms):
            live_events += 1
        if all(len(addresses) >= 2 for addresses in role_atoms):
            full_events += 1
        cross_role_feature_updates += (
            len(role_atoms[0]) * len(role_atoms[1])
            + len(role_atoms[0]) * len(role_atoms[2])
            + len(role_atoms[1]) * len(role_atoms[2])
        )

    family_rows = []
    active_valid = 0
    passive_valid = 0
    query_valid = 0
    query_total = 0
    for family in relations.TRAIN_FAMILIES:
        active = coverage_row(family.active_predicate, union_support, role_support)
        passive = coverage_row(family.passive_predicate, union_support, role_support)
        queries = [
            coverage_row(
                h105.strip_relation_query_template(query), union_support, role_support
            )
            for query in family.actor_queries + family.patient_queries
        ]
        active_valid += int(active["valid_two_atoms"])
        passive_valid += int(passive["valid_two_atoms"])
        query_valid += sum(row["valid_two_atoms"] for row in queries)
        query_total += len(queries)
        family_rows.append(
            {"family": family.name, "active": active, "passive": passive, "queries": queries}
        )
    return {
        "extraction": extraction,
        "role_atom_types": {role: len(support) for role, support in role_support.items()},
        "role_atom_types_ge4": {
            role: sum(count >= MIN_SUPPORT for count in support.values())
            for role, support in role_support.items()
        },
        "union_atom_types": len(union_support),
        "union_atom_types_ge4": len(eligible),
        "live_events": live_events,
        "live_event_rate": live_events / max(1, len(events)),
        "full_two_atom_per_role_events": full_events,
        "full_two_atom_per_role_event_rate": full_events / max(1, len(events)),
        "cross_role_feature_updates": cross_role_feature_updates,
        "train_relation_coverage": {
            "active_valid_rate": active_valid / max(1, len(relations.TRAIN_FAMILIES)),
            "passive_valid_rate": passive_valid / max(1, len(relations.TRAIN_FAMILIES)),
            "query_valid_rate": query_valid / max(1, query_total),
            "rows": family_rows,
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()
    upstream_code = Path(h105.__file__).resolve()
    upstream_result = h105.DEFAULT_RESULTS.resolve()
    started = time.perf_counter()
    text = base.read_train_region(corpus_path, args.train_chars)
    result = audit(text)
    coverage = result["train_relation_coverage"]
    gates = {
        "inherits_event_count_ge_50000": result["extraction"]["events"] >= h105.MIN_EVENT_COUNT,
        "union_atom_types_ge4_ge_5000": result["union_atom_types_ge4"] >= 5_000,
        "live_event_rate_ge_080": result["live_event_rate"] >= MIN_LIVE_EVENT_RATE,
        "train_active_valid_ge_095": coverage["active_valid_rate"] >= 0.95,
        "train_passive_valid_ge_090": coverage["passive_valid_rate"] >= 0.90,
        "train_query_valid_ge_090": coverage["query_valid_rate"] >= MIN_QUERY_VALID,
        "cross_role_feature_updates_ge_1m": result["cross_role_feature_updates"] >= 1_000_000,
    }
    verdict = (
        "ALL_PARTICIPANT_ROLE_HYPERGRAPH_SOURCE_FEASIBLE"
        if all(gates.values())
        else "ALL_PARTICIPANT_ROLE_HYPERGRAPH_SOURCE_NOT_FEASIBLE"
    )
    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Coverage and edge-opportunity audit only. No semantic representation, "
            "MATCH, dev/fresh sealed, BPC, binding, or generation claim."
        ),
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": base.sha256_file(corpus_path),
            "code": str(code_path),
            "code_sha256": base.sha256_file(code_path),
            "upstream_105h_code": str(upstream_code),
            "upstream_105h_code_sha256": base.sha256_file(upstream_code),
            "upstream_105h_result": str(upstream_result),
            "upstream_105h_result_sha256": base.sha256_file(upstream_result),
        },
        "configuration": {
            "train_chars": args.train_chars,
            "minimum_atom_support": MIN_SUPPORT,
            "roles": ROLE_NAMES,
            "train_families_only": True,
        },
        "audit": result,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "pre-register RCEG64 role-hypergraph representation and matched controls"
            if verdict == "ALL_PARTICIPANT_ROLE_HYPERGRAPH_SOURCE_FEASIBLE"
            else "close event-role source before representation learning"
        ),
    }
    base.atomic_json_dump(payload, results_path)
    print(f"[105I-EVENTS] {result['extraction']['events']:,}")
    print(
        f"[105I-ATOMS] union_ge4={result['union_atom_types_ge4']:,} "
        f"live_events={result['live_event_rate']:.3%}"
    )
    print(
        "[105I-COVERAGE] "
        f"active={coverage['active_valid_rate']:.3f} "
        f"passive={coverage['passive_valid_rate']:.3f} "
        f"query={coverage['query_valid_rate']:.3f}"
    )
    print(f"[105I-VERDICT] {verdict}")
    print(f"[105I-RESULTS] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(base.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
