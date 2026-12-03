#!/usr/bin/env python3
"""GLIM3 105J feasibility: multiscale exact-frame atoms for role events.

Keep 105I exact two-syllable atoms and add deterministic single-syllable GLIM
58-bit frame atoms for every event participant, capped at sixteen atom lookups
per word.  This audit asks only whether the multiscale policy fixes the
pre-registered role/query coverage gap without unbounded state.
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
import GLIM3_105I_ROLE_HYPERGRAPH_FEASIBILITY_LOCAL as i105


CODE_VERSION = "GLIM3_105J_MULTISCALE_ROLE_ATOM_FEASIBILITY_LOCAL"
DEFAULT_RESULTS = Path("glim3_105j_multiscale_role_atom_feasibility_results.json")
TRAIN_CHARS = 25_000_000
MIN_SUPPORT = 4
MAX_ATOMS_PER_WORD = 16
MAX_PHRASE_WORDS = base.MAX_PHRASE_WORDS
MAX_PHRASE_LOOKUPS = MAX_ATOMS_PER_WORD * MAX_PHRASE_WORDS
ROLE_NAMES = i105.ROLE_NAMES


def multiscale_atom_addresses(word: str) -> tuple[bytes, ...]:
    bigram = list(dict.fromkeys(atom.address for atom in base.atom_candidates(word)))
    syllables = []
    seen = set(bigram)
    for character in word:
        address = base.atom_address(character, True)
        if address not in seen:
            seen.add(address)
            syllables.append(address)
    remaining = MAX_ATOMS_PER_WORD - len(bigram)
    if remaining < 0:
        raise AssertionError("upstream bigram policy exceeded multiscale cap")
    if len(syllables) > remaining:
        boundary = [syllables[0]]
        if syllables[-1] != syllables[0]:
            boundary.append(syllables[-1])
        boundary_set = set(boundary)
        interior = sorted(address for address in syllables if address not in boundary_set)
        syllables = boundary + interior[: remaining - len(boundary)]
    addresses = tuple(bigram + syllables[:remaining])
    if len(addresses) > MAX_ATOMS_PER_WORD or len(addresses) != len(set(addresses)):
        raise AssertionError("invalid bounded multiscale atom policy")
    return addresses


def coverage_row(
    phrase: str,
    support: Counter[bytes],
    role_support: dict[str, Counter[bytes]],
) -> dict[str, Any]:
    addresses = []
    for word in base.phrase_words(phrase):
        addresses.extend(multiscale_atom_addresses(word))
    addresses = list(dict.fromkeys(addresses))
    if len(addresses) > MAX_PHRASE_LOOKUPS:
        raise AssertionError("multiscale phrase exceeded lookup cap")
    covered = [address for address in addresses if support[address] >= MIN_SUPPORT]
    return {
        "phrase": phrase,
        "lookups": len(addresses),
        "covered": len(covered),
        "coverage": len(covered) / max(1, len(addresses)),
        "valid_two_atoms": len(covered) >= 2,
        "role_covered": {
            role: sum(role_support[role][address] >= MIN_SUPPORT for address in addresses)
            for role in ROLE_NAMES
        },
    }


def audit(text: str) -> dict[str, Any]:
    events, _, extraction = i105.extract_events_and_support(text)
    role_support = {role: Counter() for role in ROLE_NAMES}
    lookup_counts = []
    for event in events:
        for role, word in zip(ROLE_NAMES, event):
            addresses = multiscale_atom_addresses(word)
            lookup_counts.append(len(addresses))
            role_support[role].update(addresses)
    union_support: Counter[bytes] = Counter()
    for role in ROLE_NAMES:
        union_support.update(role_support[role])
    eligible = {address for address, count in union_support.items() if count >= MIN_SUPPORT}
    live = 0
    full = 0
    feature_updates = 0
    for event in events:
        role_atoms = [
            [address for address in multiscale_atom_addresses(word) if address in eligible]
            for word in event
        ]
        live += int(all(role_atoms))
        full += int(all(len(addresses) >= 2 for addresses in role_atoms))
        feature_updates += (
            len(role_atoms[0]) * len(role_atoms[1])
            + len(role_atoms[0]) * len(role_atoms[2])
            + len(role_atoms[1]) * len(role_atoms[2])
        )

    family_rows = []
    active_valid = passive_valid = query_valid = query_total = 0
    maximum_phrase_lookups = 0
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
        maximum_phrase_lookups = max(
            maximum_phrase_lookups,
            active["lookups"],
            passive["lookups"],
            *(row["lookups"] for row in queries),
        )
        family_rows.append(
            {"family": family.name, "active": active, "passive": passive, "queries": queries}
        )
    return {
        "extraction": extraction,
        "atom_policy": {
            "bigram_exact_atoms_retained": True,
            "single_syllable_exact_58bit_atoms_added": True,
            "maximum_atoms_per_word": MAX_ATOMS_PER_WORD,
            "maximum_phrase_lookups": MAX_PHRASE_LOOKUPS,
            "observed_mean_event_word_lookups": sum(lookup_counts) / max(1, len(lookup_counts)),
            "observed_max_event_word_lookups": max(lookup_counts, default=0),
            "observed_max_relation_phrase_lookups": maximum_phrase_lookups,
        },
        "role_atom_types": {role: len(role_support[role]) for role in ROLE_NAMES},
        "role_atom_types_ge4": {
            role: sum(count >= MIN_SUPPORT for count in role_support[role].values())
            for role in ROLE_NAMES
        },
        "union_atom_types": len(union_support),
        "union_atom_types_ge4": len(eligible),
        "live_event_rate": live / max(1, len(events)),
        "full_two_atom_per_role_event_rate": full / max(1, len(events)),
        "cross_role_feature_updates": feature_updates,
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
    upstream_result = i105.DEFAULT_RESULTS.resolve()
    started = time.perf_counter()
    text = base.read_train_region(corpus_path, args.train_chars)
    result = audit(text)
    coverage = result["train_relation_coverage"]
    policy = result["atom_policy"]
    gates = {
        "inherits_event_count_ge_50000": result["extraction"]["events"] >= h105.MIN_EVENT_COUNT,
        "query_valid_ge_095": coverage["query_valid_rate"] >= 0.95,
        "active_valid_ge_095": coverage["active_valid_rate"] >= 0.95,
        "passive_valid_ge_090": coverage["passive_valid_rate"] >= 0.90,
        "full_two_atom_per_role_event_ge_080": result[
            "full_two_atom_per_role_event_rate"
        ] >= 0.80,
        "observed_word_lookup_le_16": policy["observed_max_event_word_lookups"] <= 16,
        "observed_phrase_lookup_le_96": policy[
            "observed_max_relation_phrase_lookups"
        ] <= 96,
        "union_atom_state_under_1mib": result["union_atom_types_ge4"] * 8 < 1024 * 1024,
    }
    verdict = (
        "MULTISCALE_ROLE_ATOM_SOURCE_FEASIBLE"
        if all(gates.values())
        else "MULTISCALE_ROLE_ATOM_SOURCE_NOT_FEASIBLE"
    )
    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Multiscale exact-frame coverage only. No semantic key, MATCH, "
            "dev/fresh sealed, BPC, binding, or generation claim."
        ),
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": base.sha256_file(corpus_path),
            "code": str(code_path),
            "code_sha256": base.sha256_file(code_path),
            "upstream_105i_result": str(upstream_result),
            "upstream_105i_result_sha256": base.sha256_file(upstream_result),
        },
        "configuration": {
            "train_chars": args.train_chars,
            "minimum_support": MIN_SUPPORT,
            "maximum_atoms_per_word": MAX_ATOMS_PER_WORD,
            "maximum_phrase_lookups": MAX_PHRASE_LOOKUPS,
            "train_families_only": True,
        },
        "audit": result,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "pre-register and implement RCEG64 multiscale role-hypergraph keys"
            if verdict == "MULTISCALE_ROLE_ATOM_SOURCE_FEASIBLE"
            else "close role-event source"
        ),
    }
    base.atomic_json_dump(payload, results_path)
    print(
        f"[105J-ATOMS] union_ge4={result['union_atom_types_ge4']:,} "
        f"state={result['union_atom_types_ge4'] * 8:,}B"
    )
    print(
        f"[105J-EVENTS] live={result['live_event_rate']:.3%} "
        f"full2={result['full_two_atom_per_role_event_rate']:.3%}"
    )
    print(
        "[105J-COVERAGE] "
        f"active={coverage['active_valid_rate']:.3f} "
        f"passive={coverage['passive_valid_rate']:.3f} "
        f"query={coverage['query_valid_rate']:.3f}"
    )
    print(f"[105J-VERDICT] {verdict}")
    print(f"[105J-RESULTS] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(base.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
