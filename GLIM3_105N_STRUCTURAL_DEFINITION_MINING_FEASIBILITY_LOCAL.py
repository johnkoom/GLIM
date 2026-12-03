#!/usr/bin/env python3
"""GLIM3 105N: high-precision structural definition-pair feasibility.

105M showed that discourse markers provide quantity but not reliable semantic
labels.  This audit therefore mines only asymmetric grammatical definition
templates.  It measures quantity, exact 58-bit multiscale-frame coverage and a
pattern/length matched derangement.  It does not train a semantic compiler and
does not claim that the automatically mined labels passed manual review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_105B_FROZEN_RELATION_SIGNAL_PROBE_LADDER_LOCAL as relations
import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as base
import GLIM3_105H_EVENT_ROLE_EXTRACTION_FEASIBILITY_LOCAL as h105
import GLIM3_105J_MULTISCALE_ROLE_ATOM_FEASIBILITY_LOCAL as j105


CODE_VERSION = "GLIM3_105N_STRUCTURAL_DEFINITION_MINING_FEASIBILITY_LOCAL"
DEFAULT_RESULTS = Path("glim3_105n_structural_definition_mining_feasibility_results.json")
TRAIN_CHARS = 25_000_000
MIN_PAIRS = 500
MIN_ATOM_SUPPORT = 4
MIN_DEFINITION_WORDS = 2
MAX_DEFINITION_WORDS = 14

DEFINITION_ENDINGS = (
    "의미한다",
    "뜻한다",
    "말한다",
    "일컫는다",
    "칭한다",
    "부른다",
)
COPULA_ENDINGS = ("이다", "것이다")
CALLED_ENDINGS = ("라고", "이라고")
BAD_TERMS = {
    "것",
    "것이",
    "이를",
    "이것",
    "그것",
    "무엇",
    "때",
    "수",
    "바",
    "말",
}


@dataclass(frozen=True)
class DefinitionPair:
    pattern: str
    term: str
    definition: str
    term_words: int
    definition_words: int


def strip_suffix(word: str, suffixes: tuple[str, ...]) -> str:
    for suffix in sorted(suffixes, key=len, reverse=True):
        if word.endswith(suffix) and len(word) > len(suffix):
            return word[: -len(suffix)]
    return ""


def valid_term(term: str) -> bool:
    return bool(term) and len(term) >= 2 and term not in BAD_TERMS


def phrase_words(phrase: str) -> tuple[str, ...]:
    """Tokenize without 105D's six-word relation-probe cap."""
    return tuple(event for event in base.exact104a.token_events(phrase) if event is not None)


def append_pair(
    pairs: list[DefinitionPair],
    seen: set[tuple[str, str, str]],
    pattern: str,
    term_words: list[str],
    definition_words: list[str],
) -> bool:
    term_words = [word for word in term_words if word]
    definition_words = [word for word in definition_words if word]
    if not (1 <= len(term_words) <= 3):
        return False
    if not (MIN_DEFINITION_WORDS <= len(definition_words) <= MAX_DEFINITION_WORDS):
        return False
    term = " ".join(term_words)
    definition = " ".join(definition_words)
    if not valid_term("".join(term_words)) or term == definition:
        return False
    identity = (pattern, term, definition)
    if identity in seen:
        return False
    seen.add(identity)
    pairs.append(
        DefinitionPair(pattern, term, definition, len(term_words), len(definition_words))
    )
    return True


def mine_pairs(text: str) -> tuple[list[DefinitionPair], dict[str, Any]]:
    sentence: list[str] = []
    pairs: list[DefinitionPair] = []
    seen: set[tuple[str, str, str]] = set()
    raw = Counter()
    kept = Counter()

    def flush() -> None:
        if len(sentence) < 4:
            return
        final = sentence[-1]

        # X란/이란 Y이다|Y를 뜻한다|Y를 말한다
        for index, word in enumerate(sentence[:-2]):
            term = strip_suffix(word, ("이란", "란"))
            if not term:
                continue
            lexical_end = any(final.endswith(ending) for ending in DEFINITION_ENDINGS)
            copula_end = any(final.endswith(ending) for ending in COPULA_ENDINGS)
            if not (lexical_end or copula_end):
                continue
            raw["term_ran_definition"] += 1
            definition = sentence[index + 1 :]
            if append_pair(pairs, seen, "term_ran_definition", [term], definition):
                kept["term_ran_definition"] += 1

        # X은/는 Y를 의미한다|뜻한다|말한다|일컫는다|칭한다|부른다
        if any(final.endswith(ending) for ending in DEFINITION_ENDINGS):
            for index, word in enumerate(sentence[:-2]):
                term = strip_suffix(word, ("은", "는"))
                if not term or index > 5:
                    continue
                raw["topic_definition_verb"] += 1
                definition = sentence[index + 1 :]
                if append_pair(pairs, seen, "topic_definition_verb", [term], definition):
                    kept["topic_definition_verb"] += 1
                break

        # ... Y를 X라고 한다/부른다: X is the term, the preceding clause is its definition.
        if final.endswith(("한다", "부른다", "칭한다", "일컫는다")):
            for index in range(1, len(sentence) - 1):
                term = strip_suffix(sentence[index], CALLED_ENDINGS)
                if not term:
                    continue
                raw["definition_term_called"] += 1
                start = max(0, index - MAX_DEFINITION_WORDS)
                definition = sentence[start:index]
                if append_pair(pairs, seen, "definition_term_called", [term], definition):
                    kept["definition_term_called"] += 1

    for event in base.exact104a.token_events(text):
        if event is None:
            flush()
            sentence.clear()
        else:
            sentence.append(event)
    flush()
    return pairs, {
        "raw_structural_candidates": sum(raw.values()),
        "kept_unique_pairs": len(pairs),
        "raw_by_pattern": dict(raw),
        "kept_by_pattern": dict(kept),
    }


def build_atom_support(pairs: list[DefinitionPair]) -> Counter[bytes]:
    support: Counter[bytes] = Counter()
    for pair in pairs:
        for phrase in (pair.term, pair.definition):
            addresses: list[bytes] = []
            for word in phrase_words(phrase):
                addresses.extend(j105.multiscale_atom_addresses(word))
            support.update(dict.fromkeys(addresses).keys())
    return support


def phrase_coverage(phrase: str, support: Counter[bytes]) -> dict[str, Any]:
    addresses: list[bytes] = []
    for word in phrase_words(phrase):
        addresses.extend(j105.multiscale_atom_addresses(word))
    addresses = list(dict.fromkeys(addresses))
    covered = [address for address in addresses if support[address] >= MIN_ATOM_SUPPORT]
    return {
        "phrase": phrase,
        "raw_atoms": len(addresses),
        "covered_atoms": len(covered),
        "coverage": len(covered) / max(1, len(addresses)),
        "valid_one_atom": len(covered) >= 1,
    }


def relation_coverage(support: Counter[bytes]) -> dict[str, Any]:
    rows = []
    active_valid = passive_valid = query_valid = query_total = 0
    for family in relations.TRAIN_FAMILIES:
        active = phrase_coverage(family.active_predicate, support)
        passive = phrase_coverage(family.passive_predicate, support)
        queries = [
            phrase_coverage(h105.strip_relation_query_template(query), support)
            for query in family.actor_queries + family.patient_queries
        ]
        active_valid += int(active["valid_one_atom"])
        passive_valid += int(passive["valid_one_atom"])
        query_valid += sum(row["valid_one_atom"] for row in queries)
        query_total += len(queries)
        rows.append({"family": family.name, "active": active, "passive": passive, "queries": queries})
    return {
        "active_valid_rate": active_valid / len(relations.TRAIN_FAMILIES),
        "passive_valid_rate": passive_valid / len(relations.TRAIN_FAMILIES),
        "query_valid_rate": query_valid / max(1, query_total),
        "rows": rows,
    }


def matched_control_audit(pairs: list[DefinitionPair], seed: int) -> dict[str, Any]:
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, pair in enumerate(pairs):
        groups[(pair.pattern, min(pair.definition_words, 6))].append(index)
    mapping = list(range(len(pairs)))
    rng = np.random.default_rng(seed)
    singleton = 0
    for members in groups.values():
        if len(members) == 1:
            singleton += 1
            continue
        order = np.asarray(members, dtype=np.int32)
        rng.shuffle(order)
        rotated = np.roll(order, 1)
        for source, target in zip(order.tolist(), rotated.tolist()):
            mapping[source] = target
    nonself = sum(index != target for index, target in enumerate(mapping)) / max(1, len(mapping))
    changed = sum(
        pairs[index].definition != pairs[target].definition for index, target in enumerate(mapping)
    ) / max(1, len(mapping))
    original = Counter(pair.definition for pair in pairs)
    mapped = Counter(pairs[target].definition for target in mapping)
    strata_preserved = all(
        pairs[index].pattern == pairs[target].pattern
        and min(pairs[index].definition_words, 6) == min(pairs[target].definition_words, 6)
        for index, target in enumerate(mapping)
    )
    return {
        "strata": len(groups),
        "singleton_strata": singleton,
        "row_nonself_fraction": nonself,
        "actual_definition_changed_fraction": changed,
        "definition_marginal_exact": original == mapped,
        "pattern_and_length_strata_preserved": strata_preserved,
        "valid_control": nonself >= 0.98 and changed >= 0.98 and original == mapped and strata_preserved,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()
    text = base.read_train_region(corpus_path, args.train_chars)
    pairs, mining = mine_pairs(text)
    support = build_atom_support(pairs)
    coverage = relation_coverage(support)
    control = matched_control_audit(pairs, 105_1411)
    pair_digest = hashlib.sha256(
        json.dumps([asdict(pair) for pair in pairs], ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    gates = {
        "structural_pairs_ge_500": len(pairs) >= MIN_PAIRS,
        "kept_pattern_types_ge_2": len(mining["kept_by_pattern"]) >= 2,
        "distinct_terms_ge_300": len({pair.term for pair in pairs}) >= 300,
        "distinct_definitions_ge_450": len({pair.definition for pair in pairs}) >= 450,
        "support_valid_atom_types_ge_1500": sum(count >= MIN_ATOM_SUPPORT for count in support.values()) >= 1_500,
        "train_active_valid_ge_090": coverage["active_valid_rate"] >= 0.90,
        "train_passive_valid_ge_090": coverage["passive_valid_rate"] >= 0.90,
        "train_query_valid_ge_090": coverage["query_valid_rate"] >= 0.90,
        "matched_control_valid": control["valid_control"],
    }
    automated_verdict = (
        "STRUCTURAL_DEFINITION_SOURCE_AUDIT_READY"
        if all(gates.values())
        else "STRUCTURAL_DEFINITION_SOURCE_NOT_FEASIBLE"
    )
    payload = {
        "code_version": CODE_VERSION,
        "automated_verdict": automated_verdict,
        "claim_boundary": (
            "Quantity/address/control feasibility only. Training is forbidden until the "
            "stored examples pass a manual semantic-label precision audit."
        ),
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": base.sha256_file(corpus_path),
            "code": str(code_path),
            "code_sha256": base.sha256_file(code_path),
        },
        "configuration": {
            "train_chars": args.train_chars,
            "min_definition_words": MIN_DEFINITION_WORDS,
            "max_definition_words": MAX_DEFINITION_WORDS,
            "minimum_atom_support": MIN_ATOM_SUPPORT,
            "manual_quality_gate_required": True,
            "train_families_only": True,
        },
        "mining": {
            **mining,
            "pair_sha256": pair_digest,
            "distinct_terms": len({pair.term for pair in pairs}),
            "distinct_definitions": len({pair.definition for pair in pairs}),
            "examples_for_mandatory_manual_quality_audit": [asdict(pair) for pair in pairs[:96]],
        },
        "atoms": {
            "raw_types": len(support),
            "support_valid_types": sum(count >= MIN_ATOM_SUPPORT for count in support.values()),
            "deployed_uint64_state_estimate_bytes": sum(count >= MIN_ATOM_SUPPORT for count in support.values()) * 8,
        },
        "train_relation_coverage": coverage,
        "matched_control": control,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "manual semantic-label audit; do not train yet"
            if automated_verdict == "STRUCTURAL_DEFINITION_SOURCE_AUDIT_READY"
            else "reject at 25M; do not lower gates"
        ),
    }
    base.atomic_json_dump(payload, results_path)
    print(f"[105N-PAIRS] raw={mining['raw_structural_candidates']:,} kept={len(pairs):,} patterns={mining['kept_by_pattern']}")
    print(f"[105N-ATOMS] valid={payload['atoms']['support_valid_types']:,} state={payload['atoms']['deployed_uint64_state_estimate_bytes']:,}B")
    print(f"[105N-COVERAGE] active={coverage['active_valid_rate']:.3f} passive={coverage['passive_valid_rate']:.3f} query={coverage['query_valid_rate']:.3f}")
    print(f"[105N-CONTROL] {json.dumps(control, ensure_ascii=False)}")
    print(f"[105N-VERDICT] {automated_verdict}")
    print(f"[105N-RESULTS] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(base.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
