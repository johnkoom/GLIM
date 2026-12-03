#!/usr/bin/env python3
"""GLIM3 105O: one registered precision refinement of 105N definitions.

Only the four error classes found in the mandatory 105N manual audit are
changed: term position, quoted-ending adjacency, nominalized topic rejection,
and no left-clause truncation.  This remains a mining audit, not learning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as base
import GLIM3_105N_STRUCTURAL_DEFINITION_MINING_FEASIBILITY_LOCAL as n105


CODE_VERSION = "GLIM3_105O_STRICT_DEFINITION_MINING_FEASIBILITY_LOCAL"
DEFAULT_RESULTS = Path("glim3_105o_strict_definition_mining_feasibility_results.json")
TRAIN_CHARS = 25_000_000
MIN_PAIRS = 500


def mine_pairs(text: str) -> tuple[list[n105.DefinitionPair], dict[str, Any]]:
    sentence: list[str] = []
    pairs: list[n105.DefinitionPair] = []
    seen: set[tuple[str, str, str]] = set()
    raw = Counter()
    kept = Counter()
    rejected = Counter()

    def flush() -> None:
        if len(sentence) < 4:
            return
        final = sentence[-1]

        # Strict X란/이란 Y...: cue near the clause start, first cue only.
        for index, word in enumerate(sentence[:-2]):
            term = n105.strip_suffix(word, ("이란", "란"))
            if not term:
                continue
            raw["term_ran_definition"] += 1
            if index > 3:
                rejected["ran_not_clause_initial"] += 1
                continue
            if word.endswith(("다란", "라는", "으란", "하란")):
                rejected["ran_adnominal_or_quote"] += 1
                continue
            lexical_end = any(final.endswith(ending) for ending in n105.DEFINITION_ENDINGS)
            copula_end = any(final.endswith(ending) for ending in n105.COPULA_ENDINGS)
            if not (lexical_end or copula_end):
                rejected["ran_no_definition_predicate"] += 1
                continue
            definition = sentence[index + 1 :]
            if definition and definition[0] in {"말은", "말이", "용어는", "용어가"}:
                rejected["ran_metalinguistic_nondefinition"] += 1
                break
            if n105.append_pair(pairs, seen, "term_ran_definition", [term], definition):
                kept["term_ran_definition"] += 1
            else:
                rejected["ran_length_or_term"] += 1
            break

        # Strict clause-initial topic definition.  Exclude quoted/nominalized predicates.
        if any(final.endswith(ending) for ending in n105.DEFINITION_ENDINGS):
            for index, word in enumerate(sentence[:-2]):
                term = n105.strip_suffix(word, ("은", "는"))
                if not term:
                    continue
                raw["topic_definition_verb"] += 1
                if index > 2:
                    rejected["topic_not_clause_initial"] += 1
                    continue
                if word.endswith(("다는", "라는", "에서는", "에게서는", "로서는")) or term.endswith(("하", "되", "있", "없")):
                    rejected["topic_nominalized_or_verbal"] += 1
                    continue
                definition = sentence[index + 1 :]
                if n105.append_pair(pairs, seen, "topic_definition_verb", [term], definition):
                    kept["topic_definition_verb"] += 1
                else:
                    rejected["topic_length_or_term"] += 1
                break

        # Strict '... X라고 한다': X라고 must be immediately before the calling verb.
        if final in {"한다", "부른다", "칭한다", "일컫는다"} and len(sentence) >= 3:
            index = len(sentence) - 2
            term = n105.strip_suffix(sentence[index], n105.CALLED_ENDINGS)
            if term:
                raw["definition_term_called"] += 1
                definition = sentence[:index]  # never truncate a clause silently
                if n105.append_pair(pairs, seen, "definition_term_called", [term], definition):
                    kept["definition_term_called"] += 1
                else:
                    rejected["called_length_or_term"] += 1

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
        "rejected_by_reason": dict(rejected),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()
    text = base.read_train_region(corpus_path, args.train_chars)
    pairs, mining = mine_pairs(text)
    support = n105.build_atom_support(pairs)
    coverage = n105.relation_coverage(support)
    control = n105.matched_control_audit(pairs, 105_1511)
    pair_digest = hashlib.sha256(
        json.dumps([asdict(pair) for pair in pairs], ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    gates = {
        "strict_pairs_ge_500": len(pairs) >= MIN_PAIRS,
        "kept_pattern_types_ge_2": len(mining["kept_by_pattern"]) >= 2,
        "distinct_terms_ge_300": len({pair.term for pair in pairs}) >= 300,
        "distinct_definitions_ge_450": len({pair.definition for pair in pairs}) >= 450,
        "support_valid_atom_types_ge_1500": sum(count >= n105.MIN_ATOM_SUPPORT for count in support.values()) >= 1_500,
        "train_active_valid_ge_090": coverage["active_valid_rate"] >= 0.90,
        "train_passive_valid_ge_090": coverage["passive_valid_rate"] >= 0.90,
        "train_query_valid_ge_090": coverage["query_valid_rate"] >= 0.90,
        "matched_control_valid": control["valid_control"],
    }
    automated_verdict = (
        "STRICT_DEFINITION_SOURCE_AUDIT_READY"
        if all(gates.values())
        else "STRICT_DEFINITION_SOURCE_NOT_FEASIBLE"
    )
    payload = {
        "code_version": CODE_VERSION,
        "automated_verdict": automated_verdict,
        "claim_boundary": (
            "Quantity/address/control feasibility only. Training remains forbidden until "
            "the stored examples pass the second mandatory manual precision audit."
        ),
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": base.sha256_file(corpus_path),
            "code": str(code_path),
            "code_sha256": base.sha256_file(code_path),
        },
        "configuration": {
            "train_chars": args.train_chars,
            "registered_refinement_of": "GLIM3_105N",
            "called_term_must_be_penultimate": True,
            "topic_max_index": 2,
            "ran_max_index": 3,
            "left_clause_truncation": False,
            "manual_quality_gate_required": True,
            "minimum_atom_support": n105.MIN_ATOM_SUPPORT,
            "train_families_only": True,
        },
        "mining": {
            **mining,
            "pair_sha256": pair_digest,
            "distinct_terms": len({pair.term for pair in pairs}),
            "distinct_definitions": len({pair.definition for pair in pairs}),
            "examples_for_mandatory_manual_quality_audit": [asdict(pair) for pair in pairs[:128]],
        },
        "atoms": {
            "raw_types": len(support),
            "support_valid_types": sum(count >= n105.MIN_ATOM_SUPPORT for count in support.values()),
            "deployed_uint64_state_estimate_bytes": sum(count >= n105.MIN_ATOM_SUPPORT for count in support.values()) * 8,
        },
        "train_relation_coverage": coverage,
        "matched_control": control,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "mandatory manual semantic-label audit; do not train yet"
            if automated_verdict == "STRICT_DEFINITION_SOURCE_AUDIT_READY"
            else "close automatic corpus-definition supervision at 25M"
        ),
    }
    base.atomic_json_dump(payload, results_path)
    print(f"[105O-PAIRS] raw={mining['raw_structural_candidates']:,} kept={len(pairs):,} patterns={mining['kept_by_pattern']}")
    print(f"[105O-ATOMS] valid={payload['atoms']['support_valid_types']:,} state={payload['atoms']['deployed_uint64_state_estimate_bytes']:,}B")
    print(f"[105O-COVERAGE] active={coverage['active_valid_rate']:.3f} passive={coverage['passive_valid_rate']:.3f} query={coverage['query_valid_rate']:.3f}")
    print(f"[105O-CONTROL] {json.dumps(control, ensure_ascii=False)}")
    print(f"[105O-VERDICT] {automated_verdict}")
    print(f"[105O-RESULTS] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(base.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
