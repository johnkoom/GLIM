#!/usr/bin/env python3
"""GLIM3 105M feasibility: mine explicit discourse equivalence pairs.

Mine only high-precision Korean equivalence markers such as '즉' and
'다시 말해' from the 25M train region.  This audit measures pair count,
root-disjointness, exact-frame atom coverage, and whether a marker/length
matched right-phrase derangement is possible.  It does not learn or evaluate a
semantic key and does not open dev/fresh relation families.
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


CODE_VERSION = "GLIM3_105M_DISCOURSE_EQUIVALENCE_MINING_FEASIBILITY_LOCAL"
DEFAULT_RESULTS = Path("glim3_105m_discourse_equivalence_mining_feasibility_results.json")
TRAIN_CHARS = 25_000_000
MAX_SIDE_WORDS = 6
MIN_SIDE_WORDS = 2
MIN_PAIRS = 1_000
MIN_ATOM_SUPPORT = 4
SINGLE_MARKERS = {
    "즉": "즉",
    "말하자면": "말하자면",
    "요컨대": "요컨대",
    "다시말해": "다시말해",
    "다시말하면": "다시말하면",
    "바꾸어말하면": "바꾸어말하면",
    "쉽게말해": "쉽게말해",
    "쉽게말하면": "쉽게말하면",
}
SEQUENCE_MARKERS = {
    ("다시", "말해"): "다시 말해",
    ("다시", "말하면"): "다시 말하면",
    ("바꾸어", "말하면"): "바꾸어 말하면",
    ("쉽게", "말해"): "쉽게 말해",
    ("쉽게", "말하면"): "쉽게 말하면",
}


@dataclass(frozen=True)
class EquivalencePair:
    marker: str
    left: str
    right: str
    left_words: int
    right_words: int
    char_bigram_jaccard: float
    token_overlap_fraction: float


def char_bigrams(phrase: str) -> set[str]:
    text = "".join(base.phrase_words(phrase))
    if len(text) == 1:
        return {text}
    return {text[index : index + 2] for index in range(len(text) - 1)}


def overlap_metrics(left_words: list[str], right_words: list[str]) -> tuple[float, float]:
    left_phrase = " ".join(left_words)
    right_phrase = " ".join(right_words)
    left_bigrams = char_bigrams(left_phrase)
    right_bigrams = char_bigrams(right_phrase)
    union = left_bigrams | right_bigrams
    jaccard = len(left_bigrams & right_bigrams) / max(1, len(union))
    left_tokens = set(left_words)
    right_tokens = set(right_words)
    token_overlap = len(left_tokens & right_tokens) / max(1, min(len(left_tokens), len(right_tokens)))
    return jaccard, token_overlap


def marker_spans(sentence: list[str]) -> list[tuple[int, int, str]]:
    spans = []
    index = 0
    while index < len(sentence):
        token = sentence[index]
        if token in SINGLE_MARKERS:
            spans.append((index, index + 1, SINGLE_MARKERS[token]))
            index += 1
            continue
        matched = False
        for sequence, label in SEQUENCE_MARKERS.items():
            if tuple(sentence[index : index + len(sequence)]) == sequence:
                spans.append((index, index + len(sequence), label))
                index += len(sequence)
                matched = True
                break
        if not matched:
            index += 1
    return spans


def mine_pairs(text: str) -> tuple[list[EquivalencePair], dict[str, Any]]:
    sentence: list[str] = []
    raw_candidates = 0
    rejected_short = 0
    rejected_overlap = 0
    rejected_duplicate = 0
    pairs: list[EquivalencePair] = []
    seen: set[tuple[str, str, str]] = set()
    marker_raw = Counter()
    marker_kept = Counter()

    def flush() -> None:
        nonlocal raw_candidates, rejected_short, rejected_overlap, rejected_duplicate
        if not sentence:
            return
        for start, end, marker in marker_spans(sentence):
            raw_candidates += 1
            marker_raw[marker] += 1
            left_words = sentence[max(0, start - MAX_SIDE_WORDS) : start]
            right_words = sentence[end : min(len(sentence), end + MAX_SIDE_WORDS)]
            if len(left_words) < MIN_SIDE_WORDS or len(right_words) < MIN_SIDE_WORDS:
                rejected_short += 1
                continue
            left = " ".join(left_words)
            right = " ".join(right_words)
            if left == right:
                rejected_overlap += 1
                continue
            jaccard, token_overlap = overlap_metrics(left_words, right_words)
            if jaccard > 0.35 or token_overlap > 0.25:
                rejected_overlap += 1
                continue
            identity = (marker, left, right)
            if identity in seen:
                rejected_duplicate += 1
                continue
            seen.add(identity)
            marker_kept[marker] += 1
            pairs.append(
                EquivalencePair(
                    marker,
                    left,
                    right,
                    len(left_words),
                    len(right_words),
                    jaccard,
                    token_overlap,
                )
            )

    for event in base.exact104a.token_events(text):
        if event is None:
            flush()
            sentence.clear()
        else:
            sentence.append(event)
    flush()
    return pairs, {
        "raw_candidates": raw_candidates,
        "kept_low_overlap_unique_pairs": len(pairs),
        "rejected_short": rejected_short,
        "rejected_overlap": rejected_overlap,
        "rejected_duplicate": rejected_duplicate,
        "marker_raw": dict(marker_raw),
        "marker_kept": dict(marker_kept),
    }


def build_atom_support(pairs: list[EquivalencePair]) -> Counter[bytes]:
    support: Counter[bytes] = Counter()
    for pair in pairs:
        for phrase in (pair.left, pair.right):
            addresses = []
            for word in base.phrase_words(phrase):
                addresses.extend(j105.multiscale_atom_addresses(word))
            support.update(dict.fromkeys(addresses).keys())
    return support


def phrase_coverage(phrase: str, support: Counter[bytes]) -> dict[str, Any]:
    addresses = []
    for word in base.phrase_words(phrase):
        addresses.extend(j105.multiscale_atom_addresses(word))
    addresses = list(dict.fromkeys(addresses))
    covered = [address for address in addresses if support[address] >= MIN_ATOM_SUPPORT]
    return {
        "phrase": phrase,
        "raw_atoms": len(addresses),
        "covered_atoms": len(covered),
        "coverage": len(covered) / max(1, len(addresses)),
        "valid_two_atoms": len(covered) >= 2,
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
        active_valid += int(active["valid_two_atoms"])
        passive_valid += int(passive["valid_two_atoms"])
        query_valid += sum(row["valid_two_atoms"] for row in queries)
        query_total += len(queries)
        rows.append(
            {"family": family.name, "active": active, "passive": passive, "queries": queries}
        )
    return {
        "active_valid_rate": active_valid / len(relations.TRAIN_FAMILIES),
        "passive_valid_rate": passive_valid / len(relations.TRAIN_FAMILIES),
        "query_valid_rate": query_valid / max(1, query_total),
        "rows": rows,
    }


def matched_control_audit(pairs: list[EquivalencePair], seed: int) -> dict[str, Any]:
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, pair in enumerate(pairs):
        groups[(pair.marker, min(pair.right_words, 4))].append(index)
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
    actual_changed = sum(
        pairs[index].right != pairs[target].right for index, target in enumerate(mapping)
    ) / max(1, len(mapping))
    original_right = Counter(pair.right for pair in pairs)
    mapped_right = Counter(pairs[target].right for target in mapping)
    strata_preserved = all(
        pairs[index].marker == pairs[target].marker
        and min(pairs[index].right_words, 4) == min(pairs[target].right_words, 4)
        for index, target in enumerate(mapping)
    )
    return {
        "strata": len(groups),
        "singleton_strata": singleton,
        "row_nonself_fraction": nonself,
        "actual_right_phrase_changed_fraction": actual_changed,
        "right_phrase_marginal_exact": original_right == mapped_right,
        "marker_and_right_length_strata_preserved": strata_preserved,
        "valid_control": nonself >= 0.99
        and actual_changed >= 0.99
        and original_right == mapped_right
        and strata_preserved,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()
    started = time.perf_counter()
    text = base.read_train_region(corpus_path, args.train_chars)
    pairs, mining = mine_pairs(text)
    support = build_atom_support(pairs)
    coverage = relation_coverage(support)
    control = matched_control_audit(pairs, 105_9101)
    pair_digest = hashlib.sha256(
        json.dumps(
            [asdict(pair) for pair in pairs],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    gates = {
        "low_overlap_unique_pairs_ge_1000": len(pairs) >= MIN_PAIRS,
        "kept_marker_types_ge_3": len(mining["marker_kept"]) >= 3,
        "distinct_left_phrases_ge_800": len({pair.left for pair in pairs}) >= 800,
        "distinct_right_phrases_ge_800": len({pair.right for pair in pairs}) >= 800,
        "support_valid_atom_types_ge_2000": sum(
            count >= MIN_ATOM_SUPPORT for count in support.values()
        ) >= 2_000,
        "train_active_valid_ge_090": coverage["active_valid_rate"] >= 0.90,
        "train_passive_valid_ge_090": coverage["passive_valid_rate"] >= 0.90,
        "train_query_valid_ge_090": coverage["query_valid_rate"] >= 0.90,
        "matched_control_nonself_marginal_strata_valid": control["valid_control"],
    }
    verdict = (
        "DISCOURSE_EQUIVALENCE_SOURCE_FEASIBLE"
        if all(gates.values())
        else "DISCOURSE_EQUIVALENCE_SOURCE_NOT_FEASIBLE"
    )
    examples = [asdict(pair) for pair in pairs[:64]]
    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Mining feasibility only. Marker presence is noisy supervision, not "
            "a semantic-key or relation-MATCH result. No dev/fresh sealed."
        ),
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": base.sha256_file(corpus_path),
            "code": str(code_path),
            "code_sha256": base.sha256_file(code_path),
        },
        "configuration": {
            "train_chars": args.train_chars,
            "minimum_side_words": MIN_SIDE_WORDS,
            "maximum_side_words": MAX_SIDE_WORDS,
            "single_markers": sorted(SINGLE_MARKERS),
            "sequence_markers": [list(marker) for marker in SEQUENCE_MARKERS],
            "maximum_char_bigram_jaccard": 0.35,
            "maximum_token_overlap_fraction": 0.25,
            "minimum_atom_support": MIN_ATOM_SUPPORT,
            "train_families_only": True,
        },
        "mining": {
            **mining,
            "pair_sha256": pair_digest,
            "distinct_left_phrases": len({pair.left for pair in pairs}),
            "distinct_right_phrases": len({pair.right for pair in pairs}),
            "mean_char_bigram_jaccard": sum(pair.char_bigram_jaccard for pair in pairs)
            / max(1, len(pairs)),
            "mean_token_overlap_fraction": sum(pair.token_overlap_fraction for pair in pairs)
            / max(1, len(pairs)),
            "examples_for_manual_quality_audit_not_semantic_evidence": examples,
        },
        "atoms": {
            "raw_types": len(support),
            "support_valid_types": sum(
                count >= MIN_ATOM_SUPPORT for count in support.values()
            ),
            "deployed_uint64_state_estimate_bytes": sum(
                count >= MIN_ATOM_SUPPORT for count in support.values()
            ) * 8,
        },
        "train_relation_coverage": coverage,
        "matched_control": control,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "pre-register shared binary equivalence-event atom compiler"
            if verdict == "DISCOURSE_EQUIVALENCE_SOURCE_FEASIBLE"
            else "reject marker source at 25M; do not dilute markers or lower gates"
        ),
    }
    base.atomic_json_dump(payload, results_path)
    print(
        f"[105M-PAIRS] raw={mining['raw_candidates']:,} kept={len(pairs):,} "
        f"markers={len(mining['marker_kept'])}"
    )
    print(
        f"[105M-ATOMS] valid={payload['atoms']['support_valid_types']:,} "
        f"state={payload['atoms']['deployed_uint64_state_estimate_bytes']:,}B"
    )
    print(
        "[105M-COVERAGE] "
        f"active={coverage['active_valid_rate']:.3f} "
        f"passive={coverage['passive_valid_rate']:.3f} "
        f"query={coverage['query_valid_rate']:.3f}"
    )
    print(f"[105M-CONTROL] {json.dumps(control, ensure_ascii=False)}")
    print(f"[105M-VERDICT] {verdict}")
    print(f"[105M-RESULTS] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(base.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
