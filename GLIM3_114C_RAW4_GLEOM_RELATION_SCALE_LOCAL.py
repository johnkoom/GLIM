#!/usr/bin/env python3
"""GLIM3 114C: freeze the 114B 200M test/vocabulary, count collisions to 450M."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
from pathlib import Path
import time
from typing import Any

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104
import GLIM3_114A_FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_LOCAL as a114
import GLIM3_114B_RAW4_GLEOM_RELATION_SEALED_LOCAL as b114


CODE_VERSION = "GLIM3_114C_RAW4_GLEOM_RELATION_SCALE_LOCAL"
DEFAULT_CARD = Path("GLIM3_114C_실험카드.md")
DEFAULT_RESULTS = Path("glim3_114c_raw4_gleom_relation_scale_results.json")

SELECTION_CHARS = 200_000_000
COLLISION_CHARS = 450_000_000
EXPECTED_DEVELOPMENT_PAIRS = 62
EXPECTED_DEVELOPMENT_ENDPOINTS = 90
EXPECTED_SEALED_PAIRS = 88
EXPECTED_SEALED_ENDPOINTS = 100


def ordered_vocabulary_sha256(
    interner: a104.ExactWordInterner,
) -> str:
    digest = hashlib.sha256()
    for word, address in zip(interner.words, interner.addresses):
        encoded = word.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "little"))
        digest.update(encoded)
        digest.update(len(address).to_bytes(4, "little"))
        digest.update(address)
    return digest.hexdigest()


def freeze_200m_selection(
    corpus_path: Path,
    relation_path: Path,
    inventory_path: Path,
) -> dict[str, Any]:
    print(f"[114C-FREEZE] reading first {SELECTION_CHARS:,} chars")
    with corpus_path.open("r", encoding="utf-8") as source:
        prefix_text = source.read(SELECTION_CHARS)
    if len(prefix_text) != SELECTION_CHARS:
        raise RuntimeError(
            f"corpus too short for frozen prefix: {len(prefix_text):,}"
        )
    frequencies, prefix_words, prefix_boundaries = a104.word_frequencies(
        prefix_text
    )
    del prefix_text
    gc.collect()

    sense_counts, pair_scores, _, _ = a114.load_external_labels(
        relation_path, inventory_path
    )
    development_pairs = b114.eligible_pairs_at_score(
        pair_scores,
        b114.DEVELOPMENT_SCORE,
        sense_counts,
        frequencies,
    )
    development_endpoints = {
        word for pair in development_pairs for word in pair
    }
    sealed_before_disjoint = b114.eligible_pairs_at_score(
        pair_scores,
        b114.SEALED_SCORE,
        sense_counts,
        frequencies,
    )
    sealed_pairs = [
        pair
        for pair in sealed_before_disjoint
        if pair[0] not in development_endpoints
        and pair[1] not in development_endpoints
    ]
    sealed_endpoints = sorted({word for pair in sealed_pairs for word in pair})
    overlap = development_endpoints.intersection(sealed_endpoints)

    exact_counts = (
        len(development_pairs),
        len(development_endpoints),
        len(sealed_pairs),
        len(sealed_endpoints),
    )
    expected_counts = (
        EXPECTED_DEVELOPMENT_PAIRS,
        EXPECTED_DEVELOPMENT_ENDPOINTS,
        EXPECTED_SEALED_PAIRS,
        EXPECTED_SEALED_ENDPOINTS,
    )
    if exact_counts != expected_counts:
        raise AssertionError(
            f"200M sealed selection drifted: {exact_counts} != {expected_counts}"
        )
    if overlap:
        raise AssertionError(f"development/sealed overlap: {sorted(overlap)}")

    selected = a104.select_vocabulary(frequencies)
    forced = set(sealed_endpoints)
    selected = sealed_endpoints + [word for word in selected if word not in forced]
    selected = selected[: a104.MAX_VOCAB]
    if len(selected) != a104.MAX_VOCAB:
        raise AssertionError(f"frozen vocabulary size drifted: {len(selected)}")
    if any(word not in set(selected) for word in sealed_endpoints):
        raise AssertionError("a sealed endpoint escaped the frozen vocabulary")
    interner = a104.ExactWordInterner.build(selected)
    vocabulary_sha256 = ordered_vocabulary_sha256(interner)

    print(
        "[114C-FREEZE] "
        f"development={len(development_pairs)}/{len(development_endpoints)} "
        f"sealed={len(sealed_pairs)}/{len(sealed_endpoints)} "
        f"vocab={len(selected):,} sha256={vocabulary_sha256[:16]}"
    )
    return {
        "frequencies": frequencies,
        "prefix_words": prefix_words,
        "prefix_boundaries": prefix_boundaries,
        "development_pairs": development_pairs,
        "development_endpoints": sorted(development_endpoints),
        "sealed_pairs": sealed_pairs,
        "sealed_endpoints": sealed_endpoints,
        "selected_words": selected,
        "vocabulary_sha256": vocabulary_sha256,
    }


def build_frozen_snapshot(
    text: str,
    forced_words: list[str],
    frequencies: Counter[str],
    _selection_words: int,
    _selection_boundaries: int,
    frozen: dict[str, Any],
) -> tuple[
    a104.ExactWordInterner,
    c104.ExactCandidateSnapshot,
    dict[str, Any],
]:
    if len(text) != COLLISION_CHARS:
        raise AssertionError(
            f"collision text drifted: {len(text):,} != {COLLISION_CHARS:,}"
        )
    if frequencies is not frozen["frequencies"]:
        raise AssertionError("114B did not receive the frozen prefix frequencies")
    if forced_words != frozen["sealed_endpoints"]:
        raise AssertionError("sealed endpoint order or identity drifted")

    interner = a104.ExactWordInterner.build(frozen["selected_words"])
    vocabulary_sha256 = ordered_vocabulary_sha256(interner)
    if vocabulary_sha256 != frozen["vocabulary_sha256"]:
        raise AssertionError("ordered frozen vocabulary hash drifted")

    ordered_out = a104.SparseTopKGraph(a104.TOP_K)
    ordered_in = a104.SparseTopKGraph(a104.TOP_K)
    previous: int | None = None
    full_words = 0
    full_boundaries = 0
    in_vocab = 0
    candidate_transitions = 0
    print("[114C-GRAPH] frozen-vocabulary Space-Saving K=16 candidate pass")
    for event in a104.token_events(text):
        if event is None:
            full_boundaries += 1
            previous = None
            continue
        full_words += 1
        word_id = interner.word_to_id.get(event)
        if word_id is None:
            previous = None
            continue
        in_vocab += 1
        if previous is not None:
            ordered_out.update(previous, word_id)
            ordered_in.update(word_id, previous)
            candidate_transitions += 1
        previous = word_id
    ordered_out.assert_linear_bound(len(interner.words))
    ordered_in.assert_linear_bound(len(interner.words))

    outgoing_candidates = c104.candidate_sets(ordered_out)
    incoming_candidates = c104.candidate_sets(ordered_in)
    snapshot = c104.empty_snapshot(len(interner.words))
    previous = None
    print("[114C-GRAPH] frozen-vocabulary exact candidate recount")
    for event in a104.token_events(text):
        if event is None:
            previous = None
            continue
        word_id = interner.word_to_id.get(event)
        if word_id is None:
            previous = None
            continue
        if previous is not None:
            c104.update_snapshot(
                snapshot,
                previous,
                word_id,
                outgoing_candidates,
                incoming_candidates,
            )
        previous = word_id

    candidate_out_slots = sum(
        len(counter.data) for counter in ordered_out.nodes.values()
    )
    candidate_in_slots = sum(
        len(counter.data) for counter in ordered_in.nodes.values()
    )
    row_max = max(
        max((len(row) for row in snapshot.outgoing), default=0),
        max((len(row) for row in snapshot.incoming), default=0),
    )
    audit = {
        "train_words": full_words,
        "boundaries": full_boundaries,
        "selection_prefix_chars": SELECTION_CHARS,
        "collision_observation_chars": COLLISION_CHARS,
        "vocabulary_frozen_from_prefix": True,
        "ordered_vocabulary_sha256": vocabulary_sha256,
        "vocabulary": len(interner.words),
        "forced_endpoints": len(forced_words),
        "in_vocab_events_candidate_pass": in_vocab,
        "candidate_transitions": candidate_transitions,
        "exact_transitions": snapshot.transitions,
        "exact_outgoing_edges": snapshot.edges,
        "exact_incoming_edges": sum(len(row) for row in snapshot.incoming),
        "candidate_out_slots": candidate_out_slots,
        "candidate_in_slots": candidate_in_slots,
        "row_max": row_max,
        "top_k": a104.TOP_K,
        "max_outgoing_edges_bound": len(interner.words) * a104.TOP_K,
        "max_incoming_edges_bound": len(interner.words) * a104.TOP_K,
        "address_payload_bytes": interner.address_bytes,
        "address_collisions": len(interner.addresses)
        - len(set(interner.addresses)),
    }
    return interner, snapshot, audit


def self_test() -> dict[str, Any]:
    inherited = b114.self_test()
    tiny = a104.ExactWordInterner.build(["한글", "언어"])
    first = ordered_vocabulary_sha256(tiny)
    second = ordered_vocabulary_sha256(
        a104.ExactWordInterner.build(["한글", "언어"])
    )
    reversed_hash = ordered_vocabulary_sha256(
        a104.ExactWordInterner.build(["언어", "한글"])
    )
    if first != second or first == reversed_hash:
        raise AssertionError("ordered vocabulary hash self-test failed")
    return {
        "inherited_114b": inherited,
        "ordered_vocabulary_hash_stable_and_order_sensitive": True,
        "selection_chars": SELECTION_CHARS,
        "collision_chars": COLLISION_CHARS,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    verification = self_test()
    print(f"[114C-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    korlex_root = Path(args.korlex_root).resolve()
    relation_path = korlex_root / a114.RELATION_RELATIVE
    inventory_path = korlex_root / a114.INVENTORY_RELATIVE
    card_path = Path(args.card).resolve()
    driver_path = Path(__file__).resolve()
    results_path = Path(args.results).resolve()
    for required in (corpus_path, relation_path, inventory_path, card_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    frozen = freeze_200m_selection(
        corpus_path, relation_path, inventory_path
    )

    original_word_frequencies = a104.word_frequencies
    original_build_snapshot = a114.build_bounded_snapshot

    def frozen_word_frequencies(
        text: str,
    ) -> tuple[Counter[str], int, int]:
        if len(text) != COLLISION_CHARS:
            raise AssertionError("unexpected word-frequency input length")
        return (
            frozen["frequencies"],
            frozen["prefix_words"],
            frozen["prefix_boundaries"],
        )

    def frozen_snapshot_adapter(
        text: str,
        forced_words: list[str],
        frequencies: Counter[str],
        selection_words: int,
        selection_boundaries: int,
    ) -> tuple[
        a104.ExactWordInterner,
        c104.ExactCandidateSnapshot,
        dict[str, Any],
    ]:
        return build_frozen_snapshot(
            text,
            forced_words,
            frequencies,
            selection_words,
            selection_boundaries,
            frozen,
        )

    forwarded = argparse.Namespace(
        corpus=str(corpus_path),
        korlex_root=str(korlex_root),
        korlex_commit=args.korlex_commit,
        card=str(card_path),
        results=str(results_path),
        train_chars=COLLISION_CHARS,
        self_test=False,
    )
    try:
        a104.word_frequencies = frozen_word_frequencies
        a114.build_bounded_snapshot = frozen_snapshot_adapter
        result = b114.run(forwarded)
    finally:
        a104.word_frequencies = original_word_frequencies
        a114.build_bounded_snapshot = original_build_snapshot

    selection = result["selection"]
    post_counts = (
        selection["development_pairs"],
        selection["development_endpoints"],
        selection["sealed_pairs_after_endpoint_disjoint"],
        selection["sealed_endpoints"],
    )
    expected_counts = (
        EXPECTED_DEVELOPMENT_PAIRS,
        EXPECTED_DEVELOPMENT_ENDPOINTS,
        EXPECTED_SEALED_PAIRS,
        EXPECTED_SEALED_ENDPOINTS,
    )
    if post_counts != expected_counts:
        raise AssertionError(
            f"post-run frozen selection drifted: {post_counts} != {expected_counts}"
        )
    if result["graph"]["ordered_vocabulary_sha256"] != frozen[
        "vocabulary_sha256"
    ]:
        raise AssertionError("post-run frozen vocabulary hash drifted")

    parent_verdict = result["verdict"]
    result["code_version"] = CODE_VERSION
    result["verdict"] = (
        "RAW4_GLEOM_RELATION_SCALE_PASS"
        if result["gates"]["passed"]
        else "RAW4_GLEOM_RELATION_SCALE_FAIL"
    )
    result["claim_boundary"] = (
        "This freezes the 114B first-200M label selection and ordered 20k "
        "vocabulary, then changes only directed-adjacent collision observation "
        "from 200M to 450M characters. A pass supports scale stabilization on "
        "the same external relation set only; it is not independent semantic "
        "confirmation and does not establish BPC, binding, generation, event "
        "gating, or 101 integration."
    )
    result["source"]["code"] = str(driver_path)
    result["source"]["code_sha256"] = a114.sha256_file(driver_path)
    result["source"]["scale_parent_114b"] = str(Path(b114.__file__).resolve())
    result["source"]["scale_parent_114b_sha256"] = a114.sha256_file(
        Path(b114.__file__).resolve()
    )
    result["configuration"]["selection_chars"] = SELECTION_CHARS
    result["configuration"]["collision_observation_chars"] = COLLISION_CHARS
    result["configuration"]["single_change"] = (
        "collision observations: 200000000 -> 450000000 chars; "
        "first-200M relation pairs and ordered 20k vocabulary frozen"
    )
    result["configuration"]["parent_114b_verdict_before_relabel"] = (
        parent_verdict
    )
    result["frozen_200m_selection"] = {
        "selection_prefix_chars": SELECTION_CHARS,
        "development_pairs": len(frozen["development_pairs"]),
        "development_endpoints": len(frozen["development_endpoints"]),
        "sealed_pairs": len(frozen["sealed_pairs"]),
        "sealed_endpoints": len(frozen["sealed_endpoints"]),
        "development_sealed_endpoint_overlap": 0,
        "ordered_vocabulary_size": len(frozen["selected_words"]),
        "ordered_vocabulary_sha256": frozen["vocabulary_sha256"],
        "selection_matches_114b_registered_counts": post_counts
        == expected_counts,
    }
    result["verification"] = verification
    result["elapsed_seconds"] = time.time() - started
    a114.atomic_json_dump(result, results_path)
    print(
        f"[114C-RESULT] verdict={result['verdict']} "
        f"pairs={selection['raw_valid_undirected_pairs']} "
        f"gap={result['semantic']['raw4_primary']['gap_vs_control_p95']:+.6f} "
        f"bootstrap_low="
        f"{result['semantic']['component_bootstrap_vs_strongest_control']['ci95_low']:+.6f} "
        f"elapsed={result['elapsed_seconds']:.1f}s"
    )
    print(f"[114C-SAVED] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(b114.DEFAULT_CORPUS))
    parser.add_argument("--korlex-root", default=str(b114.DEFAULT_KORLEX_ROOT))
    parser.add_argument(
        "--korlex-commit",
        default="d80fc8444e4aff125816820ce652fefb3f1da9ee",
    )
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--self-test", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
