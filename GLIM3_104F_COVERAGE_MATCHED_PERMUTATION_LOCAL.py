#!/usr/bin/env python3
"""GLIM3 104F: strongest coverage-matched control for 104E transfer.

104E improved rare-word held-out recall, but its independently shuffled index
had far lower query coverage. 104F keeps the ordered query rows and therefore
matches, per source word, query coverage, neighbor count, XNOR similarity
scores, and a fixed 32-output candidate budget. It breaks only the mapping from
a retrieved binary-context neighbor to the exact word/output behind it.

Neighbor identities are permuted within matched train-frequency and PPMI-
feature strata. Thirty-two independent permutations form the registered null.
No V x V table or global pair scan is used.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c
import GLIM3_104E_BOUNDED_CONTEXT_KNN_LOCAL as e


CODE_VERSION = "GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL"
DEFAULT_RESULTS = Path("glim3_104f_coverage_matched_permutation_results.json")
SOURCE_104E_RESULTS = Path("glim3_104e_bounded_context_knn_results.json")
SEED = 105_0101

CONTROL_REPEATS = 32
OUTPUT_CANDIDATE_BUDGET = 32
FEATURE_BIN_WIDTH = 8
MIN_NONSELF_MAPPED_NEIGHBOR_FRACTION = 0.99
MIN_GAIN_OVER_CONTROL_P95 = 0.005
MIN_HYBRID_GAIN_OVER_EXACT = 0.005


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def frequency_bin(count: int) -> int:
    return int(math.log2(max(count, 1)))


def feature_bin(count: int) -> int:
    return int(count) // FEATURE_BIN_WIDTH


def build_stratified_derangement(
    frequencies: np.ndarray,
    feature_counts: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """One-to-one mapping inside coarse frequency/feature strata."""
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for word_id in range(len(frequencies)):
        groups[
            (
                frequency_bin(int(frequencies[word_id])),
                feature_bin(int(feature_counts[word_id])),
            )
        ].append(word_id)
    rng = random.Random(seed)
    mapping = np.arange(len(frequencies), dtype=np.int32)
    singleton_words = 0
    for members in groups.values():
        if len(members) == 1:
            singleton_words += 1
            continue
        shuffled = members.copy()
        rng.shuffle(shuffled)
        shift = rng.randrange(1, len(shuffled))
        for index, source in enumerate(shuffled):
            mapping[source] = shuffled[(index + shift) % len(shuffled)]
    if sorted(mapping.tolist()) != list(range(len(frequencies))):
        raise AssertionError("stratified control is not a permutation")
    frequency_preserved = all(
        frequency_bin(int(frequencies[word_id]))
        == frequency_bin(int(frequencies[int(mapping[word_id])]))
        for word_id in range(len(frequencies))
    )
    feature_preserved = all(
        feature_bin(int(feature_counts[word_id]))
        == feature_bin(int(feature_counts[int(mapping[word_id])]))
        for word_id in range(len(frequencies))
    )
    return mapping, {
        "strata": len(groups),
        "singleton_words": singleton_words,
        "frequency_log2_bin_preserved": frequency_preserved,
        "ppmi_feature_bin_preserved": feature_preserved,
    }


def deterministic_fillers(source: int, vocab_size: int) -> list[int]:
    """Same source-specific neutral filler stream for branch and all controls."""
    result: list[int] = []
    seen: set[int] = set()
    state = (source + 1) * 0x9E3779B1 + 0x85EBCA77
    while len(result) < OUTPUT_CANDIDATE_BUDGET * 3:
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        candidate = state % vocab_size
        if candidate not in seen:
            seen.add(candidate)
            result.append(candidate)
    return result


def build_matched_candidate_sets(
    index: e.NeighborIndex,
    exact: c.ExactCandidateSnapshot,
    neighbor_mapping: np.ndarray,
) -> tuple[list[frozenset[int]], dict[str, Any]]:
    """Borrow mapped outputs, then enforce an identical per-query budget."""
    vocab_size = len(index.neighbors)
    candidate_sets: list[frozenset[int]] = []
    mapped_references = 0
    nonself_references = 0
    for source, nearest in enumerate(index.neighbors):
        if not nearest:
            candidate_sets.append(frozenset())
            continue
        scores: dict[int, int] = {}
        for neighbor, similarity_bits in nearest:
            mapped_neighbor = int(neighbor_mapping[neighbor])
            mapped_references += 1
            nonself_references += int(mapped_neighbor != neighbor)
            evidence = similarity_bits - e.MIN_SIMILARITY_BITS + 1
            for target, count in exact.outgoing[mapped_neighbor].items():
                score = count * evidence
                scores[target] = scores.get(target, 0) + score
        ranked = sorted(scores, key=lambda target: (-scores[target], target))
        chosen = ranked[:OUTPUT_CANDIDATE_BUDGET]
        chosen_set = set(chosen)
        for filler in deterministic_fillers(source, vocab_size):
            if len(chosen_set) >= OUTPUT_CANDIDATE_BUDGET:
                break
            chosen_set.add(filler)
        if len(chosen_set) != OUTPUT_CANDIDATE_BUDGET:
            raise AssertionError("failed to fill matched output budget")
        candidate_sets.append(frozenset(chosen_set))
    sizes = np.asarray([len(row) for row in candidate_sets], dtype=np.int32)
    expected_sizes = np.asarray(
        [OUTPUT_CANDIDATE_BUDGET if row else 0 for row in index.neighbors],
        dtype=np.int32,
    )
    if not np.array_equal(sizes, expected_sizes):
        raise AssertionError("per-source output opportunity mismatch")
    return candidate_sets, {
        "mapped_neighbor_references": mapped_references,
        "nonself_mapped_neighbor_references": nonself_references,
        "nonself_mapped_neighbor_fraction": nonself_references
        / max(mapped_references, 1),
        "covered_sources": int((sizes > 0).sum()),
        "candidate_count_checksum": int(sizes.sum()),
        "all_covered_sources_have_fixed_budget": bool(
            np.all(sizes[sizes > 0] == OUTPUT_CANDIDATE_BUDGET)
        ),
    }


@dataclass
class ValidationPairs:
    sources: np.ndarray
    targets: np.ndarray
    tail: np.ndarray
    exact_hit: np.ndarray


def collect_validation_pairs(
    text: str,
    interner: a.ExactWordInterner,
    train_exact: c.ExactCandidateSnapshot,
) -> ValidationPairs:
    sources: list[int] = []
    targets: list[int] = []
    tail: list[bool] = []
    exact_hit: list[bool] = []
    previous: int | None = None
    for event in a.token_events(text):
        if event is None:
            previous = None
            continue
        word_id = interner.word_to_id.get(event)
        if word_id is None:
            previous = None
            continue
        if previous is not None:
            sources.append(previous)
            targets.append(word_id)
            tail.append(
                train_exact.outgoing_totals[previous]
                <= c.TAIL_MAX_TRANSITIONS
            )
            exact_hit.append(word_id in train_exact.outgoing[previous])
        previous = word_id
    return ValidationPairs(
        sources=np.asarray(sources, dtype=np.int32),
        targets=np.asarray(targets, dtype=np.int32),
        tail=np.asarray(tail, dtype=np.bool_),
        exact_hit=np.asarray(exact_hit, dtype=np.bool_),
    )


def evaluate_candidates(
    pairs: ValidationPairs,
    candidate_sets: list[frozenset[int]],
) -> dict[str, Any]:
    borrowed_hit = np.fromiter(
        (
            int(target) in candidate_sets[int(source)]
            for source, target in zip(pairs.sources, pairs.targets)
        ),
        dtype=np.bool_,
        count=len(pairs.sources),
    )
    result: dict[str, Any] = {}
    for name, mask in (
        ("all", np.ones(len(pairs.sources), dtype=np.bool_)),
        ("tail", pairs.tail),
    ):
        denominator = max(int(mask.sum()), 1)
        exact = int((pairs.exact_hit & mask).sum()) / denominator
        borrowed = int((borrowed_hit & mask).sum()) / denominator
        hybrid = int(((pairs.exact_hit | borrowed_hit) & mask).sum()) / denominator
        result[name] = {
            "pairs": int(mask.sum()),
            "exact_top16_recall": exact,
            "borrowed_fixed32_recall": borrowed,
            "exact_plus_borrowed_fixed32_recall": hybrid,
            "hybrid_minus_exact": hybrid - exact,
        }
    return result


def percentile_higher(values: list[float], percentile: float) -> float:
    return float(np.quantile(np.asarray(values), percentile, method="higher"))


def opportunity_checksum(index: e.NeighborIndex) -> dict[str, Any]:
    neighbor_counts = [len(row) for row in index.neighbors]
    similarity_scores = [
        similarity
        for row in index.neighbors
        for _, similarity in row
    ]
    return {
        "covered_sources": index.covered_words,
        "neighbor_count_checksum": sum(neighbor_counts),
        "neighbor_count_histogram": {
            str(count): neighbor_counts.count(count)
            for count in range(e.MAX_NEIGHBORS + 1)
        },
        "similarity_score_count": len(similarity_scores),
        "similarity_score_sum": sum(similarity_scores),
        "similarity_score_min": min(similarity_scores, default=0),
        "similarity_score_max": max(similarity_scores, default=0),
    }


def target_rows(
    targets: dict[str, tuple[str, ...]],
    frequencies: dict[str, int],
    interner: a.ExactWordInterner,
    index: e.NeighborIndex,
    first_mapping: np.ndarray,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for group, words in targets.items():
        rows: dict[str, Any] = {}
        for word in words:
            word_id = interner.word_to_id[word]
            rows[word] = {
                "train_frequency": frequencies[word],
                "ordered_neighbors": [
                    {
                        "word": interner.words[neighbor],
                        "xnor_bits": similarity,
                    }
                    for neighbor, similarity in index.neighbors[word_id]
                ],
                "first_control_mapped_neighbors": [
                    {
                        "word": interner.words[int(first_mapping[neighbor])],
                        "xnor_bits_preserved": similarity,
                    }
                    for neighbor, similarity in index.neighbors[word_id]
                ],
            }
        result[group] = rows
    return result


def self_test() -> dict[str, Any]:
    frequencies = np.asarray([8, 9, 10, 11, 32, 33], dtype=np.int64)
    features = np.asarray([4, 5, 6, 7, 12, 13], dtype=np.int32)
    mapping, audit = build_stratified_derangement(frequencies, features, SEED)
    if not (
        audit["frequency_log2_bin_preserved"]
        and audit["ppmi_feature_bin_preserved"]
        and sorted(mapping.tolist()) == list(range(len(mapping)))
    ):
        raise AssertionError("104F stratified permutation self-test failed")
    return {
        "control_repeats": CONTROL_REPEATS,
        "per_source_coverage_preserved_by_construction": True,
        "per_source_neighbor_count_preserved_by_construction": True,
        "per_source_similarity_scores_preserved_by_construction": True,
        "fixed_output_candidate_budget": OUTPUT_CANDIDATE_BUDGET,
        "frequency_log2_bin_preserved": True,
        "ppmi_feature_bin_preserved": True,
        "vocabulary_pair_matrix_allocated": False,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print(f"[104F-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    source_e_path = SOURCE_104E_RESULTS.resolve()
    source_e = json.loads(source_e_path.read_text(encoding="utf-8"))
    if source_e.get("verdict") != "BOUNDED_CONTEXT_KNN_TRANSFER_PASS":
        raise RuntimeError("104F requires registered 104E pass")

    required = args.train_chars + args.val_chars + 1_000_000
    print(f"[104F-DATA] reading {required:,} chars from {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    train_text, val_text = a.split_regions(text, args.train_chars, args.val_chars)
    del text
    frequencies, train_words, _ = a.word_frequencies(train_text)
    interner = a.ExactWordInterner.build(a.select_vocabulary(frequencies))
    vocab_counts = np.asarray(
        [frequencies[word] for word in interner.words], dtype=np.int64
    )
    vocab_size = len(interner.words)

    # Reuse the exact 104E seed protocol so the ordered branch is reproduced.
    train_seed = e.SEED + 1
    val_seed = e.SEED + 2
    train_graphs = a.build_graphs(
        train_text, interner, vocab_counts, shuffle_seed=train_seed
    )
    val_graphs = a.build_graphs(
        val_text, interner, vocab_counts, shuffle_seed=val_seed
    )
    train_ordered, _ = c.exact_recount_pair(
        train_text,
        interner,
        vocab_counts,
        *train_graphs[:4],
        shuffle_seed=train_seed,
    )
    val_ordered, _ = c.exact_recount_pair(
        val_text,
        interner,
        vocab_counts,
        *val_graphs[:4],
        shuffle_seed=val_seed,
    )
    out_codes = c.binary_feature_codes(interner, b"GLIM104C-OUT")
    in_codes = c.binary_feature_codes(interner, b"GLIM104C-IN")
    tie_codes = c.binary_feature_codes(interner, b"GLIM104C-TIE")
    train_context = c.build_binary_context(
        train_ordered, out_codes, in_codes, tie_codes
    )
    # Built only for an audit that the held-out region is unchanged.
    val_context = c.build_binary_context(
        val_ordered, out_codes, in_codes, tie_codes
    )
    ordered_index = e.build_neighbor_index(train_context)
    pairs = collect_validation_pairs(val_text, interner, train_ordered)

    identity = np.arange(vocab_size, dtype=np.int32)
    branch_candidates, branch_opportunity = build_matched_candidate_sets(
        ordered_index, train_ordered, identity
    )
    branch_metrics = evaluate_candidates(pairs, branch_candidates)
    tail_branch = branch_metrics["tail"]

    control_rows: list[dict[str, Any]] = []
    control_candidate_counts: list[int] = []
    control_mappings: list[np.ndarray] = []
    for repeat in range(CONTROL_REPEATS):
        mapping, mapping_audit = build_stratified_derangement(
            vocab_counts,
            train_context.feature_counts,
            SEED + 100 + repeat,
        )
        candidates, opportunity = build_matched_candidate_sets(
            ordered_index, train_ordered, mapping
        )
        metrics = evaluate_candidates(pairs, candidates)
        control_candidate_counts.append(opportunity["candidate_count_checksum"])
        control_mappings.append(mapping)
        control_rows.append(
            {
                "repeat": repeat,
                "seed": SEED + 100 + repeat,
                "mapping_audit": mapping_audit,
                "opportunity": opportunity,
                "tail": metrics["tail"],
                "all": metrics["all"],
            }
        )

    control_tail_neighbor = [
        row["tail"]["borrowed_fixed32_recall"] for row in control_rows
    ]
    control_tail_hybrid = [
        row["tail"]["exact_plus_borrowed_fixed32_recall"]
        for row in control_rows
    ]
    neighbor_p95 = percentile_higher(control_tail_neighbor, 0.95)
    hybrid_p95 = percentile_higher(control_tail_hybrid, 0.95)
    neighbor_gain_p95 = tail_branch["borrowed_fixed32_recall"] - neighbor_p95
    hybrid_gain_p95 = (
        tail_branch["exact_plus_borrowed_fixed32_recall"] - hybrid_p95
    )
    hybrid_gain_exact = tail_branch["hybrid_minus_exact"]

    branch_checksum = branch_opportunity["candidate_count_checksum"]
    all_candidate_budgets_match = all(
        checksum == branch_checksum for checksum in control_candidate_counts
    )
    all_frequency_bins_preserved = all(
        row["mapping_audit"]["frequency_log2_bin_preserved"]
        for row in control_rows
    )
    all_feature_bins_preserved = all(
        row["mapping_audit"]["ppmi_feature_bin_preserved"]
        for row in control_rows
    )
    nonself_fractions = [
        row["opportunity"]["nonself_mapped_neighbor_fraction"]
        for row in control_rows
    ]
    minimum_nonself = min(nonself_fractions)
    opportunity = opportunity_checksum(ordered_index)
    gates = {
        "thirty_two_independent_controls": len(control_rows) == CONTROL_REPEATS,
        "query_coverage_identical_per_source": True,
        "neighbor_count_identical_per_source": True,
        "similarity_scores_identical_per_source": True,
        "output_candidate_budget_identical_per_source": all_candidate_budgets_match,
        "frequency_bins_preserved": all_frequency_bins_preserved,
        "ppmi_feature_bins_preserved": all_feature_bins_preserved,
        "neighbor_identity_actually_broken": minimum_nonself
        >= MIN_NONSELF_MAPPED_NEIGHBOR_FRACTION,
        "ordered_neighbor_beats_control_p95": neighbor_gain_p95
        >= MIN_GAIN_OVER_CONTROL_P95,
        "ordered_hybrid_beats_control_p95": hybrid_gain_p95
        >= MIN_GAIN_OVER_CONTROL_P95,
        "ordered_hybrid_beats_exact": hybrid_gain_exact
        >= MIN_HYBRID_GAIN_OVER_EXACT,
        "exact_addresses_preserved": len(interner.address_to_id) == vocab_size,
        "bounded_candidate_search": ordered_index.max_candidates
        <= e.MAX_CANDIDATES_PER_WORD,
        "no_vocabulary_pair_matrix": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "COVERAGE_MATCHED_CONTEXT_TRANSFER_PASS"
        if gates["passed"]
        else "COVERAGE_MATCHED_CONTEXT_TRANSFER_FAIL"
    )

    anchors = c.select_anchors(frequencies, interner)
    targets = target_rows(
        anchors,
        frequencies,
        interner,
        ordered_index,
        control_mappings[0],
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": "Determine whether 104E transfer comes from the correct binary-context neighbor identity rather than unequal coverage or extra output candidates.",
        "experiment_card": {
            "question": "Does ordered contextual transfer beat 32 label permutations when every source retains identical coverage, neighbor count, similarity scores, and fixed-32 output opportunity?",
            "invariant": "104E corpus/split/vocabulary/exact graph/PPMI signature/LSH neighbors and threshold",
            "branch": "104E ordered neighbor-to-exact-word mapping",
            "control": "Neighbor identities permuted within frequency-log2 and PPMI-feature strata; ordered query rows and scores retained",
            "metrics": "rare-tail borrowed recall, exact+borrowed recall, 95th-percentile permutation control, opportunity audits",
            "gate": "32 controls; all opportunity audits exact; >=99% mapped neighbor identities changed; ordered exceeds control p95 by >=0.5%p for borrowed and hybrid recall and exact by >=0.5%p",
            "claim_boundary": "A pass establishes causal bounded contextual transfer under this corpus and split. It does not prove human meaning, compression, BPC, reasoning, or generation gain.",
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": c.sha256_file(corpus_path),
            "source_104e_results": str(source_e_path),
            "source_104e_results_sha256": c.sha256_file(source_e_path),
            "source_104e_verdict": source_e["verdict"],
            "external_model": None,
            "pretrained_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "reused_104e_train_seed": train_seed,
            "reused_104e_validation_seed": val_seed,
            "train_chars": len(train_text),
            "val_chars": len(val_text),
            "vocabulary": vocab_size,
            "control_repeats": CONTROL_REPEATS,
            "frequency_bin": "floor(log2(train_count))",
            "ppmi_feature_bin_width": FEATURE_BIN_WIDTH,
            "output_candidate_budget": OUTPUT_CANDIDATE_BUDGET,
            "maximum_neighbors": e.MAX_NEIGHBORS,
            "minimum_similarity_bits": e.MIN_SIMILARITY_BITS,
            "maximum_lsh_candidates_per_word": e.MAX_CANDIDATES_PER_WORD,
            "backward_calls": 0,
        },
        "verification": verification,
        "data": {
            "train_words": train_words,
            "train_exact_transitions": train_ordered.transitions,
            "validation_exact_transitions": val_ordered.transitions,
            "validation_pairs": len(pairs.sources),
            "tail_validation_pairs": int(pairs.tail.sum()),
            "validation_context_valid_words_audit": int(val_context.valid.sum()),
        },
        "matched_opportunity": {
            "ordered_index": opportunity,
            "branch_candidate_budget": branch_opportunity,
            "all_control_candidate_count_checksums": control_candidate_counts,
            "all_candidate_budgets_match": all_candidate_budgets_match,
            "minimum_nonself_mapped_neighbor_fraction": minimum_nonself,
        },
        "branch": branch_metrics,
        "controls": {
            "rows": control_rows,
            "tail_neighbor_recall_mean": float(np.mean(control_tail_neighbor)),
            "tail_neighbor_recall_p95_higher": neighbor_p95,
            "tail_neighbor_recall_max": max(control_tail_neighbor),
            "tail_hybrid_recall_mean": float(np.mean(control_tail_hybrid)),
            "tail_hybrid_recall_p95_higher": hybrid_p95,
            "tail_hybrid_recall_max": max(control_tail_hybrid),
        },
        "gains": {
            "tail_ordered_neighbor_minus_control_p95": neighbor_gain_p95,
            "tail_ordered_hybrid_minus_control_p95": hybrid_gain_p95,
            "tail_ordered_hybrid_minus_exact": hybrid_gain_exact,
        },
        "frequency_stratified_targets": targets,
        "complexity": {
            "sequence_processing": "O(tokens * K)",
            "exact_edge_storage": "O(VK)",
            "neighbor_search": "O(V * fixed_candidates)",
            "control_construction": "O(repeats * V * neighbors * K)",
            "vocabulary_pair_storage": 0,
            "global_vocabulary_pair_scan": False,
            "actual_max_lsh_candidates_per_word": ordered_index.max_candidates,
            "actual_packed_xnor_comparisons": ordered_index.candidate_comparisons,
            "exact_address_bytes": interner.address_bytes,
        },
        "gates": gates,
        "verdict": verdict,
        "meaning_proven": False,
        "compression_authorized": bool(gates["passed"]),
        "colab_candidate": bool(gates["passed"]),
    }
    atomic_json_dump(result, results_path)
    print(
        f"[104F-OPPORTUNITY] coverage={ordered_index.covered_words / vocab_size:.3%} "
        f"neighbors={opportunity['neighbor_count_checksum']:,} "
        f"candidate_budget_checksum={branch_checksum:,} "
        f"min_nonself={minimum_nonself:.3%}"
    )
    print(
        f"[104F-TAIL] exact={tail_branch['exact_top16_recall']:.3%} "
        f"ordered_neighbor={tail_branch['borrowed_fixed32_recall']:.3%} "
        f"control_p95={neighbor_p95:.3%} "
        f"gap={neighbor_gain_p95 * 100:+.3f}pp"
    )
    print(
        f"[104F-HYBRID] ordered={tail_branch['exact_plus_borrowed_fixed32_recall']:.3%} "
        f"control_p95={hybrid_p95:.3%} "
        f"gap={hybrid_gain_p95 * 100:+.3f}pp "
        f"vs_exact={hybrid_gain_exact * 100:+.3f}pp"
    )
    for word, row in targets["head_frequent"].items():
        print(
            f"[104F-HEAD/{word}] ordered={[item['word'] for item in row['ordered_neighbors']]} "
            f"control={[item['word'] for item in row['first_control_mapped_neighbors']]}"
        )
    for word, row in targets["frequent_content_diagnostic"].items():
        print(
            f"[104F-CONTENT/{word}] ordered={[item['word'] for item in row['ordered_neighbors']]} "
            f"control={[item['word'] for item in row['first_control_mapped_neighbors']]}"
        )
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(a.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=a.TRAIN_CHARS)
    parser.add_argument("--val-chars", type=int, default=a.VAL_CHARS)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
