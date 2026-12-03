#!/usr/bin/env python3
"""GLIM3 104E: bounded nearest-context transfer without hard word merging.

104C found a strong ordered contextual signature signal but its hard prototype
merge failed. 104D showed that widening the context window did not fix it.
104E is the final isolation test for this branch: keep the 104C exact adjacent
PPMI signatures, retrieve at most four binary-nearest words through capped LSH,
and borrow only their bounded successor edges. Exact nodes are never merged.

This is O(V * fixed_candidates), never V squared. Failure of the registered
transfer gates ends the 104 contextual-meaning branch rather than tuning it.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c


CODE_VERSION = "GLIM3_104E_BOUNDED_CONTEXT_KNN_LOCAL"
DEFAULT_RESULTS = Path("glim3_104e_bounded_context_knn_results.json")
SOURCE_104C_RESULTS = Path("glim3_104c_debiased_binary_context_results.json")
SOURCE_104D_RESULTS = Path("glim3_104d_distance_lanes_results.json")
SEED = 104_9101

INDEX_BUCKET_CAPACITY = 64
MAX_CANDIDATES_PER_WORD = c.LSH_BANDS * INDEX_BUCKET_CAPACITY
MAX_NEIGHBORS = 4
MIN_SIMILARITY_BITS = 167  # 65.23%; >4.8 sigma above random at 256 bits.
SHARED_OUTPUT_K = 32

MIN_QUERY_COVERAGE = 0.20
MIN_HELDOUT_ASSOCIATIONS = 500
MIN_HELDOUT_ASSOCIATION_GAIN = 0.030
MIN_TAIL_PAIRS = c.MIN_TAIL_PAIRS
MIN_TAIL_CONTROL_GAIN = 0.005
MIN_TAIL_HYBRID_GAIN = 0.005


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def xnor_bits(left: int, right: int) -> int:
    mask = (1 << c.SIGNATURE_BITS) - 1
    return ((~(left ^ right)) & mask).bit_count()


@dataclass
class NeighborIndex:
    neighbors: list[list[tuple[int, int]]]
    candidate_comparisons: int
    max_candidates: int
    bucket_entries: int

    @property
    def covered_words(self) -> int:
        return sum(bool(row) for row in self.neighbors)


def build_neighbor_index(context: c.BinaryContext) -> NeighborIndex:
    """Capped LSH word index; exact nodes remain separate and immutable."""
    buckets: dict[tuple[int, int], list[int]] = {}
    # Deterministic word-id order is identical in branch and control.
    for word_id, signature in enumerate(context.packed):
        if not context.valid[word_id]:
            continue
        for key in c.band_keys(signature):
            bucket = buckets.setdefault(key, [])
            if len(bucket) < INDEX_BUCKET_CAPACITY:
                bucket.append(word_id)

    neighbors: list[list[tuple[int, int]]] = [
        [] for _ in context.packed
    ]
    comparisons = 0
    max_candidates = 0
    for word_id, signature in enumerate(context.packed):
        if not context.valid[word_id]:
            continue
        candidates: set[int] = set()
        for key in c.band_keys(signature):
            candidates.update(buckets.get(key, ()))
        candidates.discard(word_id)
        if len(candidates) > MAX_CANDIDATES_PER_WORD:
            raise AssertionError("bounded kNN candidate budget exceeded")
        max_candidates = max(max_candidates, len(candidates))
        scored: list[tuple[int, int]] = []
        for candidate in candidates:
            similarity_bits = xnor_bits(signature, context.packed[candidate])
            comparisons += 1
            if similarity_bits >= MIN_SIMILARITY_BITS:
                scored.append((similarity_bits, candidate))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        neighbors[word_id] = [
            (candidate, similarity_bits)
            for similarity_bits, candidate in scored[:MAX_NEIGHBORS]
        ]
    return NeighborIndex(
        neighbors=neighbors,
        candidate_comparisons=comparisons,
        max_candidates=max_candidates,
        bucket_entries=sum(len(bucket) for bucket in buckets.values()),
    )


def build_shared_outputs(
    index: NeighborIndex,
    exact: c.ExactCandidateSnapshot,
) -> list[c.WeightedTopK]:
    outputs = [c.WeightedTopK(SHARED_OUTPUT_K) for _ in index.neighbors]
    for source, nearest in enumerate(index.neighbors):
        output = outputs[source]
        for neighbor, similarity_bits in nearest:
            evidence = similarity_bits - MIN_SIMILARITY_BITS + 1
            for target, count in exact.outgoing[neighbor].items():
                output.update(target, count * evidence)
    return outputs


def evaluate_transfer(
    text: str,
    interner: a.ExactWordInterner,
    train_exact: c.ExactCandidateSnapshot,
    ordered_outputs: list[c.WeightedTopK],
    shuffled_outputs: list[c.WeightedTopK],
) -> dict[str, Any]:
    totals = {
        "all": {"pairs": 0, "exact": 0, "ordered": 0, "shuffled": 0, "hybrid": 0},
        "tail": {"pairs": 0, "exact": 0, "ordered": 0, "shuffled": 0, "hybrid": 0},
    }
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
            exact_hit = word_id in train_exact.outgoing[previous]
            ordered_hit = word_id in ordered_outputs[previous].data
            shuffled_hit = word_id in shuffled_outputs[previous].data
            for split in ("all", "tail"):
                if (
                    split == "tail"
                    and train_exact.outgoing_totals[previous]
                    > c.TAIL_MAX_TRANSITIONS
                ):
                    continue
                row = totals[split]
                row["pairs"] += 1
                row["exact"] += int(exact_hit)
                row["ordered"] += int(ordered_hit)
                row["shuffled"] += int(shuffled_hit)
                row["hybrid"] += int(exact_hit or ordered_hit)
        previous = word_id
    result: dict[str, Any] = {}
    for split, row in totals.items():
        denominator = max(row["pairs"], 1)
        result[split] = {
            "pairs": row["pairs"],
            "exact_top16_recall": row["exact"] / denominator,
            "ordered_neighbor_top32_recall": row["ordered"] / denominator,
            "shuffled_neighbor_top32_recall": row["shuffled"] / denominator,
            "exact_plus_ordered_top32_recall": row["hybrid"] / denominator,
        }
    return result


def heldout_association(
    index: NeighborIndex,
    validation: c.BinaryContext,
) -> np.ndarray:
    values: list[float] = []
    for word_id, nearest in enumerate(index.neighbors):
        if not nearest or not validation.valid[word_id]:
            continue
        for neighbor, _ in nearest:
            if not validation.valid[neighbor]:
                continue
            values.append(
                c.packed_xnor_similarity(
                    validation.packed[word_id], validation.packed[neighbor]
                )
            )
    return np.asarray(values, dtype=np.float64)


def target_neighbor_rows(
    targets: dict[str, tuple[str, ...]],
    frequencies: dict[str, int],
    interner: a.ExactWordInterner,
    context: c.BinaryContext,
    index: NeighborIndex,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for group, words in targets.items():
        group_rows: dict[str, Any] = {}
        for word in words:
            word_id = interner.word_to_id[word]
            group_rows[word] = {
                "train_frequency": frequencies[word],
                "ppmi_features": int(context.feature_counts[word_id]),
                "valid_signature": bool(context.valid[word_id]),
                "neighbors": [
                    {
                        "word": interner.words[neighbor],
                        "frequency": frequencies[interner.words[neighbor]],
                        "xnor_bits": similarity_bits,
                        "xnor_fraction": similarity_bits / c.SIGNATURE_BITS,
                    }
                    for neighbor, similarity_bits in index.neighbors[word_id]
                ],
            }
        result[group] = group_rows
    return result


def self_test() -> dict[str, Any]:
    if MIN_SIMILARITY_BITS / c.SIGNATURE_BITS < 0.65:
        raise AssertionError("similarity floor weakened")
    if MAX_CANDIDATES_PER_WORD != c.LSH_BANDS * INDEX_BUCKET_CAPACITY:
        raise AssertionError("candidate bound mismatch")
    return {
        "minimum_xnor_bits": MIN_SIMILARITY_BITS,
        "maximum_neighbors": MAX_NEIGHBORS,
        "maximum_candidates_per_word": MAX_CANDIDATES_PER_WORD,
        "exact_nodes_never_merged": True,
        "vocabulary_pair_matrix_allocated": False,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print(f"[104E-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    source_c_path = SOURCE_104C_RESULTS.resolve()
    source_d_path = SOURCE_104D_RESULTS.resolve()
    source_c = json.loads(source_c_path.read_text(encoding="utf-8"))
    source_d = json.loads(source_d_path.read_text(encoding="utf-8"))
    if source_c.get("verdict") != "DEBIASED_BINARY_CONTEXT_FAIL":
        raise RuntimeError("104E requires registered 104C failure")
    if source_d.get("verdict") != "DISTANCE_LANE_CONTEXT_FAIL":
        raise RuntimeError("104E requires registered 104D failure")

    required = args.train_chars + args.val_chars + 1_000_000
    print(f"[104E-DATA] reading {required:,} chars from {corpus_path}")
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

    train_seed = SEED + 1
    val_seed = SEED + 2
    train_graphs = a.build_graphs(
        train_text, interner, vocab_counts, shuffle_seed=train_seed
    )
    val_graphs = a.build_graphs(
        val_text, interner, vocab_counts, shuffle_seed=val_seed
    )
    train_ordered, train_shuffled = c.exact_recount_pair(
        train_text,
        interner,
        vocab_counts,
        *train_graphs[:4],
        shuffle_seed=train_seed,
    )
    val_ordered, val_shuffled = c.exact_recount_pair(
        val_text,
        interner,
        vocab_counts,
        *val_graphs[:4],
        shuffle_seed=val_seed,
    )

    out_codes = c.binary_feature_codes(interner, b"GLIM104C-OUT")
    in_codes = c.binary_feature_codes(interner, b"GLIM104C-IN")
    tie_codes = c.binary_feature_codes(interner, b"GLIM104C-TIE")
    train_ordered_context = c.build_binary_context(
        train_ordered, out_codes, in_codes, tie_codes
    )
    train_shuffled_context = c.build_binary_context(
        train_shuffled, out_codes, in_codes, tie_codes
    )
    val_ordered_context = c.build_binary_context(
        val_ordered, out_codes, in_codes, tie_codes
    )
    val_shuffled_context = c.build_binary_context(
        val_shuffled, out_codes, in_codes, tie_codes
    )

    ordered_index = build_neighbor_index(train_ordered_context)
    shuffled_index = build_neighbor_index(train_shuffled_context)
    ordered_heldout_values = heldout_association(
        ordered_index, val_ordered_context
    )
    shuffled_heldout_values = heldout_association(
        shuffled_index, val_shuffled_context
    )
    ordered_heldout = (
        float(ordered_heldout_values.mean())
        if len(ordered_heldout_values)
        else 0.0
    )
    shuffled_heldout = (
        float(shuffled_heldout_values.mean())
        if len(shuffled_heldout_values)
        else 0.0
    )
    heldout_gain = ordered_heldout - shuffled_heldout

    ordered_outputs = build_shared_outputs(ordered_index, train_ordered)
    shuffled_outputs = build_shared_outputs(shuffled_index, train_ordered)
    transfer = evaluate_transfer(
        val_text,
        interner,
        train_ordered,
        ordered_outputs,
        shuffled_outputs,
    )
    tail = transfer["tail"]
    tail_control_gain = (
        tail["ordered_neighbor_top32_recall"]
        - tail["shuffled_neighbor_top32_recall"]
    )
    tail_hybrid_gain = (
        tail["exact_plus_ordered_top32_recall"] - tail["exact_top16_recall"]
    )
    query_coverage = ordered_index.covered_words / vocab_size

    gates = {
        "ordered_query_coverage": query_coverage >= MIN_QUERY_COVERAGE,
        "enough_heldout_associations": len(ordered_heldout_values)
        >= MIN_HELDOUT_ASSOCIATIONS,
        "ordered_heldout_association_beats_shuffled": heldout_gain
        >= MIN_HELDOUT_ASSOCIATION_GAIN,
        "enough_tail_pairs": tail["pairs"] >= MIN_TAIL_PAIRS,
        "ordered_tail_transfer_beats_shuffled": tail_control_gain
        >= MIN_TAIL_CONTROL_GAIN,
        "ordered_tail_hybrid_beats_exact": tail_hybrid_gain
        >= MIN_TAIL_HYBRID_GAIN,
        "bounded_candidate_search": ordered_index.max_candidates
        <= MAX_CANDIDATES_PER_WORD,
        "exact_nodes_preserved": len(interner.address_to_id) == vocab_size,
        "no_vocabulary_pair_matrix": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "BOUNDED_CONTEXT_KNN_TRANSFER_PASS"
        if gates["passed"]
        else "BOUNDED_CONTEXT_KNN_TRANSFER_FAIL"
    )

    anchors = c.select_anchors(frequencies, interner)
    targets = target_neighbor_rows(
        anchors,
        frequencies,
        interner,
        train_ordered_context,
        ordered_index,
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": "Isolate whether 104C binary context signatures transfer useful sequential information through bounded neighbors without hard merging.",
        "experiment_card": {
            "question": "Can up to four high-XNOR ordered-context neighbors improve rare-word successor recall beyond an identical shuffled-context index?",
            "invariant": "104C exact adjacent graph, exact recount, quantized PPMI, 256-bit signature, corpus split, vocabulary",
            "branch": "Capped LSH retrieval of up to four ordered-context neighbors; exact nodes remain separate",
            "control": "Identical LSH, threshold, candidate cap, and successor borrowing over independent shuffled-context signatures",
            "metrics": "query coverage, heldout neighbor association, tail top-K transfer, hybrid recall, bounded comparisons",
            "gate": "coverage >=20%; >=500 heldout associations and +3%p; tail control and hybrid gains >=0.5%p",
            "claim_boundary": "A pass proves bounded contextual transfer, not compression, human meaning, polysemy, BPC, reasoning, or generation quality. A fail ends this 104 meaning-recovery branch.",
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": c.sha256_file(corpus_path),
            "source_104c_results": str(source_c_path),
            "source_104c_verdict": source_c["verdict"],
            "source_104d_results": str(source_d_path),
            "source_104d_verdict": source_d["verdict"],
            "external_model": None,
            "pretrained_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "train_chars": len(train_text),
            "val_chars": len(val_text),
            "vocabulary": vocab_size,
            "signature_bits": c.SIGNATURE_BITS,
            "minimum_similarity_bits": MIN_SIMILARITY_BITS,
            "minimum_similarity_fraction": MIN_SIMILARITY_BITS
            / c.SIGNATURE_BITS,
            "maximum_neighbors": MAX_NEIGHBORS,
            "lsh_bands": c.LSH_BANDS,
            "index_bucket_capacity": INDEX_BUCKET_CAPACITY,
            "maximum_candidates_per_word": MAX_CANDIDATES_PER_WORD,
            "shared_output_k": SHARED_OUTPUT_K,
            "backward_calls": 0,
        },
        "verification": verification,
        "data": {
            "train_words": train_words,
            "train_transitions": train_ordered.transitions,
            "validation_transitions": val_ordered.transitions,
            "train_exact_candidate_edges": train_ordered.edges,
        },
        "ordered_index": {
            "covered_words": ordered_index.covered_words,
            "query_coverage": query_coverage,
            "candidate_comparisons": ordered_index.candidate_comparisons,
            "max_candidates_for_one_word": ordered_index.max_candidates,
            "bucket_entries": ordered_index.bucket_entries,
            "heldout_associations": len(ordered_heldout_values),
            "heldout_xnor": ordered_heldout,
        },
        "shuffled_index": {
            "covered_words": shuffled_index.covered_words,
            "query_coverage": shuffled_index.covered_words / vocab_size,
            "candidate_comparisons": shuffled_index.candidate_comparisons,
            "max_candidates_for_one_word": shuffled_index.max_candidates,
            "bucket_entries": shuffled_index.bucket_entries,
            "heldout_associations": len(shuffled_heldout_values),
            "heldout_xnor": shuffled_heldout,
        },
        "heldout_association": {
            "ordered_minus_shuffled": heldout_gain,
        },
        "transfer": transfer,
        "gains": {
            "tail_ordered_minus_shuffled_neighbor": tail_control_gain,
            "tail_exact_plus_ordered_minus_exact": tail_hybrid_gain,
        },
        "frequency_stratified_targets": targets,
        "complexity": {
            "sequence_processing": "O(tokens * K)",
            "exact_edge_storage": "O(VK)",
            "neighbor_search": "O(V * fixed_candidates)",
            "vocabulary_pair_storage": 0,
            "global_vocabulary_pair_scan": False,
            "actual_max_candidates_per_word": max(
                ordered_index.max_candidates, shuffled_index.max_candidates
            ),
            "actual_packed_xnor_comparisons": ordered_index.candidate_comparisons
            + shuffled_index.candidate_comparisons,
            "signature_payload_bytes_four_sets": 4
            * vocab_size
            * c.SIGNATURE_BYTES,
            "exact_address_bytes": interner.address_bytes,
        },
        "gates": gates,
        "verdict": verdict,
        "meaning_proven": False,
        "branch_termination_required": not gates["passed"],
        "colab_required": gates["passed"],
    }
    atomic_json_dump(result, results_path)
    print(
        f"[104E-INDEX] ordered_coverage={query_coverage:.3%} "
        f"shuffled_coverage={shuffled_index.covered_words / vocab_size:.3%} "
        f"comparisons={ordered_index.candidate_comparisons:,} "
        f"max_candidates={ordered_index.max_candidates}"
    )
    print(
        f"[104E-HELDOUT] ordered={ordered_heldout:.4f} n={len(ordered_heldout_values):,} "
        f"shuffled={shuffled_heldout:.4f} n={len(shuffled_heldout_values):,} "
        f"gain={heldout_gain:+.4f}"
    )
    print(
        f"[104E-TAIL] pairs={tail['pairs']:,} exact={tail['exact_top16_recall']:.3%} "
        f"ordered={tail['ordered_neighbor_top32_recall']:.3%} "
        f"shuffled={tail['shuffled_neighbor_top32_recall']:.3%} "
        f"hybrid={tail['exact_plus_ordered_top32_recall']:.3%}"
    )
    for word, row in targets["head_frequent"].items():
        print(
            f"[104E-HEAD/{word}] freq={row['train_frequency']:,} "
            f"neighbors={[item['word'] for item in row['neighbors']]}"
        )
    for word, row in targets["frequent_content_diagnostic"].items():
        print(
            f"[104E-CONTENT/{word}] freq={row['train_frequency']:,} "
            f"neighbors={[item['word'] for item in row['neighbors']]}"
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
