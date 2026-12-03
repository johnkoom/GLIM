#!/usr/bin/env python3
"""GLIM3 104D: distance-coded sequential GLIM word-context lanes.

104C found a strong ordered-vs-shuffled contextual signal but failed its fixed
sample, compression, and backoff gates. 104D changes the information available
to the algorithm rather than lowering those gates: every word writes bounded
exact-address links into six relative-position lanes (-3..-1, +1..+3). Each
lane is PPMI-debiased and folded into the same 256-bit context signature.

All graphs remain O(V * window * K); no V x V matrix or global pair scan exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c


CODE_VERSION = "GLIM3_104D_DISTANCE_LANES_LOCAL"
DEFAULT_RESULTS = Path("glim3_104d_distance_lanes_results.json")
SOURCE_104C_RESULTS = Path("glim3_104c_debiased_binary_context_results.json")
SEED = 104_8101
WINDOW = 3
LANES = tuple(range(1, WINDOW + 1)) + tuple(range(-1, -WINDOW - 1, -1))
OUT_PLUS_ONE_LANE = 0
TOP_K_PER_LANE = 8


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def event_ids(
    text: str, interner: a.ExactWordInterner
) -> Iterator[int | None]:
    """None resets a sentence; -1 occupies a distance slot but has no address."""
    for event in a.token_events(text):
        if event is None:
            yield None
        else:
            yield interner.word_to_id.get(event, -1)


def directed_lane_updates(
    text: str, interner: a.ExactWordInterner
) -> Iterator[tuple[int, int, int]]:
    """Yield (lane_index, focal_word, exact_neighbor) in token order."""
    history: deque[int] = deque(maxlen=WINDOW)
    for word_id in event_ids(text, interner):
        if word_id is None:
            history.clear()
            continue
        if word_id >= 0:
            prior = list(history)
            for distance in range(1, min(WINDOW, len(prior)) + 1):
                previous = prior[-distance]
                if previous < 0:
                    continue
                # Previous word sees current word at +distance.
                yield distance - 1, previous, word_id
                # Current word sees previous word at -distance.
                yield WINDOW + distance - 1, word_id, previous
        history.append(word_id)


@dataclass
class LaneGraphs:
    ordered: list[a.SparseTopKGraph]
    shuffled: list[a.SparseTopKGraph]
    directed_updates: int


def build_lane_graphs(
    text: str,
    interner: a.ExactWordInterner,
    vocab_counts: np.ndarray,
    shuffle_seed: int,
) -> LaneGraphs:
    ordered = [a.SparseTopKGraph(TOP_K_PER_LANE) for _ in LANES]
    shuffled = [a.SparseTopKGraph(TOP_K_PER_LANE) for _ in LANES]
    sampler = a.BufferedUnigramSampler(vocab_counts, shuffle_seed)
    updates = 0
    for lane, focal, neighbor in directed_lane_updates(text, interner):
        ordered[lane].update(focal, neighbor)
        shuffled[lane].update(focal, sampler.sample())
        updates += 1
    for graph in ordered + shuffled:
        graph.assert_linear_bound(len(interner.words))
    return LaneGraphs(ordered, shuffled, updates)


@dataclass
class LaneSnapshot:
    rows: list[list[dict[int, int]]]
    row_totals: np.ndarray
    column_totals: np.ndarray
    transitions: np.ndarray

    @property
    def edges(self) -> int:
        return sum(len(row) for lane in self.rows for row in lane)


def empty_lane_snapshot(vocab_size: int) -> LaneSnapshot:
    lane_count = len(LANES)
    return LaneSnapshot(
        rows=[
            [{} for _ in range(vocab_size)]
            for _ in range(lane_count)
        ],
        row_totals=np.zeros((lane_count, vocab_size), dtype=np.int64),
        column_totals=np.zeros((lane_count, vocab_size), dtype=np.int64),
        transitions=np.zeros(lane_count, dtype=np.int64),
    )


def exact_recount_lanes(
    text: str,
    interner: a.ExactWordInterner,
    vocab_counts: np.ndarray,
    graphs: LaneGraphs,
    shuffle_seed: int,
) -> tuple[LaneSnapshot, LaneSnapshot]:
    vocab_size = len(interner.words)
    ordered = empty_lane_snapshot(vocab_size)
    shuffled = empty_lane_snapshot(vocab_size)
    ordered_candidates = [c.candidate_sets(graph) for graph in graphs.ordered]
    shuffled_candidates = [c.candidate_sets(graph) for graph in graphs.shuffled]
    sampler = a.BufferedUnigramSampler(vocab_counts, shuffle_seed)
    for lane, focal, neighbor in directed_lane_updates(text, interner):
        random_neighbor = sampler.sample()
        for snapshot, candidates, target in (
            (ordered, ordered_candidates, neighbor),
            (shuffled, shuffled_candidates, random_neighbor),
        ):
            snapshot.row_totals[lane, focal] += 1
            snapshot.column_totals[lane, target] += 1
            snapshot.transitions[lane] += 1
            if target in candidates[lane].get(focal, ()):
                row = snapshot.rows[lane][focal]
                row[target] = row.get(target, 0) + 1
    maximum_edges = vocab_size * TOP_K_PER_LANE * len(LANES)
    for snapshot in (ordered, shuffled):
        if snapshot.edges > maximum_edges:
            raise AssertionError("lane recount exceeded O(VWK)")
        if any(
            len(row) > TOP_K_PER_LANE
            for lane in snapshot.rows
            for row in lane
        ):
            raise AssertionError("lane exact row exceeded K")
    return ordered, shuffled


def lane_feature_codes(
    interner: a.ExactWordInterner,
) -> list[np.ndarray]:
    return [
        c.binary_feature_codes(
            interner,
            f"G104D{lane:+d}".encode("ascii"),
        )
        for lane in LANES
    ]


def build_lane_context(
    snapshot: LaneSnapshot,
    codes: list[np.ndarray],
    tie_codes: np.ndarray,
) -> c.BinaryContext:
    vocab_size = len(snapshot.rows[0])
    signatures = np.empty((vocab_size, c.SIGNATURE_BITS), dtype=np.bool_)
    feature_counts = np.zeros(vocab_size, dtype=np.int32)
    for word_id in range(vocab_size):
        accumulator = np.zeros(c.SIGNATURE_BITS, dtype=np.int32)
        features = 0
        for lane in range(len(LANES)):
            for neighbor, count in snapshot.rows[lane][word_id].items():
                weight = c.quantized_ppmi(
                    count,
                    int(snapshot.transitions[lane]),
                    int(snapshot.row_totals[lane, word_id]),
                    int(snapshot.column_totals[lane, neighbor]),
                )
                if weight:
                    accumulator += weight * np.where(codes[lane][neighbor], 1, -1)
                    features += 1
        feature_counts[word_id] = features
        signatures[word_id] = (accumulator > 0) | (
            (accumulator == 0) & tie_codes[word_id]
        )
    packed_bytes = np.packbits(signatures, axis=1, bitorder="little")
    packed = [int.from_bytes(row.tobytes(), "little") for row in packed_bytes]
    return c.BinaryContext(
        signatures=signatures,
        packed=packed,
        valid=feature_counts >= c.MIN_PPMI_FEATURES,
        feature_counts=feature_counts,
        signature_one_fraction=float(signatures.mean()),
    )


def adjacent_snapshot(snapshot: LaneSnapshot) -> c.ExactCandidateSnapshot:
    vocab_size = len(snapshot.rows[OUT_PLUS_ONE_LANE])
    return c.ExactCandidateSnapshot(
        outgoing=snapshot.rows[OUT_PLUS_ONE_LANE],
        incoming=[{} for _ in range(vocab_size)],
        outgoing_totals=snapshot.row_totals[OUT_PLUS_ONE_LANE].copy(),
        incoming_totals=snapshot.column_totals[OUT_PLUS_ONE_LANE].copy(),
        transitions=int(snapshot.transitions[OUT_PLUS_ONE_LANE]),
    )


def self_test() -> dict[str, Any]:
    if LANES != (1, 2, 3, -1, -2, -3):
        raise AssertionError("distance lane order changed")
    if len(LANES) * TOP_K_PER_LANE >= a.MAX_VOCAB:
        raise AssertionError("nonsensical bounded lane configuration")
    return {
        "distance_lanes": list(LANES),
        "fixed_edges_per_word_upper_bound": len(LANES) * TOP_K_PER_LANE,
        "same_104c_gates_preserved": True,
        "vocabulary_pair_matrix_allocated": False,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print(f"[104D-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    source_104c_path = SOURCE_104C_RESULTS.resolve()
    source_104c = json.loads(source_104c_path.read_text(encoding="utf-8"))
    if source_104c.get("verdict") != "DEBIASED_BINARY_CONTEXT_FAIL":
        raise RuntimeError("104D expects the registered 104C failure")

    required = args.train_chars + args.val_chars + 1_000_000
    print(f"[104D-DATA] reading {required:,} chars from {corpus_path}")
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
    train_graphs = build_lane_graphs(
        train_text, interner, vocab_counts, train_seed
    )
    val_graphs = build_lane_graphs(val_text, interner, vocab_counts, val_seed)
    train_ordered, train_shuffled = exact_recount_lanes(
        train_text, interner, vocab_counts, train_graphs, train_seed
    )
    val_ordered, val_shuffled = exact_recount_lanes(
        val_text, interner, vocab_counts, val_graphs, val_seed
    )

    codes = lane_feature_codes(interner)
    tie_codes = c.binary_feature_codes(interner, b"GLIM104D-TIE")
    train_ordered_context = build_lane_context(train_ordered, codes, tie_codes)
    train_shuffled_context = build_lane_context(train_shuffled, codes, tie_codes)
    val_ordered_context = build_lane_context(val_ordered, codes, tie_codes)
    val_shuffled_context = build_lane_context(val_shuffled, codes, tie_codes)

    ordered_eligible, ordered_values = c.same_word_stability(
        train_ordered_context, val_ordered_context
    )
    shuffled_eligible, shuffled_values = c.same_word_stability(
        train_shuffled_context, val_shuffled_context
    )
    common = np.intersect1d(ordered_eligible, shuffled_eligible, assume_unique=True)
    ordered_map = dict(zip(ordered_eligible.tolist(), ordered_values.tolist()))
    shuffled_map = dict(zip(shuffled_eligible.tolist(), shuffled_values.tolist()))
    ordered_common = np.asarray([ordered_map[int(word)] for word in common])
    shuffled_common = np.asarray([shuffled_map[int(word)] for word in common])
    ordered_stability = float(ordered_common.mean()) if len(common) else 0.0
    shuffled_stability = float(shuffled_common.mean()) if len(common) else 0.0
    stability_gain = ordered_stability - shuffled_stability

    ordered_clustering = c.cluster_context(train_ordered_context)
    shuffled_clustering = c.cluster_context(train_shuffled_context)
    ordered_cohesion_values = c.heldout_cluster_cohesion(
        ordered_clustering, train_ordered_context, val_ordered_context
    )
    shuffled_cohesion_values = c.heldout_cluster_cohesion(
        shuffled_clustering, train_shuffled_context, val_shuffled_context
    )
    ordered_cohesion = (
        float(ordered_cohesion_values.mean())
        if len(ordered_cohesion_values)
        else 0.0
    )
    shuffled_cohesion = (
        float(shuffled_cohesion_values.mean())
        if len(shuffled_cohesion_values)
        else 0.0
    )
    cohesion_gain = ordered_cohesion - shuffled_cohesion

    train_adjacent = adjacent_snapshot(train_ordered)
    ordered_outputs = c.build_prototype_outputs(
        ordered_clustering, train_adjacent
    )
    shuffled_outputs = c.build_prototype_outputs(
        shuffled_clustering, train_adjacent
    )
    backoff = c.evaluate_backoff(
        val_text,
        interner,
        train_adjacent,
        ordered_clustering,
        ordered_outputs,
        shuffled_clustering,
        shuffled_outputs,
    )
    tail = backoff["tail"]
    tail_control_gain = (
        tail["ordered_prototype_top32_recall"]
        - tail["shuffled_prototype_top32_recall"]
    )
    tail_hybrid_gain = (
        tail["exact_plus_ordered_top32_recall"] - tail["exact_top16_recall"]
    )

    ordered_ratio = ordered_clustering.prototype_count / vocab_size
    context_gates = {
        "enough_common_stability_words": len(common) >= c.MIN_STABILITY_WORDS,
        "ordered_stability_absolute": ordered_stability
        >= c.MIN_ORDERED_STABILITY,
        "ordered_stability_beats_shuffled": stability_gain
        >= c.MIN_STABILITY_GAIN,
        "enough_heldout_cluster_members": len(ordered_cohesion_values)
        >= c.MIN_COHESION_SAMPLES,
        "ordered_heldout_cohesion_beats_shuffled": cohesion_gain
        >= c.MIN_COHESION_GAIN,
        "nontrivial_compression": (1.0 - ordered_ratio)
        >= c.MIN_MERGED_FRACTION,
        "no_prototype_collapse": ordered_ratio >= c.MIN_PROTOTYPE_RATIO
        and max(map(len, ordered_clustering.members)) <= c.MAX_PROTOTYPE_MEMBERS,
        "bounded_candidate_search": ordered_clustering.max_candidates
        <= c.MAX_CANDIDATES_PER_WORD,
        "no_vocabulary_pair_matrix": True,
        "exact_addresses_preserved": len(interner.address_to_id) == vocab_size,
    }
    context_gates["passed"] = all(context_gates.values())
    backoff_gates = {
        "enough_tail_pairs": tail["pairs"] >= c.MIN_TAIL_PAIRS,
        "ordered_tail_backoff_beats_shuffled": tail_control_gain
        >= c.MIN_TAIL_CONTROL_GAIN,
        "ordered_tail_hybrid_beats_exact": tail_hybrid_gain
        >= c.MIN_TAIL_HYBRID_GAIN,
    }
    backoff_gates["passed"] = all(backoff_gates.values())
    if context_gates["passed"] and backoff_gates["passed"]:
        verdict = "DISTANCE_LANE_CONTEXT_BACKOFF_PASS"
    elif context_gates["passed"]:
        verdict = "DISTANCE_LANE_CONTEXT_PATTERN_PASS_BACKOFF_FAIL"
    else:
        verdict = "DISTANCE_LANE_CONTEXT_FAIL"

    anchors = c.select_anchors(frequencies, interner)
    targets = c.target_rows(
        anchors,
        frequencies,
        interner,
        train_ordered_context,
        ordered_clustering,
    )
    total_edges = sum(
        snapshot.edges
        for snapshot in (
            train_ordered,
            train_shuffled,
            val_ordered,
            val_shuffled,
        )
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": "Learn shared distance-coded sequential binary context patterns over exact GLIM word addresses without quadratic storage or search.",
        "experiment_card": {
            "question": "Does adding fixed relative-position lanes turn the 104C signal into stable compression and rare-word backoff?",
            "invariant": "104C exact vocabulary/address, integer PPMI, 256-bit signatures, merge threshold, LSH budget, evaluation gates",
            "branch": "Six ordered relative-position lanes at distances 1 to 3",
            "control": "Same focal word, lane, update count, and unigram distribution with independently sampled neighbors",
            "metrics": "104C same-word stability, heldout cross-member cohesion, compression, adjacent tail recall, complexity",
            "gate": "Unchanged 104C gates: stability +3%p and >=60%; cohesion +2%p; >=5% merge; tail gains >=0.5%p",
            "claim_boundary": "A pass is distance-coded contextual transfer/backoff, not proof of human meaning, reasoning, BPC, or generation quality.",
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": c.sha256_file(corpus_path),
            "source_104c_results": str(source_104c_path),
            "source_104c_results_sha256": c.sha256_file(source_104c_path),
            "source_104c_verdict": source_104c["verdict"],
            "external_model": None,
            "pretrained_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "train_chars": len(train_text),
            "val_chars": len(val_text),
            "vocabulary": vocab_size,
            "distance_lanes": list(LANES),
            "top_k_per_lane": TOP_K_PER_LANE,
            "maximum_edges_per_word": len(LANES) * TOP_K_PER_LANE,
            "signature_bits": c.SIGNATURE_BITS,
            "merge_similarity": c.MERGE_SIMILARITY,
            "max_prototype_members": c.MAX_PROTOTYPE_MEMBERS,
            "max_candidates_per_word": c.MAX_CANDIDATES_PER_WORD,
            "gates_inherited_unchanged_from_104c": True,
            "backward_calls": 0,
        },
        "verification": verification,
        "data": {
            "train_words": train_words,
            "train_directed_lane_updates": train_graphs.directed_updates,
            "val_directed_lane_updates": val_graphs.directed_updates,
            "train_ordered_exact_edges": train_ordered.edges,
            "train_shuffled_exact_edges": train_shuffled.edges,
            "val_ordered_exact_edges": val_ordered.edges,
            "val_shuffled_exact_edges": val_shuffled.edges,
        },
        "signature": {
            "ordered_train_valid_words": int(train_ordered_context.valid.sum()),
            "shuffled_train_valid_words": int(train_shuffled_context.valid.sum()),
            "ordered_validation_valid_words": int(val_ordered_context.valid.sum()),
            "shuffled_validation_valid_words": int(val_shuffled_context.valid.sum()),
            "ordered_train_one_fraction": train_ordered_context.signature_one_fraction,
            "shuffled_train_one_fraction": train_shuffled_context.signature_one_fraction,
        },
        "stability": {
            "common_words": len(common),
            "ordered_train_validation_xnor": ordered_stability,
            "shuffled_train_validation_xnor": shuffled_stability,
            "ordered_minus_shuffled": stability_gain,
        },
        "ordered_clustering": {
            "prototype_count": ordered_clustering.prototype_count,
            "prototype_ratio": ordered_ratio,
            "merged_words": vocab_size - ordered_clustering.prototype_count,
            "largest_prototype": max(map(len, ordered_clustering.members)),
            "candidate_comparisons": ordered_clustering.comparisons,
            "max_candidates_for_one_word": ordered_clustering.max_candidates,
            "heldout_cohesion_samples": len(ordered_cohesion_values),
            "heldout_crossmember_xnor": ordered_cohesion,
        },
        "shuffled_clustering": {
            "prototype_count": shuffled_clustering.prototype_count,
            "prototype_ratio": shuffled_clustering.prototype_count / vocab_size,
            "largest_prototype": max(map(len, shuffled_clustering.members)),
            "candidate_comparisons": shuffled_clustering.comparisons,
            "max_candidates_for_one_word": shuffled_clustering.max_candidates,
            "heldout_cohesion_samples": len(shuffled_cohesion_values),
            "heldout_crossmember_xnor": shuffled_cohesion,
        },
        "cohesion": {"ordered_minus_shuffled": cohesion_gain},
        "backoff": backoff,
        "gains": {
            "tail_ordered_minus_shuffled_prototype": tail_control_gain,
            "tail_exact_plus_ordered_minus_exact": tail_hybrid_gain,
        },
        "frequency_stratified_targets": targets,
        "complexity": {
            "sequence_processing": "O(tokens * fixed_window)",
            "exact_edge_storage": "O(V * fixed_window * K)",
            "vocabulary_pair_storage": 0,
            "global_vocabulary_pair_scan": False,
            "maximum_lsh_candidates_per_word": c.MAX_CANDIDATES_PER_WORD,
            "actual_max_lsh_candidates_per_word": max(
                ordered_clustering.max_candidates,
                shuffled_clustering.max_candidates,
            ),
            "actual_packed_xnor_comparisons": ordered_clustering.comparisons
            + shuffled_clustering.comparisons,
            "total_exact_candidate_edges_four_snapshots": total_edges,
            "signature_payload_bytes_four_sets": 4
            * vocab_size
            * c.SIGNATURE_BYTES,
            "exact_address_bytes": interner.address_bytes,
        },
        "context_gates": context_gates,
        "backoff_gates": backoff_gates,
        "verdict": verdict,
        "meaning_proven": False,
        "colab_required": verdict == "DISTANCE_LANE_CONTEXT_BACKOFF_PASS",
    }
    atomic_json_dump(result, results_path)
    print(
        f"[104D-STABILITY] words={len(common):,} ordered={ordered_stability:.4f} "
        f"shuffled={shuffled_stability:.4f} gain={stability_gain:+.4f}"
    )
    print(
        f"[104D-COHESION] ordered={ordered_cohesion:.4f} n={len(ordered_cohesion_values):,} "
        f"shuffled={shuffled_cohesion:.4f} n={len(shuffled_cohesion_values):,} "
        f"gain={cohesion_gain:+.4f}"
    )
    print(
        f"[104D-CLUSTER] ordered={ordered_clustering.prototype_count:,}/{vocab_size:,} "
        f"({ordered_ratio:.3%}) comparisons={ordered_clustering.comparisons:,} "
        f"max_candidates={ordered_clustering.max_candidates}"
    )
    print(
        f"[104D-TAIL] pairs={tail['pairs']:,} exact={tail['exact_top16_recall']:.3%} "
        f"ordered={tail['ordered_prototype_top32_recall']:.3%} "
        f"shuffled={tail['shuffled_prototype_top32_recall']:.3%} "
        f"hybrid={tail['exact_plus_ordered_top32_recall']:.3%}"
    )
    for word, row in targets["head_frequent"].items():
        print(
            f"[104D-HEAD/{word}] freq={row['train_frequency']:,} "
            f"features={row['ppmi_features']} "
            f"members={[item['word'] for item in row['members'][:8]]}"
        )
    for word, row in targets["frequent_content_diagnostic"].items():
        print(
            f"[104D-CONTENT/{word}] freq={row['train_frequency']:,} "
            f"members={[item['word'] for item in row['members'][:8]]}"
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
