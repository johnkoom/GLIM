#!/usr/bin/env python3
"""GLIM3 104B: bounded bottom-up binary prototypes over exact-word transitions.

104A established that a sparse O(VK) exact-word transition graph contains
held-out order signal.  104B changes one mechanism: context-equivalent exact
addresses may share a fixed 256-bit prototype discovered bottom-up.  Exact
addresses remain untouched. Candidate search uses fixed-capacity bit buckets;
there is no vocabulary-wide pair scan or V x V allocation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import glim_encoder as glim
import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a


CODE_VERSION = "GLIM3_104B_BOTTOM_UP_BINARY_PROTOTYPE_LOCAL"
DEFAULT_CORPUS = a.DEFAULT_CORPUS
DEFAULT_104A_RESULTS = a.DEFAULT_RESULTS
DEFAULT_RESULTS = Path("glim3_104b_bottom_up_binary_prototype_results.json")
SEED = 104_6101

SIGNATURE_BITS = 256
OUT_ROTATION = 17
IN_ROTATION = 83
LSH_BANDS = 8
LSH_BAND_BITS = 8
BUCKET_CAPACITY = 64
MERGE_SIMILARITY = 0.68
MAX_PROTOTYPE_MEMBERS = 64
MIN_SIGNATURE_EDGES = 2
MIN_STABILITY_EDGES = 4
TAIL_MAX_COUNT = 31

MIN_STABILITY_WORDS = 512
MIN_ORDERED_STABILITY_GAIN = 0.02
MAX_PROTOTYPE_RATIO = 0.95
MIN_PROTOTYPE_RATIO = 0.10
MIN_TAIL_GAIN_VS_SHUFFLED_PROTOTYPE = 0.005
MAX_TAIL_TOP1_REGRESSION_VS_EXACT = 0.010
MAX_OVERALL_TOP1_REGRESSION_VS_EXACT = 0.020


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def rotate_bool(bits: np.ndarray, amount: int) -> np.ndarray:
    return np.roll(bits, amount)


def fold_word_codes(interner: a.ExactWordInterner) -> np.ndarray:
    """Deterministically fold original 58-bit frames; exact addresses remain stored."""
    positions = np.arange(glim.TOTAL_BITS, dtype=np.int32)
    codes = np.empty((len(interner.words), SIGNATURE_BITS), dtype=np.bool_)
    for word_id, word in enumerate(interner.words):
        accumulator = np.zeros(SIGNATURE_BITS, dtype=np.int16)
        for char_index, character in enumerate(word):
            frame = np.fromiter(
                (1 if bit == "1" else -1 for bit in glim.encode_syllable(character)),
                dtype=np.int16,
                count=glim.TOTAL_BITS,
            )
            for lane in range(5):
                target = (
                    positions + char_index * 67 + lane * glim.TOTAL_BITS
                ) % SIGNATURE_BITS
                accumulator[target] += frame
        # Length is bound as a phase, never used instead of the exact address.
        accumulator[(len(word) * 29) % SIGNATURE_BITS] += 3
        codes[word_id] = accumulator >= 0
    return codes


def context_signatures(
    outgoing: a.SparseTopKGraph,
    incoming: a.SparseTopKGraph,
    word_codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vocab_size = word_codes.shape[0]
    signatures = np.empty((vocab_size, SIGNATURE_BITS), dtype=np.bool_)
    edge_support = np.zeros(vocab_size, dtype=np.int32)
    valid = np.zeros(vocab_size, dtype=np.bool_)
    for word_id in range(vocab_size):
        accumulator = np.zeros(SIGNATURE_BITS, dtype=np.int32)
        out_edges = outgoing.ranked(word_id)
        in_edges = incoming.ranked(word_id)
        for neighbor, count in out_edges:
            weight = min(8, 1 + int(math.log2(max(count, 1))))
            bipolar = np.where(
                rotate_bool(word_codes[neighbor], OUT_ROTATION), 1, -1
            )
            accumulator += weight * bipolar
        for neighbor, count in in_edges:
            weight = min(8, 1 + int(math.log2(max(count, 1))))
            bipolar = np.where(
                rotate_bool(word_codes[neighbor], IN_ROTATION), 1, -1
            )
            accumulator += weight * bipolar
        support = len(out_edges) + len(in_edges)
        edge_support[word_id] = support
        valid[word_id] = support >= MIN_SIGNATURE_EDGES
        # Original word code breaks exact zero ties without adding learned floats.
        signatures[word_id] = (accumulator > 0) | (
            (accumulator == 0) & word_codes[word_id]
        )
    return signatures, edge_support, valid


def pack_signatures(signatures: np.ndarray) -> list[int]:
    packed = np.packbits(signatures, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def packed_xnor_similarity(left: int, right: int) -> float:
    mask = (1 << SIGNATURE_BITS) - 1
    xnor = (~(left ^ right)) & mask
    return xnor.bit_count() / SIGNATURE_BITS


def band_keys(signature: int) -> tuple[tuple[int, int], ...]:
    mask = (1 << LSH_BAND_BITS) - 1
    offsets = np.linspace(
        0,
        SIGNATURE_BITS - LSH_BAND_BITS,
        num=LSH_BANDS,
        dtype=np.int32,
    )
    return tuple(
        (band, (signature >> int(offset)) & mask)
        for band, offset in enumerate(offsets.tolist())
    )


@dataclass
class PrototypeClustering:
    mapping: np.ndarray
    members: list[list[int]]
    representatives: list[int]
    representative_signatures: list[int]
    candidate_comparisons: int
    max_candidates_per_word: int
    merged_words: int

    @property
    def prototype_count(self) -> int:
        return len(self.members)


def cluster_signatures(
    packed: list[int],
    valid: np.ndarray,
    support: np.ndarray,
) -> PrototypeClustering:
    vocab_size = len(packed)
    mapping = np.full(vocab_size, -1, dtype=np.int32)
    members: list[list[int]] = []
    representatives: list[int] = []
    representative_signatures: list[int] = []
    buckets: dict[tuple[int, int], list[int]] = {}
    candidate_comparisons = 0
    max_candidates = 0
    merged_words = 0
    order = sorted(range(vocab_size), key=lambda index: (-int(support[index]), index))
    for word_id in order:
        if not valid[word_id]:
            prototype_id = len(members)
            mapping[word_id] = prototype_id
            members.append([word_id])
            representatives.append(word_id)
            representative_signatures.append(packed[word_id])
            continue
        candidates: set[int] = set()
        for key in band_keys(packed[word_id]):
            candidates.update(buckets.get(key, ()))
        max_candidates = max(max_candidates, len(candidates))
        best_id: int | None = None
        best_similarity = -1.0
        for prototype_id in candidates:
            if len(members[prototype_id]) >= MAX_PROTOTYPE_MEMBERS:
                continue
            similarity = packed_xnor_similarity(
                packed[word_id], representative_signatures[prototype_id]
            )
            candidate_comparisons += 1
            if similarity > best_similarity:
                best_similarity = similarity
                best_id = prototype_id
        if best_id is not None and best_similarity >= MERGE_SIMILARITY:
            mapping[word_id] = best_id
            members[best_id].append(word_id)
            merged_words += 1
            continue
        prototype_id = len(members)
        mapping[word_id] = prototype_id
        members.append([word_id])
        representatives.append(word_id)
        representative_signatures.append(packed[word_id])
        for key in band_keys(packed[word_id]):
            bucket = buckets.setdefault(key, [])
            if len(bucket) < BUCKET_CAPACITY:
                bucket.append(prototype_id)
    if np.any(mapping < 0):
        raise AssertionError("unassigned exact word address")
    return PrototypeClustering(
        mapping=mapping,
        members=members,
        representatives=representatives,
        representative_signatures=representative_signatures,
        candidate_comparisons=candidate_comparisons,
        max_candidates_per_word=max_candidates,
        merged_words=merged_words,
    )


class WeightedTopKCounter:
    __slots__ = ("capacity", "data")

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.data: dict[int, int] = {}

    def update(self, item: int, weight: int) -> None:
        current = self.data.get(item)
        if current is not None:
            self.data[item] = min(a.COUNT_MAX, current + weight)
            return
        if len(self.data) < self.capacity:
            self.data[item] = min(a.COUNT_MAX, weight)
            return
        minimum_item, minimum_count = min(self.data.items(), key=lambda pair: pair[1])
        del self.data[minimum_item]
        self.data[item] = min(a.COUNT_MAX, minimum_count + weight)

    def prediction(self) -> int | None:
        if not self.data:
            return None
        return max(self.data.items(), key=lambda pair: (pair[1], -pair[0]))[0]


def build_prototype_outputs(
    clustering: PrototypeClustering,
    ordered_out: a.SparseTopKGraph,
) -> list[WeightedTopKCounter]:
    outputs = [WeightedTopKCounter(a.TOP_K) for _ in clustering.members]
    for source, counter in ordered_out.nodes.items():
        prototype = int(clustering.mapping[source])
        for target, count in counter.data.items():
            outputs[prototype].update(target, count)
    return outputs


def evaluate_prototypes(
    text: str,
    interner: a.ExactWordInterner,
    exact_graph: a.SparseTopKGraph,
    ordered_clustering: PrototypeClustering,
    ordered_outputs: list[WeightedTopKCounter],
    shuffled_clustering: PrototypeClustering,
    shuffled_outputs: list[WeightedTopKCounter],
    train_counts: np.ndarray,
) -> dict[str, Any]:
    totals = {
        "all": {"pairs": 0, "exact": 0, "ordered": 0, "shuffled": 0},
        "tail": {"pairs": 0, "exact": 0, "ordered": 0, "shuffled": 0},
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
            exact_prediction = exact_graph.prediction(previous)
            ordered_prototype = int(ordered_clustering.mapping[previous])
            shuffled_prototype = int(shuffled_clustering.mapping[previous])
            ordered_prediction = ordered_outputs[ordered_prototype].prediction()
            shuffled_prediction = shuffled_outputs[shuffled_prototype].prediction()
            for split in ("all", "tail"):
                if split == "tail" and train_counts[previous] > TAIL_MAX_COUNT:
                    continue
                totals[split]["pairs"] += 1
                totals[split]["exact"] += int(exact_prediction == word_id)
                totals[split]["ordered"] += int(ordered_prediction == word_id)
                totals[split]["shuffled"] += int(shuffled_prediction == word_id)
        previous = word_id
    result: dict[str, Any] = {}
    for split, counts in totals.items():
        denominator = max(counts["pairs"], 1)
        result[split] = {
            "pairs": counts["pairs"],
            "exact_top1": counts["exact"] / denominator,
            "ordered_prototype_top1": counts["ordered"] / denominator,
            "shuffled_prototype_top1": counts["shuffled"] / denominator,
        }
    return result


def signature_stability(
    train_signatures: list[int],
    train_support: np.ndarray,
    val_signatures: list[int],
    val_support: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    eligible = np.flatnonzero(
        (train_support >= MIN_STABILITY_EDGES)
        & (val_support >= MIN_STABILITY_EDGES)
    )
    similarities = np.asarray(
        [
            packed_xnor_similarity(train_signatures[index], val_signatures[index])
            for index in eligible.tolist()
        ],
        dtype=np.float64,
    )
    return eligible, similarities


def target_prototype_rows(
    clustering: PrototypeClustering,
    interner: a.ExactWordInterner,
    targets: tuple[str, ...],
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for word in targets:
        word_id = interner.word_to_id.get(word)
        if word_id is None:
            rows[word] = {"in_vocabulary": False}
            continue
        prototype = int(clustering.mapping[word_id])
        member_ids = clustering.members[prototype]
        rows[word] = {
            "in_vocabulary": True,
            "prototype_id": prototype,
            "prototype_size": len(member_ids),
            "members": [interner.words[index] for index in member_ids[:32]],
        }
    return rows


def select_frequency_anchors(
    frequencies: dict[str, int], interner: a.ExactWordInterner
) -> dict[str, tuple[str, ...]]:
    """Use frequent words for mechanism screening and rare words only as stress tests."""
    ranked = sorted(
        (
            (word, frequencies[word])
            for word in interner.words
            if 2 <= len(word) <= 8
        ),
        key=lambda pair: (-pair[1], pair[0]),
    )
    if len(ranked) < 64:
        raise AssertionError("not enough multi-character words for frequency anchors")
    head = tuple(word for word, _ in ranked[:12])
    middle_start = min(len(ranked) - 12, max(12, len(ranked) // 4))
    middle = tuple(word for word, _ in ranked[middle_start : middle_start + 12])
    tail_candidates = [
        word
        for word, count in reversed(ranked)
        if a.MIN_WORD_COUNT <= count <= a.MIN_WORD_COUNT + 4
    ]
    tail = tuple(tail_candidates[:12])
    registered = tuple(
        word for word in a.TARGET_WORDS if word in interner.word_to_id
    )
    return {
        "head_frequent": head,
        "middle_frequency": middle,
        "tail_stress": tail,
        "registered_semantic_diagnostics": registered,
    }


def self_test() -> dict[str, Any]:
    base = (1 << SIGNATURE_BITS) - 1
    near = base ^ ((1 << 16) - 1)
    far = 0
    packed = [base, near, far]
    valid = np.ones(3, dtype=np.bool_)
    support = np.asarray([10, 9, 8], dtype=np.int32)
    clustering = cluster_signatures(packed, valid, support)
    if clustering.mapping[0] != clustering.mapping[1]:
        raise AssertionError("near signatures did not merge")
    if clustering.mapping[0] == clustering.mapping[2]:
        raise AssertionError("opposite signatures merged")
    if packed_xnor_similarity(base, near) != 0.9375:
        raise AssertionError("packed XNOR/popcount similarity mismatch")
    return {
        "signature_bits": SIGNATURE_BITS,
        "near_pair_merged": True,
        "opposite_pair_separate": True,
        "packed_integer_xnor_popcount_executed": True,
        "vocabulary_pair_matrix_allocated": False,
    }


def load_104a_result(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("verdict") != "EXACT_WORD_ORDERED_TRANSITION_PASS":
        raise RuntimeError("104A did not authorize prototype merging")
    return payload


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus_path = Path(args.corpus).resolve()
    source_result_path = Path(args.source_results).resolve()
    results_path = Path(args.results).resolve()
    verification = self_test()
    print(f"[104B-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}
    source_104a = load_104a_result(source_result_path)
    required = args.train_chars + args.val_chars + 1_000_000
    print(f"[104B-DATA] reading {required:,} chars from {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    train_text, val_text = a.split_regions(text, args.train_chars, args.val_chars)
    del text
    frequencies, _, _ = a.word_frequencies(train_text)
    interner = a.ExactWordInterner.build(a.select_vocabulary(frequencies))
    frequency_anchors = select_frequency_anchors(frequencies, interner)
    train_counts = np.asarray(
        [frequencies[word] for word in interner.words], dtype=np.int64
    )

    train_ordered_out, train_ordered_in, train_shuffled_out, train_shuffled_in, train_audit = a.build_graphs(
        train_text, interner, train_counts, shuffle_seed=SEED + 1
    )
    val_ordered_out, val_ordered_in, val_shuffled_out, val_shuffled_in, val_audit = a.build_graphs(
        val_text, interner, train_counts, shuffle_seed=SEED + 2
    )
    word_codes = fold_word_codes(interner)
    train_ordered_bits, train_ordered_support, train_ordered_valid = context_signatures(
        train_ordered_out, train_ordered_in, word_codes
    )
    train_shuffled_bits, train_shuffled_support, train_shuffled_valid = context_signatures(
        train_shuffled_out, train_shuffled_in, word_codes
    )
    val_ordered_bits, val_ordered_support, _ = context_signatures(
        val_ordered_out, val_ordered_in, word_codes
    )
    val_shuffled_bits, val_shuffled_support, _ = context_signatures(
        val_shuffled_out, val_shuffled_in, word_codes
    )
    train_ordered_packed = pack_signatures(train_ordered_bits)
    train_shuffled_packed = pack_signatures(train_shuffled_bits)
    val_ordered_packed = pack_signatures(val_ordered_bits)
    val_shuffled_packed = pack_signatures(val_shuffled_bits)

    ordered_clustering = cluster_signatures(
        train_ordered_packed, train_ordered_valid, train_ordered_support
    )
    shuffled_clustering = cluster_signatures(
        train_shuffled_packed, train_shuffled_valid, train_shuffled_support
    )
    ordered_outputs = build_prototype_outputs(ordered_clustering, train_ordered_out)
    shuffled_outputs = build_prototype_outputs(shuffled_clustering, train_ordered_out)
    prediction = evaluate_prototypes(
        val_text,
        interner,
        train_ordered_out,
        ordered_clustering,
        ordered_outputs,
        shuffled_clustering,
        shuffled_outputs,
        train_counts,
    )

    ordered_eligible, ordered_stability = signature_stability(
        train_ordered_packed,
        train_ordered_support,
        val_ordered_packed,
        val_ordered_support,
    )
    shuffled_eligible, shuffled_stability = signature_stability(
        train_shuffled_packed,
        train_shuffled_support,
        val_shuffled_packed,
        val_shuffled_support,
    )
    common = np.intersect1d(ordered_eligible, shuffled_eligible)
    ordered_by_id = {
        int(index): float(value)
        for index, value in zip(ordered_eligible.tolist(), ordered_stability.tolist())
    }
    shuffled_by_id = {
        int(index): float(value)
        for index, value in zip(shuffled_eligible.tolist(), shuffled_stability.tolist())
    }
    ordered_common = np.asarray([ordered_by_id[int(index)] for index in common])
    shuffled_common = np.asarray([shuffled_by_id[int(index)] for index in common])
    mean_ordered_stability = float(ordered_common.mean()) if len(common) else 0.0
    mean_shuffled_stability = float(shuffled_common.mean()) if len(common) else 0.0
    stability_gain = mean_ordered_stability - mean_shuffled_stability

    vocab_size = len(interner.words)
    ordered_ratio = ordered_clustering.prototype_count / vocab_size
    shuffled_ratio = shuffled_clustering.prototype_count / vocab_size
    tail = prediction["tail"]
    overall = prediction["all"]
    tail_gain_control = (
        tail["ordered_prototype_top1"] - tail["shuffled_prototype_top1"]
    )
    tail_regression = tail["ordered_prototype_top1"] - tail["exact_top1"]
    overall_regression = (
        overall["ordered_prototype_top1"] - overall["exact_top1"]
    )
    max_candidate_bound = LSH_BANDS * BUCKET_CAPACITY
    gates = {
        "source_104a_authorized": True,
        "enough_stability_words": len(common) >= MIN_STABILITY_WORDS,
        "ordered_context_more_stable_than_shuffled": stability_gain
        >= MIN_ORDERED_STABILITY_GAIN,
        "nontrivial_bounded_compression": MIN_PROTOTYPE_RATIO
        <= ordered_ratio
        <= MAX_PROTOTYPE_RATIO,
        "tail_beats_shuffled_prototype": tail_gain_control
        >= MIN_TAIL_GAIN_VS_SHUFFLED_PROTOTYPE,
        "tail_non_regression_vs_exact": tail_regression
        >= -MAX_TAIL_TOP1_REGRESSION_VS_EXACT,
        "overall_non_regression_vs_exact": overall_regression
        >= -MAX_OVERALL_TOP1_REGRESSION_VS_EXACT,
        "bounded_candidate_search": ordered_clustering.max_candidates_per_word
        <= max_candidate_bound
        and shuffled_clustering.max_candidates_per_word <= max_candidate_bound,
        "no_vocabulary_pair_matrix": True,
        "exact_addresses_preserved": len(interner.address_to_id) == vocab_size,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "BOTTOM_UP_BINARY_PROTOTYPE_PASS"
        if gates["passed"]
        else "BOTTOM_UP_BINARY_PROTOTYPE_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": "Compress exact-word sequential relations into shared bottom-up binary prototypes without V squared search or identity loss.",
        "experiment_card": {
            "question": "Can bounded binary context prototypes compress exact nodes and improve rare-word backoff beyond shuffled-order grouping?",
            "invariant": "104A corpus/split/tokenizer/vocabulary/top-K exact graph",
            "branch": "256-bit ordered incoming/outgoing context signature with fixed-bucket bottom-up merging",
            "control": "Identical signatures and merger built from independently shuffled-order graphs",
            "metrics": "train-val signature stability, prototype ratio, tail/overall top1, candidate comparisons",
            "gate": "stability +2%p, 5%+ merge without collapse, tail control gain +0.5%p, <=1%p tail and <=2%p overall regression",
            "claim_boundary": "A pass is bounded contextual compression and backoff, not human meaning, stemming, polysemy resolution, or generation gain.",
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "source_104a_results": str(source_result_path),
            "source_104a_results_sha256": sha256_file(source_result_path),
            "source_104a_verdict": source_104a["verdict"],
            "external_model": None,
            "pretrained_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "train_chars": len(train_text),
            "val_chars": len(val_text),
            "signature_bits": SIGNATURE_BITS,
            "lsh_bands": LSH_BANDS,
            "lsh_band_bits": LSH_BAND_BITS,
            "bucket_capacity": BUCKET_CAPACITY,
            "merge_similarity": MERGE_SIMILARITY,
            "max_prototype_members": MAX_PROTOTYPE_MEMBERS,
            "top_k_per_node": a.TOP_K,
            "packed_integer_xnor_popcount_executed": True,
            "packed_xnor_comparisons": ordered_clustering.candidate_comparisons
            + shuffled_clustering.candidate_comparisons,
            "backward_calls": 0,
        },
        "verification": verification,
        "train_audit": train_audit,
        "val_audit": val_audit,
        "stability": {
            "common_eligible_words": len(common),
            "ordered_mean_xnor": mean_ordered_stability,
            "shuffled_mean_xnor": mean_shuffled_stability,
            "ordered_minus_shuffled": stability_gain,
        },
        "ordered_clustering": {
            "prototype_count": ordered_clustering.prototype_count,
            "prototype_ratio": ordered_ratio,
            "merged_words": ordered_clustering.merged_words,
            "candidate_comparisons": ordered_clustering.candidate_comparisons,
            "max_candidates_per_word": ordered_clustering.max_candidates_per_word,
            "largest_prototype": max(map(len, ordered_clustering.members)),
            "targets": {
                group: target_prototype_rows(ordered_clustering, interner, words)
                for group, words in frequency_anchors.items()
            },
        },
        "shuffled_clustering": {
            "prototype_count": shuffled_clustering.prototype_count,
            "prototype_ratio": shuffled_ratio,
            "merged_words": shuffled_clustering.merged_words,
            "candidate_comparisons": shuffled_clustering.candidate_comparisons,
            "max_candidates_per_word": shuffled_clustering.max_candidates_per_word,
            "largest_prototype": max(map(len, shuffled_clustering.members)),
            "targets": {
                group: target_prototype_rows(shuffled_clustering, interner, words)
                for group, words in frequency_anchors.items()
            },
        },
        "prediction": prediction,
        "deltas": {
            "tail_ordered_minus_shuffled_prototype": tail_gain_control,
            "tail_ordered_prototype_minus_exact": tail_regression,
            "overall_ordered_prototype_minus_exact": overall_regression,
        },
        "complexity": {
            "sequence_graph": "O(VK)",
            "signature_build": "O(VKB)",
            "candidate_search": "O(V * bands * bucket_cap)",
            "vocabulary_pair_storage": 0,
            "global_pairwise_word_comparisons": 0,
            "candidate_bound_per_word": max_candidate_bound,
            "exact_address_bytes": interner.address_bytes,
            "binary_signature_bytes": vocab_size * SIGNATURE_BITS // 8,
            "prototype_mapping_bytes_int32": vocab_size * 4,
        },
        "gates": gates,
        "verdict": verdict,
        "language_integration_authorized": bool(gates["passed"]),
        "colab_required": False,
    }
    atomic_json_dump(result, results_path)
    print(
        f"[104B-STABILITY] words={len(common):,} ordered={mean_ordered_stability:.4f} "
        f"shuffled={mean_shuffled_stability:.4f} gain={stability_gain:+.4f}"
    )
    print(
        f"[104B-CLUSTER] ordered={ordered_clustering.prototype_count:,}/{vocab_size:,} "
        f"({ordered_ratio:.3%}) shuffled={shuffled_clustering.prototype_count:,} "
        f"comparisons={ordered_clustering.candidate_comparisons:,}"
    )
    print(
        f"[104B-PRED] tail exact={tail['exact_top1']:.3%} "
        f"ordered={tail['ordered_prototype_top1']:.3%} "
        f"shuffled={tail['shuffled_prototype_top1']:.3%} "
        f"overall exact={overall['exact_top1']:.3%} "
        f"ordered={overall['ordered_prototype_top1']:.3%}"
    )
    for word, row in result["ordered_clustering"]["targets"]["head_frequent"].items():
        if row.get("in_vocabulary"):
            print(f"[104B-HEAD/{word}] {row['members'][:12]}")
    registered_rows = result["ordered_clustering"]["targets"][
        "registered_semantic_diagnostics"
    ]
    for word, row in registered_rows.items():
        if row.get("in_vocabulary"):
            print(f"[104B-STRESS/{word}] {row['members'][:12]}")
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--source-results", default=str(DEFAULT_104A_RESULTS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=a.TRAIN_CHARS)
    parser.add_argument("--val-chars", type=int, default=a.VAL_CHARS)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
