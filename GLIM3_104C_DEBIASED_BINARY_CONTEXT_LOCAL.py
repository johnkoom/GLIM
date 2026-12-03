#!/usr/bin/env python3
"""GLIM3 104C: debiased binary context prototypes over exact GLIM word addresses.

104A established that ordered exact-word transitions contain held-out signal.
104B failed because raw frequency made most binary signatures look alike. 104C
keeps every exact address and bounded top-K edge, exactly recounts only those
candidate edges, removes the unigram expectation with quantized positive PMI,
and then searches for shared binary context patterns with a fixed LSH budget.

No V x V table or global vocabulary scan is allocated. A successful run would
show shared contextual structure and bounded backoff, not human-level meaning.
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

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a


CODE_VERSION = "GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL"
DEFAULT_RESULTS = Path("glim3_104c_debiased_binary_context_results.json")
SOURCE_104A_RESULTS = Path("glim3_104a_exact_word_sequence_graph_results.json")
SEED = 104_7101

SIGNATURE_BITS = 256
SIGNATURE_BYTES = SIGNATURE_BITS // 8
MIN_EXACT_EDGE_COUNT = 2
MIN_PPMI_FEATURES = 4
PPMI_SHRINK = 3
PPMI_SCALE = 2.0
PPMI_MAX_WEIGHT = 15

LSH_BANDS = 32
LSH_BAND_BITS = 8
LSH_BUCKET_CAPACITY = 16
MAX_CANDIDATES_PER_WORD = LSH_BANDS * LSH_BUCKET_CAPACITY
MERGE_SIMILARITY = 0.72
MAX_PROTOTYPE_MEMBERS = 32
PROTOTYPE_OUTPUT_K = 32
TAIL_MAX_TRANSITIONS = 64

MIN_STABILITY_WORDS = 1_000
MIN_STABILITY_GAIN = 0.030
MIN_ORDERED_STABILITY = 0.600
MIN_COHESION_SAMPLES = 256
MIN_COHESION_GAIN = 0.020
MIN_MERGED_FRACTION = 0.05
MIN_PROTOTYPE_RATIO = 0.20
MIN_TAIL_PAIRS = 1_000
MIN_TAIL_CONTROL_GAIN = 0.005
MIN_TAIL_HYBRID_GAIN = 0.005

FREQUENT_CONTENT_CANDIDATES = (
    "사람",
    "사회",
    "문제",
    "세계",
    "시간",
    "한국",
    "정부",
    "생각",
    "문화",
    "역사",
    "교육",
    "언어",
    "문자",
    "학교",
    "병원",
    "경제",
)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class ExactCandidateSnapshot:
    """Exact counts only for preselected O(VK) candidate edges."""

    outgoing: list[dict[int, int]]
    incoming: list[dict[int, int]]
    outgoing_totals: np.ndarray
    incoming_totals: np.ndarray
    transitions: int

    @property
    def edges(self) -> int:
        return sum(len(row) for row in self.outgoing)


def candidate_sets(graph: a.SparseTopKGraph) -> dict[int, frozenset[int]]:
    return {
        source: frozenset(counter.data)
        for source, counter in graph.nodes.items()
    }


def empty_snapshot(vocab_size: int) -> ExactCandidateSnapshot:
    return ExactCandidateSnapshot(
        outgoing=[{} for _ in range(vocab_size)],
        incoming=[{} for _ in range(vocab_size)],
        outgoing_totals=np.zeros(vocab_size, dtype=np.int64),
        incoming_totals=np.zeros(vocab_size, dtype=np.int64),
        transitions=0,
    )


def update_snapshot(
    snapshot: ExactCandidateSnapshot,
    source: int,
    target: int,
    outgoing_candidates: dict[int, frozenset[int]],
    incoming_candidates: dict[int, frozenset[int]],
) -> None:
    snapshot.outgoing_totals[source] += 1
    snapshot.incoming_totals[target] += 1
    snapshot.transitions += 1
    if target in outgoing_candidates.get(source, ()):
        row = snapshot.outgoing[source]
        row[target] = row.get(target, 0) + 1
    if source in incoming_candidates.get(target, ()):
        row = snapshot.incoming[target]
        row[source] = row.get(source, 0) + 1


def exact_recount_pair(
    text: str,
    interner: a.ExactWordInterner,
    vocab_counts: np.ndarray,
    ordered_out: a.SparseTopKGraph,
    ordered_in: a.SparseTopKGraph,
    shuffled_out: a.SparseTopKGraph,
    shuffled_in: a.SparseTopKGraph,
    shuffle_seed: int,
) -> tuple[ExactCandidateSnapshot, ExactCandidateSnapshot]:
    """Replay ordered and matched shuffled streams; never count non-candidates."""
    vocab_size = len(interner.words)
    ordered = empty_snapshot(vocab_size)
    shuffled = empty_snapshot(vocab_size)
    oo = candidate_sets(ordered_out)
    oi = candidate_sets(ordered_in)
    so = candidate_sets(shuffled_out)
    si = candidate_sets(shuffled_in)
    sampler = a.BufferedUnigramSampler(vocab_counts, shuffle_seed)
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
            update_snapshot(ordered, previous, word_id, oo, oi)
            shuffled_target = sampler.sample()
            update_snapshot(shuffled, previous, shuffled_target, so, si)
        previous = word_id
    if ordered.transitions != shuffled.transitions:
        raise AssertionError("ordered/shuffled recount update mismatch")
    for snapshot in (ordered, shuffled):
        if snapshot.edges > vocab_size * a.TOP_K:
            raise AssertionError("exact recount exceeded O(VK)")
        if any(len(row) > a.TOP_K for row in snapshot.outgoing):
            raise AssertionError("exact recount row exceeded top-K")
    return ordered, shuffled


def binary_feature_codes(
    interner: a.ExactWordInterner, person: bytes
) -> np.ndarray:
    """Balanced deterministic mixer of exact frame addresses; learns no meaning."""
    if len(person) > 16:
        raise ValueError("BLAKE2 personalization must fit 16 bytes")
    result = np.empty((len(interner.words), SIGNATURE_BITS), dtype=np.bool_)
    for word_id, address in enumerate(interner.addresses):
        digest = hashlib.blake2b(
            address, digest_size=SIGNATURE_BYTES, person=person
        ).digest()
        result[word_id] = np.unpackbits(
            np.frombuffer(digest, dtype=np.uint8), bitorder="little"
        ).astype(np.bool_, copy=False)
    return result


def quantized_ppmi(
    count: int,
    total: int,
    row_total: int,
    column_total: int,
) -> int:
    if (
        count < MIN_EXACT_EDGE_COUNT
        or total <= 0
        or row_total <= 0
        or column_total <= 0
    ):
        return 0
    raw = math.log2((count * total) / (row_total * column_total))
    if raw <= 0:
        return 0
    shrunk = raw * count / (count + PPMI_SHRINK)
    return max(0, min(PPMI_MAX_WEIGHT, int(round(shrunk * PPMI_SCALE))))


@dataclass
class BinaryContext:
    signatures: np.ndarray
    packed: list[int]
    valid: np.ndarray
    feature_counts: np.ndarray
    signature_one_fraction: float


def build_binary_context(
    snapshot: ExactCandidateSnapshot,
    out_codes: np.ndarray,
    in_codes: np.ndarray,
    tie_codes: np.ndarray,
) -> BinaryContext:
    vocab_size = len(snapshot.outgoing)
    signatures = np.empty((vocab_size, SIGNATURE_BITS), dtype=np.bool_)
    feature_counts = np.zeros(vocab_size, dtype=np.int32)
    for word_id in range(vocab_size):
        accumulator = np.zeros(SIGNATURE_BITS, dtype=np.int32)
        features = 0
        for neighbor, count in snapshot.outgoing[word_id].items():
            weight = quantized_ppmi(
                count,
                snapshot.transitions,
                int(snapshot.outgoing_totals[word_id]),
                int(snapshot.incoming_totals[neighbor]),
            )
            if weight:
                accumulator += weight * np.where(out_codes[neighbor], 1, -1)
                features += 1
        for neighbor, count in snapshot.incoming[word_id].items():
            weight = quantized_ppmi(
                count,
                snapshot.transitions,
                int(snapshot.incoming_totals[word_id]),
                int(snapshot.outgoing_totals[neighbor]),
            )
            if weight:
                accumulator += weight * np.where(in_codes[neighbor], 1, -1)
                features += 1
        feature_counts[word_id] = features
        signatures[word_id] = (accumulator > 0) | (
            (accumulator == 0) & tie_codes[word_id]
        )
    packed_bytes = np.packbits(signatures, axis=1, bitorder="little")
    packed = [int.from_bytes(row.tobytes(), "little") for row in packed_bytes]
    return BinaryContext(
        signatures=signatures,
        packed=packed,
        valid=feature_counts >= MIN_PPMI_FEATURES,
        feature_counts=feature_counts,
        signature_one_fraction=float(signatures.mean()),
    )


def packed_xnor_similarity(left: int, right: int) -> float:
    mask = (1 << SIGNATURE_BITS) - 1
    return (((~(left ^ right)) & mask).bit_count()) / SIGNATURE_BITS


def band_keys(signature: int) -> tuple[tuple[int, int], ...]:
    mask = (1 << LSH_BAND_BITS) - 1
    return tuple(
        (band, (signature >> (band * LSH_BAND_BITS)) & mask)
        for band in range(LSH_BANDS)
    )


@dataclass
class Clustering:
    mapping: np.ndarray
    members: list[list[int]]
    representatives: list[int]
    representative_signatures: list[int]
    comparisons: int
    max_candidates: int

    @property
    def prototype_count(self) -> int:
        return len(self.members)


def cluster_context(context: BinaryContext) -> Clustering:
    vocab_size = len(context.packed)
    mapping = np.full(vocab_size, -1, dtype=np.int32)
    members: list[list[int]] = []
    representatives: list[int] = []
    representative_signatures: list[int] = []
    buckets: dict[tuple[int, int], list[int]] = {}
    comparisons = 0
    max_candidates = 0
    order = sorted(
        range(vocab_size),
        key=lambda word_id: (-int(context.feature_counts[word_id]), word_id),
    )
    for word_id in order:
        candidates: set[int] = set()
        if context.valid[word_id]:
            for key in band_keys(context.packed[word_id]):
                candidates.update(buckets.get(key, ()))
        if len(candidates) > MAX_CANDIDATES_PER_WORD:
            raise AssertionError("LSH candidate budget exceeded")
        max_candidates = max(max_candidates, len(candidates))
        best: int | None = None
        best_similarity = -1.0
        for prototype in candidates:
            if len(members[prototype]) >= MAX_PROTOTYPE_MEMBERS:
                continue
            similarity = packed_xnor_similarity(
                context.packed[word_id], representative_signatures[prototype]
            )
            comparisons += 1
            if similarity > best_similarity:
                best_similarity = similarity
                best = prototype
        if best is not None and best_similarity >= MERGE_SIMILARITY:
            mapping[word_id] = best
            members[best].append(word_id)
            continue
        prototype = len(members)
        mapping[word_id] = prototype
        members.append([word_id])
        representatives.append(word_id)
        representative_signatures.append(context.packed[word_id])
        if context.valid[word_id]:
            for key in band_keys(context.packed[word_id]):
                bucket = buckets.setdefault(key, [])
                if len(bucket) < LSH_BUCKET_CAPACITY:
                    bucket.append(prototype)
    if np.any(mapping < 0):
        raise AssertionError("unassigned exact address")
    return Clustering(
        mapping=mapping,
        members=members,
        representatives=representatives,
        representative_signatures=representative_signatures,
        comparisons=comparisons,
        max_candidates=max_candidates,
    )


def same_word_stability(
    train: BinaryContext, validation: BinaryContext
) -> tuple[np.ndarray, np.ndarray]:
    eligible = np.flatnonzero(train.valid & validation.valid)
    similarities = np.asarray(
        [
            packed_xnor_similarity(train.packed[index], validation.packed[index])
            for index in eligible.tolist()
        ],
        dtype=np.float64,
    )
    return eligible, similarities


def heldout_cluster_cohesion(
    clustering: Clustering,
    train: BinaryContext,
    validation: BinaryContext,
) -> np.ndarray:
    values: list[float] = []
    for prototype, member_ids in enumerate(clustering.members):
        if len(member_ids) < 2:
            continue
        representative = clustering.representatives[prototype]
        if not train.valid[representative]:
            continue
        train_signature = train.packed[representative]
        for member in member_ids:
            if member == representative or not validation.valid[member]:
                continue
            values.append(
                packed_xnor_similarity(train_signature, validation.packed[member])
            )
    return np.asarray(values, dtype=np.float64)


class WeightedTopK:
    __slots__ = ("capacity", "data")

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data: dict[int, int] = {}

    def update(self, item: int, count: int) -> None:
        current = self.data.get(item)
        if current is not None:
            self.data[item] = current + count
            return
        if len(self.data) < self.capacity:
            self.data[item] = count
            return
        minimum_item, minimum_count = min(self.data.items(), key=lambda pair: pair[1])
        if count > minimum_count:
            del self.data[minimum_item]
            self.data[item] = count


def build_prototype_outputs(
    clustering: Clustering, snapshot: ExactCandidateSnapshot
) -> list[WeightedTopK]:
    outputs = [WeightedTopK(PROTOTYPE_OUTPUT_K) for _ in clustering.members]
    for source, row in enumerate(snapshot.outgoing):
        output = outputs[int(clustering.mapping[source])]
        for target, count in row.items():
            output.update(target, count)
    return outputs


def evaluate_backoff(
    text: str,
    interner: a.ExactWordInterner,
    train_exact: ExactCandidateSnapshot,
    ordered_clustering: Clustering,
    ordered_outputs: list[WeightedTopK],
    shuffled_clustering: Clustering,
    shuffled_outputs: list[WeightedTopK],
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
            ordered_output = ordered_outputs[int(ordered_clustering.mapping[previous])]
            shuffled_output = shuffled_outputs[int(shuffled_clustering.mapping[previous])]
            ordered_hit = word_id in ordered_output.data
            shuffled_hit = word_id in shuffled_output.data
            hybrid_hit = exact_hit or ordered_hit
            for split in ("all", "tail"):
                if (
                    split == "tail"
                    and train_exact.outgoing_totals[previous] > TAIL_MAX_TRANSITIONS
                ):
                    continue
                row = totals[split]
                row["pairs"] += 1
                row["exact"] += int(exact_hit)
                row["ordered"] += int(ordered_hit)
                row["shuffled"] += int(shuffled_hit)
                row["hybrid"] += int(hybrid_hit)
        previous = word_id
    result: dict[str, Any] = {}
    for split, row in totals.items():
        denominator = max(row["pairs"], 1)
        result[split] = {
            "pairs": row["pairs"],
            "exact_top16_recall": row["exact"] / denominator,
            "ordered_prototype_top32_recall": row["ordered"] / denominator,
            "shuffled_prototype_top32_recall": row["shuffled"] / denominator,
            "exact_plus_ordered_top32_recall": row["hybrid"] / denominator,
        }
    return result


def select_anchors(
    frequencies: dict[str, int], interner: a.ExactWordInterner
) -> dict[str, tuple[str, ...]]:
    in_vocab = interner.word_to_id
    head = sorted(
        (
            word
            for word in interner.words
            if 2 <= len(word) <= 8
        ),
        key=lambda word: (-frequencies[word], word),
    )[:12]
    content = sorted(
        (word for word in FREQUENT_CONTENT_CANDIDATES if word in in_vocab),
        key=lambda word: (-frequencies[word], word),
    )[:12]
    registered = tuple(word for word in a.TARGET_WORDS if word in in_vocab)
    return {
        "head_frequent": tuple(head),
        "frequent_content_diagnostic": tuple(content),
        "registered_stress": registered,
    }


def target_rows(
    targets: dict[str, tuple[str, ...]],
    frequencies: dict[str, int],
    interner: a.ExactWordInterner,
    context: BinaryContext,
    clustering: Clustering,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for group, words in targets.items():
        rows: dict[str, Any] = {}
        for word in words:
            word_id = interner.word_to_id[word]
            prototype = int(clustering.mapping[word_id])
            representative_signature = clustering.representative_signatures[prototype]
            members = sorted(
                clustering.members[prototype],
                key=lambda member: (
                    -packed_xnor_similarity(
                        context.packed[member], representative_signature
                    ),
                    -frequencies[interner.words[member]],
                    interner.words[member],
                ),
            )
            rows[word] = {
                "train_frequency": frequencies[word],
                "ppmi_features": int(context.feature_counts[word_id]),
                "valid_signature": bool(context.valid[word_id]),
                "prototype_id": prototype,
                "prototype_size": len(members),
                "members": [
                    {
                        "word": interner.words[member],
                        "frequency": frequencies[interner.words[member]],
                        "xnor_to_representative": packed_xnor_similarity(
                            context.packed[member], representative_signature
                        ),
                    }
                    for member in members[:16]
                ],
            }
        result[group] = rows
    return result


def self_test() -> dict[str, Any]:
    strong = quantized_ppmi(20, 1000, 40, 50)
    expected = quantized_ppmi(20, 1000, 400, 500)
    base = (1 << SIGNATURE_BITS) - 1
    near = base ^ ((1 << 12) - 1)
    opposite = 0
    valid = np.asarray([True, True, True], dtype=np.bool_)
    signatures = np.asarray(
        [
            np.ones(SIGNATURE_BITS, dtype=np.bool_),
            np.asarray([(near >> bit) & 1 for bit in range(SIGNATURE_BITS)], dtype=np.bool_),
            np.zeros(SIGNATURE_BITS, dtype=np.bool_),
        ]
    )
    context = BinaryContext(
        signatures=signatures,
        packed=[base, near, opposite],
        valid=valid,
        feature_counts=np.asarray([10, 9, 8], dtype=np.int32),
        signature_one_fraction=float(signatures.mean()),
    )
    clustered = cluster_context(context)
    near_merged = clustered.mapping[0] == clustered.mapping[1]
    opposite_separate = clustered.mapping[0] != clustered.mapping[2]
    if not (strong > expected and near_merged and opposite_separate):
        raise AssertionError("104C self-test failed")
    return {
        "ppmi_specific_edge_exceeds_expected_edge": strong > expected,
        "near_signature_merged": bool(near_merged),
        "opposite_signature_separate": bool(opposite_separate),
        "packed_xnor_popcount_executed": True,
        "vocabulary_pair_matrix_allocated": False,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print(f"[104C-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    source_results_path = SOURCE_104A_RESULTS.resolve()
    source_result = json.loads(source_results_path.read_text(encoding="utf-8"))
    if source_result.get("verdict") != "EXACT_WORD_ORDERED_TRANSITION_PASS":
        raise RuntimeError("104A did not establish ordered exact-word signal")

    required = args.train_chars + args.val_chars + 1_000_000
    print(f"[104C-DATA] reading {required:,} chars from {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    train_text, val_text = a.split_regions(text, args.train_chars, args.val_chars)
    del text
    frequencies, train_words, _ = a.word_frequencies(train_text)
    selected_words = a.select_vocabulary(frequencies)
    interner = a.ExactWordInterner.build(selected_words)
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
    train_ordered, train_shuffled = exact_recount_pair(
        train_text,
        interner,
        vocab_counts,
        *train_graphs[:4],
        shuffle_seed=train_seed,
    )
    val_ordered, val_shuffled = exact_recount_pair(
        val_text,
        interner,
        vocab_counts,
        *val_graphs[:4],
        shuffle_seed=val_seed,
    )

    out_codes = binary_feature_codes(interner, b"GLIM104C-OUT")
    in_codes = binary_feature_codes(interner, b"GLIM104C-IN")
    tie_codes = binary_feature_codes(interner, b"GLIM104C-TIE")
    train_ordered_context = build_binary_context(
        train_ordered, out_codes, in_codes, tie_codes
    )
    train_shuffled_context = build_binary_context(
        train_shuffled, out_codes, in_codes, tie_codes
    )
    val_ordered_context = build_binary_context(
        val_ordered, out_codes, in_codes, tie_codes
    )
    val_shuffled_context = build_binary_context(
        val_shuffled, out_codes, in_codes, tie_codes
    )

    ordered_eligible, ordered_stability = same_word_stability(
        train_ordered_context, val_ordered_context
    )
    shuffled_eligible, shuffled_stability = same_word_stability(
        train_shuffled_context, val_shuffled_context
    )
    common = np.intersect1d(ordered_eligible, shuffled_eligible, assume_unique=True)
    ordered_map = {
        int(word): float(value)
        for word, value in zip(ordered_eligible.tolist(), ordered_stability.tolist())
    }
    shuffled_map = {
        int(word): float(value)
        for word, value in zip(shuffled_eligible.tolist(), shuffled_stability.tolist())
    }
    ordered_common = np.asarray([ordered_map[int(word)] for word in common])
    shuffled_common = np.asarray([shuffled_map[int(word)] for word in common])
    ordered_stability_mean = float(ordered_common.mean()) if len(common) else 0.0
    shuffled_stability_mean = float(shuffled_common.mean()) if len(common) else 0.0
    stability_gain = ordered_stability_mean - shuffled_stability_mean

    ordered_clustering = cluster_context(train_ordered_context)
    shuffled_clustering = cluster_context(train_shuffled_context)
    ordered_cohesion_values = heldout_cluster_cohesion(
        ordered_clustering, train_ordered_context, val_ordered_context
    )
    shuffled_cohesion_values = heldout_cluster_cohesion(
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

    ordered_outputs = build_prototype_outputs(ordered_clustering, train_ordered)
    shuffled_outputs = build_prototype_outputs(shuffled_clustering, train_ordered)
    backoff = evaluate_backoff(
        val_text,
        interner,
        train_ordered,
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
    merged_fraction = 1.0 - ordered_ratio
    context_gates = {
        "enough_common_stability_words": len(common) >= MIN_STABILITY_WORDS,
        "ordered_stability_absolute": ordered_stability_mean
        >= MIN_ORDERED_STABILITY,
        "ordered_stability_beats_shuffled": stability_gain
        >= MIN_STABILITY_GAIN,
        "enough_heldout_cluster_members": len(ordered_cohesion_values)
        >= MIN_COHESION_SAMPLES,
        "ordered_heldout_cohesion_beats_shuffled": cohesion_gain
        >= MIN_COHESION_GAIN,
        "nontrivial_compression": merged_fraction >= MIN_MERGED_FRACTION,
        "no_prototype_collapse": ordered_ratio >= MIN_PROTOTYPE_RATIO
        and max(map(len, ordered_clustering.members)) <= MAX_PROTOTYPE_MEMBERS,
        "bounded_candidate_search": ordered_clustering.max_candidates
        <= MAX_CANDIDATES_PER_WORD,
        "no_vocabulary_pair_matrix": True,
        "exact_addresses_preserved": len(interner.address_to_id) == vocab_size,
    }
    context_gates["passed"] = all(context_gates.values())
    backoff_gates = {
        "enough_tail_pairs": tail["pairs"] >= MIN_TAIL_PAIRS,
        "ordered_tail_backoff_beats_shuffled": tail_control_gain
        >= MIN_TAIL_CONTROL_GAIN,
        "ordered_tail_hybrid_beats_exact": tail_hybrid_gain
        >= MIN_TAIL_HYBRID_GAIN,
    }
    backoff_gates["passed"] = all(backoff_gates.values())
    if context_gates["passed"] and backoff_gates["passed"]:
        verdict = "DEBIASED_BINARY_CONTEXT_BACKOFF_PASS"
    elif context_gates["passed"]:
        verdict = "DEBIASED_BINARY_CONTEXT_PATTERN_PASS_BACKOFF_FAIL"
    else:
        verdict = "DEBIASED_BINARY_CONTEXT_FAIL"

    anchors = select_anchors(frequencies, interner)
    targets = target_rows(
        anchors,
        frequencies,
        interner,
        train_ordered_context,
        ordered_clustering,
    )
    total_candidate_edges = sum(
        snapshot.edges
        for snapshot in (train_ordered, train_shuffled, val_ordered, val_shuffled)
    )
    total_comparisons = ordered_clustering.comparisons + shuffled_clustering.comparisons
    result = {
        "code_version": CODE_VERSION,
        "objective": "Find shared sequential context patterns from exact GLIM word-frame addresses after removing unigram frequency, without V squared storage or search.",
        "experiment_card": {
            "question": "Do quantized PPMI binary context signatures remain more stable and cohesive than independently shuffled-order controls, and provide rare-word backoff?",
            "invariant": "104A corpus split/tokenizer/vocabulary/exact addresses/top-K candidate cap",
            "branch": "Exact recount plus quantized PPMI incoming/outgoing binary sketch and bounded bottom-up LSH merge",
            "control": "Independent shuffled-successor graph through the identical recount, PPMI, signature, LSH, and prototype-output path",
            "metrics": "train-validation same-word XNOR, heldout cross-member cohesion, compression, tail top-K recall, complexity",
            "gate": "stability +3%p and >=60%; heldout cohesion +2%p; >=5% merge without collapse; tail control and hybrid gains >=0.5%p",
            "claim_boundary": "A pass establishes shared contextual pattern and bounded backoff only; it does not prove human semantics, polysemy resolution, reasoning, BPC, or generation improvement.",
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "source_104a_results": str(source_results_path),
            "source_104a_results_sha256": sha256_file(source_results_path),
            "source_104a_verdict": source_result["verdict"],
            "external_model": None,
            "pretrained_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "train_chars": len(train_text),
            "val_chars": len(val_text),
            "vocabulary": vocab_size,
            "top_k_candidate_edges": a.TOP_K,
            "signature_bits": SIGNATURE_BITS,
            "minimum_exact_edge_count": MIN_EXACT_EDGE_COUNT,
            "minimum_ppmi_features": MIN_PPMI_FEATURES,
            "ppmi_shrink": PPMI_SHRINK,
            "ppmi_scale": PPMI_SCALE,
            "ppmi_max_integer_weight": PPMI_MAX_WEIGHT,
            "lsh_bands": LSH_BANDS,
            "lsh_band_bits": LSH_BAND_BITS,
            "lsh_bucket_capacity": LSH_BUCKET_CAPACITY,
            "max_candidates_per_word": MAX_CANDIDATES_PER_WORD,
            "merge_similarity": MERGE_SIMILARITY,
            "max_prototype_members": MAX_PROTOTYPE_MEMBERS,
            "prototype_output_k": PROTOTYPE_OUTPUT_K,
            "tail_max_transitions": TAIL_MAX_TRANSITIONS,
            "backward_calls": 0,
        },
        "verification": verification,
        "data": {
            "train_words": train_words,
            "train_ordered_transitions": train_ordered.transitions,
            "val_ordered_transitions": val_ordered.transitions,
            "train_ordered_exact_candidate_edges": train_ordered.edges,
            "train_shuffled_exact_candidate_edges": train_shuffled.edges,
            "val_ordered_exact_candidate_edges": val_ordered.edges,
            "val_shuffled_exact_candidate_edges": val_shuffled.edges,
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
            "ordered_train_validation_xnor": ordered_stability_mean,
            "shuffled_train_validation_xnor": shuffled_stability_mean,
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
        "cohesion": {
            "ordered_minus_shuffled": cohesion_gain,
        },
        "backoff": backoff,
        "gains": {
            "tail_ordered_minus_shuffled_prototype": tail_control_gain,
            "tail_exact_plus_ordered_minus_exact": tail_hybrid_gain,
        },
        "frequency_stratified_targets": targets,
        "complexity": {
            "vocabulary_pair_storage": 0,
            "global_vocabulary_pair_scan": False,
            "exact_candidate_edge_storage": "O(VK)",
            "binary_signature_storage": "O(VB)",
            "maximum_lsh_candidates_per_word": MAX_CANDIDATES_PER_WORD,
            "actual_max_lsh_candidates_per_word": max(
                ordered_clustering.max_candidates,
                shuffled_clustering.max_candidates,
            ),
            "actual_packed_xnor_comparisons": total_comparisons,
            "total_exact_candidate_edges_four_snapshots": total_candidate_edges,
            "signature_payload_bytes_four_sets": 4
            * vocab_size
            * SIGNATURE_BYTES,
            "exact_address_bytes": interner.address_bytes,
        },
        "context_gates": context_gates,
        "backoff_gates": backoff_gates,
        "verdict": verdict,
        "meaning_proven": False,
        "colab_required": verdict == "DEBIASED_BINARY_CONTEXT_BACKOFF_PASS",
    }
    atomic_json_dump(result, results_path)
    print(
        f"[104C-STABILITY] words={len(common):,} ordered={ordered_stability_mean:.4f} "
        f"shuffled={shuffled_stability_mean:.4f} gain={stability_gain:+.4f}"
    )
    print(
        f"[104C-COHESION] ordered={ordered_cohesion:.4f} n={len(ordered_cohesion_values):,} "
        f"shuffled={shuffled_cohesion:.4f} n={len(shuffled_cohesion_values):,} "
        f"gain={cohesion_gain:+.4f}"
    )
    print(
        f"[104C-CLUSTER] ordered={ordered_clustering.prototype_count:,}/{vocab_size:,} "
        f"({ordered_ratio:.3%}) comparisons={ordered_clustering.comparisons:,} "
        f"max_candidates={ordered_clustering.max_candidates}"
    )
    print(
        f"[104C-TAIL] pairs={tail['pairs']:,} exact={tail['exact_top16_recall']:.3%} "
        f"ordered={tail['ordered_prototype_top32_recall']:.3%} "
        f"shuffled={tail['shuffled_prototype_top32_recall']:.3%} "
        f"hybrid={tail['exact_plus_ordered_top32_recall']:.3%}"
    )
    for word, row in targets["head_frequent"].items():
        print(
            f"[104C-HEAD/{word}] freq={row['train_frequency']:,} "
            f"features={row['ppmi_features']} "
            f"members={[item['word'] for item in row['members'][:8]]}"
        )
    for word, row in targets["frequent_content_diagnostic"].items():
        print(
            f"[104C-CONTENT/{word}] freq={row['train_frequency']:,} "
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
