#!/usr/bin/env python3
"""GLIM3 104A: bounded exact-word GLIM sequence graph without N x N storage.

This experiment does not claim meaning.  It asks whether ordered transitions
between reversible word-frame addresses contain held-out signal beyond a
matched unigram-shuffled stream while every node stores at most K edges.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

import glim_encoder as glim


CODE_VERSION = "GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL"
DEFAULT_CORPUS = Path("한국어 데이터") / "korean_corpus.txt"
DEFAULT_RESULTS = Path("glim3_104a_exact_word_sequence_graph_results.json")
SEED = 104_5101

TRAIN_CHARS = 25_000_000
VAL_CHARS = 5_000_000
MAX_WORD_CHARS = 16
MIN_WORD_COUNT = 8
MAX_VOCAB = 20_000
TOP_K = 16
COUNT_MAX = (1 << 16) - 1
UNIGRAM_SAMPLE_BUFFER = 262_144
POSTING_K = 64
TARGET_WORDS = ("한글", "한국어", "언어", "문자", "학교", "병원", "경제")

MIN_TRAIN_TRANSITIONS = 100_000
MIN_VAL_TRANSITIONS = 20_000
MIN_VAL_VOCAB_TOKEN_COVERAGE = 0.50
MIN_TOP1_GAIN_VS_SHUFFLED = 0.005
MIN_TOP1_GAIN_VS_UNIGRAM = 0.002
MIN_TOPK_GAIN_VS_SHUFFLED = 0.020
MIN_TARGET_SUPPORT = 8

WORD_OR_BOUNDARY = re.compile(r"[가-힣]+|[.!?。！？\n]+")
BOUNDARY_CHARS = frozenset(".!?。！？\n")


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


def split_regions(text: str, train_chars: int, val_chars: int) -> tuple[str, str]:
    if len(text) < train_chars + val_chars:
        raise RuntimeError(
            f"corpus region too short: {len(text):,} < {train_chars + val_chars:,}"
        )
    train_end = text.rfind("\n", 0, train_chars)
    if train_end < int(train_chars * 0.95):
        train_end = train_chars
    val_end_target = min(len(text), train_end + 1 + val_chars)
    val_end = text.rfind("\n", train_end + 1, val_end_target)
    if val_end <= train_end:
        val_end = val_end_target
    return text[:train_end], text[train_end + 1 : val_end]


def token_events(text: str) -> Iterator[str | None]:
    """Yield exact whitespace-like Hangul runs; None is a hard sentence boundary."""
    for match in WORD_OR_BOUNDARY.finditer(text):
        token = match.group(0)
        if token[0] in BOUNDARY_CHARS:
            yield None
        elif len(token) <= MAX_WORD_CHARS:
            yield token
        else:
            # Do not split a long word into fake adjacent words.
            yield None


def word_frequencies(text: str) -> tuple[Counter[str], int, int]:
    counts: Counter[str] = Counter()
    words = 0
    boundaries = 0
    for event in token_events(text):
        if event is None:
            boundaries += 1
        else:
            counts[event] += 1
            words += 1
    return counts, words, boundaries


def exact_word_address(word: str) -> bytes:
    if not word or len(word) > 65535:
        raise ValueError("invalid exact word length")
    bit_string = "".join(glim.encode_syllable(character) for character in word)
    if len(bit_string) != len(word) * glim.TOTAL_BITS:
        raise AssertionError("word frame length mismatch")
    packed = np.packbits(
        np.fromiter((bit == "1" for bit in bit_string), dtype=np.uint8),
        bitorder="little",
    ).tobytes()
    return len(word).to_bytes(2, "little") + packed


@dataclass
class ExactWordInterner:
    words: list[str]
    addresses: list[bytes]
    word_to_id: dict[str, int]
    address_to_id: dict[bytes, int]

    @classmethod
    def build(cls, selected_words: list[str]) -> "ExactWordInterner":
        words: list[str] = []
        addresses: list[bytes] = []
        word_to_id: dict[str, int] = {}
        address_to_id: dict[bytes, int] = {}
        for word in selected_words:
            address = exact_word_address(word)
            prior = address_to_id.get(address)
            if prior is not None and words[prior] != word:
                raise AssertionError(
                    f"exact GLIM address collision: {words[prior]!r} vs {word!r}"
                )
            word_id = len(words)
            words.append(word)
            addresses.append(address)
            word_to_id[word] = word_id
            address_to_id[address] = word_id
        return cls(words, addresses, word_to_id, address_to_id)

    @property
    def address_bytes(self) -> int:
        return sum(len(address) for address in self.addresses)


class BoundedTopKCounter:
    """Space-Saving heavy hitters with fixed K and saturating integer counts."""

    __slots__ = ("capacity", "data")

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.data: dict[int, int] = {}

    def update(self, item: int) -> None:
        current = self.data.get(item)
        if current is not None:
            self.data[item] = min(COUNT_MAX, current + 1)
            return
        if len(self.data) < self.capacity:
            self.data[item] = 1
            return
        minimum_item, minimum_count = min(self.data.items(), key=lambda pair: pair[1])
        del self.data[minimum_item]
        self.data[item] = min(COUNT_MAX, minimum_count + 1)

    def prediction(self) -> int | None:
        if not self.data:
            return None
        return max(self.data.items(), key=lambda pair: (pair[1], -pair[0]))[0]

    def ranked(self) -> list[tuple[int, int]]:
        return sorted(self.data.items(), key=lambda pair: (-pair[1], pair[0]))


class SparseTopKGraph:
    """No V x V allocation: only observed source nodes and at most K edges each."""

    def __init__(self, top_k: int):
        self.top_k = int(top_k)
        self.nodes: dict[int, BoundedTopKCounter] = {}
        self.updates = 0

    def update(self, source: int, target: int) -> None:
        counter = self.nodes.get(source)
        if counter is None:
            counter = BoundedTopKCounter(self.top_k)
            self.nodes[source] = counter
        counter.update(target)
        self.updates += 1

    def prediction(self, source: int) -> int | None:
        counter = self.nodes.get(source)
        return None if counter is None else counter.prediction()

    def contains(self, source: int, target: int) -> bool:
        counter = self.nodes.get(source)
        return counter is not None and target in counter.data

    def ranked(self, source: int) -> list[tuple[int, int]]:
        counter = self.nodes.get(source)
        return [] if counter is None else counter.ranked()

    @property
    def edges(self) -> int:
        return sum(len(counter.data) for counter in self.nodes.values())

    def assert_linear_bound(self, vocab_size: int) -> None:
        if self.edges > vocab_size * self.top_k:
            raise AssertionError("graph exceeded O(VK) edge bound")
        if any(len(counter.data) > self.top_k for counter in self.nodes.values()):
            raise AssertionError("node exceeded fixed top-K")


class BufferedUnigramSampler:
    def __init__(self, counts: np.ndarray, seed: int):
        probabilities = counts.astype(np.float64)
        probabilities /= probabilities.sum()
        self.probabilities = probabilities
        self.rng = np.random.default_rng(seed)
        self.buffer = np.empty(0, dtype=np.int32)
        self.offset = 0

    def sample(self) -> int:
        if self.offset >= len(self.buffer):
            self.buffer = self.rng.choice(
                len(self.probabilities),
                size=UNIGRAM_SAMPLE_BUFFER,
                replace=True,
                p=self.probabilities,
            ).astype(np.int32, copy=False)
            self.offset = 0
        value = int(self.buffer[self.offset])
        self.offset += 1
        return value


def build_graphs(
    text: str,
    interner: ExactWordInterner,
    vocab_counts: np.ndarray,
    shuffle_seed: int = SEED + 1,
) -> tuple[SparseTopKGraph, SparseTopKGraph, SparseTopKGraph, SparseTopKGraph, dict[str, Any]]:
    ordered_out = SparseTopKGraph(TOP_K)
    ordered_in = SparseTopKGraph(TOP_K)
    shuffled_out = SparseTopKGraph(TOP_K)
    shuffled_in = SparseTopKGraph(TOP_K)
    sampler = BufferedUnigramSampler(vocab_counts, shuffle_seed)
    previous: int | None = None
    words = 0
    in_vocab = 0
    oov_breaks = 0
    for event in token_events(text):
        if event is None:
            previous = None
            continue
        words += 1
        word_id = interner.word_to_id.get(event)
        if word_id is None:
            previous = None
            oov_breaks += 1
            continue
        in_vocab += 1
        if previous is not None:
            ordered_out.update(previous, word_id)
            ordered_in.update(word_id, previous)
            shuffled_target = sampler.sample()
            shuffled_out.update(previous, shuffled_target)
            shuffled_in.update(shuffled_target, previous)
        previous = word_id
    for graph in (ordered_out, ordered_in, shuffled_out, shuffled_in):
        graph.assert_linear_bound(len(interner.words))
    return ordered_out, ordered_in, shuffled_out, shuffled_in, {
        "words": words,
        "in_vocab_words": in_vocab,
        "vocab_token_coverage": in_vocab / max(words, 1),
        "oov_sequence_breaks": oov_breaks,
        "ordered_transitions": ordered_out.updates,
        "shuffled_transitions": shuffled_out.updates,
    }


def evaluate_graphs(
    text: str,
    interner: ExactWordInterner,
    ordered: SparseTopKGraph,
    shuffled: SparseTopKGraph,
    unigram_prediction: int,
) -> dict[str, Any]:
    previous: int | None = None
    words = 0
    in_vocab = 0
    pairs = 0
    ordered_covered = 0
    shuffled_covered = 0
    ordered_top1 = 0
    shuffled_top1 = 0
    unigram_top1 = 0
    ordered_topk = 0
    shuffled_topk = 0
    for event in token_events(text):
        if event is None:
            previous = None
            continue
        words += 1
        word_id = interner.word_to_id.get(event)
        if word_id is None:
            previous = None
            continue
        in_vocab += 1
        if previous is not None:
            pairs += 1
            ordered_prediction = ordered.prediction(previous)
            shuffled_prediction = shuffled.prediction(previous)
            ordered_covered += int(ordered_prediction is not None)
            shuffled_covered += int(shuffled_prediction is not None)
            ordered_top1 += int(ordered_prediction == word_id)
            shuffled_top1 += int(shuffled_prediction == word_id)
            unigram_top1 += int(unigram_prediction == word_id)
            ordered_topk += int(ordered.contains(previous, word_id))
            shuffled_topk += int(shuffled.contains(previous, word_id))
        previous = word_id
    denominator = max(pairs, 1)
    return {
        "words": words,
        "in_vocab_words": in_vocab,
        "vocab_token_coverage": in_vocab / max(words, 1),
        "eligible_pairs": pairs,
        "ordered_coverage": ordered_covered / denominator,
        "shuffled_coverage": shuffled_covered / denominator,
        "ordered_top1_accuracy": ordered_top1 / denominator,
        "shuffled_top1_accuracy": shuffled_top1 / denominator,
        "unigram_top1_accuracy": unigram_top1 / denominator,
        "ordered_topk_recall": ordered_topk / denominator,
        "shuffled_topk_recall": shuffled_topk / denominator,
    }


def edge_rows(
    graph: SparseTopKGraph,
    word_id: int,
    interner: ExactWordInterner,
    limit: int = 12,
) -> list[dict[str, Any]]:
    return [
        {"word": interner.words[target], "count": count}
        for target, count in graph.ranked(word_id)[:limit]
    ]


def context_profile(
    word_id: int,
    outgoing: SparseTopKGraph,
    incoming: SparseTopKGraph,
) -> dict[int, float]:
    raw: dict[int, float] = {}
    for neighbor, count in outgoing.ranked(word_id):
        raw[neighbor * 2] = math.log1p(count)
    for neighbor, count in incoming.ranked(word_id):
        raw[neighbor * 2 + 1] = math.log1p(count)
    norm = math.sqrt(sum(value * value for value in raw.values()))
    if norm > 0:
        raw = {feature: value / norm for feature, value in raw.items()}
    return raw


def build_postings(
    graph_out: SparseTopKGraph,
    graph_in: SparseTopKGraph,
) -> dict[int, BoundedTopKCounter]:
    postings: dict[int, BoundedTopKCounter] = {}
    for word_id, counter in graph_out.nodes.items():
        for neighbor, count in counter.data.items():
            feature = neighbor * 2
            posting = postings.setdefault(feature, BoundedTopKCounter(POSTING_K))
            # A bounded number of repeated updates preserves stronger edges without
            # allocating an unbounded posting list.
            for _ in range(min(8, 1 + int(math.log2(max(count, 1))))):
                posting.update(word_id)
    for word_id, counter in graph_in.nodes.items():
        for neighbor, count in counter.data.items():
            feature = neighbor * 2 + 1
            posting = postings.setdefault(feature, BoundedTopKCounter(POSTING_K))
            for _ in range(min(8, 1 + int(math.log2(max(count, 1))))):
                posting.update(word_id)
    return postings


def local_context_neighbors(
    target_id: int,
    outgoing: SparseTopKGraph,
    incoming: SparseTopKGraph,
    interner: ExactWordInterner,
    postings: dict[int, BoundedTopKCounter],
    limit: int = 15,
) -> dict[str, Any]:
    target = context_profile(target_id, outgoing, incoming)
    candidates: set[int] = set()
    for feature in target:
        posting = postings.get(feature)
        if posting is not None:
            candidates.update(posting.data)
    candidates.discard(target_id)
    scored = []
    for candidate in candidates:
        profile = context_profile(candidate, outgoing, incoming)
        similarity = sum(
            value * profile.get(feature, 0.0) for feature, value in target.items()
        )
        if similarity > 0:
            scored.append((similarity, candidate))
    scored.sort(key=lambda pair: (-pair[0], interner.words[pair[1]]))
    return {
        "candidate_comparisons": len(candidates),
        "global_vocabulary_scan": False,
        "neighbors": [
            {"word": interner.words[word_id], "context_cosine": score}
            for score, word_id in scored[:limit]
        ],
    }


def self_test() -> dict[str, Any]:
    bits = glim.encode_syllable("한") + glim.encode_syllable("글")
    if len(bits) != 116:
        raise AssertionError("한글 must be 116 GLIM bits")
    if glim.decode_syllable(bits[:58]) != "한" or glim.decode_syllable(bits[58:]) != "글":
        raise AssertionError("GLIM word frames are not reversible")
    interner = ExactWordInterner.build(["한글", "한국어", "문자"])
    if len(interner.address_to_id) != 3:
        raise AssertionError("synthetic address collision")
    graph = SparseTopKGraph(2)
    for target in (1, 1, 1, 2, 0, 1):
        graph.update(0, target)
    graph.assert_linear_bound(3)
    if graph.prediction(0) != 1 or graph.edges > 2:
        raise AssertionError("bounded top-K transition self-test failed")
    synthetic_counts = Counter({word: MIN_WORD_COUNT for word in TARGET_WORDS})
    synthetic_counts.update({f"단어{index}": 100 - index for index in range(32)})
    selected = select_vocabulary(synthetic_counts, max_vocab=10)
    expected_targets = {
        word for word in TARGET_WORDS if synthetic_counts[word] >= MIN_WORD_COUNT
    }
    if not expected_targets.issubset(selected):
        raise AssertionError("eligible registered target was evicted from vocabulary")
    return {
        "한글_frame_bits": len(bits),
        "한글_address_bytes": len(exact_word_address("한글")),
        "reversible": True,
        "synthetic_collision_count": 0,
        "fixed_top_k_enforced": True,
        "registered_targets_are_not_evicted": True,
        "vocabulary_pair_matrix_allocated": False,
    }


def select_vocabulary(
    counts: Counter[str], max_vocab: int = MAX_VOCAB
) -> list[str]:
    eligible = [
        (word, count)
        for word, count in counts.items()
        if count >= MIN_WORD_COUNT and len(word) <= MAX_WORD_CHARS
    ]
    eligible.sort(key=lambda pair: (-pair[1], pair[0]))
    # Reserve target slots first. Appending one target and then popping for the
    # next target can silently evict the earlier one when the vocabulary is full.
    forced = [
        target for target in TARGET_WORDS if counts.get(target, 0) >= MIN_WORD_COUNT
    ]
    if len(forced) > max_vocab:
        raise AssertionError("max_vocab is smaller than the eligible target set")
    forced_set = set(forced)
    selected = forced + [
        word
        for word, _ in eligible
        if word not in forced_set
    ][: max_vocab - len(forced)]
    return selected


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    verification = self_test()
    print(f"[104A-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}
    random.seed(SEED)
    np.random.seed(SEED)

    required = args.train_chars + args.val_chars + 1_000_000
    print(f"[104A-DATA] reading {required:,} chars from {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    train_text, val_text = split_regions(text, args.train_chars, args.val_chars)
    del text
    frequencies, train_words, train_boundaries = word_frequencies(train_text)
    selected_words = select_vocabulary(frequencies)
    interner = ExactWordInterner.build(selected_words)
    vocab_counts = np.asarray(
        [frequencies[word] for word in interner.words], dtype=np.int64
    )
    unigram_prediction = int(vocab_counts.argmax())
    print(
        f"[104A-VOCAB] train_words={train_words:,} types={len(frequencies):,} "
        f"selected={len(interner.words):,} target_한글={frequencies.get('한글', 0)}"
    )

    ordered_out, ordered_in, shuffled_out, shuffled_in, train_audit = build_graphs(
        train_text, interner, vocab_counts
    )
    validation = evaluate_graphs(
        val_text, interner, ordered_out, shuffled_out, unigram_prediction
    )
    top1_gain_control = (
        validation["ordered_top1_accuracy"] - validation["shuffled_top1_accuracy"]
    )
    top1_gain_unigram = (
        validation["ordered_top1_accuracy"] - validation["unigram_top1_accuracy"]
    )
    topk_gain_control = (
        validation["ordered_topk_recall"] - validation["shuffled_topk_recall"]
    )
    print(
        f"[104A-VAL] pairs={validation['eligible_pairs']:,} "
        f"top1 ordered={validation['ordered_top1_accuracy']:.3%} "
        f"shuffled={validation['shuffled_top1_accuracy']:.3%} "
        f"unigram={validation['unigram_top1_accuracy']:.3%} "
        f"topK ordered={validation['ordered_topk_recall']:.3%} "
        f"shuffled={validation['shuffled_topk_recall']:.3%}"
    )

    ordered_postings = build_postings(ordered_out, ordered_in)
    shuffled_postings = build_postings(shuffled_out, shuffled_in)
    targets: dict[str, Any] = {}
    for word in TARGET_WORDS:
        word_id = interner.word_to_id.get(word)
        if word_id is None:
            targets[word] = {
                "train_support": frequencies.get(word, 0),
                "in_vocabulary": False,
            }
            continue
        targets[word] = {
            "train_support": frequencies[word],
            "frame_bits": len(word) * glim.TOTAL_BITS,
            "address_bytes": len(interner.addresses[word_id]),
            "in_vocabulary": True,
            "ordered_next": edge_rows(ordered_out, word_id, interner),
            "ordered_previous": edge_rows(ordered_in, word_id, interner),
            "ordered_context_neighbors": local_context_neighbors(
                word_id,
                ordered_out,
                ordered_in,
                interner,
                ordered_postings,
            ),
            "shuffled_context_neighbors": local_context_neighbors(
                word_id,
                shuffled_out,
                shuffled_in,
                interner,
                shuffled_postings,
            ),
        }
        print(
            f"[104A-TARGET/{word}] support={frequencies[word]} "
            f"next={[row['word'] for row in targets[word]['ordered_next'][:5]]} "
            f"similar={[row['word'] for row in targets[word]['ordered_context_neighbors']['neighbors'][:5]]}"
        )

    graphs = (ordered_out, ordered_in, shuffled_out, shuffled_in)
    total_edges = sum(graph.edges for graph in graphs)
    theoretical_edge_bytes = total_edges * (4 + 2)
    target_support = frequencies.get("한글", 0)
    gates = {
        "enough_train_transitions": train_audit["ordered_transitions"]
        >= MIN_TRAIN_TRANSITIONS,
        "enough_validation_transitions": validation["eligible_pairs"]
        >= MIN_VAL_TRANSITIONS,
        "validation_vocabulary_coverage": validation["vocab_token_coverage"]
        >= MIN_VAL_VOCAB_TOKEN_COVERAGE,
        "ordered_top1_beats_shuffled": top1_gain_control
        >= MIN_TOP1_GAIN_VS_SHUFFLED,
        "ordered_top1_beats_unigram": top1_gain_unigram
        >= MIN_TOP1_GAIN_VS_UNIGRAM,
        "ordered_topk_beats_shuffled": topk_gain_control
        >= MIN_TOPK_GAIN_VS_SHUFFLED,
        "target_has_minimum_support": target_support >= MIN_TARGET_SUPPORT
        and "한글" in interner.word_to_id,
        "exact_address_injective": len(interner.address_to_id) == len(interner.words),
        "all_graphs_within_O_VK": all(
            graph.edges <= len(interner.words) * TOP_K for graph in graphs
        ),
        "no_vocabulary_pair_matrix": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "EXACT_WORD_ORDERED_TRANSITION_PASS"
        if gates["passed"]
        else "EXACT_WORD_ORDERED_TRANSITION_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": "Test whether sequential exact GLIM word addresses contain held-out order signal without sequence or vocabulary quadratic storage.",
        "experiment_card": {
            "question": "Does W_t -> W_t+1 from reversible word-frame addresses beat a matched order-destroyed control?",
            "invariant": "Same corpus regions, exact tokenizer, vocabulary, top-K, count width, and update count",
            "branch": "Observed ordered successor",
            "control": "Same current addresses with unigram-matched shuffled successors plus unigram top-1",
            "metrics": "held-out top-1, top-K recall, coverage, edge bound, address collisions",
            "gate": "top1 gains >=0.5%p shuffled and >=0.2%p unigram; topK gain >=2%p; O(VK) only",
            "claim_boundary": "A pass proves ordered lexical signal, not meaning, stemming, long-context reasoning, or generation gain.",
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "external_model": None,
            "pretrained_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "train_chars": len(train_text),
            "val_chars": len(val_text),
            "max_word_chars": MAX_WORD_CHARS,
            "min_word_count": MIN_WORD_COUNT,
            "max_vocab": MAX_VOCAB,
            "top_k_per_node": TOP_K,
            "counter_bits": 16,
            "posting_k": POSTING_K,
            "packed_xnor_executed": 0,
            "backward_calls": 0,
        },
        "verification": verification,
        "vocabulary": {
            "train_words": train_words,
            "train_boundaries": train_boundaries,
            "observed_types": len(frequencies),
            "selected_types": len(interner.words),
            "exact_address_bytes": interner.address_bytes,
            "exact_address_collisions": len(interner.words)
            - len(interner.address_to_id),
            "most_frequent_word": interner.words[unigram_prediction],
            "most_frequent_count": int(vocab_counts[unigram_prediction]),
        },
        "train": train_audit,
        "validation": validation,
        "gains": {
            "ordered_top1_minus_shuffled": top1_gain_control,
            "ordered_top1_minus_unigram": top1_gain_unigram,
            "ordered_topk_minus_shuffled": topk_gain_control,
        },
        "complexity": {
            "sequence_processing": "O(tokens * K), fixed K",
            "deployed_edge_storage": "O(VK)",
            "vocabulary_pair_storage": 0,
            "global_pairwise_word_comparisons": 0,
            "ordered_out_edges": ordered_out.edges,
            "ordered_in_edges": ordered_in.edges,
            "shuffled_out_edges": shuffled_out.edges,
            "shuffled_in_edges": shuffled_in.edges,
            "all_graph_edges": total_edges,
            "raw_edge_payload_bytes_id32_count16": theoretical_edge_bytes,
            "max_possible_edges_per_graph": len(interner.words) * TOP_K,
        },
        "targets": targets,
        "gates": gates,
        "verdict": verdict,
        "prototype_merge_authorized": bool(gates["passed"]),
        "colab_required": False,
    }
    atomic_json_dump(result, results_path)
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--val-chars", type=int, default=VAL_CHARS)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
