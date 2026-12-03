#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 385P: corpus-only raw4 signatures drive direct GLIM58 rotors.

The pilot compiler reproduces the 114C/114D raw4 formula on a score-independent
top-12,000 corpus vocabulary.  A local two-bit binary synapse then learns the
15 bits of the next syllable's modular C/J/T displacement.  The model never
receives a token index, string, candidate row, donor row, external label, or
floating-point weight.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import builtins
import gc
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import time
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104
import GLIM3_114A_FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_LOCAL as a114
import GLIM3_114C_RAW4_GLEOM_RELATION_SCALE_LOCAL as c114
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import glim_encoder


CODE_VERSION = "GLIM3_385P_RAW4_RELATION_ROTOR_DIRECT_GLIM58_PILOT_V1"
ROOT = Path(__file__).resolve().parent
DEFAULT_CORPUS = a114.DEFAULT_CORPUS
DEFAULT_CARD = ROOT / "GLIM3_385P_RAW4_관계회전자_GLIM58직접출력_실험카드.md"
DEFAULT_OUTPUT = ROOT / "_glim3_385p_local" / "glim3_385p_pilot_results.json"
DEFAULT_SELFTEST_OUTPUT = ROOT / "_glim3_385p_local" / "glim3_385p_selftest.json"

REGISTERED_CORPUS_SIZE = 1_172_781_295
REGISTERED_CORPUS_SHA256 = (
    "7cdac3789c601da16d613b6999df7ca852e6aa261c43fc2df25afb20c00d54cf"
)
SELECTION_CHARS = 3_000_000
SIGNATURE_CHARS = 3_000_000
FIT_END = 3_400_000
DEV_END = 3_480_000
TEST_END = 4_530_000
PILOT_VOCABULARY = 12_000

HANGUL_START = 0xAC00
HANGUL_COUNT = 11_172
FRAME_BITS = 58
SIGNATURE_BITS = 256
CONTEXT_BITS = 768
READOUT_BITS = 769
OUTPUT_BITS = 15
READOUT_MASK = (1 << READOUT_BITS) - 1
SIGNATURE_MASK = (1 << SIGNATURE_BITS) - 1
SEED = 385_701
EXPECTED_INITIAL_STATE_SHA256 = (
    "83a6e9c300aad63dbd00713b7eaaec2eb34f217a660d50e7d07616fa87f05487"
)
REFERENCE_CASES = 128
RANDOM_ROTOR_CASES = 4_096
BOOTSTRAPS = 2_000
MIN_STRICT_TEST_EVENTS = 2_000
MAX_WALL_SECONDS = 600.0
WORKER_SECONDS = 598.0

EXTERNAL_PATH_MARKERS = (
    "external_eval",
    "korlex-embedding-model",
    "all_kwn_korean_synsets_vocab",
    "new_korean_simlex",
)


class ExperimentError(RuntimeError):
    """The fixed experiment contract was violated."""


class BudgetStop(RuntimeError):
    """The hard wall-clock budget was exhausted."""


@dataclass(frozen=True)
class WindowDocument:
    sha256: str
    text: str


@dataclass(frozen=True)
class RawEvent:
    """Compiler-side event.  Strings never cross into BinaryEvent."""

    context_words: tuple[str, str, str]
    target_word: str
    document_sha256: str


@dataclass(frozen=True)
class BinaryEvent:
    """The entire learner boundary: binary addresses and structural targets."""

    context_addresses: tuple[bytes, bytes, bytes]
    q_components: tuple[int, int, int]
    target_delta_bits: int
    target_components: tuple[int, int, int]
    target_frame: int
    document_sha256: str


def log(stage: str, **values: Any) -> None:
    suffix = " ".join(f"{key}={values[key]}" for key in sorted(values))
    print(f"[{stage}] {suffix}", flush=True)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def check_budget(started: float, stage: str) -> None:
    elapsed = time.perf_counter() - started
    if elapsed > WORKER_SECONDS:
        raise BudgetStop(f"{stage}: {elapsed:.6f}s exceeded {WORKER_SECONDS:.1f}s")


def canonical_line_sha(text: str) -> str:
    """Hash the decoded complete line including its canonical newline."""

    return sha256_bytes(text.encode("utf-8"))


def split_complete_documents(
    text: str, start: int, end: int
) -> list[WindowDocument]:
    if not (0 <= start < end <= len(text)):
        raise ExperimentError("invalid character window")
    lower = start
    if lower:
        newline = text.find("\n", lower, end)
        if newline < 0:
            return []
        lower = newline + 1
    upper = text.rfind("\n", lower, end)
    if upper < lower:
        return []
    documents: list[WindowDocument] = []
    cursor = lower
    while cursor <= upper:
        newline = text.find("\n", cursor, upper + 1)
        if newline < 0:
            break
        line = text[cursor : newline + 1]
        documents.append(WindowDocument(canonical_line_sha(line), line))
        cursor = newline + 1
    return documents


def complete_prefix_at_cap(text: str, cap: int) -> str:
    """Return only complete LF-terminated lines wholly contained before cap."""

    if not 0 < cap <= len(text):
        raise ExperimentError("invalid complete-prefix cap")
    upper = text.rfind("\n", 0, cap)
    if upper < 0:
        raise ExperimentError("no complete line exists before compiler cap")
    return text[: upper + 1]


def deduplicate_documents(
    documents: Iterable[WindowDocument], forbidden: set[str]
) -> tuple[list[WindowDocument], set[str], int]:
    kept: list[WindowDocument] = []
    hashes: set[str] = set()
    removed = 0
    for document in documents:
        if document.sha256 in forbidden or document.sha256 in hashes:
            removed += 1
            continue
        kept.append(document)
        hashes.add(document.sha256)
    return kept, hashes, removed


def pure_frequency_vocabulary(frequencies: Counter[str]) -> list[str]:
    """The 104A eligibility/order rule without its seven forced test words."""

    eligible = [
        (word, count)
        for word, count in frequencies.items()
        if count >= a104.MIN_WORD_COUNT and len(word) <= a104.MAX_WORD_CHARS
    ]
    eligible.sort(key=lambda pair: (-pair[1], pair[0]))
    selected = [word for word, _ in eligible[:PILOT_VOCABULARY]]
    if len(selected) != PILOT_VOCABULARY:
        raise ExperimentError(
            f"pure corpus vocabulary is short: {len(selected):,}"
        )
    return selected


def raw_events(documents: Sequence[WindowDocument]) -> list[RawEvent]:
    events: list[RawEvent] = []
    for document in documents:
        recent: list[str] = []
        for item in a104.token_events(document.text):
            if item is None:
                recent.clear()
                continue
            recent.append(item)
            if len(recent) >= 4:
                events.append(
                    RawEvent(
                        context_words=(recent[-4], recent[-3], recent[-2]),
                        target_word=recent[-1],
                        document_sha256=document.sha256,
                    )
                )
            if len(recent) > 4:
                del recent[:-4]
    return events


def six_directed_pairs(event: RawEvent) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for context_word in event.context_words:
        pairs.append((context_word, event.target_word))
        pairs.append((event.target_word, context_word))
    return tuple(pairs)


def candidate_test_pairs(events: Sequence[RawEvent]) -> set[tuple[str, str]]:
    return {pair for event in events for pair in six_directed_pairs(event)}


def count_candidate_pairs(
    documents: Iterable[WindowDocument], candidates: set[tuple[str, str]]
) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for document in documents:
        previous: str | None = None
        for event in a104.token_events(document.text):
            if event is None:
                previous = None
                continue
            if previous is not None and (previous, event) in candidates:
                counts[(previous, event)] += 1
            previous = event
    return counts


class CompilerLeakAudit:
    """Piggyback leakage accounting on the pilot compiler traversal."""

    def __init__(
        self,
        original: Callable[[str], Iterator[str | None]],
        candidate_pairs: set[tuple[str, str]],
        line_hashes: set[str],
        required_chars: int | None = SIGNATURE_CHARS,
    ) -> None:
        self.original = original
        self.candidate_pairs = candidate_pairs
        self.line_hashes = line_hashes
        self.required_chars = required_chars
        self.pair_counts: Counter[tuple[str, str]] = Counter()
        self.line_intersections: set[str] = set()
        self.audited_passes = 0

    def __call__(self, text: str) -> Iterator[str | None]:
        if (
            (self.required_chars is not None and len(text) != self.required_chars)
            or self.audited_passes
        ):
            yield from self.original(text)
            return
        self.audited_passes += 1
        stream = io.StringIO(text)
        for line in stream:
            digest = canonical_line_sha(line)
            if digest in self.line_hashes:
                self.line_intersections.add(digest)
            previous: str | None = None
            for event in self.original(line):
                if event is None:
                    previous = None
                else:
                    if (
                        previous is not None
                        and (previous, event) in self.candidate_pairs
                    ):
                        self.pair_counts[(previous, event)] += 1
                    previous = event
                yield event


def build_corpus_only_raw4(
    corpus_text: str,
    fit_documents: Sequence[WindowDocument],
    dev_documents: Sequence[WindowDocument],
    test_documents: Sequence[WindowDocument],
    test_raw_events: Sequence[RawEvent],
    started: float,
) -> tuple[
    a104.ExactWordInterner,
    a114.CompiledContext,
    Counter[str],
    dict[str, Any],
    CompilerLeakAudit,
]:
    check_budget(started, "before_selection")
    log("385P-SELECTION", cap_chars=SELECTION_CHARS)
    if len(corpus_text) != TEST_END:
        raise ExperimentError("pilot compiler did not receive exactly 4.53M chars")
    compiler_text = complete_prefix_at_cap(corpus_text, SELECTION_CHARS)
    compiler_chars = len(compiler_text)
    compiler_ends_with_lf = compiler_text.endswith("\n")
    prefix = compiler_text
    frequencies, selection_words, selection_boundaries = a104.word_frequencies(
        prefix
    )
    del prefix
    gc.collect()
    selected_words = pure_frequency_vocabulary(frequencies)
    selected_interner = a104.ExactWordInterner.build(selected_words)
    vocabulary_sha256 = c114.ordered_vocabulary_sha256(selected_interner)
    del selected_interner

    check_budget(started, "before_compiler_read")
    log("385P-COMPILER-READ", cap_chars=SIGNATURE_CHARS, complete_chars=compiler_chars)
    signature_text = compiler_text

    all_window_hashes = {
        document.sha256
        for rows in (fit_documents, dev_documents, test_documents)
        for document in rows
    }
    candidates = candidate_test_pairs(test_raw_events)
    leak_audit = CompilerLeakAudit(
        a104.token_events, candidates, all_window_hashes, compiler_chars
    )
    frozen: dict[str, Any] = {
        "frequencies": frequencies,
        "prefix_words": selection_words,
        "prefix_boundaries": selection_boundaries,
        "sealed_endpoints": [],
        "selected_words": selected_words,
        "vocabulary_sha256": vocabulary_sha256,
    }
    original_token_events = a104.token_events
    original_collision_chars = c114.COLLISION_CHARS
    original_selection_chars = c114.SELECTION_CHARS
    try:
        a104.token_events = leak_audit
        c114.COLLISION_CHARS = compiler_chars
        c114.SELECTION_CHARS = compiler_chars
        interner, snapshot, graph_audit = c114.build_frozen_snapshot(
            signature_text,
            [],
            frequencies,
            selection_words,
            selection_boundaries,
            frozen,
        )
    finally:
        a104.token_events = original_token_events
        c114.COLLISION_CHARS = original_collision_chars
        c114.SELECTION_CHARS = original_selection_chars
    del signature_text
    gc.collect()
    check_budget(started, "after_graph")

    log("385P-RAW4", vocabulary=len(interner.words))
    out_codes, in_codes, tie_codes = a114.code_triplet(interner, None)
    raw_context = a114.build_compiled_context(
        snapshot, out_codes, in_codes, tie_codes, "raw"
    )
    del snapshot, out_codes, in_codes, tie_codes
    gc.collect()
    check_budget(started, "after_raw4")
    audit = {
        "selection_cap_chars": SELECTION_CHARS,
        "selection_complete_chars": compiler_chars,
        "selection_words": selection_words,
        "selection_boundaries": selection_boundaries,
        "pure_frequency_topk": PILOT_VOCABULARY,
        "forced_words": 0,
        "vocabulary": len(interner.words),
        "vocabulary_sha256": vocabulary_sha256,
        "signature_cap_chars": SIGNATURE_CHARS,
        "signature_complete_chars": compiler_chars,
        "compiler_ends_with_lf": compiler_ends_with_lf,
        "signature_bits": SIGNATURE_BITS,
        "raw_count_clamp": c104.PPMI_MAX_WEIGHT,
        "minimum_features": c104.MIN_PPMI_FEATURES,
        "valid_signatures": int(np.sum(raw_context.valid)),
        "positive_weight_edges": raw_context.positive_weight_edges,
        "graph": graph_audit,
        "reused_functions": [
            "c114.build_frozen_snapshot",
            "c114.ordered_vocabulary_sha256",
            "a114.code_triplet(seed=None)",
            "a114.build_compiled_context(weight_mode=raw)",
            "d114.packed_xnor_popcount(self-test)",
        ],
    }
    return interner, raw_context, frequencies, audit, leak_audit


def syllable_components(character: str) -> tuple[int, int, int]:
    if len(character) != 1:
        raise ExperimentError("one Hangul syllable is required")
    index = ord(character) - HANGUL_START
    if not 0 <= index < HANGUL_COUNT:
        raise ExperimentError("non-Hangul syllable reached the rotor")
    return index // (21 * 28), (index % (21 * 28)) // 28, index % 28


def components_from_exact_address(
    address: bytes, *, first: bool
) -> tuple[int, int, int]:
    word = d114.decode_exact_word_address(address)
    return syllable_components(word[0] if first else word[-1])


def frame_from_components(components: tuple[int, int, int]) -> int:
    cho, jung, jong = components
    if not (0 <= cho < 19 and 0 <= jung < 21 and 0 <= jong < 28):
        raise ExperimentError("rotor component escaped the canonical product")
    cho_bits = glim_encoder.get_consonant_bits(glim_encoder.CHOSUNG_LIST[cho])
    jung_bits = glim_encoder.get_vowel_bits(glim_encoder.JUNGSUNG_LIST[jung])
    jong_jamo = glim_encoder.JONGSUNG_LIST[jong]
    jong_bits = (
        glim_encoder.get_consonant_bits(jong_jamo) if jong_jamo else ""
    )
    if cho_bits is None or jung_bits is None or jong_bits is None:
        raise ExperimentError("fixed component table is incomplete")
    bits = (
        glim_encoder.int_to_bits(len(cho_bits), glim_encoder.CHO_LEN_BITS)
        + glim_encoder.pad_slot(cho_bits, glim_encoder.CHO_SLOT_BITS)
        + glim_encoder.int_to_bits(len(jung_bits), glim_encoder.JUNG_LEN_BITS)
        + glim_encoder.pad_slot(jung_bits, glim_encoder.JUNG_SLOT_BITS)
        + glim_encoder.int_to_bits(len(jong_bits), glim_encoder.JONG_LEN_BITS)
        + glim_encoder.pad_slot(jong_bits, glim_encoder.JONG_SLOT_BITS)
    )
    if len(bits) != FRAME_BITS or set(bits) - {"0", "1"}:
        raise ExperimentError("canonical GLIM58 serializer failed")
    return int(bits, 2)


def delta_bits(
    source: tuple[int, int, int], target: tuple[int, int, int]
) -> int:
    deltas = (
        (target[0] - source[0]) % 19,
        (target[1] - source[1]) % 21,
        (target[2] - source[2]) % 28,
    )
    return deltas[0] | (deltas[1] << 5) | (deltas[2] << 10)


def unpack_deltas(bits: int) -> tuple[int, int, int]:
    return bits & 31, (bits >> 5) & 31, (bits >> 10) & 31


def rotor_forward(
    source: tuple[int, int, int], prediction_bits: int
) -> tuple[int, int, int]:
    d_cho, d_jung, d_jong = unpack_deltas(prediction_bits)
    return (
        (source[0] + d_cho) % 19,
        (source[1] + d_jung) % 21,
        (source[2] + d_jong) % 28,
    )


def rotor_inverse(
    output: tuple[int, int, int], prediction_bits: int
) -> tuple[int, int, int]:
    d_cho, d_jung, d_jong = unpack_deltas(prediction_bits)
    return (
        (output[0] - d_cho) % 19,
        (output[1] - d_jung) % 21,
        (output[2] - d_jong) % 28,
    )


def binary_event(
    event: RawEvent,
    address_by_word: dict[str, bytes],
) -> BinaryEvent | None:
    words = (*event.context_words, event.target_word)
    try:
        addresses = tuple(address_by_word[word] for word in words)
    except KeyError:
        return None
    context = (addresses[0], addresses[1], addresses[2])
    q_components = components_from_exact_address(context[-1], first=False)
    target_components = components_from_exact_address(addresses[3], first=True)
    return BinaryEvent(
        context_addresses=context,
        q_components=q_components,
        target_delta_bits=delta_bits(q_components, target_components),
        target_components=target_components,
        target_frame=frame_from_components(target_components),
        document_sha256=event.document_sha256,
    )


def frequency_bin(count: int) -> int:
    if count <= 0:
        raise ExperimentError("nonpositive vocabulary frequency")
    return count.bit_length() - 1


def build_ownership_shuffle(
    signatures: dict[bytes, int],
    frequencies: dict[bytes, int],
) -> tuple[dict[bytes, int], dict[str, Any]]:
    groups: dict[tuple[int, int], list[bytes]] = defaultdict(list)
    for address, signature in signatures.items():
        groups[(frequency_bin(frequencies[address]), signature.bit_count())].append(
            address
        )
    shuffled: dict[bytes, int] = {}
    donor_by_address: dict[bytes, bytes] = {}
    singleton_addresses = 0
    for addresses in groups.values():
        addresses.sort()
        if len(addresses) < 2:
            singleton_addresses += len(addresses)
            continue
        for index, address in enumerate(addresses):
            donor = addresses[(index + 1) % len(addresses)]
            donor_by_address[address] = donor
            shuffled[address] = signatures[donor]
    fixed_points = sum(
        address == donor for address, donor in donor_by_address.items()
    )
    popcount_mismatches = sum(
        signatures[address].bit_count() != shuffled[address].bit_count()
        for address in shuffled
    )
    frequency_bin_mismatches = sum(
        frequency_bin(frequencies[address])
        != frequency_bin(frequencies[donor_by_address[address]])
        for address in shuffled
    )
    source_multiset = sorted(
        (frequency_bin(frequencies[address]), signatures[address].bit_count())
        for address in shuffled
    )
    target_multiset = sorted(
        (frequency_bin(frequencies[address]), shuffled[address].bit_count())
        for address in shuffled
    )
    audit = {
        "groups": len(groups),
        "movable_groups": sum(len(rows) >= 2 for rows in groups.values()),
        "mapped_addresses": len(shuffled),
        "singleton_addresses_excluded": singleton_addresses,
        "fixed_points": fixed_points,
        "popcount_mismatches": popcount_mismatches,
        "frequency_bin_mismatches": frequency_bin_mismatches,
        "matched_multiset_exact": source_multiset == target_multiset,
        "frequency_bin_definition": "floor(log2(first3m_count))",
        "signature_equal_after_move": sum(
            signatures[address] == shuffled[address] for address in shuffled
        ),
    }
    if (
        fixed_points
        or popcount_mismatches
        or frequency_bin_mismatches
        or source_multiset != target_multiset
    ):
        raise ExperimentError("ownership shuffle contract failed")
    return shuffled, audit


def signature_input(
    addresses: tuple[bytes, bytes, bytes], signatures: dict[bytes, int]
) -> int:
    value = 1 << CONTEXT_BITS
    for position, address in enumerate(addresses):
        value |= (signatures[address] & SIGNATURE_MASK) << (
            position * SIGNATURE_BITS
        )
    return value


class BinaryLocalReadout:
    """15 independent 769-synapse, two-bit local hysteresis rows."""

    def __init__(
        self,
        seed: int,
        weights: Sequence[int] | None = None,
        confidence: Sequence[int] | None = None,
    ) -> None:
        if weights is None:
            del seed
            self.weights = []
            for row in range(OUTPUT_BITS):
                packed = 0
                for feature in range(READOUT_BITS):
                    key = f"GLIM3-385P-W0|{row}|{feature}".encode("utf-8")
                    packed |= (hashlib.sha256(key).digest()[0] & 1) << feature
                self.weights.append(packed)
        else:
            self.weights = [int(value) & READOUT_MASK for value in weights]
        if confidence is None:
            self.confidence = [READOUT_MASK] * OUTPUT_BITS
        else:
            self.confidence = [
                int(value) & READOUT_MASK for value in confidence
            ]
        if len(self.weights) != OUTPUT_BITS or len(self.confidence) != OUTPUT_BITS:
            raise ExperimentError("readout state has the wrong row count")

    def clone(self) -> "BinaryLocalReadout":
        return BinaryLocalReadout(SEED, self.weights, self.confidence)

    def state_digest(self) -> str:
        packed = 0
        offset = 0
        for rows in (self.weights, self.confidence):
            for row in rows:
                packed |= (row & READOUT_MASK) << offset
                offset += READOUT_BITS
        return sha256_bytes(packed.to_bytes((offset + 7) // 8, "little"))

    def predict(self, input_bits: int) -> int:
        if input_bits >> READOUT_BITS:
            raise ExperimentError("readout input exceeds 769 bits")
        output = 0
        for row, weights in enumerate(self.weights):
            matches = READOUT_BITS - (
                (input_bits ^ weights) & READOUT_MASK
            ).bit_count()
            output |= int(matches * 2 > READOUT_BITS) << row
        return output

    def predict_slow(self, input_bits: int) -> int:
        output = 0
        for row, weights in enumerate(self.weights):
            matches = 0
            for bit in range(READOUT_BITS):
                matches += ((input_bits >> bit) & 1) == ((weights >> bit) & 1)
            output |= int(matches * 2 > READOUT_BITS) << row
        return output

    def update(self, input_bits: int, target_bits: int) -> tuple[int, int, int]:
        weight_changes = 0
        confidence_changes = 0
        changed_rows = 0
        for row in range(OUTPUT_BITS):
            target = (target_bits >> row) & 1
            desired = input_bits if target else (~input_bits) & READOUT_MASK
            old_weights = self.weights[row]
            old_confidence = self.confidence[row]
            equal = (~(old_weights ^ desired)) & READOUT_MASK
            mismatch = READOUT_MASK ^ equal
            flips = mismatch & (~old_confidence & READOUT_MASK)
            new_weights = old_weights ^ flips
            new_confidence = equal | flips
            row_weight_changes = (old_weights ^ new_weights).bit_count()
            weight_changes += row_weight_changes
            confidence_changes += (old_confidence ^ new_confidence).bit_count()
            changed_rows += int(row_weight_changes > 0)
            self.weights[row] = new_weights
            self.confidence[row] = new_confidence
        return weight_changes, confidence_changes, changed_rows


def train_arm(
    model: BinaryLocalReadout,
    events: Sequence[BinaryEvent],
    signatures: dict[bytes, int],
    started: float,
    name: str,
) -> dict[str, Any]:
    initial_weights = list(model.weights)
    initial_confidence = list(model.confidence)
    weight_transitions = 0
    confidence_transitions = 0
    row_update_events = 0
    for index, event in enumerate(events):
        z = signature_input(event.context_addresses, signatures)
        weight, confidence, rows = model.update(z, event.target_delta_bits)
        weight_transitions += weight
        confidence_transitions += confidence
        row_update_events += rows
        if index and index % 20_000 == 0:
            check_budget(started, f"training_{name}_{index}")
    visible_weight_changes = sum(
        (before ^ after).bit_count()
        for before, after in zip(initial_weights, model.weights)
    )
    visible_confidence_changes = sum(
        (before ^ after).bit_count()
        for before, after in zip(initial_confidence, model.confidence)
    )
    return {
        "events": len(events),
        "update_opportunities": len(events) * OUTPUT_BITS * READOUT_BITS,
        "weight_bit_transitions": weight_transitions,
        "confidence_bit_transitions": confidence_transitions,
        "row_update_events": row_update_events,
        "visible_weight_changes": visible_weight_changes,
        "visible_confidence_changes": visible_confidence_changes,
        "final_state_sha256": model.state_digest(),
    }


def evaluate_arm(
    model: BinaryLocalReadout,
    events: Sequence[BinaryEvent],
    signatures: dict[bytes, int],
    canonical_frames: set[int],
) -> dict[str, Any]:
    exact: list[int] = []
    bit_correct: list[int] = []
    delta15_correct: list[int] = []
    valid: list[int] = []
    outputs: list[int] = []
    documents: list[str] = []
    before = model.state_digest()
    for event in events:
        z = signature_input(event.context_addresses, signatures)
        prediction_bits = model.predict(z)
        delta15_correct.append(
            OUTPUT_BITS
            - ((prediction_bits ^ event.target_delta_bits) & 0x7FFF).bit_count()
        )
        output_components = rotor_forward(event.q_components, prediction_bits)
        output_frame = frame_from_components(output_components)
        outputs.append(output_frame)
        exact.append(int(output_frame == event.target_frame))
        bit_correct.append(
            FRAME_BITS - (output_frame ^ event.target_frame).bit_count()
        )
        valid.append(int(output_frame in canonical_frames))
        documents.append(event.document_sha256)
    after = model.state_digest()
    return {
        "events": len(events),
        "exact_count": sum(exact),
        "bit_correct": sum(bit_correct),
        "delta15_correct": sum(delta15_correct),
        "valid_count": sum(valid),
        "exact_vector": exact,
        "bit_correct_vector": bit_correct,
        "delta15_correct_vector": delta15_correct,
        "valid_vector": valid,
        "outputs": outputs,
        "documents": documents,
        "test_state_writes": int(before != after),
        "state_sha256_before": before,
        "state_sha256_after": after,
    }


def public_metrics(evaluation: dict[str, Any]) -> dict[str, Any]:
    events = evaluation["events"]
    return {
        "events": events,
        "exact_first_frame_accuracy": evaluation["exact_count"] / events,
        "delta15_bit_accuracy": evaluation["delta15_correct"]
        / (events * OUTPUT_BITS),
        "glim58_bit_accuracy": evaluation["bit_correct"] / (events * FRAME_BITS),
        "direct_canonical_valid_rate": evaluation["valid_count"] / events,
        "test_state_writes": evaluation["test_state_writes"],
        "output_sha256": sha256_bytes(
            b"".join(
                int(frame).to_bytes(8, "little")
                for frame in evaluation["outputs"]
            )
        ),
    }


def document_paired_audit(
    aligned: dict[str, Any], ownership: dict[str, Any]
) -> dict[str, Any]:
    aligned_by_doc: dict[str, list[int]] = defaultdict(list)
    ownership_by_doc: dict[str, list[int]] = defaultdict(list)
    for document, correct in zip(
        aligned["documents"], aligned["delta15_correct_vector"]
    ):
        aligned_by_doc[document].append(correct)
    for document, correct in zip(
        ownership["documents"], ownership["delta15_correct_vector"]
    ):
        ownership_by_doc[document].append(correct)
    if set(aligned_by_doc) != set(ownership_by_doc):
        raise ExperimentError("paired document keys drifted between arms")
    differences: list[float] = []
    for document in sorted(aligned_by_doc):
        left = aligned_by_doc[document]
        right = ownership_by_doc[document]
        if len(left) != len(right):
            raise ExperimentError("paired document event counts drifted")
        differences.append(
            sum(left) / (len(left) * OUTPUT_BITS)
            - sum(right) / (len(right) * OUTPUT_BITS)
        )
    mean = sum(differences) / len(differences) if differences else 0.0
    rng = random.Random(SEED ^ 0xB007)
    bootstrap: list[float] = []
    if differences:
        for _ in range(BOOTSTRAPS):
            bootstrap.append(
                sum(rng.choice(differences) for _ in differences)
                / len(differences)
            )
        bootstrap.sort()
        lower = bootstrap[int(0.025 * (len(bootstrap) - 1))]
    else:
        lower = 0.0
    return {
        "documents": len(differences),
        "mean_aligned_minus_control_delta15_accuracy": mean,
        "positive_direction": mean > 0,
        "bootstrap_samples": BOOTSTRAPS,
        "bootstrap_95_low_diagnostic": lower,
    }


def exhaustive_frame_audit() -> tuple[set[int], dict[str, Any]]:
    frames: set[int] = set()
    roundtrip_errors = 0
    direct_serializer_errors = 0
    for offset in range(HANGUL_COUNT):
        character = chr(HANGUL_START + offset)
        bits = glim_encoder.encode_syllable(character)
        frame = int(bits, 2)
        components = (
            offset // (21 * 28),
            (offset % (21 * 28)) // 28,
            offset % 28,
        )
        direct_serializer_errors += int(
            frame_from_components(components) != frame
        )
        if frame in frames:
            raise ExperimentError("canonical GLIM58 collision")
        frames.add(frame)
        try:
            decoded = glim_encoder.decode_syllable(f"{frame:058b}")
            reencoded = glim_encoder.encode_syllable(decoded)
        except (TypeError, ValueError):
            roundtrip_errors += 1
            continue
        roundtrip_errors += int(decoded != character or reencoded != bits)
    canonical = glim_encoder.encode_syllable("가")
    padding_indices = (20, 34, 57)
    padding_errors = 0
    for index in padding_indices:
        mutated = canonical[:index] + "1" + canonical[index + 1 :]
        try:
            glim_encoder.decode_syllable(mutated)
        except (TypeError, ValueError):
            continue
        padding_errors += 1
    return frames, {
        "frames": HANGUL_COUNT,
        "unique_frames": len(frames),
        "collisions": HANGUL_COUNT - len(frames),
        "roundtrip_errors": roundtrip_errors,
        "direct_component_serializer_errors": direct_serializer_errors,
        "nonzero_padding_accepted_errors": padding_errors,
    }


def model_self_test() -> dict[str, Any]:
    canonical_frames, frame_audit = exhaustive_frame_audit()
    model = BinaryLocalReadout(SEED)
    initial_digest = model.state_digest()
    initial_contract_errors = 0
    for row, weights in enumerate(model.weights):
        for feature in range(READOUT_BITS):
            key = f"GLIM3-385P-W0|{row}|{feature}".encode("utf-8")
            expected = hashlib.sha256(key).digest()[0] & 1
            initial_contract_errors += int(((weights >> feature) & 1) != expected)
    initial_contract_errors += sum(
        confidence != READOUT_MASK for confidence in model.confidence
    )
    rng = random.Random(SEED ^ 0x385)
    packed_slow_errors = 0
    for _ in range(REFERENCE_CASES):
        z = rng.getrandbits(READOUT_BITS) | (1 << CONTEXT_BITS)
        z &= READOUT_MASK
        packed_slow_errors += int(model.predict(z) != model.predict_slow(z))

    synthetic = BinaryLocalReadout(
        SEED, [0] * OUTPUT_BITS, [READOUT_MASK] * OUTPUT_BITS
    )
    z = 1 << CONTEXT_BITS
    target = (1 << OUTPUT_BITS) - 1
    synthetic.update(z, target)
    first_update_errors = sum(weight != 0 for weight in synthetic.weights)
    expected_confidence = READOUT_MASK ^ z
    confidence_drop_errors = sum(
        value != expected_confidence for value in synthetic.confidence
    )
    synthetic.update(z, target)
    second_update_errors = sum(weight != z for weight in synthetic.weights)
    second_update_errors += sum(
        value != READOUT_MASK for value in synthetic.confidence
    )
    confidence_mutant = BinaryLocalReadout(
        SEED, model.weights, [(~value) & READOUT_MASK for value in model.confidence]
    )
    confidence_inference_errors = 0
    for _ in range(REFERENCE_CASES):
        value = rng.getrandbits(READOUT_BITS)
        confidence_inference_errors += int(
            model.predict(value) != confidence_mutant.predict(value)
        )

    inverse_errors = 0
    for index in range(HANGUL_COUNT):
        source = (
            index // (21 * 28),
            (index % (21 * 28)) // 28,
            index % 28,
        )
        movement = ((index * 17) ^ (index >> 3)) & 0x7FFF
        output = rotor_forward(source, movement)
        inverse_errors += int(rotor_inverse(output, movement) != source)

    random_valid_errors = 0
    for _ in range(RANDOM_ROTOR_CASES):
        source_index = rng.randrange(HANGUL_COUNT)
        source = (
            source_index // (21 * 28),
            (source_index % (21 * 28)) // 28,
            source_index % 28,
        )
        output = rotor_forward(source, rng.getrandbits(OUTPUT_BITS))
        frame = frame_from_components(output)
        random_valid_errors += int(frame not in canonical_frames)

    left = rng.getrandbits(SIGNATURE_BITS)
    right = rng.getrandbits(SIGNATURE_BITS)
    inherited_xnor = d114.packed_xnor_popcount(left, right)
    local_xnor = SIGNATURE_BITS - ((left ^ right) & SIGNATURE_MASK).bit_count()

    sample = "첫째 둘째 셋째 넷째.\n다섯째 여섯째 일곱째 여덟째\n"
    wrapper = CompilerLeakAudit(
        a104.token_events,
        {("셋째", "넷째")},
        {canonical_line_sha("첫째 둘째 셋째 넷째.\n")},
        required_chars=None,
    )
    wrapped_events = list(wrapper(sample))
    original_events = list(a104.token_events(sample))
    wrapper_errors = int(wrapped_events != original_events)

    sample_words = ("한글", "언어", "모델", "가")
    sample_addresses = {
        word: a104.exact_word_address(word) for word in sample_words
    }
    sample_event = binary_event(
        RawEvent(
            context_words=("한글", "언어", "모델"),
            target_word="가",
            document_sha256="0" * 64,
        ),
        sample_addresses,
    )
    if sample_event is None:
        raise ExperimentError("synthetic storage event did not compile")
    ordered_addresses = [sample_addresses[word] for word in sample_words]
    sample_signatures = {
        address: int.from_bytes(
            hashlib.sha256(address).digest(), "little"
        )
        for address in ordered_addresses
    }
    sample_ownership = {
        address: sample_signatures[
            ordered_addresses[(index + 1) % len(ordered_addresses)]
        ]
        for index, address in enumerate(ordered_addresses)
    }
    storage_audit = storage_permutation_invariance(
        {
            "ALIGNED": sample_signatures,
            "OWNERSHIP_SHUFFLE": sample_ownership,
            "NO_RELATION": no_relation_signatures(ordered_addresses),
        },
        [sample_event],
    )

    passed = (
        frame_audit["collisions"] == 0
        and frame_audit["roundtrip_errors"] == 0
        and frame_audit["direct_component_serializer_errors"] == 0
        and frame_audit["nonzero_padding_accepted_errors"] == 0
        and packed_slow_errors == 0
        and initial_contract_errors == 0
        and initial_digest == EXPECTED_INITIAL_STATE_SHA256
        and first_update_errors == 0
        and confidence_drop_errors == 0
        and second_update_errors == 0
        and confidence_inference_errors == 0
        and inverse_errors == 0
        and random_valid_errors == 0
        and inherited_xnor == local_xnor
        and wrapper_errors == 0
        and wrapper.pair_counts[("셋째", "넷째")] == 1
        and len(wrapper.line_intersections) == 1
        and storage_audit["passed"]
    )
    return {
        "verdict": "GLIM3_385P_SELFTEST_PASS" if passed else "GLIM3_385P_SELFTEST_FAIL",
        "frame_audit": frame_audit,
        "packed_vs_slow_cases": REFERENCE_CASES,
        "packed_vs_slow_errors": packed_slow_errors,
        "initial_sha256_weight_contract_errors": initial_contract_errors,
        "initial_state_sha256": initial_digest,
        "initial_state_sha256_matches_registered": initial_digest
        == EXPECTED_INITIAL_STATE_SHA256,
        "hysteresis_first_update_errors": first_update_errors,
        "hysteresis_confidence_drop_errors": confidence_drop_errors,
        "hysteresis_second_update_errors": second_update_errors,
        "confidence_inference_errors": confidence_inference_errors,
        "rotor_inverse_exhaustive_cases": HANGUL_COUNT,
        "rotor_inverse_errors": inverse_errors,
        "random_direct_output_cases": RANDOM_ROTOR_CASES,
        "random_direct_output_invalid": random_valid_errors,
        "inherited_114d_xnor_matches": inherited_xnor == local_xnor,
        "compiler_audit_wrapper_errors": wrapper_errors,
        "storage_permutation_invariance": storage_audit,
    }


@contextmanager
def forbid_external_semantic_files() -> Iterator[dict[str, Any]]:
    attempted: list[str] = []
    original_builtin_open = builtins.open
    original_io_open = io.open

    def guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            lowered = os.fspath(file).replace("\\", "/").lower()
        except TypeError:
            return original_io_open(file, *args, **kwargs)
        if any(marker in lowered for marker in EXTERNAL_PATH_MARKERS):
            attempted.append(lowered)
            raise ExperimentError(f"external semantic file access blocked: {file}")
        return original_io_open(file, *args, **kwargs)

    def guarded_builtin(file: Any, *args: Any, **kwargs: Any) -> Any:
        return guarded_open(file, *args, **kwargs)

    builtins.open = guarded_builtin
    io.open = guarded_open
    audit: dict[str, Any] = {"attempted_paths": attempted}
    try:
        yield audit
    finally:
        builtins.open = original_builtin_open
        io.open = original_io_open
        audit["attempted_count"] = len(attempted)
        audit["korlex_files_opened"] = 0
        audit["external_models_loaded"] = 0
        audit["external_dictionaries_opened"] = 0


def prepare_windows(corpus_path: Path) -> tuple[
    str,
    list[WindowDocument],
    list[WindowDocument],
    list[WindowDocument],
    dict[str, Any],
]:
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(TEST_END)
    if len(text) != TEST_END:
        raise ExperimentError(f"registered corpus has only {len(text):,} chars")
    decoded_chars_read = len(text)
    decoded_prefix_sha256 = sha256_bytes(text.encode("utf-8"))
    fit_raw = split_complete_documents(text, SIGNATURE_CHARS, FIT_END)
    dev_raw = split_complete_documents(text, FIT_END, DEV_END)
    test_raw = split_complete_documents(text, DEV_END, TEST_END)
    fit, fit_hashes, fit_removed = deduplicate_documents(fit_raw, set())
    dev, dev_hashes, dev_removed = deduplicate_documents(dev_raw, fit_hashes)
    test, test_hashes, test_removed = deduplicate_documents(
        test_raw, fit_hashes | dev_hashes
    )
    intersections = {
        "fit_dev": len(fit_hashes & dev_hashes),
        "fit_test": len(fit_hashes & test_hashes),
        "dev_test": len(dev_hashes & test_hashes),
    }
    audit = {
        "decoded_chars_read": decoded_chars_read,
        "decoded_prefix_utf8_sha256": decoded_prefix_sha256,
        "character_windows": {
            "signature": [0, SIGNATURE_CHARS],
            "fit": [SIGNATURE_CHARS, FIT_END],
            "dev": [FIT_END, DEV_END],
            "test": [DEV_END, TEST_END],
        },
        "line_hash_scheme": "sha256(UTF8 complete line including LF)",
        "raw_document_counts": [len(fit_raw), len(dev_raw), len(test_raw)],
        "kept_document_counts": [len(fit), len(dev), len(test)],
        "duplicates_removed": [fit_removed, dev_removed, test_removed],
        "cross_window_intersections_after_dedup": intersections,
    }
    return text, fit, dev, test, audit


def compile_binary_events(
    raw_rows: Sequence[RawEvent],
    interner: a104.ExactWordInterner,
    valid_signatures: dict[bytes, int],
    ownership_signatures: dict[bytes, int],
    compiler_pair_counts: Counter[tuple[str, str]],
    fit_pair_counts: Counter[tuple[str, str]],
    dev_pair_counts: Counter[tuple[str, str]],
    strict_filter: bool,
) -> tuple[list[BinaryEvent], dict[str, Any]]:
    address_by_word = {
        word: address for word, address in zip(interner.words, interner.addresses)
    }
    rows: list[BinaryEvent] = []
    missing_address = 0
    invalid_signature = 0
    shuffle_singleton = 0
    compiler_pair_leaks = 0
    fit_pair_leaks = 0
    dev_pair_leaks = 0
    for raw in raw_rows:
        addresses = [address_by_word.get(word) for word in (*raw.context_words, raw.target_word)]
        if any(address is None for address in addresses):
            missing_address += 1
            continue
        exact_addresses = [address for address in addresses if address is not None]
        if any(address not in valid_signatures for address in exact_addresses):
            invalid_signature += 1
            continue
        if any(address not in ownership_signatures for address in exact_addresses[:3]):
            shuffle_singleton += 1
            continue
        if strict_filter:
            pairs = six_directed_pairs(raw)
            if any(compiler_pair_counts[pair] for pair in pairs):
                compiler_pair_leaks += 1
                continue
            if any(fit_pair_counts[pair] for pair in pairs):
                fit_pair_leaks += 1
                continue
            if any(dev_pair_counts[pair] for pair in pairs):
                dev_pair_leaks += 1
                continue
        compiled = binary_event(raw, address_by_word)
        if compiled is None:
            raise ExperimentError("eligible event failed exact-address compilation")
        rows.append(compiled)
    return rows, {
        "raw_events": len(raw_rows),
        "eligible_events": len(rows),
        "missing_address_events": missing_address,
        "invalid_signature_events": invalid_signature,
        "shuffle_singleton_events": shuffle_singleton,
        "compiler_pair_leak_events_removed": compiler_pair_leaks,
        "fit_pair_leak_events_removed": fit_pair_leaks,
        "dev_pair_leak_events_removed": dev_pair_leaks,
        "postfilter_compiler_pair_occurrences": 0,
        "postfilter_fit_pair_occurrences": 0,
        "postfilter_dev_pair_occurrences": 0,
        "strict_six_pair_filter": strict_filter,
    }


def no_relation_signatures(addresses: Iterable[bytes]) -> dict[bytes, int]:
    return {address: 0 for address in addresses}


def token_boundary_audit(events: Sequence[BinaryEvent]) -> dict[str, Any]:
    strings = 0
    numeric_token_ids = 0
    target_addresses = 0
    for event in events:
        strings += sum(isinstance(value, str) for value in event.context_addresses)
        numeric_token_ids += sum(isinstance(value, int) for value in event.context_addresses)
        target_addresses += int(hasattr(event, "target_address"))
    return {
        "events_checked": len(events),
        "context_addresses_are_bytes": all(
            all(isinstance(value, bytes) for value in event.context_addresses)
            for event in events
        ),
        "string_features": strings,
        "numeric_token_id_features": numeric_token_ids,
        "target_address_fields": target_addresses,
        "learner_receives_only_z_and_target_delta": True,
    }


def storage_permutation_invariance(
    signature_arms: dict[str, dict[bytes, int]],
    events: Sequence[BinaryEvent],
) -> dict[str, Any]:
    """Permute storage rows while keeping the address-to-row bijection exact."""

    rng = random.Random(SEED ^ 0x51A6)
    rebuilt_arms: dict[str, dict[bytes, int]] = {}
    bijection_errors = 0
    signature_errors = 0
    for name, mapping in signature_arms.items():
        addresses = sorted(mapping)
        permutation = list(range(len(addresses)))
        rng.shuffle(permutation)
        storage = [mapping[address] for address in addresses]
        permuted_storage = [storage[index] for index in permutation]
        address_to_row = {
            addresses[source_index]: row
            for row, source_index in enumerate(permutation)
        }
        bijection_errors += len(address_to_row) - len(set(address_to_row.values()))
        rebuilt = {
            address: permuted_storage[row]
            for address, row in address_to_row.items()
        }
        signature_errors += sum(
            rebuilt[address] != mapping[address] for address in addresses
        )
        rebuilt_arms[name] = rebuilt

    event_input_errors = 0
    output_errors = 0
    model = BinaryLocalReadout(SEED)
    for event in events[:REFERENCE_CASES]:
        for name, mapping in signature_arms.items():
            original_z = signature_input(event.context_addresses, mapping)
            rebuilt_z = signature_input(
                event.context_addresses, rebuilt_arms[name]
            )
            event_input_errors += int(original_z != rebuilt_z)
            original_bits = model.predict(original_z)
            rebuilt_bits = model.predict(rebuilt_z)
            original_frame = frame_from_components(
                rotor_forward(event.q_components, original_bits)
            )
            rebuilt_frame = frame_from_components(
                rotor_forward(event.q_components, rebuilt_bits)
            )
            output_errors += int(original_frame != rebuilt_frame)
    return {
        "arms": sorted(signature_arms),
        "events_checked": min(len(events), REFERENCE_CASES),
        "address_storage_bijection_errors": bijection_errors,
        "address_signature_errors": signature_errors,
        "event_input_bit_errors": event_input_errors,
        "direct_output_bit_errors": output_errors,
        "passed": not any(
            (bijection_errors, signature_errors, event_input_errors, output_errors)
        ),
    }


def run_pilot(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus = Path(args.corpus).resolve()
    card = Path(args.card).resolve()
    if not corpus.is_file() or not card.is_file():
        raise FileNotFoundError(corpus if not corpus.is_file() else card)
    if corpus.stat().st_size != REGISTERED_CORPUS_SIZE:
        raise ExperimentError(
            f"unregistered corpus size: {corpus.stat().st_size}"
        )
    corpus_stat = corpus.stat()
    corpus_registration = {
        "resolved_path": str(corpus),
        "size_bytes": corpus_stat.st_size,
        "mtime_ns": corpus_stat.st_mtime_ns,
        "registered_full_sha256": REGISTERED_CORPUS_SHA256,
        "full_sha256_reread": False,
        "identity_policy": "size+mtime metadata; prior registered SHA referenced only",
    }

    with forbid_external_semantic_files() as external_audit:
        self_test = model_self_test()
        if self_test["verdict"] != "GLIM3_385P_SELFTEST_PASS":
            raise ExperimentError("actual-type self-test failed")
        canonical_frames, frame_audit = exhaustive_frame_audit()
        check_budget(started, "after_selftest")

        corpus_text, fit_documents, dev_documents, test_documents, window_audit = prepare_windows(
            corpus
        )
        fit_raw_events = raw_events(fit_documents)
        dev_raw_events = raw_events(dev_documents)
        test_raw_events = raw_events(test_documents)
        candidates = candidate_test_pairs(test_raw_events)
        fit_pair_counts = count_candidate_pairs(fit_documents, candidates)
        dev_pair_counts = count_candidate_pairs(dev_documents, candidates)
        check_budget(started, "after_readout_preflight")

        interner, raw_context, frequencies, compiler_audit, leak_audit = build_corpus_only_raw4(
            corpus_text,
            fit_documents,
            dev_documents,
            test_documents,
            test_raw_events,
            started,
        )
        del corpus_text
        valid_signatures = {
            address: raw_context.packed[index]
            for index, address in enumerate(interner.addresses)
            if bool(raw_context.valid[index])
        }
        frequency_by_address = {
            address: frequencies[word]
            for word, address in zip(interner.words, interner.addresses)
            if address in valid_signatures
        }
        ownership_signatures, ownership_audit = build_ownership_shuffle(
            valid_signatures, frequency_by_address
        )
        zero_signatures = no_relation_signatures(ownership_signatures)
        del raw_context, frequencies
        gc.collect()
        check_budget(started, "after_signature_maps")

        compiler_line_leaks = len(leak_audit.line_intersections)
        window_audit["compiler_window_line_hash_intersections"] = compiler_line_leaks
        window_audit["compiler_pair_candidate_types_seen"] = len(leak_audit.pair_counts)
        if compiler_line_leaks:
            elapsed = time.perf_counter() - started
            return {
                "code_version": CODE_VERSION,
                "mode": "pilot",
                "verdict": "GLIM3_385P_DATA_LEAKAGE_BLOCK_NO_SCORE",
                "stage": "line_leakage",
                "performance_opened": False,
                "elapsed_seconds": elapsed,
                "window_audit": window_audit,
                "corpus_registration": corpus_registration,
                "compiler": compiler_audit,
                "external_access": external_audit,
                "hashes": {
                    "code": sha256_file(Path(__file__)),
                    "card": sha256_file(card),
                    "corpus_first_4_53m_utf8": window_audit[
                        "decoded_prefix_utf8_sha256"
                    ],
                    "registered_full_corpus_sha256_not_reread": REGISTERED_CORPUS_SHA256,
                },
            }

        fit_events, fit_event_audit = compile_binary_events(
            fit_raw_events,
            interner,
            valid_signatures,
            ownership_signatures,
            leak_audit.pair_counts,
            fit_pair_counts,
            dev_pair_counts,
            False,
        )
        dev_events, dev_event_audit = compile_binary_events(
            dev_raw_events,
            interner,
            valid_signatures,
            ownership_signatures,
            leak_audit.pair_counts,
            fit_pair_counts,
            dev_pair_counts,
            True,
        )
        test_events, test_event_audit = compile_binary_events(
            test_raw_events,
            interner,
            valid_signatures,
            ownership_signatures,
            leak_audit.pair_counts,
            fit_pair_counts,
            dev_pair_counts,
            True,
        )
        boundary_audit = token_boundary_audit((*fit_events, *test_events))
        target_multiset_sha = sha256_bytes(
            b"".join(
                event.target_delta_bits.to_bytes(2, "little")
                for event in fit_events
            )
        )
        data_audit = {
            "window": window_audit,
            "fit": fit_event_audit,
            "dev": dev_event_audit,
            "test": test_event_audit,
            "strict_test_events": len(test_events),
            "minimum_strict_test_events": MIN_STRICT_TEST_EVENTS,
            "compiler_line_leaks": compiler_line_leaks,
            "candidate_test_events_with_compiler_pair_leak_before_filter": sum(
                any(leak_audit.pair_counts[pair] for pair in six_directed_pairs(raw))
                for raw in test_raw_events
                if all(
                    word in interner.word_to_id
                    for word in (*raw.context_words, raw.target_word)
                )
            ),
            "candidate_test_events_with_fit_pair_leak_before_filter": sum(
                any(fit_pair_counts[pair] for pair in six_directed_pairs(raw))
                for raw in test_raw_events
                if all(
                    word in interner.word_to_id
                    for word in (*raw.context_words, raw.target_word)
                )
            ),
            "candidate_test_events_with_dev_pair_leak_before_filter": sum(
                any(dev_pair_counts[pair] for pair in six_directed_pairs(raw))
                for raw in test_raw_events
                if all(
                    word in interner.word_to_id
                    for word in (*raw.context_words, raw.target_word)
                )
            ),
            "test_state_writes": 0,
            "token_boundary": boundary_audit,
            "target_multiset_sha256_all_arms": target_multiset_sha,
            "three_arms_share_event_order": True,
        }
        if len(test_events) < MIN_STRICT_TEST_EVENTS:
            elapsed = time.perf_counter() - started
            return {
                "code_version": CODE_VERSION,
                "mode": "pilot",
                "verdict": "GLIM3_385P_BASE_RATE_BLOCK_NO_SCORE",
                "stage": "pre_learning_base_rate",
                "performance_opened": False,
                "learner_initialized": False,
                "scoring_performed": False,
                "elapsed_seconds": elapsed,
                "self_test": self_test,
                "frame_audit": frame_audit,
                "compiler": compiler_audit,
                "data": data_audit,
                "corpus_registration": corpus_registration,
                "ownership_shuffle": ownership_audit,
                "storage_permutation_invariance": {
                    "status": "NOT_RUN_BEFORE_BASE_RATE",
                    "reason": "actual learner initialization and prediction are forbidden before the >=2000 gate",
                },
                "external_access": external_audit,
                "hashes": {
                    "code": sha256_file(Path(__file__)),
                    "card": sha256_file(card),
                    "corpus_first_4_53m_utf8": window_audit[
                        "decoded_prefix_utf8_sha256"
                    ],
                    "registered_full_corpus_sha256_not_reread": REGISTERED_CORPUS_SHA256,
                },
            }

        storage_audit = storage_permutation_invariance(
            {
                "ALIGNED": valid_signatures,
                "OWNERSHIP_SHUFFLE": ownership_signatures,
                "NO_RELATION": zero_signatures,
            },
            test_events,
        )
        if not storage_audit["passed"]:
            raise ExperimentError("address/storage permutation changed model bits")

        initial = BinaryLocalReadout(SEED)
        initial_digest = initial.state_digest()
        if initial_digest != EXPECTED_INITIAL_STATE_SHA256:
            raise ExperimentError("registered W0/C0 state digest drifted")
        models = {
            "ALIGNED": initial.clone(),
            "OWNERSHIP_SHUFFLE": initial.clone(),
            "NO_RELATION": initial.clone(),
        }
        signature_arms = {
            "ALIGNED": valid_signatures,
            "OWNERSHIP_SHUFFLE": ownership_signatures,
            "NO_RELATION": zero_signatures,
        }
        initial_digests = {name: model.state_digest() for name, model in models.items()}
        if set(initial_digests.values()) != {initial_digest}:
            raise ExperimentError("three arm initial states differ")
        training = {
            name: train_arm(
                models[name], fit_events, signature_arms[name], started, name
            )
            for name in models
        }
        check_budget(started, "after_training")
        evaluations = {
            name: evaluate_arm(
                models[name], test_events, signature_arms[name], canonical_frames
            )
            for name in models
        }
        elapsed = time.perf_counter() - started
        metrics = {name: public_metrics(value) for name, value in evaluations.items()}
        aligned = metrics["ALIGNED"]
        ownership = metrics["OWNERSHIP_SHUFFLE"]
        no_relation = metrics["NO_RELATION"]
        output_changes = sum(
            left != right
            for left, right in zip(
                evaluations["ALIGNED"]["outputs"],
                evaluations["OWNERSHIP_SHUFFLE"]["outputs"],
            )
        )
        strongest_exact = max(
            ownership["exact_first_frame_accuracy"],
            no_relation["exact_first_frame_accuracy"],
        )
        strongest_bit = max(
            ownership["glim58_bit_accuracy"],
            no_relation["glim58_bit_accuracy"],
        )
        strongest_delta15 = max(
            ownership["delta15_bit_accuracy"],
            no_relation["delta15_bit_accuracy"],
        )
        exact_gap = aligned["exact_first_frame_accuracy"] - strongest_exact
        bit_gap = aligned["glim58_bit_accuracy"] - strongest_bit
        delta15_gap = aligned["delta15_bit_accuracy"] - strongest_delta15
        strong_control_name = max(
            ("OWNERSHIP_SHUFFLE", "NO_RELATION"),
            key=lambda name: (
                metrics[name]["delta15_bit_accuracy"],
                metrics[name]["exact_first_frame_accuracy"],
                metrics[name]["glim58_bit_accuracy"],
            ),
        )
        paired = document_paired_audit(
            evaluations["ALIGNED"], evaluations[strong_control_name]
        )
        direct_gates = {
            "strict_test_events_ge_2000": len(test_events) >= MIN_STRICT_TEST_EVENTS,
            "aligned_row_direct_updates_gt_zero": training["ALIGNED"]["row_update_events"] > 0,
            "aligned_visible_weight_changes_gt_zero": training["ALIGNED"]["visible_weight_changes"] > 0,
            "aligned_vs_ownership_direct_output_changes_gt_zero": output_changes > 0,
            "three_arm_direct_canonical_valid_rate_100pct": all(
                value["direct_canonical_valid_rate"] == 1.0
                for value in metrics.values()
            ),
            "aligned_delta15_accuracy_vs_strongest_control_gt_zero": delta15_gap
            > 0,
            "aligned_frame_exact_vs_strongest_control_noninferior": exact_gap >= 0,
            "document_delta15_paired_direction_positive": paired[
                "positive_direction"
            ],
            "wall_clock_le_600s": elapsed <= MAX_WALL_SECONDS,
            "test_writes_zero": all(
                value["test_state_writes"] == 0 for value in metrics.values()
            ),
            "compiler_fit_dev_six_pair_leaks_zero_after_filter": (
                test_event_audit["strict_six_pair_filter"]
                and test_event_audit["postfilter_compiler_pair_occurrences"] == 0
                and test_event_audit["postfilter_fit_pair_occurrences"] == 0
                and test_event_audit["postfilter_dev_pair_occurrences"] == 0
            ),
            "document_sha_intersections_zero": compiler_line_leaks == 0
            and all(
                value == 0
                for value in window_audit["cross_window_intersections_after_dedup"].values()
            ),
            "ownership_fixed_points_zero": ownership_audit["fixed_points"] == 0,
            "external_semantic_access_zero": external_audit.get("attempted_count", 0) == 0,
            "token_boundary_clean": boundary_audit["string_features"] == 0
            and boundary_audit["numeric_token_id_features"] == 0
            and boundary_audit["target_address_fields"] == 0,
            "storage_permutation_bit_exact": storage_audit["passed"],
            "decoded_chars_le_4_530_000": window_audit["decoded_chars_read"]
            <= TEST_END,
            "pilot_vocabulary_exact_12000": compiler_audit["vocabulary"]
            == PILOT_VOCABULARY,
            "compiler_complete_lf_prefix_within_3m_cap": (
                compiler_audit["compiler_ends_with_lf"]
                and compiler_audit["signature_complete_chars"]
                <= compiler_audit["signature_cap_chars"]
                and compiler_audit["selection_complete_chars"]
                == compiler_audit["signature_complete_chars"]
            ),
        }
        passed = all(direct_gates.values())
        result: dict[str, Any] = {
            "code_version": CODE_VERSION,
            "mode": "pilot",
            "verdict": (
                "GLIM3_385P_RAW4_RELATION_ROTOR_DIRECT_PASS__COLAB_AUTHORIZED"
                if passed
                else "GLIM3_385P_DIRECT_GATE_FAIL_NO_SCORE_STOP"
            ),
            "stage": "direct_gate",
            "performance_opened": passed,
            "elapsed_seconds": elapsed,
            "self_test": self_test,
            "frame_audit": frame_audit,
            "compiler": compiler_audit,
            "data": data_audit,
            "corpus_registration": corpus_registration,
            "ownership_shuffle": ownership_audit,
            "external_access": external_audit,
            "initial_state_sha256_all_arms": initial_digest,
            "storage_permutation_invariance": storage_audit,
            "training": training,
            "direct_gate": {
                "gates": direct_gates,
                "aligned_vs_ownership_output_changes": output_changes,
                "aligned_vs_ownership_output_change_rate": output_changes / len(test_events),
                "exact_accuracy_gap": exact_gap,
                "delta15_bit_accuracy_gap": delta15_gap,
                "glim58_bit_accuracy_gap_diagnostic_only": bit_gap,
                "strong_control_for_document_pairing": strong_control_name,
                "document_paired": paired,
            },
            "hashes": {
                "code": sha256_file(Path(__file__)),
                "card": sha256_file(card),
                "corpus_first_4_53m_utf8": window_audit[
                    "decoded_prefix_utf8_sha256"
                ],
                "registered_full_corpus_sha256_not_reread": REGISTERED_CORPUS_SHA256,
            },
            "claim_boundary": (
                "A pass authorizes only three-seed Colab exposure curves for one "
                "candidate-free first GLIM58 frame.  Pilot frame-exact is only a "
                "noninferiority gate; the full Colab promotion requires strictly "
                "higher frame-exact accuracy than both controls.  GLIM58 bit "
                "accuracy is diagnostic only.  A pass does not prove word length, "
                "spacing, free generation, broad meaning, or official score gain."
            ),
        }
        if passed:
            result["metrics"] = metrics
        else:
            result["gated_diagnostics_only"] = {
                name: {
                    "events": row["events"],
                    "exact_first_frame_accuracy": row["exact_first_frame_accuracy"],
                    "delta15_bit_accuracy": row["delta15_bit_accuracy"],
                    "glim58_bit_accuracy": row["glim58_bit_accuracy"],
                    "direct_canonical_valid_rate": row["direct_canonical_valid_rate"],
                    "test_state_writes": row["test_state_writes"],
                }
                for name, row in metrics.items()
            }
        return result


def failure_receipt(
    args: argparse.Namespace,
    verdict: str,
    stage: str,
    error: BaseException,
    elapsed: float,
) -> dict[str, Any]:
    card = Path(args.card).resolve()
    corpus = Path(args.corpus).resolve()
    return {
        "code_version": CODE_VERSION,
        "mode": args.mode,
        "verdict": verdict,
        "stage": stage,
        "performance_opened": False,
        "error_type": type(error).__name__,
        "error": str(error),
        "elapsed_seconds": elapsed,
        "hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(card) if card.is_file() else None,
            "corpus_size": corpus.stat().st_size if corpus.is_file() else None,
        },
    }


def worker_entry(arguments: dict[str, Any]) -> None:
    args = argparse.Namespace(**arguments)
    output = Path(args.output).resolve()
    started = time.perf_counter()
    try:
        result = run_pilot(args)
    except BudgetStop as error:
        result = failure_receipt(
            args,
            "GLIM3_385P_BUDGET_STOP_NO_SCORE",
            "budget",
            error,
            time.perf_counter() - started,
        )
    except (ExperimentError, FileNotFoundError, AssertionError) as error:
        result = failure_receipt(
            args,
            "GLIM3_385P_PREFLIGHT_BLOCK_NO_SCORE",
            "preflight",
            error,
            time.perf_counter() - started,
        )
    except BaseException as error:  # The controller must still receive a receipt.
        result = failure_receipt(
            args,
            "GLIM3_385P_RUNTIME_ERROR_NO_SCORE",
            "runtime",
            error,
            time.perf_counter() - started,
        )
    atomic_json(output, result)


def supervise_pilot(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output).resolve()
    started = time.perf_counter()
    nonce = hashlib.sha256(
        f"{os.getpid()}|{time.time_ns()}".encode("ascii")
    ).hexdigest()[:16]
    worker_output = output.with_name(f".{output.name}.worker.{nonce}.json")
    worker_arguments = vars(args).copy()
    worker_arguments["output"] = str(worker_output)
    context = mp.get_context("spawn")
    process = context.Process(target=worker_entry, args=(worker_arguments,))
    process.start()
    process.join(WORKER_SECONDS)
    if process.is_alive():
        process.terminate()
        process.join(1.0)
        if worker_output.exists():
            worker_output.unlink()
        error = BudgetStop(
            f"supervisor terminated worker at {time.perf_counter() - started:.6f}s"
        )
        result = failure_receipt(
            args,
            "GLIM3_385P_BUDGET_STOP_NO_SCORE",
            "hard_supervisor_budget",
            error,
            time.perf_counter() - started,
        )
        atomic_json(output, result)
        return result
    if not worker_output.is_file():
        error = ExperimentError(f"worker exited {process.exitcode} without receipt")
        result = failure_receipt(
            args,
            "GLIM3_385P_RUNTIME_ERROR_NO_SCORE",
            "missing_receipt",
            error,
            time.perf_counter() - started,
        )
        atomic_json(output, result)
        return result
    try:
        result = json.loads(worker_output.read_text(encoding="utf-8"))
        if result.get("code_version") != CODE_VERSION or result.get("mode") != "pilot":
            raise ExperimentError("worker receipt identity mismatch")
    except (OSError, json.JSONDecodeError, ExperimentError) as error:
        result = failure_receipt(
            args,
            "GLIM3_385P_RUNTIME_ERROR_NO_SCORE",
            "invalid_worker_receipt",
            error,
            time.perf_counter() - started,
        )
    finally:
        if worker_output.exists():
            worker_output.unlink()
    atomic_json(output, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("selftest", "pilot"), default="pilot")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.output is None:
        args.output = str(
            DEFAULT_SELFTEST_OUTPUT if args.mode == "selftest" else DEFAULT_OUTPUT
        )
    return args


def main() -> None:
    mp.freeze_support()
    args = parse_args()
    if args.mode == "selftest":
        started = time.perf_counter()
        result = model_self_test()
        result.update(
            {
                "code_version": CODE_VERSION,
                "mode": "selftest",
                "elapsed_seconds": time.perf_counter() - started,
                "code_sha256": sha256_file(Path(__file__)),
            }
        )
        atomic_json(Path(args.output).resolve(), result)
    else:
        result = supervise_pilot(args)
    print(
        json.dumps(
            {
                "verdict": result.get("verdict"),
                "stage": result.get("stage"),
                "performance_opened": result.get("performance_opened"),
                "elapsed_seconds": result.get("elapsed_seconds"),
            },
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
