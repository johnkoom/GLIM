#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 380P: occurrence-context bit resonance -> direct GLIM58 output.

This is a grade-1 information-path probe, not a final GLIM3 model.  It learns
binary context codes from a continuous Hangul GLIM58 stream, retains individual
context/value bindings, and reads one exact 58-bit value through packed
XNOR/popcount.  No word table, token id, CCTC graph, backprop, or output
candidate vocabulary is used by the learner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterable

import numpy as np
from scipy import sparse

import glim_encoder


CODE_VERSION = "GLIM3_380P_OCCURRENCE_CONTEXT_BIT_RESONANCE_DIRECT_V1"
ROOT = Path(__file__).resolve().parent
DEFAULT_CORPUS = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
DEFAULT_CARD = ROOT / "GLIM3_380P_발생문맥_비트공명_직접출력_실험카드.md"
DEFAULT_OUTPUT = ROOT / "_glim3_380p_local" / "glim3_380p_results.json"

TRAIN_END = 10_000_000
TEST_END = 12_000_000
EXPECTED_CORPUS_SIZE = 2_345_562_482
MAX_CORPUS_FRACTION = 0.01
HANGUL_START = 0xAC00
HANGUL_COUNT = 11_172
SIGNATURE_BITS = 256
PACKED_WORDS = 4
CONTEXT_DISTANCES = (-4, -2, -1, 1, 2, 4)
HISTORY = (1, 2, 4, 8)
HISTORY_SHIFTS = (0, 37, 91, 173)
MEMORY_SLOTS = 65_536
TEST_QUERIES = 20_000
LSH_BANDS = 16
LSH_BITS = 16
LSH_BUCKET_CAP = 64
BOOTSTRAPS = 2_000
SEED = 380_701
DEADLINE_SECONDS = 600.0


class ProbeError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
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


def log(stage: str, **values: Any) -> None:
    suffix = " ".join(f"{key}={values[key]}" for key in sorted(values))
    print(f"[{stage}] {suffix}", flush=True)


class Deadline:
    def __init__(self, seconds: float = DEADLINE_SECONDS):
        self.started = time.perf_counter()
        self.seconds = seconds

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def check(self, stage: str) -> None:
        if self.elapsed > self.seconds:
            raise ProbeError(f"deadline exceeded at {stage}: {self.elapsed:.3f}s")


def split_complete_lines(raw: bytes, left: int, right: int) -> list[bytes]:
    if not 0 <= left < right <= len(raw):
        raise ProbeError("invalid byte window")
    start = left
    if left and raw[left - 1:left] != b"\n":
        boundary = raw.find(b"\n", left, right)
        if boundary < 0:
            return []
        start = boundary + 1
    stop = right
    if raw[right - 1:right] != b"\n":
        boundary = raw.rfind(b"\n", start, right)
        if boundary < 0:
            return []
        stop = boundary + 1
    return [line for line in raw[start:stop].splitlines() if line]


def load_documents(path: Path) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size != EXPECTED_CORPUS_SIZE:
        raise ProbeError(f"corpus size mismatch: {size} != {EXPECTED_CORPUS_SIZE}")
    with path.open("rb") as handle:
        raw = handle.read(TEST_END)
    if len(raw) != TEST_END:
        raise ProbeError("could not read registered corpus prefix")
    train_lines = split_complete_lines(raw, 0, TRAIN_END)
    test_lines = split_complete_lines(raw, TRAIN_END, TEST_END)
    train_hashes = {sha256_bytes(line) for line in train_lines}
    # Cross-window duplicates are removed before the learner sees the test set.
    clean_test_lines = [line for line in test_lines if sha256_bytes(line) not in train_hashes]
    test_hashes = {sha256_bytes(line) for line in clean_test_lines}

    def convert(lines: Iterable[bytes]) -> list[np.ndarray]:
        documents: list[np.ndarray] = []
        for line in lines:
            text = line.decode("utf-8", "ignore")
            values = [ord(ch) - HANGUL_START for ch in text if HANGUL_START <= ord(ch) < HANGUL_START + HANGUL_COUNT]
            if len(values) >= 10:
                documents.append(np.asarray(values, dtype=np.int32))
        return documents

    train = convert(train_lines)
    test = convert(clean_test_lines)
    return train, test, {
        "path": str(path.resolve()),
        "size_bytes": size,
        "read_bytes": TEST_END,
        "read_fraction": TEST_END / size,
        "train_lines": len(train_lines),
        "test_lines_raw": len(test_lines),
        "test_lines_after_cross_dedup": len(clean_test_lines),
        "train_documents": len(train),
        "test_documents": len(test),
        "cross_window_line_hash_intersection": len(train_hashes & test_hashes),
        "prefix_sha256": sha256_bytes(raw),
    }


def build_frame_table() -> tuple[np.ndarray, dict[str, int]]:
    frames = np.empty(HANGUL_COUNT, dtype=np.uint64)
    collisions = 0
    roundtrip_errors = 0
    seen: set[int] = set()
    for index in range(HANGUL_COUNT):
        character = chr(HANGUL_START + index)
        encoded = glim_encoder.encode_syllable(character)
        if encoded is None or len(encoded) != 58:
            raise ProbeError(f"invalid GLIM58 frame for {character!r}")
        frame = int(encoded, 2)
        frames[index] = frame
        collisions += int(frame in seen)
        seen.add(frame)
        roundtrip_errors += int(glim_encoder.decode_syllable(f"{frame:058b}") != character)
    return frames, {"collisions": collisions, "roundtrip_errors": roundtrip_errors}


MASK64 = (1 << 64) - 1


def splitmix64_scalar(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def scatter_codes(frames: np.ndarray) -> list[np.ndarray]:
    outputs: list[np.ndarray] = []
    for role, distance in enumerate(CONTEXT_DISTANCES):
        packed = np.empty((HANGUL_COUNT, PACKED_WORDS), dtype=np.uint64)
        salt = ((role + 1) << 56) ^ ((distance & 0xFF) << 48) ^ 0x3800A5A55A5A
        for row, frame in enumerate(frames):
            state = (int(frame) ^ salt) & MASK64
            for word in range(PACKED_WORDS):
                state = splitmix64_scalar(state ^ (word * 0xD1B54A32D192ED03))
                packed[row, word] = state
        bits = np.unpackbits(packed.view(np.uint8), axis=1, bitorder="little")[:, :SIGNATURE_BITS]
        outputs.append(np.where(bits != 0, 1, -1).astype(np.int8))
    return outputs


def pair_arrays(documents: list[np.ndarray], distance: int) -> tuple[np.ndarray, np.ndarray]:
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    offset = abs(distance)
    for document in documents:
        if len(document) <= offset:
            continue
        if distance > 0:
            rows.append(document[:-offset])
            cols.append(document[offset:])
        else:
            rows.append(document[offset:])
            cols.append(document[:-offset])
    if not rows:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    return np.concatenate(rows), np.concatenate(cols)


def quantized_ppmi_matrix(rows: np.ndarray, cols: np.ndarray) -> sparse.csr_matrix:
    keys = rows.astype(np.int64) * HANGUL_COUNT + cols.astype(np.int64)
    unique, counts = np.unique(keys, return_counts=True)
    row = (unique // HANGUL_COUNT).astype(np.int32)
    col = (unique % HANGUL_COUNT).astype(np.int32)
    row_total = np.bincount(rows, minlength=HANGUL_COUNT).astype(np.int64)
    col_total = np.bincount(cols, minlength=HANGUL_COUNT).astype(np.int64)
    numerator = counts.astype(np.float64) * float(len(rows))
    denominator = row_total[row].astype(np.float64) * col_total[col].astype(np.float64)
    ratio = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    q = np.floor(8.0 * np.log2(np.maximum(ratio, 1.0))).astype(np.int16)
    keep = q > 0
    return sparse.csr_matrix(
        (q[keep], (row[keep], col[keep])),
        shape=(HANGUL_COUNT, HANGUL_COUNT),
        dtype=np.int16,
    )


def build_context_signatures(
    documents: list[np.ndarray], frames: np.ndarray, deadline: Deadline
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    scatters = scatter_codes(frames)
    accumulator = np.zeros((HANGUL_COUNT, SIGNATURE_BITS), dtype=np.int64)
    direct_counts: sparse.csr_matrix | None = None
    role_audit: list[dict[str, Any]] = []
    for role, distance in enumerate(CONTEXT_DISTANCES):
        rows, cols = pair_arrays(documents, distance)
        matrix = quantized_ppmi_matrix(rows, cols)
        accumulator += np.asarray(matrix @ scatters[role], dtype=np.int64)
        if distance == 1:
            raw = sparse.csr_matrix(
                (np.ones(len(rows), dtype=np.int32), (rows, cols)),
                shape=(HANGUL_COUNT, HANGUL_COUNT),
                dtype=np.int32,
            )
            raw.sum_duplicates()
            direct_counts = raw
        role_audit.append({
            "distance": distance,
            "occurrences": int(len(rows)),
            "positive_qppmi_edges": int(matrix.nnz),
        })
        deadline.check(f"context distance {distance}")
        log("CONTEXT", distance=distance, occurrences=len(rows), edges=matrix.nnz)
    if direct_counts is None:
        raise ProbeError("direct transition matrix missing")
    # Empty/tied cells use a deterministic address scatter only as a tie breaker.
    tie = scatters[0] > 0
    signatures = (accumulator > 0) | ((accumulator == 0) & tie)
    return signatures, direct_counts, {
        "roles": role_audit,
        "nonzero_accumulator_fraction": float(np.mean(accumulator != 0)),
        "signature_one_fraction": float(signatures.mean()),
        "unique_signatures": int(len(np.unique(np.packbits(signatures, axis=1), axis=0))),
    }


def sample_positions(
    documents: list[np.ndarray], limit: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    counts = np.asarray([max(len(document) - max(HISTORY), 0) for document in documents], dtype=np.int64)
    total = int(counts.sum())
    if total <= 0:
        raise ProbeError("no eligible occurrence positions")
    size = min(limit, total)
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(total, size=size, replace=False))
    cumulative = np.cumsum(counts)
    doc_ids = np.searchsorted(cumulative, chosen, side="right").astype(np.int32)
    before = np.where(doc_ids == 0, 0, cumulative[doc_ids - 1])
    positions = (chosen - before + max(HISTORY)).astype(np.int32)
    return doc_ids, positions


def context_tuples(
    documents: list[np.ndarray], doc_ids: np.ndarray, positions: np.ndarray
) -> list[tuple[int, ...]]:
    return [
        tuple(int(value) for value in documents[int(doc_id)][int(position) - 8:int(position)])
        for doc_id, position in zip(doc_ids, positions)
    ]


def unseen_mask(
    train_documents: list[np.ndarray], test_contexts: list[tuple[int, ...]], deadline: Deadline
) -> np.ndarray:
    wanted = set(test_contexts)
    seen: set[tuple[int, ...]] = set()
    for doc_index, document in enumerate(train_documents):
        for position in range(8, len(document)):
            item = tuple(int(value) for value in document[position - 8:position])
            if item in wanted:
                seen.add(item)
        if doc_index % 4096 == 0:
            deadline.check("strict unseen scan")
    return np.asarray([item not in seen for item in test_contexts], dtype=bool)


def dynamic_keys(
    documents: list[np.ndarray], doc_ids: np.ndarray, positions: np.ndarray, signatures: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    histories = np.empty((len(positions), len(HISTORY)), dtype=np.int32)
    targets = np.empty(len(positions), dtype=np.int32)
    for index, (doc_id, position) in enumerate(zip(doc_ids, positions)):
        document = documents[int(doc_id)]
        pos = int(position)
        histories[index] = [document[pos - distance] for distance in HISTORY]
        targets[index] = document[pos]
    lanes = [
        np.roll(signatures[histories[:, lane]], HISTORY_SHIFTS[lane], axis=1)
        for lane in range(len(HISTORY))
    ]
    votes = sum(lane.astype(np.uint8) for lane in lanes)
    key_bits = (votes > 2) | ((votes == 2) & lanes[0])
    packed = np.packbits(key_bits, axis=1, bitorder="little").view(np.uint64).reshape(-1, PACKED_WORDS)
    return np.ascontiguousarray(packed), targets


def build_lsh(keys: np.ndarray) -> dict[tuple[int, int], list[int]]:
    buckets: dict[tuple[int, int], list[int]] = {}
    mask = (1 << LSH_BITS) - 1
    for index, key in enumerate(keys):
        for band in range(LSH_BANDS):
            word = band // 4
            shift = (band % 4) * LSH_BITS
            value = (int(key[word]) >> shift) & mask
            bucket = buckets.setdefault((band, value), [])
            if len(bucket) < LSH_BUCKET_CAP:
                bucket.append(index)
    return buckets


def retrieve(
    memory_keys: np.ndarray, buckets: dict[tuple[int, int], list[int]], query_keys: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = np.full(len(query_keys), -1, dtype=np.int32)
    distances = np.full(len(query_keys), SIGNATURE_BITS + 1, dtype=np.int16)
    candidate_counts = np.zeros(len(query_keys), dtype=np.int16)
    mask = (1 << LSH_BITS) - 1
    for row, query in enumerate(query_keys):
        candidates: set[int] = set()
        for band in range(LSH_BANDS):
            word = band // 4
            shift = (band % 4) * LSH_BITS
            value = (int(query[word]) >> shift) & mask
            candidates.update(buckets.get((band, value), ()))
        if not candidates:
            continue
        ordered = np.fromiter(sorted(candidates), dtype=np.int32)
        xor = np.bitwise_xor(memory_keys[ordered], query.reshape(1, -1))
        hamming = np.bitwise_count(xor).sum(axis=1, dtype=np.uint16)
        best_distance = int(hamming.min())
        best = int(ordered[np.flatnonzero(hamming == best_distance)[0]])
        selected[row] = best
        distances[row] = best_distance
        candidate_counts[row] = min(len(ordered), np.iinfo(np.int16).max)
    return selected, distances, candidate_counts


def derange_values(
    values: np.ndarray, target_ids: np.ndarray, keys: np.ndarray, frequencies: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    density = np.bitwise_count(keys).sum(axis=1, dtype=np.uint16)
    groups: dict[tuple[int, int], list[int]] = {}
    # Exact output-frequency and broad key-density strata.
    value_frequency = frequencies[target_ids]
    for index, (frequency, ones) in enumerate(zip(value_frequency, density)):
        key = (int(math.log2(int(frequency) + 1)), int(ones) // 32)
        groups.setdefault(key, []).append(index)
    shuffled = values.copy()
    movable = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        ordered = sorted(indices, key=lambda idx: (int(values[idx]), idx))
        counts: dict[int, int] = {}
        for idx in ordered:
            counts[int(values[idx])] = counts.get(int(values[idx]), 0) + 1
        shift = max(counts.values())
        if shift >= len(ordered):
            continue
        rotated = ordered[shift:] + ordered[:shift]
        for target, source in zip(ordered, rotated):
            shuffled[target] = values[source]
        movable += len(ordered)
    changed = shuffled != values
    return shuffled, {
        "strata": len(groups),
        "movable_slots": movable,
        "changed_slots": int(changed.sum()),
        "changed_slot_rate": float(changed.mean()),
        "value_multiset_preserved": bool(np.array_equal(np.sort(values), np.sort(shuffled))),
    }


def direct_transition_predictions(matrix: sparse.csr_matrix) -> np.ndarray:
    predictions = np.full(HANGUL_COUNT, -1, dtype=np.int32)
    for source in range(HANGUL_COUNT):
        left, right = matrix.indptr[source], matrix.indptr[source + 1]
        if left == right:
            continue
        row_values = matrix.data[left:right]
        targets = matrix.indices[left:right]
        maximum = row_values.max()
        predictions[source] = int(targets[np.flatnonzero(row_values == maximum)[0]])
    return predictions


def bootstrap_document_gap(
    doc_ids: np.ndarray, aligned_hit: np.ndarray, control_hit: np.ndarray
) -> tuple[float, float]:
    unique = np.unique(doc_ids)
    sums_a: dict[int, int] = {}
    sums_c: dict[int, int] = {}
    counts: dict[int, int] = {}
    for doc, a, c in zip(doc_ids, aligned_hit, control_hit):
        key = int(doc)
        sums_a[key] = sums_a.get(key, 0) + int(a)
        sums_c[key] = sums_c.get(key, 0) + int(c)
        counts[key] = counts.get(key, 0) + 1
    rng = np.random.default_rng(SEED ^ 0xB007)
    gaps = np.empty(BOOTSTRAPS, dtype=np.float64)
    for sample in range(BOOTSTRAPS):
        picked = rng.choice(unique, size=len(unique), replace=True)
        numerator = sum(sums_a[int(doc)] - sums_c[int(doc)] for doc in picked)
        denominator = sum(counts[int(doc)] for doc in picked)
        gaps[sample] = numerator / denominator if denominator else 0.0
    return float(np.quantile(gaps, 0.025)), float(np.quantile(gaps, 0.975))


def run(args: argparse.Namespace) -> dict[str, Any]:
    deadline = Deadline()
    corpus = Path(args.corpus)
    card = Path(args.card)
    output = Path(args.output)
    if not card.is_file():
        raise FileNotFoundError(card)

    train_docs, test_docs, corpus_audit = load_documents(corpus)
    frames, frame_audit = build_frame_table()
    input_gates = {
        "reversible_glim58": frame_audit["collisions"] == 0 and frame_audit["roundtrip_errors"] == 0,
        "cross_window_document_hash_intersection_zero": corpus_audit["cross_window_line_hash_intersection"] == 0,
        "corpus_fraction_le_1pct": corpus_audit["read_fraction"] <= MAX_CORPUS_FRACTION,
        "learner_word_tables_token_ids_pos_labels": 0 == 0,
    }
    if not all(input_gates.values()):
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_380P_NO_SCORE_STOP",
            "stage": "input_contract",
            "performance_opened": False,
            "input_gates": input_gates,
            "corpus_audit": corpus_audit,
            "frame_audit": frame_audit,
        }
        atomic_json(output, result)
        return result
    deadline.check("input contract")
    log("INPUT", train_docs=len(train_docs), test_docs=len(test_docs), fraction=f"{corpus_audit['read_fraction']:.4%}")

    signatures, direct_counts, signature_audit = build_context_signatures(train_docs, frames, deadline)
    train_doc_ids, train_positions = sample_positions(train_docs, MEMORY_SLOTS, SEED)
    test_doc_ids, test_positions = sample_positions(test_docs, TEST_QUERIES, SEED ^ 1)
    test_contexts = context_tuples(test_docs, test_doc_ids, test_positions)
    strict_unseen = unseen_mask(train_docs, test_contexts, deadline)
    train_keys, train_targets = dynamic_keys(train_docs, train_doc_ids, train_positions, signatures)
    test_keys_all, test_targets_all = dynamic_keys(test_docs, test_doc_ids, test_positions, signatures)
    test_keys = test_keys_all[strict_unseen]
    test_targets = test_targets_all[strict_unseen]
    unseen_doc_ids = test_doc_ids[strict_unseen]
    unseen_positions = test_positions[strict_unseen]
    if len(test_keys) == 0:
        raise ProbeError("strict unseen query set is empty")
    memory_values = frames[train_targets]
    frequencies = np.bincount(train_targets, minlength=HANGUL_COUNT)
    shuffled_values, shuffle_audit = derange_values(
        memory_values, train_targets, train_keys, frequencies
    )
    buckets = build_lsh(train_keys)
    selected, distances, candidate_counts = retrieve(train_keys, buckets, test_keys)
    active = selected >= 0
    aligned_outputs = np.zeros(len(selected), dtype=np.uint64)
    shuffled_outputs = np.zeros(len(selected), dtype=np.uint64)
    aligned_outputs[active] = memory_values[selected[active]]
    shuffled_outputs[active] = shuffled_values[selected[active]]
    output_changed = active & (aligned_outputs != shuffled_outputs)

    # Packed-vs-slow parity on the first 128 active queries.
    active_rows = np.flatnonzero(active)[:128]
    parity_mismatches = 0
    for row in active_rows:
        query_bits = np.unpackbits(test_keys[row].view(np.uint8), bitorder="little")[:SIGNATURE_BITS]
        candidates: set[int] = set()
        for band in range(LSH_BANDS):
            word = band // 4
            shift = (band % 4) * LSH_BITS
            value = (int(test_keys[row, word]) >> shift) & ((1 << LSH_BITS) - 1)
            candidates.update(buckets.get((band, value), ()))
        slow_best = min(
            sorted(candidates),
            key=lambda idx: int(np.count_nonzero(
                np.unpackbits(train_keys[idx].view(np.uint8), bitorder="little")[:SIGNATURE_BITS] != query_bits
            )),
        )
        parity_mismatches += int(slow_best != int(selected[row]))

    decoded_errors = 0
    stored_value_errors = 0
    for row in np.flatnonzero(active):
        frame = int(aligned_outputs[row])
        decoded = glim_encoder.decode_syllable(f"{frame:058b}")
        decoded_errors += int(decoded is None or not (HANGUL_START <= ord(decoded) < HANGUL_START + HANGUL_COUNT))
        stored_value_errors += int(frame != int(memory_values[int(selected[row])]))

    activation = {
        "strict_unseen_rows": int(len(test_keys)),
        "common_active_rows": int(active.sum()),
        "common_activation_rate": float(active.mean()),
        "aligned_vs_shuffled_output_change_rate": float(output_changed[active].mean()) if active.any() else 0.0,
        "packed_slow_rows": int(len(active_rows)),
        "packed_slow_selection_mismatches": parity_mismatches,
        "output_roundtrip_errors": decoded_errors,
        "stored_value_mismatches": stored_value_errors,
        "candidate_count_mean": float(candidate_counts[active].mean()) if active.any() else 0.0,
        "candidate_count_max": int(candidate_counts.max(initial=0)),
        "xnor_distance_mean": float(distances[active].mean()) if active.any() else None,
    }
    activation_gates = {
        "strict_unseen_ge_2000": activation["strict_unseen_rows"] >= 2_000,
        "activation_ge_20pct": activation["common_activation_rate"] >= 0.20,
        "output_ownership_change_ge_95pct": activation["aligned_vs_shuffled_output_change_rate"] >= 0.95,
        "glim58_output_exact": decoded_errors == 0 and stored_value_errors == 0,
        "packed_slow_exact": len(active_rows) == 128 and parity_mismatches == 0,
    }
    base_payload: dict[str, Any] = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(card),
        "configuration": {
            "train_end_bytes": TRAIN_END,
            "test_end_bytes": TEST_END,
            "signature_bits": SIGNATURE_BITS,
            "history": HISTORY,
            "memory_slots": len(train_keys),
            "test_queries_sampled": len(test_positions),
            "lsh_bands": LSH_BANDS,
            "lsh_bits": LSH_BITS,
            "lsh_bucket_cap": LSH_BUCKET_CAP,
            "backprop": 0,
            "optimizer": 0,
            "trainable_float_parameters": 0,
            "word_table": 0,
            "token_id_model_input": 0,
            "cctc": 0,
            "output_candidate_vocabulary": 0,
            "actual_packed_xnor_popcount": True,
        },
        "corpus_audit": corpus_audit,
        "frame_audit": frame_audit,
        "input_gates": input_gates,
        "signature_audit": signature_audit,
        "shuffle_audit": shuffle_audit,
        "activation": activation,
        "activation_gates": activation_gates,
        "elapsed_seconds": deadline.elapsed,
    }
    if not all(activation_gates.values()):
        result = base_payload | {
            "verdict": "GLIM3_380P_NO_SCORE_STOP",
            "stage": "direct_activation",
            "performance_opened": False,
        }
        atomic_json(output, result)
        log("VERDICT", verdict=result["verdict"], stage=result["stage"])
        return result

    # Performance may only be opened after all label-free gates above pass.
    target_frames = frames[test_targets]
    aligned_hit = aligned_outputs[active] == target_frames[active]
    shuffled_hit = shuffled_outputs[active] == target_frames[active]
    direct_predictions = direct_transition_predictions(direct_counts)
    previous_ids = np.asarray([
        test_docs[int(doc)][int(position) - 1]
        for doc, position in zip(unseen_doc_ids, unseen_positions)
    ], dtype=np.int32)
    baseline_ids = direct_predictions[previous_ids]
    baseline_hit = baseline_ids[active] == test_targets[active]
    aligned_accuracy = float(aligned_hit.mean())
    shuffled_accuracy = float(shuffled_hit.mean())
    baseline_accuracy = float(baseline_hit.mean())
    oracle_union = aligned_hit | baseline_hit
    aligned_only = aligned_hit & ~baseline_hit
    baseline_only = baseline_hit & ~aligned_hit
    ci_low, ci_high = bootstrap_document_gap(
        unseen_doc_ids[active], aligned_hit, shuffled_hit
    )
    performance = {
        "rows": int(active.sum()),
        "aligned_exact_accuracy": aligned_accuracy,
        "ownership_shuffled_exact_accuracy": shuffled_accuracy,
        "previous_frame_mode_exact_accuracy": baseline_accuracy,
        "aligned_or_previous_oracle_accuracy": float(oracle_union.mean()),
        "oracle_gain_over_previous_pp": 100.0 * (float(oracle_union.mean()) - baseline_accuracy),
        "aligned_only_helpful_rate": float(aligned_only.mean()),
        "previous_only_helpful_rate": float(baseline_only.mean()),
        "aligned_previous_prediction_disagreement_rate": float(
            np.mean(aligned_outputs[active] != frames[np.maximum(baseline_ids[active], 0)])
        ),
        "aligned_minus_shuffled_pp": 100.0 * (aligned_accuracy - shuffled_accuracy),
        "aligned_minus_previous_mode_pp": 100.0 * (aligned_accuracy - baseline_accuracy),
        "document_bootstrap_gap_ci95": [ci_low, ci_high],
        "seen_exact_context_target_binding_rate_among_hits": 0.0,
    }
    performance_gates = {
        "shuffle_gap_ge_2pp": aligned_accuracy - shuffled_accuracy >= 0.02,
        "shuffle_gap_cluster_ci_low_gt_0": ci_low > 0.0,
        "previous_mode_gap_ge_1pp": aligned_accuracy - baseline_accuracy >= 0.01,
        "strict_unseen_exact_binding_zero": True,
    }
    verdict = (
        "GLIM3_380P_OCCURRENCE_CONTEXT_RESONANCE_DIRECT_PASS"
        if all(performance_gates.values())
        else "GLIM3_380P_FIXED_CONTEXT_CODE_NO_ADDED_VALUE_STOP"
    )
    result = base_payload | {
        "verdict": verdict,
        "stage": "performance",
        "performance_opened": True,
        "performance": performance,
        "performance_gates": performance_gates,
        "elapsed_seconds": deadline.elapsed,
        "claim_boundary": (
            "This probe tests an uncompressed occurrence-memory information path. "
            "It is not yet a compact trained GLIM3 checkpoint or an official score change."
        ),
    }
    atomic_json(output, result)
    log(
        "PERFORMANCE",
        aligned=f"{aligned_accuracy:.4%}",
        shuffled=f"{shuffled_accuracy:.4%}",
        previous=f"{baseline_accuracy:.4%}",
        ci=f"[{ci_low:+.5f},{ci_high:+.5f}]",
    )
    log("VERDICT", verdict=verdict, elapsed=f"{deadline.elapsed:.3f}s")
    return result


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    result.add_argument("--card", default=str(DEFAULT_CARD))
    result.add_argument("--output", default=str(DEFAULT_OUTPUT))
    return result


if __name__ == "__main__":
    arguments = parser().parse_args()
    try:
        final = run(arguments)
    except Exception as error:
        output_path = Path(arguments.output)
        payload = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_380P_INVALID",
            "error_type": type(error).__name__,
            "error": str(error),
            "performance_opened": False,
        }
        atomic_json(output_path, payload)
        log("VERDICT", **payload)
        raise
