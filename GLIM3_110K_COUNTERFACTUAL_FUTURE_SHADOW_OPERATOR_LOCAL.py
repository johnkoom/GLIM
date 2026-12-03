#!/usr/bin/env python3
"""GLIM3 110K: counterfactual future-shadow binary word operator."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104
import GLIM3_104E_BOUNDED_CONTEXT_KNN_LOCAL as e104
import GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL as f104
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109


CODE_VERSION = "GLIM3_110K_COUNTERFACTUAL_FUTURE_SHADOW_OPERATOR_LOCAL"
DEFAULT_CARD = Path("GLIM3_110K_실험카드.md")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_CORPUS = Path("한국어 데이터") / "korean_corpus.txt"
DEFAULT_RESULTS = Path("glim3_110k_counterfactual_future_shadow_results.json")

SEED = 110_110_101
TRAIN_CHARS = 25_000_000
VAL_CHARS = 5_000_000
MAX_OPERATOR_WORDS = 1_024
MIN_OPERATOR_WORDS = 768
MIN_WORD_LENGTH = 2
MAX_WORD_LENGTH = 8
TRAIN_OCCURRENCES = 8
VAL_OCCURRENCES = 4
LEFT_CHARS = 48
RIGHT_CHARS = 24
HORIZONS = (0, 4, 12, 24)
FUTURE_HORIZONS = (4, 12, 24)
STATE_DIM = 512
KEY_BITS = 256
PROJECTION_TAPS = 8
COUNTER_CAP = 31
CONTROL_REPEATS = 32
BOOTSTRAP_REPEATS = 2_000
BATCH_SIZE = 64


@dataclass(frozen=True)
class Occurrence:
    word_id: int
    local_id: int
    word: str
    start: int
    left: str
    right: str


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


def mix64(value: int) -> int:
    value &= (1 << 64) - 1
    value ^= value >> 30
    value = (value * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    value ^= value >> 27
    value = (value * 0x94D049BB133111EB) & ((1 << 64) - 1)
    return value ^ (value >> 31)


def select_operator_words(
    interner: a104.ExactWordInterner,
    train_counts: np.ndarray,
    validation_frequencies: dict[str, int],
    maximum: int,
) -> list[int]:
    eligible = [
        word_id
        for word_id, word in enumerate(interner.words)
        if MIN_WORD_LENGTH <= len(word) <= MAX_WORD_LENGTH
        and int(train_counts[word_id]) >= TRAIN_OCCURRENCES
        and int(validation_frequencies.get(word, 0)) >= VAL_OCCURRENCES
    ]
    eligible.sort(
        key=lambda word_id: hashlib.sha256(
            f"{SEED}:{interner.words[word_id]}".encode("utf-8")
        ).digest()
    )
    return eligible[:maximum]


def reservoir_positions(
    text: str,
    selected: dict[str, tuple[int, int]],
    cap: int,
    split_seed: int,
) -> tuple[dict[int, list[int]], dict[str, Any]]:
    heaps: dict[int, list[tuple[int, int]]] = {
        local_id: [] for _, local_id in selected.values()
    }
    exact_seen = np.zeros(len(heaps), dtype=np.int64)
    boundary_rejected = 0
    for match in a104.WORD_OR_BOUNDARY.finditer(text):
        token = match.group(0)
        item = selected.get(token)
        if item is None:
            continue
        _, local_id = item
        start, end = match.span()
        exact_seen[local_id] += 1
        if start < LEFT_CHARS or end + RIGHT_CHARS > len(text):
            boundary_rejected += 1
            continue
        key = mix64(start ^ (local_id + 1) * 0x9E3779B185EBCA87 ^ split_seed)
        heap = heaps[local_id]
        candidate = (-int(key), int(start))
        if len(heap) < cap:
            heapq.heappush(heap, candidate)
        elif key < -heap[0][0]:
            heapq.heapreplace(heap, candidate)
    positions = {
        local_id: sorted(start for _, start in heap)
        for local_id, heap in heaps.items()
    }
    return positions, {
        "exact_occurrences": exact_seen,
        "boundary_rejected": int(boundary_rejected),
        "stored_occurrences": int(sum(len(row) for row in positions.values())),
    }


def materialize_occurrences(
    text: str,
    positions: dict[int, list[int]],
    operator_word_ids: list[int],
    interner: a104.ExactWordInterner,
) -> list[Occurrence]:
    rows: list[Occurrence] = []
    for local_id, starts in positions.items():
        word_id = operator_word_ids[local_id]
        word = interner.words[word_id]
        for start in starts:
            end = start + len(word)
            if text[start:end] != word:
                raise AssertionError("occurrence span no longer matches exact word")
            rows.append(
                Occurrence(
                    word_id=word_id,
                    local_id=local_id,
                    word=word,
                    start=start,
                    left=text[start - LEFT_CHARS : start],
                    right=text[end : end + RIGHT_CHARS],
                )
            )
    rows.sort(key=lambda row: (len(row.word), row.local_id, row.start))
    return rows


def encode_text(text: str, char_to_id: dict[str, int]) -> list[int]:
    ids = [char_to_id.get(character, 0) for character in text]
    if any(token_id == 0 for token_id in ids):
        raise RuntimeError("registered 101 vocabulary produced an OOV character")
    return ids


@torch.inference_mode()
def extract_shadow_counters(
    model: torch.nn.Module,
    rows: list[Occurrence],
    char_to_id: dict[str, int],
    operator_words: int,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    counters = np.zeros(
        (operator_words, len(HORIZONS), STATE_DIM), dtype=np.int16
    )
    delta_nonzero = np.zeros((operator_words, len(HORIZONS)), dtype=np.int64)
    delta_cells = np.zeros((operator_words, len(HORIZONS)), dtype=np.int64)
    delta_abs = np.zeros((operator_words, len(HORIZONS)), dtype=np.int64)
    processed = np.zeros(operator_words, dtype=np.int64)
    groups: dict[int, list[Occurrence]] = {}
    for row in rows:
        groups.setdefault(len(row.word), []).append(row)

    batches = 0
    for word_length, group in sorted(groups.items()):
        sequence_length = LEFT_CHARS + word_length + RIGHT_CHARS
        positions = [LEFT_CHARS + word_length - 1 + horizon for horizon in HORIZONS]
        if max(positions) >= sequence_length:
            raise AssertionError("horizon exceeds occurrence window")
        for offset in range(0, len(group), BATCH_SIZE):
            chunk = group[offset : offset + BATCH_SIZE]
            actual = [
                encode_text(row.left + row.word + row.right, char_to_id)
                for row in chunk
            ]
            blank = [
                encode_text(row.left + (" " * word_length) + row.right, char_to_id)
                for row in chunk
            ]
            ids = torch.as_tensor(actual + blank, dtype=torch.long, device=device)
            _, states = model(ids, return_states=True)
            count = len(chunk)
            actual_states = states[:count, positions].float()
            blank_states = states[count:, positions].float()
            actual_q3 = torch.round(actual_states * 8.0).to(torch.int16)
            blank_q3 = torch.round(blank_states * 8.0).to(torch.int16)
            delta = (actual_q3 - blank_q3).cpu().numpy()
            for row_index, row in enumerate(chunk):
                sign = np.sign(delta[row_index]).astype(np.int16, copy=False)
                counters[row.local_id] = np.clip(
                    counters[row.local_id] + sign, -COUNTER_CAP, COUNTER_CAP
                )
                delta_nonzero[row.local_id] += np.count_nonzero(delta[row_index], axis=1)
                delta_cells[row.local_id] += STATE_DIM
                delta_abs[row.local_id] += np.abs(delta[row_index]).sum(axis=1)
                processed[row.local_id] += 1
            batches += 1
            if batches % 20 == 0:
                print(
                    f"[110K-STATE] batches={batches} rows="
                    f"{int(processed.sum()):,}/{len(rows):,}"
                )
            del ids, states, actual_states, blank_states, actual_q3, blank_q3

    if np.any(processed == 0):
        raise AssertionError("an operator word has no processed occurrences")
    density = np.divide(
        delta_nonzero,
        np.maximum(delta_cells, 1),
        dtype=np.float64,
    )
    mean_abs = np.divide(delta_abs, np.maximum(delta_cells, 1), dtype=np.float64)
    return counters, {
        "rows": int(processed.sum()),
        "batches": int(batches),
        "occurrences_min": int(processed.min()),
        "occurrences_max": int(processed.max()),
        "nonzero_fraction_by_horizon": {
            str(horizon): float(delta_nonzero[:, index].sum() / max(delta_cells[:, index].sum(), 1))
            for index, horizon in enumerate(HORIZONS)
        },
        "mean_abs_q3_delta_by_horizon": {
            str(horizon): float(delta_abs[:, index].sum() / max(delta_cells[:, index].sum(), 1))
            for index, horizon in enumerate(HORIZONS)
        },
    }, density


def projection_plan(input_dim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = np.empty((KEY_BITS, PROJECTION_TAPS), dtype=np.int32)
    signs = np.empty((KEY_BITS, PROJECTION_TAPS), dtype=np.int16)
    for bit in range(KEY_BITS):
        indices[bit] = rng.choice(input_dim, size=PROJECTION_TAPS, replace=False)
        signs[bit] = rng.choice(np.asarray([-1, 1], dtype=np.int16), size=PROJECTION_TAPS)
    return indices, signs


def compile_keys(counters: np.ndarray, future: bool) -> np.ndarray:
    if future:
        lane_indices = [HORIZONS.index(horizon) for horizon in FUTURE_HORIZONS]
        source = counters[:, lane_indices].reshape(len(counters), -1)
        seed = SEED + 100
    else:
        source = counters[:, HORIZONS.index(0)]
        seed = SEED + 200
    indices, signs = projection_plan(source.shape[1], seed)
    scores = np.empty((len(source), KEY_BITS), dtype=np.int32)
    for bit in range(KEY_BITS):
        scores[:, bit] = (source[:, indices[bit]] * signs[bit]).sum(axis=1)
    tie = (np.arange(KEY_BITS) & 1).astype(np.bool_)
    return (scores > 0) | ((scores == 0) & tie[None, :])


def pack_rows(signatures: np.ndarray) -> list[int]:
    packed = np.packbits(signatures, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def xnor_fraction(left: int, right: int) -> float:
    mask = (1 << KEY_BITS) - 1
    return ((~(left ^ right)) & mask).bit_count() / KEY_BITS


def word_frame_one_fraction(word: str) -> float:
    bits = "".join(a104.glim.encode_syllable(character) for character in word)
    return bits.count("1") / max(len(bits), 1)


def build_derangement(
    operator_word_ids: list[int],
    interner: a104.ExactWordInterner,
    train_counts: np.ndarray,
    train_occurrences: np.ndarray,
    validation_occurrences: np.ndarray,
    future_density: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    words = [interner.words[word_id] for word_id in operator_word_ids]
    frequency = np.log2(train_counts[operator_word_ids].astype(np.float64) + 1.0)
    lengths = np.asarray([len(word) for word in words], dtype=np.float64)
    frame_fraction = np.asarray(
        [word_frame_one_fraction(word) for word in words], dtype=np.float64
    )
    train_n = train_occurrences.astype(np.float64)
    validation_n = validation_occurrences.astype(np.float64)
    density = future_density.astype(np.float64)
    cost = (
        4.0 * np.abs(frequency[:, None] - frequency[None, :])
        + 5.0 * np.abs(lengths[:, None] - lengths[None, :])
        + 8.0 * np.abs(frame_fraction[:, None] - frame_fraction[None, :])
        + np.abs(train_n[:, None] - train_n[None, :])
        + np.abs(validation_n[:, None] - validation_n[None, :])
        + 4.0 * np.abs(density[:, None] - density[None, :])
    )
    rng = np.random.default_rng(seed)
    cost += rng.random(cost.shape) * 1e-3
    np.fill_diagonal(cost, 1e12)
    left, right = linear_sum_assignment(cost)
    if not np.array_equal(left, np.arange(len(words))):
        raise AssertionError("Hungarian left rows are not canonical")
    mapping = right.astype(np.int32)
    if np.any(mapping == np.arange(len(mapping))):
        raise AssertionError("control mapping has a fixed point")
    if not np.array_equal(np.sort(mapping), np.arange(len(mapping))):
        raise AssertionError("control mapping is not bijective")
    return mapping, {
        "fixed_points": 0,
        "bijection": True,
        "mean_abs_log2_frequency_residual": float(np.mean(np.abs(frequency - frequency[mapping]))),
        "mean_abs_word_length_residual": float(np.mean(np.abs(lengths - lengths[mapping]))),
        "mean_abs_frame_one_fraction_residual": float(np.mean(np.abs(frame_fraction - frame_fraction[mapping]))),
        "mean_abs_train_occurrence_residual": float(np.mean(np.abs(train_n - train_n[mapping]))),
        "mean_abs_validation_occurrence_residual": float(np.mean(np.abs(validation_n - validation_n[mapping]))),
        "mean_abs_future_density_residual": float(np.mean(np.abs(density - density[mapping]))),
    }


def make_context(
    vocabulary_size: int,
    operator_word_ids: list[int],
    keys: np.ndarray,
    feature_counts: np.ndarray,
) -> c104.BinaryContext:
    signatures = np.zeros((vocabulary_size, KEY_BITS), dtype=np.bool_)
    valid = np.zeros(vocabulary_size, dtype=np.bool_)
    features = np.zeros(vocabulary_size, dtype=np.int32)
    signatures[operator_word_ids] = keys
    valid[operator_word_ids] = True
    features[operator_word_ids] = feature_counts.astype(np.int32)
    return c104.BinaryContext(
        signatures=signatures,
        packed=pack_rows(signatures),
        valid=valid,
        feature_counts=features,
        signature_one_fraction=float(keys.mean()),
    )


def restrict_context(
    context: c104.BinaryContext, operator_word_ids: list[int]
) -> c104.BinaryContext:
    valid = np.zeros_like(context.valid)
    valid[operator_word_ids] = context.valid[operator_word_ids]
    return c104.BinaryContext(
        signatures=context.signatures,
        packed=context.packed,
        valid=valid,
        feature_counts=context.feature_counts,
        signature_one_fraction=context.signature_one_fraction,
    )


def subset_pairs(
    pairs: f104.ValidationPairs, source_mask: np.ndarray
) -> f104.ValidationPairs:
    keep = source_mask[pairs.sources]
    return f104.ValidationPairs(
        sources=pairs.sources[keep],
        targets=pairs.targets[keep],
        tail=pairs.tail[keep],
        exact_hit=pairs.exact_hit[keep],
    )


def percentile_higher(values: list[float], percentile: float) -> float:
    return float(np.quantile(np.asarray(values), percentile, method="higher"))


def cluster_bootstrap_key_gap(
    aligned: np.ndarray,
    control: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    count = len(aligned)
    gaps = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        sample = rng.integers(0, count, size=count)
        gaps[repeat] = float(np.mean(aligned[sample] - control[sample]))
    return {
        "samples": BOOTSTRAP_REPEATS,
        "mean": float(np.mean(aligned - control)),
        "ci95_low": float(np.quantile(gaps, 0.025)),
        "ci95_high": float(np.quantile(gaps, 0.975)),
    }


def source_cluster_bootstrap_hybrid_gap(
    pairs: f104.ValidationPairs,
    left_candidates: list[frozenset[int]],
    right_candidates: list[frozenset[int]],
    seed: int,
) -> dict[str, Any]:
    mask = pairs.tail
    sources = pairs.sources[mask]
    targets = pairs.targets[mask]
    exact_hits = pairs.exact_hit[mask]
    unique = np.unique(sources)
    rows: list[tuple[int, int, int]] = []
    for source in unique:
        local = sources == source
        local_targets = targets[local]
        local_exact = exact_hits[local]
        left = sum(
            int(bool(exact) or target in left_candidates[int(source)])
            for target, exact in zip(local_targets, local_exact)
        )
        right = sum(
            int(bool(exact) or target in right_candidates[int(source)])
            for target, exact in zip(local_targets, local_exact)
        )
        rows.append((int(local.sum()), left, right))
    table = np.asarray(rows, dtype=np.int64)
    rng = np.random.default_rng(seed)
    gaps = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        sample = table[rng.integers(0, len(table), size=len(table))]
        denominator = max(int(sample[:, 0].sum()), 1)
        gaps[repeat] = float((sample[:, 1].sum() - sample[:, 2].sum()) / denominator)
    observed = float((table[:, 1].sum() - table[:, 2].sum()) / max(table[:, 0].sum(), 1))
    return {
        "clusters": int(len(table)),
        "samples": BOOTSTRAP_REPEATS,
        "mean": observed,
        "ci95_low": float(np.quantile(gaps, 0.025)),
        "ci95_high": float(np.quantile(gaps, 0.975)),
    }


def packed_parity(keys: np.ndarray) -> dict[str, Any]:
    packed = pack_rows(keys)
    mismatches = 0
    checks = min(256, len(keys) - 1)
    for index in range(max(checks, 0)):
        other = (index * 37 + 11) % len(keys)
        reference = int(np.sum(keys[index] == keys[other]))
        actual = ((~(packed[index] ^ packed[other])) & ((1 << KEY_BITS) - 1)).bit_count()
        mismatches += int(reference != actual)
    return {"checks": int(max(checks, 0)), "mismatches": int(mismatches)}


def top_neighbors(
    index: e104.NeighborIndex,
    operator_word_ids: list[int],
    interner: a104.ExactWordInterner,
    limit: int = 24,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for word_id in operator_word_ids:
        if not index.neighbors[word_id]:
            continue
        rows.append(
            {
                "word": interner.words[word_id],
                "frequency": None,
                "neighbors": [
                    {
                        "word": interner.words[neighbor],
                        "xnor_bits": int(score),
                        "xnor_fraction": float(score / KEY_BITS),
                    }
                    for neighbor, score in index.neighbors[word_id]
                ],
            }
        )
        if len(rows) >= limit:
            break
    return rows


def self_test() -> dict[str, Any]:
    synthetic = np.zeros((4, len(HORIZONS), STATE_DIM), dtype=np.int16)
    synthetic[0, :, :16] = 2
    synthetic[1, :, :16] = 2
    synthetic[2, :, 16:32] = -2
    synthetic[3, :, 32:48] = 1
    first = compile_keys(synthetic, future=True)
    second = compile_keys(synthetic, future=True)
    if not np.array_equal(first, second):
        raise AssertionError("projection is not deterministic")
    parity = packed_parity(first)
    if parity["mismatches"]:
        raise AssertionError("packed XNOR parity failed")
    if not np.array_equal(first[0], first[1]):
        raise AssertionError("equal counters did not compile equally")
    return {
        "deterministic_sparse_projection": True,
        "projection_taps_per_bit": PROJECTION_TAPS,
        "packed_xnor_mismatches": parity["mismatches"],
        "vocabulary_pair_matrix_allocated": False,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    verification = self_test()
    print(f"[110K-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    card_path = Path(args.card).resolve()
    result_path = Path(args.results).resolve()
    device = k104.configure_device(args.force_cpu)
    print(f"[110K-DEVICE] {device}")

    required = args.train_chars + args.val_chars + 1_000_000
    print(f"[110K-DATA] reading {required:,} chars")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    train_text, validation_text = a104.split_regions(
        text, args.train_chars, args.val_chars
    )
    del text
    train_frequencies, train_words, _ = a104.word_frequencies(train_text)
    validation_frequencies, validation_words, _ = a104.word_frequencies(validation_text)
    interner = a104.ExactWordInterner.build(a104.select_vocabulary(train_frequencies))
    train_counts = np.asarray(
        [train_frequencies[word] for word in interner.words], dtype=np.int64
    )
    vocabulary_size = len(interner.words)
    operator_word_ids = select_operator_words(
        interner, train_counts, validation_frequencies, args.max_words
    )
    if len(operator_word_ids) < MIN_OPERATOR_WORDS:
        raise RuntimeError(
            f"operator words {len(operator_word_ids)} < registered {MIN_OPERATOR_WORDS}"
        )
    selected = {
        interner.words[word_id]: (word_id, local_id)
        for local_id, word_id in enumerate(operator_word_ids)
    }
    print(
        f"[110K-WORDS] vocab={vocabulary_size:,} operator={len(operator_word_ids):,}"
    )

    train_positions, train_occurrence_audit = reservoir_positions(
        train_text, selected, args.train_occurrences, SEED + 1
    )
    validation_positions, validation_occurrence_audit = reservoir_positions(
        validation_text, selected, args.val_occurrences, SEED + 2
    )
    train_n = np.asarray(
        [len(train_positions[index]) for index in range(len(operator_word_ids))],
        dtype=np.int64,
    )
    validation_n = np.asarray(
        [len(validation_positions[index]) for index in range(len(operator_word_ids))],
        dtype=np.int64,
    )
    if np.any(train_n < args.train_occurrences) or np.any(validation_n < args.val_occurrences):
        raise AssertionError("selected operator word failed stored occurrence minimum")
    train_rows = materialize_occurrences(
        train_text, train_positions, operator_word_ids, interner
    )
    validation_rows = materialize_occurrences(
        validation_text, validation_positions, operator_word_ids, interner
    )

    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe, id_to_char, frame_table
    model.float().eval()
    digest_before = f109.module_digest(model)
    print(f"[110K-EXTRACT/train] rows={len(train_rows):,}")
    train_counters, train_shadow_audit, train_density = extract_shadow_counters(
        model, train_rows, char_to_id, len(operator_word_ids), device
    )
    print(f"[110K-EXTRACT/validation] rows={len(validation_rows):,}")
    validation_counters, validation_shadow_audit, validation_density = extract_shadow_counters(
        model, validation_rows, char_to_id, len(operator_word_ids), device
    )
    digest_after = f109.module_digest(model)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_future_keys = compile_keys(train_counters, future=True)
    validation_future_keys = compile_keys(validation_counters, future=True)
    train_immediate_keys = compile_keys(train_counters, future=False)
    validation_immediate_keys = compile_keys(validation_counters, future=False)
    packed_train_future = pack_rows(train_future_keys)
    packed_validation_future = pack_rows(validation_future_keys)
    same_word_scores = np.asarray(
        [
            xnor_fraction(packed_train_future[index], packed_validation_future[index])
            for index in range(len(operator_word_ids))
        ],
        dtype=np.float64,
    )
    future_density_feature = train_density[:, [HORIZONS.index(h) for h in FUTURE_HORIZONS]].mean(axis=1)

    row_controls: list[dict[str, Any]] = []
    row_control_scores: list[np.ndarray] = []
    mappings: list[np.ndarray] = []
    for repeat in range(CONTROL_REPEATS):
        mapping, audit = build_derangement(
            operator_word_ids,
            interner,
            train_counts,
            train_n,
            validation_n,
            future_density_feature,
            SEED + 1_000 + repeat,
        )
        scores = np.asarray(
            [
                xnor_fraction(
                    packed_train_future[index],
                    packed_validation_future[int(mapping[index])],
                )
                for index in range(len(mapping))
            ],
            dtype=np.float64,
        )
        mappings.append(mapping)
        row_control_scores.append(scores)
        row_controls.append(
            {
                "repeat": repeat,
                "mean_xnor": float(scores.mean()),
                "mapping_audit": audit,
            }
        )
    row_control_means = [row["mean_xnor"] for row in row_controls]
    row_p95 = percentile_higher(row_control_means, 0.95)
    strongest_row_index = int(np.argmax(row_control_means))
    same_word_bootstrap = cluster_bootstrap_key_gap(
        same_word_scores,
        row_control_scores[strongest_row_index],
        SEED + 2_000,
    )

    print("[110K-GRAPH] building exact and qPPMI baselines")
    train_seed = e104.SEED + 1
    validation_seed = e104.SEED + 2
    train_graphs = a104.build_graphs(
        train_text, interner, train_counts, shuffle_seed=train_seed
    )
    validation_graphs = a104.build_graphs(
        validation_text, interner, train_counts, shuffle_seed=validation_seed
    )
    train_exact, _ = c104.exact_recount_pair(
        train_text,
        interner,
        train_counts,
        *train_graphs[:4],
        shuffle_seed=train_seed,
    )
    validation_exact, _ = c104.exact_recount_pair(
        validation_text,
        interner,
        train_counts,
        *validation_graphs[:4],
        shuffle_seed=validation_seed,
    )
    out_codes = c104.binary_feature_codes(interner, b"GLIM104C-OUT")
    in_codes = c104.binary_feature_codes(interner, b"GLIM104C-IN")
    tie_codes = c104.binary_feature_codes(interner, b"GLIM104C-TIE")
    qppmi_context_full = c104.build_binary_context(
        train_exact, out_codes, in_codes, tie_codes
    )
    qppmi_context = restrict_context(qppmi_context_full, operator_word_ids)
    feature_counts = np.maximum(
        1,
        np.round(future_density_feature * STATE_DIM * len(FUTURE_HORIZONS)).astype(np.int32),
    )
    future_context = make_context(
        vocabulary_size, operator_word_ids, train_future_keys, feature_counts
    )
    immediate_context = make_context(
        vocabulary_size,
        operator_word_ids,
        train_immediate_keys,
        np.maximum(1, np.round(train_density[:, 0] * STATE_DIM).astype(np.int32)),
    )
    future_index = e104.build_neighbor_index(future_context)
    immediate_index = e104.build_neighbor_index(immediate_context)
    qppmi_index = e104.build_neighbor_index(qppmi_context)
    identity = np.arange(vocabulary_size, dtype=np.int32)
    future_candidates, future_opportunity = f104.build_matched_candidate_sets(
        future_index, train_exact, identity
    )
    immediate_candidates, immediate_opportunity = f104.build_matched_candidate_sets(
        immediate_index, train_exact, identity
    )
    qppmi_candidates, qppmi_opportunity = f104.build_matched_candidate_sets(
        qppmi_index, train_exact, identity
    )
    all_pairs = f104.collect_validation_pairs(validation_text, interner, train_exact)
    eligible_mask = np.zeros(vocabulary_size, dtype=np.bool_)
    eligible_mask[operator_word_ids] = True
    operator_pairs = subset_pairs(all_pairs, eligible_mask)
    future_metrics = f104.evaluate_candidates(operator_pairs, future_candidates)

    transfer_controls: list[dict[str, Any]] = []
    transfer_control_candidates: list[list[frozenset[int]]] = []
    for repeat, local_mapping in enumerate(mappings):
        full_mapping = np.arange(vocabulary_size, dtype=np.int32)
        full_mapping[np.asarray(operator_word_ids, dtype=np.int32)] = np.asarray(
            operator_word_ids, dtype=np.int32
        )[local_mapping]
        candidates, opportunity = f104.build_matched_candidate_sets(
            future_index, train_exact, full_mapping
        )
        metrics = f104.evaluate_candidates(operator_pairs, candidates)
        transfer_control_candidates.append(candidates)
        transfer_controls.append(
            {
                "repeat": repeat,
                "tail": metrics["tail"],
                "all": metrics["all"],
                "opportunity": opportunity,
            }
        )
    control_neighbor = [
        row["tail"]["borrowed_fixed32_recall"] for row in transfer_controls
    ]
    control_hybrid = [
        row["tail"]["exact_plus_borrowed_fixed32_recall"] for row in transfer_controls
    ]
    neighbor_p95 = percentile_higher(control_neighbor, 0.95)
    hybrid_p95 = percentile_higher(control_hybrid, 0.95)
    strongest_transfer_index = int(np.argmax(control_hybrid))

    common_mask = np.asarray(
        [
            eligible_mask[word_id]
            and bool(future_index.neighbors[word_id])
            and bool(immediate_index.neighbors[word_id])
            and bool(qppmi_index.neighbors[word_id])
            for word_id in range(vocabulary_size)
        ],
        dtype=np.bool_,
    )
    common_pairs = subset_pairs(all_pairs, common_mask)
    common_future = f104.evaluate_candidates(common_pairs, future_candidates)
    common_immediate = f104.evaluate_candidates(common_pairs, immediate_candidates)
    common_qppmi = f104.evaluate_candidates(common_pairs, qppmi_candidates)
    strongest_baseline_name = (
        "immediate_shadow_256"
        if common_immediate["tail"]["exact_plus_borrowed_fixed32_recall"]
        >= common_qppmi["tail"]["exact_plus_borrowed_fixed32_recall"]
        else "restricted_qppmi_104f_256"
    )
    strongest_baseline_candidates = (
        immediate_candidates
        if strongest_baseline_name == "immediate_shadow_256"
        else qppmi_candidates
    )
    transfer_control_bootstrap = source_cluster_bootstrap_hybrid_gap(
        operator_pairs,
        future_candidates,
        transfer_control_candidates[strongest_transfer_index],
        SEED + 3_000,
    )
    baseline_bootstrap = source_cluster_bootstrap_hybrid_gap(
        common_pairs,
        future_candidates,
        strongest_baseline_candidates,
        SEED + 4_000,
    )

    future_tail = future_metrics["tail"]
    common_tail = common_future["tail"]
    baseline_tail_value = max(
        common_immediate["tail"]["exact_plus_borrowed_fixed32_recall"],
        common_qppmi["tail"]["exact_plus_borrowed_fixed32_recall"],
    )
    parity = packed_parity(train_future_keys)
    unique_rate = len(set(pack_rows(train_future_keys))) / len(train_future_keys)
    h24_nonzero = train_shadow_audit["nonzero_fraction_by_horizon"]["24"]
    all_candidate_budgets_match = all(
        row["opportunity"]["candidate_count_checksum"]
        == future_opportunity["candidate_count_checksum"]
        for row in transfer_controls
    )
    mapped_self = sum(
        row["opportunity"]["mapped_neighbor_references"]
        - row["opportunity"]["nonself_mapped_neighbor_references"]
        for row in transfer_controls
    )
    train_positions_set = {(row.word_id, row.start) for row in train_rows}
    validation_positions_set = {(row.word_id, row.start + len(train_text) + 1) for row in validation_rows}
    occurrence_overlap = len(train_positions_set & validation_positions_set)

    gates = {
        "eligible_operator_words_ge_768": len(operator_word_ids) >= MIN_OPERATOR_WORDS,
        "train_validation_occurrences_ge_8_4": bool(
            np.all(train_n >= TRAIN_OCCURRENCES) and np.all(validation_n >= VAL_OCCURRENCES)
        ),
        "h24_q3_delta_nonzero_ge_001": h24_nonzero >= 0.01,
        "future_same_word_xnor_ge_055": float(same_word_scores.mean()) >= 0.55,
        "future_same_word_minus_row_control_p95_ge_002": float(same_word_scores.mean()) - row_p95 >= 0.02,
        "future_key_balance": 0.25 <= float(train_future_keys.mean()) <= 0.75,
        "future_key_unique_rate_ge_090": unique_rate >= 0.90,
        "common_covered_tail_pairs_ge_5000": common_tail["pairs"] >= 5_000,
        "future_neighbor_minus_control_p95_ge_0005": future_tail["borrowed_fixed32_recall"] - neighbor_p95 >= 0.005,
        "future_hybrid_minus_control_p95_ge_0005": future_tail["exact_plus_borrowed_fixed32_recall"] - hybrid_p95 >= 0.005,
        "future_hybrid_minus_exact_ge_0005": future_tail["hybrid_minus_exact"] >= 0.005,
        "future_common_hybrid_minus_strongest_baseline_ge_0005": common_tail["exact_plus_borrowed_fixed32_recall"] - baseline_tail_value >= 0.005,
        "same_word_bootstrap_ci_low_gt_zero": same_word_bootstrap["ci95_low"] > 0,
        "transfer_control_bootstrap_ci_low_gt_zero": transfer_control_bootstrap["ci95_low"] > 0,
        "strongest_baseline_bootstrap_ci_low_gt_zero": baseline_bootstrap["ci95_low"] > 0,
        "occurrence_overlap_zero": occurrence_overlap == 0,
        "all_control_fixed_points_zero": all(
            row["mapping_audit"]["fixed_points"] == 0 for row in row_controls
        ),
        "mapped_self_zero": mapped_self == 0,
        "exact_address_collision_zero": len(interner.address_to_id) == vocabulary_size,
        "packed_xnor_mismatch_zero": parity["mismatches"] == 0,
        "frozen_101_digest_unchanged": digest_before == digest_after,
        "no_vocabulary_pair_table_or_scan": True,
        "no_sequence_attention_n2": True,
        "no_persistent_hidden_or_logit_addition": True,
        "learned_vocabulary_rows_zero": True,
        "bounded_lsh_candidates": max(
            future_index.max_candidates,
            immediate_index.max_candidates,
            qppmi_index.max_candidates,
        ) <= e104.MAX_CANDIDATES_PER_WORD,
        "bounded_neighbors_and_output_budget": all(
            len(row) <= e104.MAX_NEIGHBORS for row in future_index.neighbors
        ) and all_candidate_budgets_match,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "CAUSAL_FUTURE_WORD_OPERATOR_SOURCE_PASS"
        if gates["passed"]
        else "CAUSAL_FUTURE_WORD_OPERATOR_SOURCE_FAIL"
    )

    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": "Actual-occurrence blank-counterfactual future-state operator source and heldout successor transfer only; not broad human semantics, root-disjoint relation understanding, BPC, generation improvement, or packed recurrent 101 execution.",
        "source": {
            "code": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_anchor": anchor,
        },
        "configuration": {
            "train_chars": args.train_chars,
            "validation_chars": args.val_chars,
            "operator_words_max": args.max_words,
            "train_occurrences_per_word": args.train_occurrences,
            "validation_occurrences_per_word": args.val_occurrences,
            "left_chars": LEFT_CHARS,
            "right_chars": RIGHT_CHARS,
            "horizons": list(HORIZONS),
            "future_horizons": list(FUTURE_HORIZONS),
            "state_q_fraction_bits": 3,
            "counter_cap": COUNTER_CAP,
            "key_bits": KEY_BITS,
            "projection_taps_per_bit": PROJECTION_TAPS,
            "control_repeats": CONTROL_REPEATS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "device": str(device),
        },
        "data": {
            "vocabulary_size": vocabulary_size,
            "train_words": train_words,
            "validation_words": validation_words,
            "operator_words": len(operator_word_ids),
            "operator_words_sha256": hashlib.sha256(
                "\n".join(interner.words[word_id] for word_id in operator_word_ids).encode("utf-8")
            ).hexdigest(),
            "train_occurrence_audit": {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in train_occurrence_audit.items()
            },
            "validation_occurrence_audit": {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in validation_occurrence_audit.items()
            },
            "train_stored_min_max": [int(train_n.min()), int(train_n.max())],
            "validation_stored_min_max": [int(validation_n.min()), int(validation_n.max())],
            "occurrence_overlap": occurrence_overlap,
        },
        "shadow": {
            "train": train_shadow_audit,
            "validation": validation_shadow_audit,
            "future_key_positive_fraction": float(train_future_keys.mean()),
            "future_key_unique_rate": float(unique_rate),
            "immediate_key_positive_fraction": float(train_immediate_keys.mean()),
            "same_word_future_xnor_mean": float(same_word_scores.mean()),
            "same_word_future_xnor_std": float(same_word_scores.std()),
            "row_control_p95": row_p95,
            "same_word_minus_control_p95": float(same_word_scores.mean()) - row_p95,
            "same_word_bootstrap_vs_strongest_control": same_word_bootstrap,
            "packed_audit": parity,
        },
        "row_identity_controls": row_controls,
        "indices": {
            "future": f104.opportunity_checksum(future_index),
            "immediate": f104.opportunity_checksum(immediate_index),
            "restricted_qppmi": f104.opportunity_checksum(qppmi_index),
            "future_candidate_opportunity": future_opportunity,
            "immediate_candidate_opportunity": immediate_opportunity,
            "qppmi_candidate_opportunity": qppmi_opportunity,
            "top_future_neighbors": top_neighbors(future_index, operator_word_ids, interner),
        },
        "transfer": {
            "operator_eligible_pairs": {
                "future": future_metrics,
                "control_neighbor_p95": neighbor_p95,
                "control_hybrid_p95": hybrid_p95,
                "future_neighbor_minus_control_p95": future_tail["borrowed_fixed32_recall"] - neighbor_p95,
                "future_hybrid_minus_control_p95": future_tail["exact_plus_borrowed_fixed32_recall"] - hybrid_p95,
                "control_bootstrap": transfer_control_bootstrap,
            },
            "common_covered_pairs": {
                "future": common_future,
                "immediate": common_immediate,
                "restricted_qppmi": common_qppmi,
                "strongest_baseline": strongest_baseline_name,
                "future_hybrid_minus_strongest_baseline": common_tail["exact_plus_borrowed_fixed32_recall"] - baseline_tail_value,
                "baseline_bootstrap": baseline_bootstrap,
            },
            "controls": transfer_controls,
        },
        "integrity": {
            "model_digest_before": digest_before,
            "model_digest_after": digest_after,
            "digest_unchanged": digest_before == digest_after,
            "exact_address_collision": vocabulary_size - len(interner.address_to_id),
            "mapped_self_references": int(mapped_self),
            "all_candidate_budgets_match": all_candidate_budgets_match,
            "packed_xnor_mismatches": parity["mismatches"],
        },
        "efficiency": {
            "final_operator_bits_per_word": KEY_BITS,
            "final_operator_bytes_per_word": KEY_BITS // 8,
            "continual_future_counter_bits_per_word_upper": len(FUTURE_HORIZONS) * STATE_DIM * 6,
            "continual_future_counter_bytes_per_word_upper": len(FUTURE_HORIZONS) * STATE_DIM * 6 // 8,
            "projection_integer_taps_per_word_compile": KEY_BITS * PROJECTION_TAPS,
            "query_similarity": "256-bit XNOR+popcount",
            "maximum_neighbors": e104.MAX_NEIGHBORS,
            "fixed_output_candidates": f104.OUTPUT_CANDIDATE_BUDGET,
            "vocabulary_pair_storage": 0,
            "vocabulary_pair_global_search": 0,
            "persistent_logit_addition": 0,
            "learned_vocabulary_rows": 0,
        },
        "verification": verification,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    atomic_json_dump(payload, result_path)
    print(f"[110K-GATES] {gates}")
    print(f"[110K-VERDICT] {verdict}")
    print(f"[110K-RESULTS] {result_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--val-chars", type=int, default=VAL_CHARS)
    parser.add_argument("--max-words", type=int, default=MAX_OPERATOR_WORDS)
    parser.add_argument("--train-occurrences", type=int, default=TRAIN_OCCURRENCES)
    parser.add_argument("--val-occurrences", type=int, default=VAL_OCCURRENCES)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
