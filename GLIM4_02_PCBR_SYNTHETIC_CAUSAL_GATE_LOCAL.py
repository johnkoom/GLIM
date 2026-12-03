#!/usr/bin/env python3
"""One sealed synthetic causal gate for the PCBR binding algebra.

The controller is learned only by minimizing final target GLIM-bit error.  It
never receives address, role, block-position, or source labels.  Runtime state
is a four-cell live register, not a corpus table.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import GLIM_GACTM_STATIC_COMPILER_AUDIT as grammar
from glim_encoder import compose_syllable


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "GLIM4_02_POST_GRBE_BINDING_GATE_CORRECTION_AND_PCBR_ALGEBRA_2026-08-27.md"
DEFAULT_OUTPUT = ROOT / "GLIM4_02_PCBR_SYNTHETIC_CAUSAL_GATE_RESULT_2026-08-27.json"
SCHEMA = "GLIM4_02_PCBR_SYNTHETIC_CAUSAL_GATE_V1"
SEED = 4_020_827
LEGAL_HANGUL = 11_172
LEGAL_SPECIALS = 13
LEGAL_WORDS = LEGAL_HANGUL + LEGAL_SPECIALS
CHOICE_STATES = 59
FRAME_BITS = 58
REGISTER_CELLS = 4
TRAIN_SAMPLES = 768
TEST_SAMPLES = 768
MARKERS_PER_SPLIT = 8
ENERGY_SCALE = 2.0

CHO_SLICE = slice(0, 21)
JUNG_SLICE = slice(21, 35)
JONG_SLICE = slice(35, 58)
CHO_PAYLOAD_FEATURES = tuple(range(5, 21))
JUNG_PAYLOAD_FEATURES = tuple(range(25, 35))
CANDIDATE_FEATURES = CHO_PAYLOAD_FEATURES + JUNG_PAYLOAD_FEATURES
CHOS = ("ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ", "ㅂ", "ㅅ", "ㅈ")
JUNGS = ("ㅏ", "ㅓ", "ㅗ", "ㅜ", "ㅡ", "ㅣ", "ㅐ", "ㅔ")


@dataclass(frozen=True)
class Program:
    words: tuple[str, ...]
    signatures: tuple[tuple[bool, int, int], ...]
    root_state: int
    counts: np.ndarray
    choice_states: tuple[int, ...]
    base_bias: np.ndarray
    path_q: np.ndarray
    path_b: np.ndarray
    path_len: np.ndarray


def compile_program() -> Program:
    words = tuple(grammar.legal_words())
    trie = grammar.build_trie(list(words))
    signatures_list, trie_to_state = grammar.minimize_right_language(trie)
    signatures = tuple(signatures_list)
    root_state = int(trie_to_state[0])
    counts = grammar.suffix_counts(list(signatures))
    choice_states = tuple(
        state
        for state, (_, child_zero, child_one) in enumerate(signatures)
        if child_zero >= 0 and child_one >= 0
    )
    choice_index = {state: index for index, state in enumerate(choice_states)}
    base_bias = np.empty(len(choice_states), dtype=np.float64)
    for index, state in enumerate(choice_states):
        _, child_zero, child_one = signatures[state]
        base_bias[index] = math.log(float(counts[child_one]) / float(counts[child_zero]))
    paths: list[list[tuple[int, int]]] = []
    for word in words:
        state = root_state
        events: list[tuple[int, int]] = []
        for raw_bit in word:
            bit = int(raw_bit)
            terminal, child_zero, child_one = signatures[state]
            if terminal:
                raise RuntimeError("terminal state before codeword end")
            if child_zero >= 0 and child_one >= 0:
                events.append((choice_index[state], bit))
            target = child_one if bit else child_zero
            if target < 0:
                raise RuntimeError("illegal program transition")
            state = target
        if not signatures[state][0]:
            raise RuntimeError("codeword did not terminate")
        paths.append(events)
    maximum = max(map(len, paths))
    path_q = np.zeros((len(words), maximum), dtype=np.uint8)
    path_b = np.zeros((len(words), maximum), dtype=np.uint8)
    path_len = np.empty(len(words), dtype=np.uint8)
    for word_index, events in enumerate(paths):
        path_len[word_index] = len(events)
        for position, (state, bit) in enumerate(events):
            path_q[word_index, position] = state
            path_b[word_index, position] = bit
    return Program(
        words, signatures, root_state, counts, choice_states,
        base_bias, path_q, path_b, path_len,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def word_id(character: str) -> int:
    if len(character) != 1 or not 0xAC00 <= ord(character) <= 0xD7A3:
        raise ValueError(character)
    return ord(character) - 0xAC00


def parse_frame(word: str) -> np.ndarray:
    if not word or word[0] != "1":
        raise ValueError("not a Hangul GLIM codeword")
    cursor = 1
    cho_length = int(word[cursor:cursor + 5], 2)
    cursor += 5
    cho = word[cursor:cursor + cho_length]
    cursor += cho_length
    jung_length = int(word[cursor:cursor + 4], 2)
    cursor += 4
    jung = word[cursor:cursor + jung_length]
    cursor += jung_length
    jong_length = int(word[cursor:cursor + 5], 2)
    cursor += 5
    jong = word[cursor:cursor + jong_length]
    cursor += jong_length
    if cursor != len(word) or cho_length > 16 or jung_length > 10 or jong_length > 18:
        raise ValueError("malformed GLIM codeword")
    packed = (
        f"{cho_length:05b}" + cho.ljust(16, "0")
        + f"{jung_length:04b}" + jung.ljust(10, "0")
        + f"{jong_length:05b}" + jong.ljust(18, "0")
    )
    if len(packed) != FRAME_BITS:
        raise AssertionError(len(packed))
    return np.fromiter((int(bit) for bit in packed), dtype=np.uint8, count=FRAME_BITS)


def compile_frames(program: Program) -> np.ndarray:
    frames = np.stack([parse_frame(program.words[index]) for index in range(LEGAL_HANGUL)])
    if frames.shape != (LEGAL_HANGUL, FRAME_BITS):
        raise AssertionError(frames.shape)
    if len(np.unique(np.packbits(frames, axis=1), axis=0)) != LEGAL_HANGUL:
        raise AssertionError("fixed GLIM frames are not injective")
    return frames


def target_grid() -> tuple[np.ndarray, dict[int, tuple[int, int]]]:
    ids = np.empty((len(CHOS), len(JUNGS)), dtype=np.int32)
    inverse: dict[int, tuple[int, int]] = {}
    for cho_index, cho in enumerate(CHOS):
        for jung_index, jung in enumerate(JUNGS):
            identifier = word_id(compose_syllable(cho, jung, ""))
            ids[cho_index, jung_index] = identifier
            inverse[identifier] = (cho_index, jung_index)
    return ids, inverse


@dataclass(frozen=True)
class MarkerPool:
    hidden_features: tuple[int, int]
    path_length: int
    train: np.ndarray
    test: np.ndarray
    counts: tuple[int, int, int, int]


def discover_marker_pool(
    program: Program, frames: np.ndarray, excluded: set[int],
) -> MarkerPool:
    empty_jong = np.count_nonzero(frames[:, JONG_SLICE], axis=1) == 0
    best: tuple[int, int, int, int, tuple[int, int, int, int]] | None = None
    best_groups: list[np.ndarray] | None = None
    for path_length in sorted(set(int(value) for value in program.path_len[:LEGAL_HANGUL])):
        eligible = np.flatnonzero(
            (program.path_len[:LEGAL_HANGUL] == path_length) & empty_jong
        ).astype(np.int32)
        if len(eligible) < 4 * 2 * MARKERS_PER_SPLIT:
            continue
        eligible = np.asarray([value for value in eligible if int(value) not in excluded], dtype=np.int32)
        for left in CHO_PAYLOAD_FEATURES:
            for right in JUNG_PAYLOAD_FEATURES:
                address = (frames[eligible, left] << 1) | frames[eligible, right]
                groups = [eligible[address == category] for category in range(REGISTER_CELLS)]
                counts = tuple(int(len(group)) for group in groups)
                minimum = min(counts)
                if minimum < 2 * MARKERS_PER_SPLIT:
                    continue
                balance = -sum(abs(count - int(np.mean(counts))) for count in counts)
                key = (minimum, balance, -path_length, -(left * FRAME_BITS + right), counts)
                if best is None or key[:4] > best[:4]:
                    best = key
                    best_groups = groups
    if best is None or best_groups is None:
        raise RuntimeError("no balanced same-length structural marker pool")
    hidden_code = -best[3]
    left, right = divmod(hidden_code, FRAME_BITS)
    rng = np.random.default_rng(SEED)
    train = np.empty((REGISTER_CELLS, MARKERS_PER_SPLIT), dtype=np.int32)
    test = np.empty_like(train)
    for category, group in enumerate(best_groups):
        shuffled = group[rng.permutation(len(group))]
        train[category] = shuffled[:MARKERS_PER_SPLIT]
        test[category] = shuffled[MARKERS_PER_SPLIT:2 * MARKERS_PER_SPLIT]
    addresses = (frames[:, left] << 1) | frames[:, right]
    for category in range(REGISTER_CELLS):
        if not np.all(addresses[train[category]] == category):
            raise AssertionError("train marker category mismatch")
        if not np.all(addresses[test[category]] == category):
            raise AssertionError("test marker category mismatch")
    return MarkerPool(
        hidden_features=(left, right),
        path_length=-best[2],
        train=train,
        test=test,
        counts=best[4],
    )


@dataclass(frozen=True)
class Samples:
    sources: np.ndarray
    source_cho: np.ndarray
    source_jung: np.ndarray
    markers: np.ndarray
    block_categories: np.ndarray
    query_markers: np.ndarray
    query_categories: np.ndarray
    targets: np.ndarray
    target_indices: np.ndarray


def is_heldout(cho_index: int, jung_index: int) -> bool:
    return ((cho_index + 2 * jung_index) % 4) == 0


def make_samples(
    count: int,
    heldout: bool,
    marker_variants: np.ndarray,
    grid: np.ndarray,
    seed: int,
) -> Samples:
    rng = np.random.default_rng(seed)
    sources = np.empty((count, REGISTER_CELLS), dtype=np.int32)
    source_cho = np.empty_like(sources)
    source_jung = np.empty_like(sources)
    markers = np.empty_like(sources)
    categories = np.empty_like(sources)
    query_markers = np.empty((count, 2), dtype=np.int32)
    query_categories = np.empty((count, 2), dtype=np.int32)
    targets = np.empty(count, dtype=np.int32)
    target_indices = np.empty(count, dtype=np.int32)
    allowed_source_pairs = [
        (cho, jung)
        for cho in range(len(CHOS))
        for jung in range(len(JUNGS))
        if not is_heldout(cho, jung)
    ]
    for row in range(count):
        while True:
            query = rng.choice(REGISTER_CELLS, size=2, replace=False).astype(np.int32)
            desired_cho = int(rng.integers(len(CHOS)))
            desired_jung = int(rng.integers(len(JUNGS)))
            if is_heldout(desired_cho, desired_jung) == heldout:
                break
        pair_by_category: list[tuple[int, int]] = []
        for category in range(REGISTER_CELLS):
            for _ in range(10_000):
                cho, jung = allowed_source_pairs[int(rng.integers(len(allowed_source_pairs)))]
                if category == int(query[0]):
                    cho = desired_cho
                    candidates = [value for value in range(len(JUNGS)) if not is_heldout(cho, value)]
                    jung = int(candidates[int(rng.integers(len(candidates)))])
                if category == int(query[1]):
                    jung = desired_jung
                    candidates = [value for value in range(len(CHOS)) if not is_heldout(value, jung)]
                    cho = int(candidates[int(rng.integers(len(candidates)))])
                pair = (cho, jung)
                if pair not in pair_by_category and pair != (desired_cho, desired_jung):
                    pair_by_category.append(pair)
                    break
            else:
                raise RuntimeError("could not draw source components")
        order = rng.permutation(REGISTER_CELLS).astype(np.int32)
        for position, category in enumerate(order):
            cho, jung = pair_by_category[int(category)]
            sources[row, position] = grid[cho, jung]
            source_cho[row, position] = cho
            source_jung[row, position] = jung
            markers[row, position] = marker_variants[
                int(category), int(rng.integers(MARKERS_PER_SPLIT))
            ]
            categories[row, position] = category
        query_categories[row] = query
        query_markers[row, 0] = marker_variants[
            int(query[0]), int(rng.integers(MARKERS_PER_SPLIT))
        ]
        query_markers[row, 1] = marker_variants[
            int(query[1]), int(rng.integers(MARKERS_PER_SPLIT))
        ]
        targets[row] = grid[desired_cho, desired_jung]
        target_indices[row] = desired_cho * len(JUNGS) + desired_jung
    return Samples(
        sources, source_cho, source_jung, markers, categories,
        query_markers, query_categories, targets, target_indices,
    )


def matched_derangement(program: Program, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    mapping = np.arange(LEGAL_WORDS, dtype=np.int32)
    rng = np.random.default_rng(seed)
    for length in sorted(set(int(value) for value in program.path_len[:LEGAL_HANGUL])):
        group = np.flatnonzero(program.path_len[:LEGAL_HANGUL] == length).astype(np.int32)
        if len(group) < 2:
            raise RuntimeError(f"cannot derange singleton choice length {length}")
        shuffled = group[rng.permutation(len(group))]
        mapping[shuffled] = np.roll(shuffled, 1)
    return mapping, {
        "bijection": bool(len(np.unique(mapping)) == LEGAL_WORDS),
        "choice_length_mismatches": int(np.count_nonzero(
            program.path_len != program.path_len[mapping]
        )),
        "hangul_fixed_points": int(np.count_nonzero(
            mapping[:LEGAL_HANGUL] == np.arange(LEGAL_HANGUL)
        )),
        "mapping_sha256": sha256_array(mapping),
    }


def full_random_mapping(seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    mapping = np.arange(LEGAL_WORDS, dtype=np.int32)
    rng = np.random.default_rng(seed)
    mapping[:LEGAL_HANGUL] = rng.permutation(LEGAL_HANGUL).astype(np.int32)
    return mapping, {
        "bijection": bool(len(np.unique(mapping)) == LEGAL_WORDS),
        "hangul_fixed_points": int(np.count_nonzero(mapping[:LEGAL_HANGUL] == np.arange(LEGAL_HANGUL))),
        "mapping_sha256": sha256_array(mapping),
    }


def mapped_frames(ids: np.ndarray, mapping: np.ndarray, frames: np.ndarray) -> np.ndarray:
    return frames[mapping[ids]]


def addresses(features: np.ndarray, pair: tuple[int, int]) -> np.ndarray:
    return ((features[..., pair[0]] << 1) | features[..., pair[1]]).astype(np.int64)


@dataclass(frozen=True)
class Simulation:
    predicted: np.ndarray
    valid: np.ndarray
    bank: np.ndarray
    block_addresses: np.ndarray
    query_addresses: np.ndarray


def simulate(
    sources: np.ndarray,
    markers: np.ndarray,
    query_markers: np.ndarray,
    mapping: np.ndarray,
    frames: np.ndarray,
    pair: tuple[int, int],
    marker_override: np.ndarray | None = None,
    query_override: np.ndarray | None = None,
) -> Simulation:
    source_frames = mapped_frames(sources, mapping, frames)
    marker_frames = mapped_frames(markers, mapping, frames) if marker_override is None else marker_override
    query_frames = mapped_frames(query_markers, mapping, frames) if query_override is None else query_override
    block_address = addresses(marker_frames, pair)
    query_address = addresses(query_frames, pair)
    rows = np.arange(len(sources))
    bank = np.zeros((len(sources), REGISTER_CELLS, FRAME_BITS), dtype=np.uint8)
    occupied = np.zeros((len(sources), REGISTER_CELLS), dtype=np.bool_)
    for position in range(sources.shape[1]):
        address = block_address[:, position]
        bank[rows, address] = source_frames[:, position]
        occupied[rows, address] = True
    first = bank[rows, query_address[:, 0]]
    second = bank[rows, query_address[:, 1]]
    valid = occupied[rows, query_address[:, 0]] & occupied[rows, query_address[:, 1]]
    predicted = np.zeros((len(sources), FRAME_BITS), dtype=np.uint8)
    predicted[:, CHO_SLICE] = first[:, CHO_SLICE]
    predicted[:, JUNG_SLICE] = second[:, JUNG_SLICE]
    return Simulation(predicted, valid, bank, block_address, query_address)


def training_error(
    samples: Samples,
    mapping: np.ndarray,
    frames: np.ndarray,
    pair: tuple[int, int],
) -> tuple[int, int]:
    simulation = simulate(
        samples.sources, samples.markers, samples.query_markers, mapping, frames, pair,
    )
    target = mapped_frames(samples.targets, mapping, frames)
    bit_errors = np.count_nonzero(simulation.predicted != target, axis=1).astype(np.int64)
    bit_errors[~simulation.valid] = FRAME_BITS
    return int(bit_errors.sum()), int(np.count_nonzero(~simulation.valid))


def learn_controller(
    samples: Samples, mapping: np.ndarray, frames: np.ndarray,
) -> tuple[tuple[int, int], dict[str, Any]]:
    started = time.perf_counter()
    rows: list[tuple[int, int, int, int]] = []
    for left, right in itertools.combinations(CANDIDATE_FEATURES, 2):
        errors, invalid = training_error(samples, mapping, frames, (left, right))
        rows.append((errors, invalid, left, right))
    rows.sort()
    best = rows[0]
    runner_up = rows[1]
    return (best[2], best[3]), {
        "candidate_pairs": len(rows),
        "selected_next_bit_errors": best[0],
        "selected_invalid_reads": best[1],
        "runner_up_next_bit_errors": runner_up[0],
        "runner_up_invalid_reads": runner_up[1],
        "selected_features": [best[2], best[3]],
        "elapsed_seconds": time.perf_counter() - started,
    }


def joint_metrics(
    simulation: Simulation,
    target_indices: np.ndarray,
    candidate_frames: np.ndarray,
) -> dict[str, Any]:
    distances = np.count_nonzero(
        simulation.predicted[:, None, :] != candidate_frames[None, :, :], axis=2,
    ).astype(np.float64)
    logits = -ENERGY_SCALE * distances
    logits[~simulation.valid] = 0.0
    maximum = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - maximum)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    rows = np.arange(len(target_indices))
    target_probability = probabilities[rows, target_indices]
    prediction = np.argmax(probabilities, axis=1)
    losses = -np.log2(np.maximum(target_probability, 1e-300))
    return {
        "target_bpc": float(losses.mean()),
        "full_syllable_exact_accuracy": float(np.mean(prediction == target_indices)),
        "valid_read_rate": float(simulation.valid.mean()),
        "joint_mass_error_max": float(np.max(np.abs(probabilities.sum(axis=1) - 1.0))),
        "finite": bool(np.isfinite(losses).all() and np.isfinite(probabilities).all()),
        "losses": losses,
        "prediction": prediction,
    }


def anonymous_sum_simulation(
    samples: Samples, mapping: np.ndarray, frames: np.ndarray,
) -> Simulation:
    source_frames = mapped_frames(samples.sources, mapping, frames)
    anonymous = np.bitwise_xor.reduce(source_frames, axis=1)
    predicted = np.zeros((len(samples.sources), FRAME_BITS), dtype=np.uint8)
    predicted[:, CHO_SLICE] = anonymous[:, CHO_SLICE]
    predicted[:, JUNG_SLICE] = anonymous[:, JUNG_SLICE]
    bank = np.repeat(anonymous[:, None, :], REGISTER_CELLS, axis=1)
    return Simulation(
        predicted,
        np.ones(len(samples.sources), dtype=np.bool_),
        bank,
        np.zeros_like(samples.markers, dtype=np.int64),
        np.zeros_like(samples.query_markers, dtype=np.int64),
    )


def source_positions(samples: Samples, categories: np.ndarray) -> np.ndarray:
    positions = np.empty(len(samples.sources), dtype=np.int64)
    for row in range(len(samples.sources)):
        found = np.flatnonzero(samples.block_categories[row] == categories[row])
        if len(found) != 1:
            raise AssertionError("category is not unique")
        positions[row] = int(found[0])
    return positions


def counterfactual_samples(samples: Samples, operation: str, grid: np.ndarray) -> Samples:
    sources = samples.sources.copy()
    source_cho = samples.source_cho.copy()
    source_jung = samples.source_jung.copy()
    markers = samples.markers.copy()
    query0 = source_positions(samples, samples.query_categories[:, 0])
    query1 = source_positions(samples, samples.query_categories[:, 1])
    rows = np.arange(len(sources))
    if operation == "PAIR_SWAP":
        sources[rows, query0], sources[rows, query1] = (
            sources[rows, query1].copy(), sources[rows, query0].copy(),
        )
        source_cho[rows, query0], source_cho[rows, query1] = (
            source_cho[rows, query1].copy(), source_cho[rows, query0].copy(),
        )
        source_jung[rows, query0], source_jung[rows, query1] = (
            source_jung[rows, query1].copy(), source_jung[rows, query0].copy(),
        )
    elif operation == "POSTFIX_SWAP":
        markers[rows, query0], markers[rows, query1] = (
            markers[rows, query1].copy(), markers[rows, query0].copy(),
        )
    else:
        raise ValueError(operation)
    desired_cho = source_cho[rows, query0]
    desired_jung = source_jung[rows, query1]
    if operation == "POSTFIX_SWAP":
        desired_cho = source_cho[rows, query1]
        desired_jung = source_jung[rows, query0]
    targets = grid[desired_cho, desired_jung]
    indices = desired_cho * len(JUNGS) + desired_jung
    return Samples(
        sources, source_cho, source_jung, markers, samples.block_categories.copy(),
        samples.query_markers.copy(), samples.query_categories.copy(), targets, indices,
    )


def decoy_injected(
    samples: Samples, marker_variants: np.ndarray, grid: np.ndarray, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    extra_sources = np.empty((len(samples.sources), 2), dtype=np.int32)
    extra_markers = np.empty_like(extra_sources)
    for row in range(len(samples.sources)):
        unused = [
            category for category in range(REGISTER_CELLS)
            if category not in set(int(value) for value in samples.query_categories[row])
        ]
        for column, category in enumerate(unused):
            while True:
                cho = int(rng.integers(len(CHOS)))
                jung = int(rng.integers(len(JUNGS)))
                if not is_heldout(cho, jung):
                    break
            extra_sources[row, column] = grid[cho, jung]
            extra_markers[row, column] = marker_variants[
                category, int(rng.integers(MARKERS_PER_SPLIT))
            ]
    return (
        np.concatenate((samples.sources, extra_sources), axis=1),
        np.concatenate((samples.markers, extra_markers), axis=1),
    )


def paired_margin(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    difference = left - right
    mean = float(difference.mean())
    standard_error = float(difference.std(ddof=1) / math.sqrt(len(difference)))
    return {
        "mean_bpc": mean,
        "ci95_low": mean - 1.96 * standard_error,
        "ci95_high": mean + 1.96 * standard_error,
    }


def audit_payload(
    program: Program,
    frames: np.ndarray,
    pool: MarkerPool,
    train: Samples,
    test: Samples,
    shuffle_audit: dict[str, Any],
    token_audit: dict[str, Any],
) -> dict[str, Any]:
    train_targets = set(int(value) for value in train.targets)
    test_targets = set(int(value) for value in test.targets)
    train_sources = set(int(value) for value in train.sources.ravel())
    return {
        "schema": SCHEMA,
        "mode": "AUDIT",
        "configuration": {
            "frame_bits": FRAME_BITS,
            "register_cells": REGISTER_CELLS,
            "train_samples": len(train.sources),
            "test_samples": len(test.sources),
            "candidate_features": len(CANDIDATE_FEATURES),
            "candidate_feature_pairs": math.comb(len(CANDIDATE_FEATURES), 2),
            "markers_per_category_per_split": MARKERS_PER_SPLIT,
        },
        "marker_pool": {
            "hidden_features": list(pool.hidden_features),
            "path_length": pool.path_length,
            "available_counts": list(pool.counts),
            "train_test_surface_overlap": int(len(set(pool.train.ravel()) & set(pool.test.ravel()))),
            "train_sha256": sha256_array(pool.train),
            "test_sha256": sha256_array(pool.test),
        },
        "split": {
            "target_overlap": len(train_targets & test_targets),
            "heldout_targets_in_train_sources": len(test_targets & train_sources),
            "all_cho_seen_in_train_targets": len(set(int(value) for value in train.target_indices // len(JUNGS))) == len(CHOS),
            "all_jung_seen_in_train_targets": len(set(int(value) for value in train.target_indices % len(JUNGS))) == len(JUNGS),
            "train_sha256": sha256_array(np.concatenate((train.sources, train.markers), axis=1)),
            "test_sha256": sha256_array(np.concatenate((test.sources, test.markers), axis=1)),
        },
        "invariants": {
            "legal_words": len(program.words),
            "choice_states": len(program.choice_states),
            "frame_shape": list(frames.shape),
            "frame_injective": len(np.unique(np.packbits(frames, axis=1), axis=0)) == LEGAL_HANGUL,
            "shuffle_bijection": shuffle_audit["bijection"],
            "shuffle_choice_lengths_exact": shuffle_audit["choice_length_mismatches"] == 0,
            "token_bijection": token_audit["bijection"],
            "external_pretrained_model_weight_embedding_teacher": False,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("AUDIT", "RUN"), required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    program = compile_program()
    frames = compile_frames(program)
    grid, _ = target_grid()
    pool = discover_marker_pool(program, frames, set(int(value) for value in grid.ravel()))
    train = make_samples(TRAIN_SAMPLES, False, pool.train, grid, SEED + 11)
    test = make_samples(TEST_SAMPLES, True, pool.test, grid, SEED + 29)
    true_mapping = np.arange(LEGAL_WORDS, dtype=np.int32)
    shuffle_mapping, shuffle_audit = matched_derangement(program, SEED + 101)
    token_mapping, token_audit = full_random_mapping(SEED + 211)
    audit = audit_payload(program, frames, pool, train, test, shuffle_audit, token_audit)
    exact_audit_gates = {
        "legal_words_11185": audit["invariants"]["legal_words"] == LEGAL_WORDS,
        "choice_states_59": audit["invariants"]["choice_states"] == CHOICE_STATES,
        "frame_injective": audit["invariants"]["frame_injective"],
        "marker_surface_overlap_zero": audit["marker_pool"]["train_test_surface_overlap"] == 0,
        "target_overlap_zero": audit["split"]["target_overlap"] == 0,
        "heldout_targets_absent_from_train_sources": audit["split"]["heldout_targets_in_train_sources"] == 0,
        "all_components_seen_in_train": audit["split"]["all_cho_seen_in_train_targets"] and audit["split"]["all_jung_seen_in_train_targets"],
        "shuffle_exact_length": audit["invariants"]["shuffle_choice_lengths_exact"],
        "control_bijections": audit["invariants"]["shuffle_bijection"] and audit["invariants"]["token_bijection"],
    }
    audit["exact_audit_gates"] = exact_audit_gates
    if not all(exact_audit_gates.values()):
        raise AssertionError(json.dumps(exact_audit_gates, ensure_ascii=False))
    if args.mode == "AUDIT":
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return
    if args.output.exists():
        raise FileExistsError(args.output)

    mappings = {
        "TRUE": true_mapping,
        "SHUFFLE": shuffle_mapping,
        "TOKEN": token_mapping,
    }
    arms: dict[str, Any] = {}
    metrics_internal: dict[str, dict[str, Any]] = {}
    target_candidates = grid.ravel()
    for name, mapping in mappings.items():
        pair, learning = learn_controller(train, mapping, frames)
        test_simulation = simulate(
            test.sources, test.markers, test.query_markers, mapping, frames, pair,
        )
        candidates = mapped_frames(target_candidates, mapping, frames)
        metrics = joint_metrics(test_simulation, test.target_indices, candidates)
        anonymous = joint_metrics(
            anonymous_sum_simulation(test, mapping, frames), test.target_indices, candidates,
        )
        arms[name] = {
            "selected_features": list(pair),
            "learning": learning,
            "target_bpc": metrics["target_bpc"],
            "full_syllable_exact_accuracy": metrics["full_syllable_exact_accuracy"],
            "valid_read_rate": metrics["valid_read_rate"],
            "joint_mass_error_max": metrics["joint_mass_error_max"],
            "anonymous_sum_bpc": anonymous["target_bpc"],
            "anonymous_sum_exact_accuracy": anonymous["full_syllable_exact_accuracy"],
            "pcbr_gain_over_anonymous_bpc": anonymous["target_bpc"] - metrics["target_bpc"],
            "finite": metrics["finite"] and anonymous["finite"],
        }
        metrics_internal[name] = metrics

    true_pair = tuple(int(value) for value in arms["TRUE"]["selected_features"])
    true_candidates = mapped_frames(target_candidates, true_mapping, frames)
    base_true = simulate(
        test.sources, test.markers, test.query_markers, true_mapping, frames, true_pair,
    )
    pair_swap_samples = counterfactual_samples(test, "PAIR_SWAP", grid)
    postfix_swap_samples = counterfactual_samples(test, "POSTFIX_SWAP", grid)
    pair_swap_simulation = simulate(
        pair_swap_samples.sources, pair_swap_samples.markers,
        pair_swap_samples.query_markers, true_mapping, frames, true_pair,
    )
    postfix_swap_simulation = simulate(
        postfix_swap_samples.sources, postfix_swap_samples.markers,
        postfix_swap_samples.query_markers, true_mapping, frames, true_pair,
    )
    pair_swap_metrics = joint_metrics(
        pair_swap_simulation, pair_swap_samples.target_indices, true_candidates,
    )
    postfix_swap_metrics = joint_metrics(
        postfix_swap_simulation, postfix_swap_samples.target_indices, true_candidates,
    )
    zero_markers = np.zeros((len(test.sources), test.sources.shape[1], FRAME_BITS), dtype=np.uint8)
    zero_queries = np.zeros((len(test.sources), 2, FRAME_BITS), dtype=np.uint8)
    zero_simulation = simulate(
        test.sources, test.markers, test.query_markers, true_mapping, frames, true_pair,
        marker_override=zero_markers, query_override=zero_queries,
    )
    zero_metrics = joint_metrics(zero_simulation, test.target_indices, true_candidates)
    reverse_simulation = simulate(
        test.sources[:, ::-1], test.markers[:, ::-1], test.query_markers,
        true_mapping, frames, true_pair,
    )
    injected_sources, injected_markers = decoy_injected(test, pool.test, grid, SEED + 307)
    injected_simulation = simulate(
        injected_sources, injected_markers, test.query_markers,
        true_mapping, frames, true_pair,
    )
    state_collision_count = int(np.count_nonzero(np.all(
        base_true.bank == pair_swap_simulation.bank, axis=(1, 2),
    )))
    causal = {
        "pair_swap_exact_accuracy": pair_swap_metrics["full_syllable_exact_accuracy"],
        "postfix_swap_exact_accuracy": postfix_swap_metrics["full_syllable_exact_accuracy"],
        "zero_postfix_bpc": zero_metrics["target_bpc"],
        "zero_postfix_minus_true_bpc": zero_metrics["target_bpc"] - arms["TRUE"]["target_bpc"],
        "decoy_inject_prediction_mismatches": int(np.count_nonzero(
            injected_simulation.predicted != base_true.predicted
        )),
        "block_reverse_prediction_mismatches": int(np.count_nonzero(
            reverse_simulation.predicted != base_true.predicted
        )),
        "pair_swap_state_collisions": state_collision_count,
        "pair_swap_samples": len(test.sources),
    }

    reloaded_pair = tuple(json.loads(json.dumps(list(true_pair))))
    reload_simulation = simulate(
        test.sources, test.markers, test.query_markers,
        true_mapping, frames, reloaded_pair,
    )
    strict_reload_mismatches = int(np.count_nonzero(reload_simulation.predicted != base_true.predicted))
    margins = {
        "shuffle_minus_true": paired_margin(
            metrics_internal["SHUFFLE"]["losses"], metrics_internal["TRUE"]["losses"],
        ),
        "token_minus_true": paired_margin(
            metrics_internal["TOKEN"]["losses"], metrics_internal["TRUE"]["losses"],
        ),
    }
    gates = {
        "true_exact_accuracy_ge_0_90": arms["TRUE"]["full_syllable_exact_accuracy"] >= 0.90,
        "true_beats_shuffle_1_00": arms["SHUFFLE"]["target_bpc"] - arms["TRUE"]["target_bpc"] >= 1.00,
        "true_beats_token_1_00": arms["TOKEN"]["target_bpc"] - arms["TRUE"]["target_bpc"] >= 1.00,
        "true_beats_anonymous_1_00": arms["TRUE"]["pcbr_gain_over_anonymous_bpc"] >= 1.00,
        "pair_swap_exact_ge_0_95": causal["pair_swap_exact_accuracy"] >= 0.95,
        "postfix_swap_exact_ge_0_95": causal["postfix_swap_exact_accuracy"] >= 0.95,
        "zero_postfix_hurts_2_00": causal["zero_postfix_minus_true_bpc"] >= 2.00,
        "decoy_inject_mismatch_zero": causal["decoy_inject_prediction_mismatches"] == 0,
        "block_order_mismatch_zero": causal["block_reverse_prediction_mismatches"] == 0,
        "pair_swap_state_collision_zero": causal["pair_swap_state_collisions"] == 0,
        "joint_mass_error_le_1e_9": max(
            float(arms[name]["joint_mass_error_max"]) for name in arms
        ) <= 1e-9,
        "strict_reload_mismatch_zero": strict_reload_mismatches == 0,
        "all_finite": all(bool(arms[name]["finite"]) for name in arms),
        "audit_exact": all(exact_audit_gates.values()),
    }
    passed = all(gates.values())
    result = {
        **audit,
        "mode": "RUN",
        "verdict": "PASS_PCBR_SYNTHETIC_BINDING" if passed else "KILL_PCBR_SYNTHETIC_BINDING",
        "algorithm": {
            "name": "Postfix-Compiled Binding Register",
            "controller": "two learned canonical phase-bit literals selected only by final target-bit loss",
            "runtime_state": "four separated 58-bit live cells",
            "read": "direct two-bit address; no historical similarity scan",
            "output": "one softmax over 64 legal full-syllable candidates",
            "corpus_ledger": False,
            "gold_role_labels": False,
            "source_position_labels": False,
        },
        "arms": arms,
        "margins": margins,
        "causal_audit": causal,
        "strict_reload_prediction_mismatches": strict_reload_mismatches,
        "runtime_memory": {
            "register_bits": REGISTER_CELLS * FRAME_BITS,
            "register_bytes_ceil": math.ceil(REGISTER_CELLS * FRAME_BITS / 8),
            "controller_feature_indices_bytes": 2,
        },
        "gates": gates,
        "provenance": {
            "code_path": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "contract_path": str(CONTRACT.resolve()),
            "contract_sha256": sha256_file(CONTRACT),
            "true_mapping_sha256": sha256_array(true_mapping),
            "shuffle_mapping_sha256": sha256_array(shuffle_mapping),
            "token_mapping_sha256": sha256_array(token_mapping),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "One synthetic postfix-address binding gate only; no natural-language, "
            "RWKV/Transformer, novelty, scaling, or efficiency victory claim."
        ),
    }
    save_once(args.output, result)
    print(json.dumps({
        "verdict": result["verdict"],
        "output": str(args.output.resolve()),
        "arms": {
            name: {
                "bpc": arms[name]["target_bpc"],
                "exact": arms[name]["full_syllable_exact_accuracy"],
                "features": arms[name]["selected_features"],
            }
            for name in arms
        },
        "causal": causal,
        "gates": gates,
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
