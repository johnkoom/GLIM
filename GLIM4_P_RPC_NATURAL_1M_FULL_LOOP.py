#!/usr/bin/env python3
"""GLIM4-P/RPC natural 1M full-loop, sealed CPU baseline.

Corpus relation counts own word probabilities. Canonical GLIM programs own
reversible word addressing, executable character fallback, and legal output.
This is a known-component integration baseline, not a new semantic algebra.
"""

from __future__ import annotations

import argparse
import bisect
import ctypes
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange, set_num_threads
from scipy.optimize import minimize

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_P_RFL_TRUE_SHUFFLE_TOKEN_1M_ORACLE as rfl
import GLIM4_P_RPC_WORD_TO_CHAR_ADAPTER_TOY as adapter_toy


SCHEMA = "GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_V1"
EXPECTED_CACHE_SHA256 = "ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015"
EXPECTED_SLICE_SHA256 = {
    "train_900k": "d23058166b94cf7246cb9f6b44a35f396e335146cf150340826864b9ca13d265",
    "cal_100k": "62d22b066edafd003dd3555ff5d7bf169bb81ea0d61d65e054afd48963cd03c0",
    "train_1m": "20c79a357a67b61f515ef4fd2801b42aad7dde38d02d2e18f117b8388a6f1c98",
    "val_last_200k": "092f165149bacc6fa3cf4564df403e46446b90d508c42c7ae330c517cf32c39c",
}
EXPECTED_VOCAB_TEXT_SHA256 = "c8555fa2145dc2ce6375a2243df5b29864ad5d60e98320db4426ffd8819e951f"
EXPECTED_TOY_CODE_SHA256 = "703569279c245771e6a8a5db40367a38bc49c91f69685ae751a010b2eb2eada5"
EXPECTED_TOY_RESULT_SHA256 = "40f880089a45bb4be7df73e6ec576ae7eca4484a88891401f92ee0258a112b5f"
BACKOFF_MASS = 8.0
MAX_WORD_SYMBOLS = 16
RESET = -2
OOV = -1
RESET_SYMBOLS = frozenset((".", "!", "?", "\n"))
REPRESENTATION_CONTEXTS = 64
GENERATION_SYMBOLS = 64
SEED = 401_336_1
ROOT = Path(__file__).resolve().parent


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def vocab_text_sha256(characters: list[str]) -> str:
    return hashlib.sha256("\0".join(characters).encode("utf-8")).hexdigest()


def write_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary output already exists: {temporary}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def artifact_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def jsonable(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _read_npy_header(handle: Any) -> tuple[tuple[int, ...], bool, np.dtype]:
    version = np.lib.format.read_magic(handle)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(handle)
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(handle)
    if version == (3, 0):
        return np.lib.format.read_array_header_2_0(handle)
    raise ValueError(f"unsupported npy version {version}")


def _discard_exact(handle: Any, byte_count: int) -> None:
    remaining = byte_count
    while remaining:
        block = handle.read(min(8 << 20, remaining))
        if not block:
            raise EOFError("unexpected end while skipping npy payload")
        remaining -= len(block)


def read_numeric_member_slice(
    archive: Path, member: str, start: int, count: int,
) -> np.ndarray:
    with zipfile.ZipFile(archive) as payload, payload.open(member) as handle:
        shape, fortran_order, dtype = _read_npy_header(handle)
        if fortran_order or len(shape) != 1 or dtype.hasobject:
            raise ValueError(f"unsupported member layout {member}: {shape}, {dtype}")
        if start < 0 or count < 0 or start + count > int(shape[0]):
            raise ValueError(f"slice outside {member}: start={start} count={count} shape={shape}")
        _discard_exact(handle, start * dtype.itemsize)
        raw = handle.read(count * dtype.itemsize)
        if len(raw) != count * dtype.itemsize:
            raise EOFError(f"short read from {member}")
        return np.frombuffer(raw, dtype=dtype, count=count).copy()


def read_characters(archive: Path) -> list[str]:
    with zipfile.ZipFile(archive) as payload, payload.open("chars.npy") as handle:
        values = np.load(handle, allow_pickle=True)
    return [str(value) for value in values.tolist()]


def is_hangul(character: str) -> bool:
    return len(character) == 1 and "가" <= character <= "힣"


def bits_for_code(code: int, length: int) -> str:
    return format(int(code), f"0{int(length)}b")


def run_adapter_regression() -> dict[str, Any]:
    actual_programs = {
        character: g713.encode_variable(character)
        for character in adapter_toy.EXPECTED_PROGRAMS
    }
    representation = adapter_toy.representation_audit(actual_programs)
    raw = adapter_toy.raw_character_audit()
    events = adapter_toy.event_semantics_audit()
    tolerance = adapter_toy.TOLERANCE
    gates = {
        "actual_glim_programs_exact": actual_programs == adapter_toy.EXPECTED_PROGRAMS,
        "representation_subtree_conservation": representation["maximum_subtree_conservation_error"] <= tolerance,
        "representation_leaf_probability": representation["maximum_leaf_probability_error"] <= tolerance,
        "representation_known_nll": representation["maximum_known_nll_error"] <= tolerance,
        "q_rows_normalized": max(raw["q_row_sum_errors"].values()) <= tolerance,
        "outside_distribution_normalized": raw["outside_sum_error"] <= tolerance,
        "outside_expected": raw["outside_expected_max_error"] <= tolerance,
        "inside_distributions_normalized": max(raw["inside_sum_errors"].values()) <= tolerance,
        "after_ga_expected": raw["after_ga_expected_max_error"] <= tolerance,
        "sequential_direct_paths": raw["path_max_error"] <= tolerance,
        "q_state_advances": raw["q_state_total_advances"] == raw["observed_symbol_total"],
        "wrong_implementations_detected": raw["wrong_counterexample_min_error"] >= 1.0e-6,
        "reset_oov_direct": events["direct_all_exact"],
        "reset_oov_compose": events["compose_all_exact"],
        "reset_oov_digest_different": events["digest_inequality"],
        "oov_preserves_d2": events["oov_d2_A_B"] == 1,
        "reset_breaks_d2": events["reset_d2_A_B"] == 0,
        "relation_edges_known_only": events["all_edge_endpoints_nonnegative"],
        "toy_source_hash": file_sha256(ROOT / "GLIM4_P_RPC_WORD_TO_CHAR_ADAPTER_TOY.py") == EXPECTED_TOY_CODE_SHA256,
        "toy_result_hash": file_sha256(ROOT / "GLIM4_P_RPC_WORD_TO_CHAR_ADAPTER_TOY_RESULT_20260831.json") == EXPECTED_TOY_RESULT_SHA256,
    }
    return {
        "passed": all(gates.values()),
        "passed_count": sum(bool(value) for value in gates.values()),
        "gate_count": len(gates),
        "failed": [name for name, value in gates.items() if not value],
        "gates": gates,
    }


def collect_word_counts(ids: np.ndarray, characters: list[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    position = 0
    while position < len(ids):
        character = characters[int(ids[position])]
        if not is_hangul(character):
            position += 1
            continue
        end = position + 1
        while end < len(ids) and is_hangul(characters[int(ids[end])]):
            end += 1
        if end - position <= MAX_WORD_SYMBOLS:
            counts["".join(characters[int(value)] for value in ids[position:end])] += 1
        position = end
    return counts


def relation_events(
    ids: np.ndarray, characters: list[str], word_to_id: dict[str, int],
) -> list[int]:
    events: list[int] = []
    position = 0
    while position < len(ids):
        character = characters[int(ids[position])]
        if is_hangul(character):
            end = position + 1
            while end < len(ids) and is_hangul(characters[int(ids[end])]):
                end += 1
            word = "".join(characters[int(value)] for value in ids[position:end])
            events.append(word_to_id.get(word, OOV) if end - position <= MAX_WORD_SYMBOLS else OOV)
            position = end
        else:
            if character in RESET_SYMBOLS:
                events.append(RESET)
            position += 1
    return events


def compose_relation_audit(events: list[int]) -> tuple[Counter[tuple[int, int, int]], dict[str, Any]]:
    direct = adapter_toy.summarize_events(events)
    rows: dict[str, Any] = {}
    for segments in (2, 3, 5):
        cuts = [len(events) * index // segments for index in range(segments + 1)]
        pieces = [adapter_toy.summarize_events(events[cuts[i] : cuts[i + 1]]) for i in range(segments)]
        combined = pieces[0]
        for piece in pieces[1:]:
            combined = adapter_toy.compose(combined, piece)
        missing = direct.counts - combined.counts
        extra = combined.counts - direct.counts
        rows[str(segments)] = {
            "exact": not missing and not extra,
            "missing": int(sum(missing.values())),
            "extra": int(sum(extra.values())),
            "edge_keys": len(combined.counts),
        }
    return direct.counts, {
        "direct_edge_keys": len(direct.counts),
        "direct_total": int(sum(direct.counts.values())),
        "segments": rows,
        "all_exact": all(row["exact"] for row in rows.values()),
    }


def build_csr(
    counts: Counter[tuple[int, int, int]], distance: int, vocabulary: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[list[tuple[int, int]]] = [[] for _ in range(vocabulary)]
    for (edge_distance, source, target), count in counts.items():
        if edge_distance == distance:
            rows[source].append((target, count))
    offsets = np.zeros(vocabulary + 1, dtype=np.int64)
    for source, row in enumerate(rows):
        row.sort()
        offsets[source + 1] = offsets[source] + len(row)
    targets = np.empty(int(offsets[-1]), dtype=np.int32)
    values = np.empty(int(offsets[-1]), dtype=np.uint32)
    cursor = 0
    for row in rows:
        for target, count in row:
            targets[cursor] = target
            values[cursor] = count
            cursor += 1
    return offsets, targets, values


@dataclass
class RelationBuildReport:
    directory: Path
    vocabulary: int
    word_events: int
    oov_events: int
    reset_events: int
    compose: dict[str, Any]
    word_program_audit: dict[str, Any]
    files: dict[str, int]
    elapsed_seconds: float


def build_relation_artifact(
    ids: np.ndarray,
    characters: list[str],
    char_codes: np.ndarray,
    char_lengths: np.ndarray,
    directory: Path,
) -> RelationBuildReport:
    started = time.perf_counter()
    directory.mkdir(parents=True, exist_ok=False)
    counts_by_word = collect_word_counts(ids, characters)
    lexical_words = sorted(counts_by_word)
    lexical_programs, preliminary_audit = rfl.build_word_programs(
        lexical_words, characters, char_codes, char_lengths,
    )
    ordering = sorted(range(len(lexical_words)), key=lambda index: lexical_programs[index])
    words = [lexical_words[index] for index in ordering]
    programs = [lexical_programs[index] for index in ordering]
    if len(programs) != len(set(programs)) or programs != sorted(programs):
        raise AssertionError("canonical word programs are not sorted unique")
    word_to_id = {word: index for index, word in enumerate(words)}
    unigram = np.asarray([counts_by_word[word] for word in words], dtype=np.uint32)
    events = relation_events(ids, characters, word_to_id)
    relation_counts, compose = compose_relation_audit(events)
    d1 = build_csr(relation_counts, 1, len(words))
    d2 = build_csr(relation_counts, 2, len(words))
    word_programs, word_program_audit = rfl.build_word_programs(
        words, characters, char_codes, char_lengths,
    )
    if programs != word_programs:
        raise AssertionError("word program rebuild mismatch")
    word_program_audit["preliminary_roundtrip_failures"] = preliminary_audit["word_program_roundtrip_failures"]
    (directory / "words.json").write_text(
        json.dumps(words, ensure_ascii=False), encoding="utf-8",
    )
    arrays = {
        "unigram_counts.npy": unigram,
        "d1_offsets.npy": d1[0], "d1_targets.npy": d1[1], "d1_counts.npy": d1[2],
        "d2_offsets.npy": d2[0], "d2_targets.npy": d2[1], "d2_counts.npy": d2[2],
    }
    for name, value in arrays.items():
        np.save(directory / name, value, allow_pickle=False)
    metadata = {
        "vocabulary": len(words),
        "programs_sha256": hashlib.sha256("\0".join(programs).encode("ascii")).hexdigest(),
        "word_events": int(sum(unigram)),
        "oov_events": int(sum(event == OOV for event in events)),
        "reset_events": int(sum(event == RESET for event in events)),
        "compose": compose,
        "word_program_audit": word_program_audit,
    }
    (directory / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    files = {item.name: item.stat().st_size for item in directory.iterdir() if item.is_file()}
    return RelationBuildReport(
        directory=directory,
        vocabulary=len(words),
        word_events=int(sum(unigram)),
        oov_events=metadata["oov_events"],
        reset_events=metadata["reset_events"],
        compose=compose,
        word_program_audit=word_program_audit,
        files=files,
        elapsed_seconds=time.perf_counter() - started,
    )


@dataclass
class RelationModel:
    words: list[str]
    programs: list[str]
    word_to_id: dict[str, int]
    unigram_counts: np.ndarray
    unigram_probability: np.ndarray
    unigram_prefix: np.ndarray
    escape_probability: float
    d1_offsets: np.ndarray
    d1_targets: np.ndarray
    d1_counts: np.ndarray
    d2_offsets: np.ndarray
    d2_targets: np.ndarray
    d2_counts: np.ndarray

    @classmethod
    def load(
        cls, directory: Path, characters: list[str], char_codes: np.ndarray, char_lengths: np.ndarray,
    ) -> "RelationModel":
        words = json.loads((directory / "words.json").read_text(encoding="utf-8"))
        programs, audit = rfl.build_word_programs(words, characters, char_codes, char_lengths)
        if audit["word_program_roundtrip_failures"]:
            raise AssertionError("loaded word program roundtrip failure")
        counts = np.load(directory / "unigram_counts.npy", mmap_mode="r")
        denominator = float(counts.astype(np.float64).sum()) + 0.5 * (len(counts) + 1)
        probability = (counts.astype(np.float64) + 0.5) / denominator
        prefix = np.empty(len(probability) + 1, dtype=np.float64)
        prefix[0] = 0.0
        np.cumsum(probability, out=prefix[1:])
        return cls(
            words=words,
            programs=programs,
            word_to_id={word: index for index, word in enumerate(words)},
            unigram_counts=counts,
            unigram_probability=probability,
            unigram_prefix=prefix,
            escape_probability=0.5 / denominator,
            d1_offsets=np.load(directory / "d1_offsets.npy", mmap_mode="r"),
            d1_targets=np.load(directory / "d1_targets.npy", mmap_mode="r"),
            d1_counts=np.load(directory / "d1_counts.npy", mmap_mode="r"),
            d2_offsets=np.load(directory / "d2_offsets.npy", mmap_mode="r"),
            d2_targets=np.load(directory / "d2_targets.npy", mmap_mode="r"),
            d2_counts=np.load(directory / "d2_counts.npy", mmap_mode="r"),
        )

    def row(self, distance: int, source: int | None) -> tuple[np.ndarray, np.ndarray]:
        if source is None or source < 0 or source >= len(self.words):
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.uint32)
        offsets = self.d1_offsets if distance == 1 else self.d2_offsets
        targets = self.d1_targets if distance == 1 else self.d2_targets
        counts = self.d1_counts if distance == 1 else self.d2_counts
        start, end = int(offsets[source]), int(offsets[source + 1])
        return targets[start:end], counts[start:end]

    def prefix_interval(self, prefix: str) -> tuple[int, int]:
        return bisect.bisect_left(self.programs, prefix), bisect.bisect_left(self.programs, prefix + "2")


@dataclass
class SparseWordDistribution:
    model: RelationModel
    base_factor: float
    normalizer: float
    targets: np.ndarray
    adjustments: np.ndarray
    adjustment_prefix: np.ndarray

    def point(self, target: int) -> float:
        base = self.base_factor * float(self.model.unigram_probability[target])
        position = int(np.searchsorted(self.targets, target))
        if position < len(self.targets) and int(self.targets[position]) == target:
            base += float(self.adjustments[position])
        return base / self.normalizer

    def interval(self, low: int, high: int) -> float:
        base = self.base_factor * float(
            self.model.unigram_prefix[high] - self.model.unigram_prefix[low]
        )
        left = int(np.searchsorted(self.targets, low))
        right = int(np.searchsorted(self.targets, high))
        base += float(self.adjustment_prefix[right] - self.adjustment_prefix[left])
        return base / self.normalizer

    @property
    def escape(self) -> float:
        return self.base_factor * self.model.escape_probability / self.normalizer

    def dense_known(self) -> np.ndarray:
        result = self.base_factor * self.model.unigram_probability.copy()
        result[self.targets] += self.adjustments
        result /= self.normalizer
        return result


def make_distribution(
    model: RelationModel, history: tuple[int, ...], a: float, b: float,
) -> SparseWordDistribution:
    source1 = history[-1] if len(history) >= 1 and history[-1] >= 0 else None
    source2 = history[-2] if len(history) >= 2 and history[-2] >= 0 else None
    t1, c1 = model.row(1, source1)
    t2, c2 = model.row(2, source2)
    total1 = float(c1.astype(np.float64).sum())
    total2 = float(c2.astype(np.float64).sum())
    default1 = 1.0 if source1 is None else BACKOFF_MASS / (total1 + BACKOFF_MASS)
    default2 = 1.0 if source2 is None else BACKOFF_MASS / (total2 + BACKOFF_MASS)
    base_factor = math.exp(a * math.log(default1) + b * math.log(default2))
    targets = np.union1d(t1, t2).astype(np.int32, copy=False)
    adjustments = np.empty(len(targets), dtype=np.float64)
    for index, target_value in enumerate(targets):
        target = int(target_value)
        probability = float(model.unigram_probability[target])
        ratio1 = default1
        pos1 = int(np.searchsorted(t1, target))
        if pos1 < len(t1) and int(t1[pos1]) == target:
            ratio1 += float(c1[pos1]) / ((total1 + BACKOFF_MASS) * probability)
        ratio2 = default2
        pos2 = int(np.searchsorted(t2, target))
        if pos2 < len(t2) and int(t2[pos2]) == target:
            ratio2 += float(c2[pos2]) / ((total2 + BACKOFF_MASS) * probability)
        factor = math.exp(a * math.log(ratio1) + b * math.log(ratio2))
        adjustments[index] = probability * (factor - base_factor)
    adjustment_prefix = np.empty(len(adjustments) + 1, dtype=np.float64)
    adjustment_prefix[0] = 0.0
    np.cumsum(adjustments, out=adjustment_prefix[1:])
    normalizer = base_factor + float(adjustment_prefix[-1])
    if not math.isfinite(normalizer) or normalizer <= 0:
        raise FloatingPointError("invalid sparse distribution normalizer")
    return SparseWordDistribution(
        model, base_factor, normalizer, targets, adjustments, adjustment_prefix,
    )


@njit
def pre_character_states(
    ids: np.ndarray, codes: np.ndarray, lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rolling_states = np.empty(len(ids), dtype=np.uint64)
    bits_seen_states = np.empty(len(ids), dtype=np.int64)
    rolling = np.uint64(0)
    bits_seen = 0
    for position in range(len(ids)):
        rolling_states[position] = rolling
        bits_seen_states[position] = bits_seen
        token = int(ids[position])
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            rolling = (rolling << np.uint64(1)) | (
                (code >> np.uint64(shift)) & np.uint64(1)
            )
            bits_seen += 1
    return rolling_states, bits_seen_states


@njit(parallel=True)
def legal_q_trace(
    ids: np.ndarray,
    token_terminals: np.ndarray,
    rolling_states: np.ndarray,
    bits_seen_states: np.ndarray,
    parents: np.ndarray,
    edge_bits: np.ndarray,
    depths: np.ndarray,
    legal_terminals: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
    legal_hangul_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_probability = np.empty(len(ids), dtype=np.float64)
    hangul_mass = np.empty(len(ids), dtype=np.float64)
    normalization_error = np.empty(len(ids), dtype=np.float64)
    thread_count = get_num_threads()
    node_log2_scratch = np.empty((thread_count, len(parents)), dtype=np.float64)
    node_rolling_scratch = np.empty((thread_count, len(parents)), dtype=np.uint64)
    for position in prange(len(ids)):
        thread = get_thread_id()
        node_log2 = node_log2_scratch[thread]
        node_rolling = node_rolling_scratch[thread]
        rolling = rolling_states[position]
        bits_seen = int(bits_seen_states[position])
        node_log2[0] = 0.0
        node_rolling[0] = rolling
        for node in range(1, len(parents)):
            parent = int(parents[node])
            bit = int(edge_bits[node])
            parent_rolling = node_rolling[parent]
            probability_one = g714.probability_one(
                parent_rolling,
                bits_seen + int(depths[parent]),
                keys, used, long_zero, long_one, short_zero, short_one, stats,
            )
            probability = probability_one if bit == 1 else 1.0 - probability_one
            node_log2[node] = node_log2[parent] + math.log2(probability)
            node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)
        maximum = -1.0e300
        for terminal in legal_terminals:
            value = node_log2[int(terminal)]
            if value > maximum:
                maximum = value
        scaled_sum = 0.0
        for terminal in legal_terminals:
            scaled_sum += 2.0 ** (node_log2[int(terminal)] - maximum)
        log2_normalizer = maximum + math.log2(scaled_sum)
        normalized_sum = 0.0
        local_hangul = 0.0
        for index in range(len(legal_terminals)):
            probability = 2.0 ** (
                node_log2[int(legal_terminals[index])] - log2_normalizer
            )
            normalized_sum += probability
            if index < legal_hangul_count:
                local_hangul += probability
        target_probability[position] = 2.0 ** (
            node_log2[int(token_terminals[int(ids[position])])] - log2_normalizer
        )
        hangul_mass[position] = local_hangul
        normalization_error[position] = abs(normalized_sum - 1.0)
    return target_probability, hangul_mass, normalization_error


@njit
def legal_distribution_dense(
    rolling: np.uint64,
    bits_seen: int,
    parents: np.ndarray,
    edge_bits: np.ndarray,
    depths: np.ndarray,
    legal_terminals: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
) -> tuple[np.ndarray, float]:
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    node_log2[0] = 0.0
    node_rolling[0] = rolling
    for node in range(1, len(parents)):
        parent = int(parents[node])
        bit = int(edge_bits[node])
        parent_rolling = node_rolling[parent]
        probability_one = g714.probability_one(
            parent_rolling,
            bits_seen + int(depths[parent]),
            keys, used, long_zero, long_one, short_zero, short_one, stats,
        )
        probability = probability_one if bit == 1 else 1.0 - probability_one
        node_log2[node] = node_log2[parent] + math.log2(probability)
        node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)
    maximum = -1.0e300
    for terminal in legal_terminals:
        value = node_log2[int(terminal)]
        if value > maximum:
            maximum = value
    total = 0.0
    for terminal in legal_terminals:
        total += 2.0 ** (node_log2[int(terminal)] - maximum)
    normalizer = maximum + math.log2(total)
    probabilities = np.empty(len(legal_terminals), dtype=np.float64)
    mass = 0.0
    for index in range(len(legal_terminals)):
        probabilities[index] = 2.0 ** (
            node_log2[int(legal_terminals[index])] - normalizer
        )
        mass += probabilities[index]
    return probabilities, abs(mass - 1.0)


def save_fallback(directory: Path, tables: tuple[np.ndarray, ...]) -> dict[str, int]:
    directory.mkdir(parents=True, exist_ok=False)
    names = ("keys", "used", "long_zero", "long_one", "short_zero", "short_one", "stats")
    files: dict[str, int] = {}
    for name, value in zip(names, tables):
        path = directory / f"{name}.npy"
        np.save(path, value, allow_pickle=False)
        files[path.name] = path.stat().st_size
    return files


def load_fallback(directory: Path) -> tuple[np.ndarray, ...]:
    names = ("keys", "used", "long_zero", "long_one", "short_zero", "short_one", "stats")
    return tuple(np.load(directory / f"{name}.npy", mmap_mode="r") for name in names)


def build_and_trace_fallback(
    train_ids: np.ndarray,
    score_ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    token_terminals: np.ndarray,
    trie: tuple[np.ndarray, ...],
    table_bits: int,
    save_directory: Path | None,
    trace_directory: Path,
    trace_label: str,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    started = time.perf_counter()
    tables = g713.train_tables_variable(train_ids, codes, lengths, table_bits)
    keys, used, long_zero, long_one, short_zero, short_one, stats = tables
    total_attempts = int(stats[0] + stats[1] + stats[2])
    fallback_files: dict[str, int] = {}
    if save_directory is not None:
        fallback_files = save_fallback(save_directory, tables)
    rolling_states, bits_seen_states = pre_character_states(score_ids, codes, lengths)
    parents, edge_bits, depths, legal_terminals = trie
    q_target, q_hangul, q_error = legal_q_trace(
        score_ids, token_terminals, rolling_states, bits_seen_states,
        parents, edge_bits, depths, legal_terminals,
        keys, used, long_zero, long_one, short_zero, short_one, stats,
        g714.LEGAL_HANGUL,
    )
    trace_directory.mkdir(parents=True, exist_ok=True)
    trace_files: dict[str, int] = {}
    for name, value in (
        (f"{trace_label}_q_target.npy", q_target),
        (f"{trace_label}_q_hangul.npy", q_hangul),
        (f"{trace_label}_q_error.npy", q_error),
    ):
        path = trace_directory / name
        np.save(path, value, allow_pickle=False)
        trace_files[name] = path.stat().st_size
    report = {
        "table_bits": table_bits,
        "inserted": int(stats[0]),
        "matched_updates": int(stats[1]),
        "dropped_updates": int(stats[2]),
        "load": float(stats[0] / (1 << table_bits)),
        "drop_rate": float(stats[2] / max(total_attempts, 1)),
        "bits_seen": int(stats[5]),
        "score_symbols": len(score_ids),
        "q_normalization_error_max": float(np.max(q_error)),
        "q_target_min": float(np.min(q_target)),
        "q_target_all_finite": bool(np.isfinite(q_target).all()),
        "hangul_mass_min": float(np.min(q_hangul)),
        "hangul_mass_max": float(np.max(q_hangul)),
        "fallback_files": fallback_files,
        "trace_files": trace_files,
        "elapsed_seconds": time.perf_counter() - started,
    }
    return report, (q_target, q_hangul, q_error)


def update_history(history: tuple[int, ...], event: int) -> tuple[int, ...]:
    if event == RESET:
        return ()
    return (history + (event,))[-2:]


def category_labels(
    ids: np.ndarray, characters: list[str], word_to_id: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    category = np.full(len(ids), 2, dtype=np.int8)  # 0 known, 1 OOV, 2 non-Hangul
    role = np.full(len(ids), 2, dtype=np.int8)      # 0 start, 1 interior, 2 outside/boundary
    position = 0
    while position < len(ids):
        if not is_hangul(characters[int(ids[position])]):
            position += 1
            continue
        end = position + 1
        while end < len(ids) and is_hangul(characters[int(ids[end])]):
            end += 1
        word = "".join(characters[int(value)] for value in ids[position:end])
        known = end - position <= MAX_WORD_SYMBOLS and word in word_to_id
        category[position:end] = 0 if known else 1
        role[position] = 0
        if end > position + 1:
            role[position + 1 : end] = 1
        position = end
    return category, role


def score_adapter(
    ids: np.ndarray,
    characters: list[str],
    char_programs: list[str],
    relation: RelationModel,
    q_target: np.ndarray,
    q_hangul: np.ndarray,
    a: float,
    b: float,
    with_partitions: bool,
) -> dict[str, Any]:
    if not (len(ids) == len(q_target) == len(q_hangul)):
        raise ValueError("adapter trace length mismatch")
    if with_partitions:
        category, role = category_labels(ids, characters, relation.word_to_id)
    else:
        category = np.empty(0, dtype=np.int8)
        role = np.empty(0, dtype=np.int8)
    category_loss = np.zeros(3, dtype=np.float64)
    category_count = np.zeros(3, dtype=np.int64)
    role_loss = np.zeros(3, dtype=np.float64)
    role_count = np.zeros(3, dtype=np.int64)
    total_loss = 0.0
    min_probability = 1.0
    scored = 0
    history: tuple[int, ...] = ()
    inside = False
    distribution: SparseWordDistribution | None = None
    prefix_program = ""
    surface_parts: list[str] = []
    q_hangul_start = 0.0
    known_mass = 0.0
    escape_mass = 0.0
    normalization_error_max = 0.0
    direct_path_error_max = 0.0
    word_onsets = 0
    for position, token_value in enumerate(ids):
        token = int(token_value)
        character = characters[token]
        target_q = float(q_target[position])
        hangul_mass = float(q_hangul[position])
        nonhangul_mass = 1.0 - hangul_mass
        if not inside:
            if is_hangul(character):
                distribution = make_distribution(relation, history, a, b)
                normalization_error_max = max(
                    normalization_error_max,
                    abs(
                        nonhangul_mass
                        + hangul_mass * (1.0 - distribution.escape)
                        + distribution.escape * hangul_mass
                        - 1.0
                    ),
                )
                prefix_program = char_programs[token]
                surface_parts = [character]
                low, high = relation.prefix_interval(prefix_program)
                q_hangul_start = hangul_mass
                known_mass = q_hangul_start * distribution.interval(low, high)
                escape_mass = distribution.escape * target_q
                probability = known_mass + escape_mass
                direct_path_error_max = max(
                    direct_path_error_max, abs(probability - (known_mass + escape_mass)),
                )
                inside = True
                word_onsets += 1
            else:
                probability = target_q
                if character in RESET_SYMBOLS:
                    history = ()
        else:
            assert distribution is not None
            previous_total = known_mass + escape_mass
            current_word = "".join(surface_parts)
            current_word_id = relation.word_to_id.get(current_word, OOV)
            current_terminal = (
                q_hangul_start * distribution.point(current_word_id)
                if current_word_id >= 0 and len(surface_parts) <= MAX_WORD_SYMBOLS
                else 0.0
            )
            normalization_error_max = max(
                normalization_error_max,
                abs((known_mass - current_terminal) + current_terminal + escape_mass - previous_total),
            )
            if is_hangul(character):
                prefix_program += char_programs[token]
                surface_parts.append(character)
                low, high = relation.prefix_interval(prefix_program)
                next_known = q_hangul_start * distribution.interval(low, high)
                next_escape = escape_mass * target_q
                probability = (next_known + next_escape) / previous_total
                direct_path_error_max = max(
                    direct_path_error_max,
                    abs(probability * previous_total - (next_known + next_escape)),
                )
                known_mass, escape_mass = next_known, next_escape
            else:
                word = "".join(surface_parts)
                word_id = relation.word_to_id.get(word, OOV)
                terminal = (
                    q_hangul_start * distribution.point(word_id)
                    if word_id >= 0 and len(surface_parts) <= MAX_WORD_SYMBOLS
                    else 0.0
                )
                if nonhangul_mass <= 0:
                    raise FloatingPointError("zero non-Hangul mass at word boundary")
                numerator = terminal * target_q / nonhangul_mass + escape_mass * target_q
                probability = numerator / previous_total
                direct_path_error_max = max(
                    direct_path_error_max, abs(probability * previous_total - numerator),
                )
                history = update_history(history, word_id if word_id >= 0 else OOV)
                if character in RESET_SYMBOLS:
                    history = ()
                inside = False
                distribution = None
                prefix_program = ""
                surface_parts = []
                known_mass = 0.0
                escape_mass = 0.0
        if not math.isfinite(probability) or probability <= 0 or probability > 1.0 + 1.0e-10:
            raise FloatingPointError(
                f"invalid target probability at {position}: {probability}"
            )
        probability = min(probability, 1.0)
        loss = -math.log2(probability)
        total_loss += loss
        scored += 1
        min_probability = min(min_probability, probability)
        if with_partitions:
            local_category = int(category[position])
            local_role = int(role[position])
            category_loss[local_category] += loss
            category_count[local_category] += 1
            role_loss[local_role] += loss
            role_count[local_role] += 1
        normalization_error_max = max(normalization_error_max, 0.0)
    partition_loss = float(category_loss.sum()) if with_partitions else total_loss
    return {
        "loss_bits": total_loss,
        "symbols": scored,
        "bpc": total_loss / max(scored, 1),
        "minimum_target_probability": min_probability,
        "all_finite": math.isfinite(total_loss),
        "word_onsets": word_onsets,
        "mass_error_max": normalization_error_max,
        "direct_path_error_max": direct_path_error_max,
        "partition_loss_error_bits": abs(partition_loss - total_loss),
        "category": {
            name: {
                "loss_bits": float(category_loss[index]),
                "symbols": int(category_count[index]),
                "bpc": float(category_loss[index] / category_count[index]) if category_count[index] else None,
            }
            for index, name in enumerate(("known_word_characters", "oov_word_characters", "non_hangul"))
        } if with_partitions else {},
        "role": {
            name: {
                "loss_bits": float(role_loss[index]),
                "symbols": int(role_count[index]),
                "bpc": float(role_loss[index] / role_count[index]) if role_count[index] else None,
            }
            for index, name in enumerate(("word_start", "word_interior", "outside_or_boundary"))
        } if with_partitions else {},
    }


def calibrate_read(
    ids: np.ndarray,
    characters: list[str],
    char_programs: list[str],
    relation: RelationModel,
    q_target: np.ndarray,
    q_hangul: np.ndarray,
) -> dict[str, Any]:
    evaluations: dict[str, int] = {"d1": 0, "d1_d2": 0}

    def objective_d1(value: np.ndarray) -> float:
        evaluations["d1"] += 1
        return float(score_adapter(
            ids, characters, char_programs, relation, q_target, q_hangul,
            float(value[0]), 0.0, False,
        )["loss_bits"])

    def objective_d1_d2(value: np.ndarray) -> float:
        evaluations["d1_d2"] += 1
        return float(score_adapter(
            ids, characters, char_programs, relation, q_target, q_hangul,
            float(value[0]), float(value[1]), False,
        )["loss_bits"])

    d1 = minimize(
        objective_d1, np.asarray([1.0]), method="L-BFGS-B", bounds=((0.0, None),),
        options={"maxiter": 64, "ftol": 1.0e-12, "gtol": 1.0e-8, "maxls": 32},
    )
    d1_d2 = minimize(
        objective_d1_d2, np.asarray([1.0, 1.0]), method="L-BFGS-B",
        bounds=((0.0, None), (0.0, None)),
        options={"maxiter": 64, "ftol": 1.0e-12, "gtol": 1.0e-8, "maxls": 32},
    )
    finite = bool(
        np.isfinite(d1.x).all() and np.isfinite(d1.fun)
        and np.isfinite(d1_d2.x).all() and np.isfinite(d1_d2.fun)
    )
    return {
        "d1_log_a": float(d1.x[0]),
        "d1_d2_log_a": float(d1_d2.x[0]),
        "d1_d2_log_b": float(d1_d2.x[1]),
        "d1": {
            "success": bool(d1.success), "status": int(d1.status), "message": str(d1.message),
            "loss_bits": float(d1.fun), "iterations": int(d1.nit), "evaluations": evaluations["d1"],
        },
        "d1_d2": {
            "success": bool(d1_d2.success), "status": int(d1_d2.status), "message": str(d1_d2.message),
            "loss_bits": float(d1_d2.fun), "iterations": int(d1_d2.nit), "evaluations": evaluations["d1_d2"],
        },
        "finite": finite,
    }


def hangul_jamo_path(word: str) -> tuple[int, ...]:
    result: list[int] = []
    for character in word:
        offset = ord(character) - 0xAC00
        cho = offset // (21 * 28)
        jung = (offset // 28) % 21
        jong = offset % 28
        result.extend((cho, 32 + jung, 64 + jong))
    return tuple(result)


def representation_paths(relation: RelationModel) -> dict[str, list[tuple[int, ...]]]:
    width = max(1, math.ceil(math.log2(max(len(relation.words), 2))))
    return {
        "TRUE_GLIM": [tuple(int(bit) for bit in program) for program in relation.programs],
        "TOKEN_LEX_CHAR": [tuple(ord(character) for character in word) for word in relation.words],
        "ARBITRARY_BINARY": [
            tuple(int(bit) for bit in format(index, f"0{width}b"))
            for index in range(len(relation.words))
        ],
        "JAMO_CJT": [hangul_jamo_path(word) for word in relation.words],
    }


def path_leaf_probability(
    path: tuple[int, ...],
    target_probability: float,
    sorted_paths: list[tuple[int, ...]],
    cumulative: np.ndarray,
) -> float:
    root_mass = float(cumulative[-1])
    if root_mass <= 0:
        raise FloatingPointError("zero known mass")
    probability = root_mass
    prefix: tuple[int, ...] = ()
    parent_mass = root_mass
    high_symbol = 1 << 30
    for symbol in path:
        prefix = prefix + (symbol,)
        low = bisect.bisect_left(sorted_paths, prefix)
        high = bisect.bisect_left(sorted_paths, prefix + (high_symbol,))
        child_mass = float(cumulative[high] - cumulative[low])
        probability *= child_mass / parent_mass
        parent_mass = child_mass
    probability *= target_probability / parent_mass
    return probability


def collect_known_contexts(
    ids: np.ndarray, characters: list[str], relation: RelationModel, limit: int,
) -> list[tuple[tuple[int, ...], int]]:
    contexts: list[tuple[tuple[int, ...], int]] = []
    history: tuple[int, ...] = ()
    position = 0
    while position < len(ids) and len(contexts) < limit:
        character = characters[int(ids[position])]
        if is_hangul(character):
            end = position + 1
            while end < len(ids) and is_hangul(characters[int(ids[end])]):
                end += 1
            word = "".join(characters[int(value)] for value in ids[position:end])
            word_id = relation.word_to_id.get(word, OOV) if end - position <= MAX_WORD_SYMBOLS else OOV
            if word_id >= 0:
                contexts.append((history, word_id))
            history = update_history(history, word_id if word_id >= 0 else OOV)
            position = end
        else:
            if character in RESET_SYMBOLS:
                history = ()
            position += 1
    return contexts


def representation_invariance_audit(
    ids: np.ndarray,
    characters: list[str],
    relation: RelationModel,
    a: float,
    b: float,
) -> dict[str, Any]:
    contexts = collect_known_contexts(ids, characters, relation, REPRESENTATION_CONTEXTS)
    paths_by_arm = representation_paths(relation)
    prepared: dict[str, tuple[list[tuple[int, ...]], np.ndarray]] = {}
    for arm, paths in paths_by_arm.items():
        order = np.asarray(sorted(range(len(paths)), key=lambda index: paths[index]), dtype=np.int32)
        prepared[arm] = ([paths[int(index)] for index in order], order)
    direct_nll = 0.0
    arm_nll = {arm: 0.0 for arm in paths_by_arm}
    maximum_leaf_error = 0.0
    for history, target in contexts:
        distribution = make_distribution(relation, history, a, b)
        dense = distribution.dense_known()
        target_probability = float(dense[target])
        direct_nll -= math.log2(target_probability)
        for arm, paths in paths_by_arm.items():
            sorted_paths, order = prepared[arm]
            ordered_probability = dense[order]
            cumulative = np.empty(len(ordered_probability) + 1, dtype=np.float64)
            cumulative[0] = 0.0
            np.cumsum(ordered_probability, out=cumulative[1:])
            probability = path_leaf_probability(
                paths[target], target_probability, sorted_paths, cumulative,
            )
            maximum_leaf_error = max(maximum_leaf_error, abs(probability - target_probability))
            arm_nll[arm] -= math.log2(probability)
    nll_errors = {arm: abs(value - direct_nll) for arm, value in arm_nll.items()}
    return {
        "contexts": len(contexts),
        "direct_known_nll_bits": direct_nll,
        "arm_known_nll_bits": arm_nll,
        "nll_errors": nll_errors,
        "maximum_nll_error": max(nll_errors.values(), default=float("inf")),
        "maximum_leaf_probability_error": maximum_leaf_error,
    }


def append_program_state(
    rolling: np.uint64, bits_seen: int, code: int, length: int,
) -> tuple[np.uint64, int]:
    for shift in range(length - 1, -1, -1):
        rolling = (rolling << np.uint64(1)) | np.uint64((code >> shift) & 1)
        bits_seen += 1
    return rolling, bits_seen


def generate_symbols(
    relation: RelationModel,
    characters: list[str],
    char_programs: list[str],
    legal_characters: list[str],
    legal_codes: np.ndarray,
    legal_lengths: np.ndarray,
    trie: tuple[np.ndarray, ...],
    fallback: tuple[np.ndarray, ...],
    a: float,
    b: float,
    greedy: bool,
    seed: int,
) -> dict[str, Any]:
    keys, used, long_zero, long_one, short_zero, short_one, stats = fallback
    parents, edge_bits, depths, legal_terminals = trie
    rolling = np.uint64(0)
    bits_seen = 0
    history: tuple[int, ...] = ()
    inside = False
    distribution: SparseWordDistribution | None = None
    prefix_program = ""
    surface_parts: list[str] = []
    q_hangul_start = 0.0
    known_mass = 0.0
    escape_mass = 0.0
    rng = np.random.default_rng(seed)
    generated: list[str] = []
    mass_error_max = 0.0
    for _ in range(GENERATION_SYMBOLS):
        q, q_error = legal_distribution_dense(
            rolling, bits_seen, parents, edge_bits, depths, legal_terminals,
            keys, used, long_zero, long_one, short_zero, short_one, stats,
        )
        q_hangul = float(q[: g714.LEGAL_HANGUL].sum())
        q_nonhangul = 1.0 - q_hangul
        probability = np.empty_like(q)
        if not inside:
            distribution = make_distribution(relation, history, a, b)
            for index in range(g714.LEGAL_HANGUL):
                character = legal_characters[index]
                program = g713.encode_variable(character)
                low, high = relation.prefix_interval(program)
                probability[index] = q_hangul * distribution.interval(low, high) + distribution.escape * q[index]
            probability[g714.LEGAL_HANGUL :] = q[g714.LEGAL_HANGUL :]
        else:
            assert distribution is not None
            previous_total = known_mass + escape_mass
            terminal_word = "".join(surface_parts)
            terminal_id = relation.word_to_id.get(terminal_word, OOV)
            terminal = q_hangul_start * distribution.point(terminal_id) if terminal_id >= 0 else 0.0
            for index in range(g714.LEGAL_HANGUL):
                character = legal_characters[index]
                program = prefix_program + g713.encode_variable(character)
                low, high = relation.prefix_interval(program)
                next_known = q_hangul_start * distribution.interval(low, high)
                next_escape = escape_mass * q[index]
                probability[index] = (next_known + next_escape) / previous_total
            probability[g714.LEGAL_HANGUL :] = (
                terminal * q[g714.LEGAL_HANGUL :] / q_nonhangul
                + escape_mass * q[g714.LEGAL_HANGUL :]
            ) / previous_total
        mass_error = abs(float(probability.sum()) - 1.0)
        mass_error_max = max(mass_error_max, q_error, mass_error)
        probability /= probability.sum()
        selected = int(np.argmax(probability)) if greedy else int(rng.choice(len(probability), p=probability))
        character = legal_characters[selected]
        generated.append(character)
        if not inside:
            if is_hangul(character):
                assert distribution is not None
                prefix_program = g713.encode_variable(character)
                surface_parts = [character]
                low, high = relation.prefix_interval(prefix_program)
                q_hangul_start = q_hangul
                known_mass = q_hangul_start * distribution.interval(low, high)
                escape_mass = distribution.escape * float(q[selected])
                inside = True
            else:
                if character in RESET_SYMBOLS:
                    history = ()
                distribution = None
        else:
            assert distribution is not None
            if is_hangul(character):
                prefix_program += g713.encode_variable(character)
                surface_parts.append(character)
                low, high = relation.prefix_interval(prefix_program)
                known_mass = q_hangul_start * distribution.interval(low, high)
                escape_mass *= float(q[selected])
            else:
                word = "".join(surface_parts)
                word_id = relation.word_to_id.get(word, OOV)
                history = update_history(history, word_id if word_id >= 0 else OOV)
                if character in RESET_SYMBOLS:
                    history = ()
                inside = False
                distribution = None
                prefix_program = ""
                surface_parts = []
                known_mass = 0.0
                escape_mass = 0.0
        rolling, bits_seen = append_program_state(
            rolling, bits_seen, int(legal_codes[selected]), int(legal_lengths[selected]),
        )
    return {
        "symbols": generated,
        "surface": "".join(generated),
        "symbol_count": len(generated),
        "legal_rate": 1.0,
        "mass_error_max": mass_error_max,
    }


def benchmark_relation_read(
    ids: np.ndarray,
    characters: list[str],
    relation: RelationModel,
    a: float,
    b: float,
    samples: int = 4096,
) -> dict[str, Any]:
    contexts = collect_known_contexts(ids, characters, relation, samples)
    timings: list[float] = []
    checksum = 0.0
    for history, target in contexts[:256]:
        checksum += make_distribution(relation, history, a, b).point(target)
    for history, target in contexts:
        started = time.perf_counter_ns()
        distribution = make_distribution(relation, history, a, b)
        checksum += distribution.point(target)
        timings.append((time.perf_counter_ns() - started) / 1_000.0)
    values = np.asarray(timings, dtype=np.float64)
    return {
        "samples": len(values),
        "p50_us": float(np.quantile(values, 0.50)) if len(values) else None,
        "p95_us": float(np.quantile(values, 0.95)) if len(values) else None,
        "checksum": checksum,
    }


def report_from_build(build: RelationBuildReport) -> dict[str, Any]:
    return {
        "vocabulary": build.vocabulary,
        "word_events": build.word_events,
        "oov_events": build.oov_events,
        "reset_events": build.reset_events,
        "compose": build.compose,
        "word_program_audit": build.word_program_audit,
        "files": build.files,
        "total_file_bytes": sum(build.files.values()),
        "elapsed_seconds": build.elapsed_seconds,
    }


def run_worker(args: argparse.Namespace) -> dict[str, Any]:
    overall_started = time.perf_counter()
    set_num_threads(args.threads)
    args.artifact_dir.mkdir(parents=True, exist_ok=False)
    stage_seconds: dict[str, float] = {}
    print("[RPC-1M] adapter regression", flush=True)
    adapter_regression = run_adapter_regression()
    if not adapter_regression["passed"]:
        return {
            "schema": SCHEMA,
            "status": "FATAL_IMPLEMENTATION_ADAPTER_REGRESSION",
            "adapter_regression": adapter_regression,
            "gpu_calls": 0,
            "elapsed_seconds_worker": time.perf_counter() - overall_started,
        }

    print("[RPC-1M] verifying input and streaming fixed slices", flush=True)
    stage = time.perf_counter()
    cache_sha = file_sha256(args.cache)
    if cache_sha != EXPECTED_CACHE_SHA256:
        raise RuntimeError(f"cache SHA mismatch: {cache_sha}")
    characters = read_characters(args.cache)
    if vocab_text_sha256(characters) != EXPECTED_VOCAB_TEXT_SHA256:
        raise RuntimeError("vocabulary SHA mismatch")
    train_ids = read_numeric_member_slice(args.cache, "train.npy", 0, args.train_symbols)
    base_count = args.train_symbols - args.calibration_symbols
    base_ids = train_ids[:base_count]
    calibration_ids = train_ids[base_count:]
    validation_ids = read_numeric_member_slice(
        args.cache, "val.npy", 2_000_000 - args.validation_symbols, args.validation_symbols,
    )
    slice_hashes = {
        "train_900k": array_sha256(base_ids),
        "cal_100k": array_sha256(calibration_ids),
        "train_1m": array_sha256(train_ids),
        "val_last_200k": array_sha256(validation_ids),
    }
    if slice_hashes != EXPECTED_SLICE_SHA256:
        raise RuntimeError(f"slice SHA mismatch: {slice_hashes}")
    stage_seconds["input"] = time.perf_counter() - stage

    true_codes, true_lengths, character_audit = g713.true_codewords(characters)
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    parents, edge_bits, depths, legal_terminals = trie
    token_terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    char_programs = [
        bits_for_code(int(true_codes[index]), int(true_lengths[index]))
        for index in range(len(characters))
    ]
    legal_characters = [chr(0xAC00 + index) for index in range(g714.LEGAL_HANGUL)] + characters[:13]
    if len(legal_characters) != len(legal_codes):
        raise AssertionError("legal character/code length mismatch")

    relation_root = args.artifact_dir / "relation"
    trace_root = args.artifact_dir / "traces"
    print("[RPC-1M] building calibration relation CSR", flush=True)
    stage = time.perf_counter()
    base_build = build_relation_artifact(
        base_ids, characters, true_codes, true_lengths, relation_root / "calibration_900k",
    )
    stage_seconds["relation_calibration"] = time.perf_counter() - stage

    print("[RPC-1M] building calibration fallback and exact 100K q trace", flush=True)
    stage = time.perf_counter()
    base_fallback_report, base_trace = build_and_trace_fallback(
        base_ids, calibration_ids, true_codes, true_lengths, token_terminals, trie,
        args.table_bits, None, trace_root, "calibration_100k",
    )
    stage_seconds["fallback_calibration"] = time.perf_counter() - stage
    gc.collect()

    print("[RPC-1M] calibrating d1 and d1+d2 raw-likelihood weights", flush=True)
    stage = time.perf_counter()
    base_relation = RelationModel.load(
        relation_root / "calibration_900k", characters, true_codes, true_lengths,
    )
    calibration = calibrate_read(
        calibration_ids, characters, char_programs, base_relation,
        base_trace[0], base_trace[1],
    )
    stage_seconds["scalar_calibration"] = time.perf_counter() - stage
    del base_relation, base_trace
    gc.collect()

    print("[RPC-1M] building final 1M relation CSR", flush=True)
    stage = time.perf_counter()
    final_build = build_relation_artifact(
        train_ids, characters, true_codes, true_lengths, relation_root / "final_1m",
    )
    stage_seconds["relation_final"] = time.perf_counter() - stage

    print("[RPC-1M] building final fallback and exact last-200K q trace", flush=True)
    stage = time.perf_counter()
    final_fallback_directory = args.artifact_dir / "fallback_final_1m"
    final_fallback_report, final_trace = build_and_trace_fallback(
        train_ids, validation_ids, true_codes, true_lengths, token_terminals, trie,
        args.table_bits, final_fallback_directory, trace_root, "validation_last_200k",
    )
    stage_seconds["fallback_final"] = time.perf_counter() - stage
    gc.collect()

    print("[RPC-1M] scoring four full raw-symbol arms", flush=True)
    stage = time.perf_counter()
    final_relation = RelationModel.load(
        relation_root / "final_1m", characters, true_codes, true_lengths,
    )
    arm_parameters = {
        "U": (0.0, 0.0),
        "D1_ARITH": (1.0, 0.0),
        "D1_LOG": (calibration["d1_log_a"], 0.0),
        "D1_D2_LOG": (calibration["d1_d2_log_a"], calibration["d1_d2_log_b"]),
    }
    scores: dict[str, Any] = {}
    for arm, (a, b) in arm_parameters.items():
        arm_started = time.perf_counter()
        scores[arm] = score_adapter(
            validation_ids, characters, char_programs, final_relation,
            final_trace[0], final_trace[1], a, b, True,
        )
        scores[arm]["a"] = a
        scores[arm]["b"] = b
        scores[arm]["elapsed_seconds"] = time.perf_counter() - arm_started
        print(f"[RPC-1M-SCORE] {arm} BPC={scores[arm]['bpc']:.6f}", flush=True)
    stage_seconds["adapter_scoring"] = time.perf_counter() - stage

    deltas = {
        "relation": scores["U"]["bpc"] - scores["D1_D2_LOG"]["bpc"],
        "d1": scores["U"]["bpc"] - scores["D1_LOG"]["bpc"],
        "d2": scores["D1_LOG"]["bpc"] - scores["D1_D2_LOG"]["bpc"],
        "d1_arith": scores["U"]["bpc"] - scores["D1_ARITH"]["bpc"],
    }

    print("[RPC-1M] representation invariance and relation-read benchmark", flush=True)
    stage = time.perf_counter()
    representation = representation_invariance_audit(
        validation_ids, characters, final_relation,
        calibration["d1_d2_log_a"], calibration["d1_d2_log_b"],
    )
    read_benchmark = benchmark_relation_read(
        validation_ids, characters, final_relation,
        calibration["d1_d2_log_a"], calibration["d1_d2_log_b"],
    )
    stage_seconds["representation_and_read_benchmark"] = time.perf_counter() - stage

    print("[RPC-1M] legal greedy and sampled generation", flush=True)
    stage = time.perf_counter()
    fallback = load_fallback(final_fallback_directory)
    greedy = generate_symbols(
        final_relation, characters, char_programs, legal_characters,
        legal_codes, legal_lengths, trie, fallback,
        calibration["d1_d2_log_a"], calibration["d1_d2_log_b"], True, SEED,
    )
    sampled = generate_symbols(
        final_relation, characters, char_programs, legal_characters,
        legal_codes, legal_lengths, trie, fallback,
        calibration["d1_d2_log_a"], calibration["d1_d2_log_b"], False, SEED + 1,
    )
    stage_seconds["generation"] = time.perf_counter() - stage

    score_gates = {
        arm: (
            row["symbols"] == args.validation_symbols
            and row["all_finite"]
            and row["minimum_target_probability"] > 0
            and row["mass_error_max"] <= 1.0e-10
            and row["direct_path_error_max"] <= 1.0e-10
            and row["partition_loss_error_bits"] <= 1.0e-9
        )
        for arm, row in scores.items()
    }
    gates = {
        "adapter_regression_20_of_20": adapter_regression["passed"] and adapter_regression["gate_count"] == 20,
        "input_hashes_exact": cache_sha == EXPECTED_CACHE_SHA256 and slice_hashes == EXPECTED_SLICE_SHA256,
        "character_roundtrip": character_audit["roundtrip_failures"] == 0,
        "legal_language_prefix_free": bool(legal_audit["prefix_free"]),
        "calibration_word_program_roundtrip": base_build.word_program_audit["word_program_roundtrip_failures"] == 0,
        "final_word_program_roundtrip": final_build.word_program_audit["word_program_roundtrip_failures"] == 0,
        "calibration_relation_compose_2_3_5": base_build.compose["all_exact"],
        "final_relation_compose_2_3_5": final_build.compose["all_exact"],
        "calibration_q_mass": base_fallback_report["q_normalization_error_max"] <= 1.0e-10,
        "final_q_mass": final_fallback_report["q_normalization_error_max"] <= 1.0e-10,
        "q_target_positive_finite": (
            base_fallback_report["q_target_min"] > 0
            and final_fallback_report["q_target_min"] > 0
            and base_fallback_report["q_target_all_finite"]
            and final_fallback_report["q_target_all_finite"]
        ),
        "calibration_finite": calibration["finite"],
        "all_four_arms_score_200k": all(score_gates.values()),
        "representation_leaf_probability": representation["maximum_leaf_probability_error"] <= 1.0e-12,
        "representation_known_nll": representation["maximum_nll_error"] <= 1.0e-12,
        "greedy_generation_legal_mass": greedy["legal_rate"] == 1.0 and greedy["mass_error_max"] <= 1.0e-10,
        "sampled_generation_legal_mass": sampled["legal_rate"] == 1.0 and sampled["mass_error_max"] <= 1.0e-10,
    }
    failed = [name for name, value in gates.items() if not value]
    if failed:
        status = "FATAL_IMPLEMENTATION"
    elif deltas["relation"] > 0:
        status = "FULL_LOOP_BASELINE_PASS__OWNERSHIP_PENDING"
    else:
        status = "FULL_LOOP_BASELINE_PASS__RELATION_LOCAL_NEGATIVE__NO_SCALE"
    deployed_files = {
        str(path.relative_to(args.artifact_dir)): path.stat().st_size
        for path in args.artifact_dir.rglob("*") if path.is_file()
    }
    result = {
        "schema": SCHEMA,
        "status": status,
        "scope": "natural 1M known-component full-loop baseline; no GLIM ownership or scale claim",
        "code_sha256": file_sha256(Path(__file__)),
        "configuration": {
            "cache": str(args.cache.resolve()),
            "train_symbols": args.train_symbols,
            "calibration_symbols": args.calibration_symbols,
            "validation_symbols": args.validation_symbols,
            "table_bits": args.table_bits,
            "threads": args.threads,
            "backoff_mass": BACKOFF_MASS,
            "maximum_word_symbols": MAX_WORD_SYMBOLS,
            "validation_rule": "frozen cache val[-200000:], cold start, cache symbols not Python string length",
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "provenance": {
            "cache_sha256": cache_sha,
            "slice_sha256": slice_hashes,
            "vocabulary_text_sha256": vocab_text_sha256(characters),
            "validation_unk_symbols": int(np.count_nonzero(validation_ids == 0)),
            "train_unk_symbols": int(np.count_nonzero(train_ids == 0)),
        },
        "adapter_regression": adapter_regression,
        "character_audit": character_audit,
        "legal_audit": legal_audit,
        "relation_build": {
            "calibration": report_from_build(base_build),
            "final": report_from_build(final_build),
        },
        "fallback": {
            "calibration": base_fallback_report,
            "final": final_fallback_report,
            "physical_hash_compose_claim": False,
        },
        "calibration": calibration,
        "scores": scores,
        "deltas_bpc": deltas,
        "representation_invariance": representation,
        "generation": {"greedy": greedy, "sampled": sampled},
        "read_benchmark": read_benchmark,
        "engineering": {
            "stage_seconds": stage_seconds,
            "q_validation_symbols_per_second": args.validation_symbols / max(final_fallback_report["elapsed_seconds"], 1.0e-9),
            "deployed_files": deployed_files,
            "artifact_bytes_before_worker_result": sum(deployed_files.values()),
            "trainable_scalar_parameters_selected_arm": 2,
            "external_ledger_separate_from_parameters": True,
            "energy": None,
        },
        "score_arm_gates": score_gates,
        "gates": gates,
        "failed_gates": failed,
        "local_quality": {
            name: "LOCAL_POSITIVE" if value > 0 else "LOCAL_NEGATIVE"
            for name, value in deltas.items()
        },
        "gpu_calls": 0,
        "elapsed_seconds_worker": time.perf_counter() - overall_started,
    }
    return result


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def process_memory(pid: int) -> tuple[int | None, int | None]:
    if sys.platform != "win32":
        return None, None
    process = ctypes.windll.kernel32.OpenProcess(0x1010, False, pid)
    if not process:
        return None, None
    try:
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb,
        )
        if not ok:
            return None, None
        return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
    finally:
        ctypes.windll.kernel32.CloseHandle(process)


def write_verdict(result_path: Path, payload: dict[str, Any]) -> Path:
    verdict_path = ROOT / "GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_VERDICT_2026-08-31.md"
    deltas = payload.get("deltas_bpc", {})
    supervisor = payload.get("supervisor", {})
    scores = payload.get("scores", {})
    lines = [
        "# GLIM4-P/RPC 자연 1M full-loop 판정",
        "",
        "날짜: 2026-08-31  ",
        f"판정: `{payload.get('status', 'UNKNOWN')}`",
        "",
        "## 핵심 결과",
        "",
        f"- U BPC: `{scores.get('U', {}).get('bpc')}`",
        f"- D1+D2 log BPC: `{scores.get('D1_D2_LOG', {}).get('bpc')}`",
        f"- relation delta BPC: `{deltas.get('relation')}`",
        f"- validation scored symbols: `{scores.get('D1_D2_LOG', {}).get('symbols')}`",
        f"- failed implementation gates: `{payload.get('failed_gates', [])}`",
        f"- peak working set: `{supervisor.get('peak_working_set_bytes')}` B",
        f"- artifact bytes: `{supervisor.get('artifact_bytes')}` B",
        f"- wall time: `{supervisor.get('elapsed_seconds')}` s",
        "- GPU calls: `0`",
        "",
        "## 주장 경계",
        "",
        "이 실행은 자연 1M full-loop correctness와 generic relation delta만 판정한다. ",
        "matched native-q/engineering control, GLIM 소유권, scale, Transformer 경쟁력은 미확인이다.",
        "",
        "## 증거",
        "",
        f"- result SHA-256: `{file_sha256(result_path)}`",
        f"- code SHA-256: `{payload.get('code_sha256')}`",
    ]
    if verdict_path.exists():
        raise FileExistsError(f"refusing to overwrite {verdict_path}")
    verdict_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return verdict_path


def worker_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
        "--cache", str(args.cache),
        "--train-symbols", str(args.train_symbols),
        "--calibration-symbols", str(args.calibration_symbols),
        "--validation-symbols", str(args.validation_symbols),
        "--table-bits", str(args.table_bits),
        "--threads", str(args.threads),
        "--max-peak-working-set-bytes", str(args.max_peak_working_set_bytes),
        "--max-wall-seconds", str(args.max_wall_seconds),
        "--artifact-dir", str(args.artifact_dir),
        "--result", str(args.result),
        "--worker",
    ]


def run_supervisor(args: argparse.Namespace) -> int:
    verdict = ROOT / "GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_VERDICT_2026-08-31.md"
    for path in (args.result, args.artifact_dir, verdict):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    started = time.perf_counter()
    process = subprocess.Popen(worker_command(args))
    peak = 0
    stop_reason: str | None = None
    while process.poll() is None:
        working, observed_peak = process_memory(process.pid)
        if observed_peak is not None:
            peak = max(peak, observed_peak)
        elif working is not None:
            peak = max(peak, working)
        elapsed = time.perf_counter() - started
        if peak > args.max_peak_working_set_bytes:
            stop_reason = "peak_working_set_limit"
        elif elapsed > args.max_wall_seconds:
            stop_reason = "wall_time_limit"
        if stop_reason is not None:
            process.terminate()
            break
        time.sleep(0.25)
    exit_code = process.wait()
    elapsed = time.perf_counter() - started
    worker_result = args.artifact_dir / "worker_result.json"
    if worker_result.exists():
        payload = json.loads(worker_result.read_text(encoding="utf-8"))
    else:
        payload = {
            "schema": SCHEMA,
            "status": "LOCAL_FAIL_RESOURCE_STOP" if stop_reason else "FATAL_WORKER_NO_RESULT",
            "failed_gates": [stop_reason or f"worker_exit_{exit_code}"],
            "gpu_calls": 0,
        }
    total_artifact_bytes = artifact_bytes(args.artifact_dir)
    resource_gates = {
        "peak_working_set_within_limit": peak <= args.max_peak_working_set_bytes,
        "wall_time_within_limit": elapsed <= args.max_wall_seconds,
        "artifact_bytes_within_limit": total_artifact_bytes <= 536_870_912,
    }
    if stop_reason or not all(resource_gates.values()):
        payload["status"] = "LOCAL_FAIL_RESOURCE"
    payload["resource_gates"] = resource_gates
    payload["supervisor"] = {
        "worker_exit_code": exit_code,
        "stop_reason": stop_reason,
        "peak_working_set_bytes": peak or None,
        "elapsed_seconds": elapsed,
        "artifact_bytes": total_artifact_bytes,
        "maximum_peak_working_set_bytes": args.max_peak_working_set_bytes,
        "maximum_wall_seconds": args.max_wall_seconds,
        "maximum_artifact_bytes": 536_870_912,
    }
    write_json_once(args.result, payload)
    verdict_path = write_verdict(args.result, payload)
    print(f"[RPC-1M-RESULT] {payload['status']}", flush=True)
    print(f"[RPC-1M-SAVE] {args.result.resolve()}", flush=True)
    print(f"[RPC-1M-VERDICT] {verdict_path.resolve()}", flush=True)
    return 1 if payload["status"].startswith("FATAL") or payload["status"] == "LOCAL_FAIL_RESOURCE" else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--train-symbols", type=int, required=True)
    parser.add_argument("--calibration-symbols", type=int, required=True)
    parser.add_argument("--validation-symbols", type=int, required=True)
    parser.add_argument("--table-bits", type=int, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--max-peak-working-set-bytes", type=int, required=True)
    parser.add_argument("--max-wall-seconds", type=int, required=True)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    expected = (1_000_000, 100_000, 200_000, 24, 8, 1_342_177_280, 10_800)
    observed = (
        args.train_symbols, args.calibration_symbols, args.validation_symbols,
        args.table_bits, args.threads, args.max_peak_working_set_bytes, args.max_wall_seconds,
    )
    if observed != expected:
        raise SystemExit(f"arguments differ from preregistration: {observed}")
    if args.result.resolve() != (ROOT / "GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_RESULT_20260831.json").resolve():
        raise SystemExit("result path differs from preregistration")
    if args.artifact_dir.resolve() != (ROOT / "GLIM4_P_RPC_NATURAL_1M_FULL_LOOP_ARTIFACTS_20260831").resolve():
        raise SystemExit("artifact path differs from preregistration")
    return args


def main() -> None:
    args = parse_args()
    if args.worker:
        worker_result = args.artifact_dir / "worker_result.json"
        try:
            payload = run_worker(args)
        except Exception as error:
            if not args.artifact_dir.exists():
                args.artifact_dir.mkdir(parents=True, exist_ok=False)
            payload = {
                "schema": SCHEMA,
                "status": "FATAL_WORKER_EXCEPTION",
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
                "code_sha256": file_sha256(Path(__file__)),
                "gpu_calls": 0,
            }
        write_json_once(worker_result, payload)
        if payload["status"].startswith("FATAL"):
            raise SystemExit(1)
    else:
        raise SystemExit(run_supervisor(args))


if __name__ == "__main__":
    main()
