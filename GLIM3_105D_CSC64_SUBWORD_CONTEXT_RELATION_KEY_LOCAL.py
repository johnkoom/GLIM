#!/usr/bin/env python3
"""GLIM3 105D: CSC64 subword-context relation key.

Build a deterministic, bounded, three-pass corpus graph over exact two-Hangul
atoms.  Adjacent exact-word contexts are compressed into one 64-bit key with
integer qPPMI-weighted BLAKE2b coordinates.  Event predicates and template-
stripped relation queries are composed into packed 64-bit phrase keys and
matched with one uint64 XNOR+popcount.

This experiment performs no backward pass, optimizer step, float inference,
external embedding, vocabulary-pair scan, or persistent logit addition.
Fresh sealed relation families stay locked unless the explicit review token is
provided.  A dev pass remains a structural MATCH result, not a generation or
world-best-latency claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import threading
import time
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as exact104a
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as context104c
import GLIM3_105B_FROZEN_RELATION_SIGNAL_PROBE_LADDER_LOCAL as relation105b


CODE_VERSION = "GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL"
DEFAULT_CORPUS = exact104a.DEFAULT_CORPUS
DEFAULT_RESULTS = Path("glim3_105d_csc64_subword_context_relation_key_dev_results.json")
EXPERIMENT_CARD_PATH = Path("GLIM3_105D_실험카드.md")

SEED = 105_4101
HASH_SEEDS = (105_4111, 105_4112, 105_4113, 105_4114, 105_4115)
TRAIN_CHARS = 25_000_000
REGISTERED_CORPUS_SHA256 = (
    "7cdac3789c601da16d613b6999df7ca852e6aa261c43fc2df25afb20c00d54cf"
)
MAX_ATOMS = 65_535
TOP_K = 16
MIN_SUPPORT = 4
MAX_ATOMS_PER_WORD = 8
MAX_PHRASE_WORDS = 6
MAX_PHRASE_LOOKUPS = 48
CONTEXT_CONTROL_REPEATS = 32
ATOM_CONTROL_REPEATS = 32
BOOTSTRAP_SAMPLES = 2_000
DEFAULT_PROFILE_CHARS = 1_000_000
MAX_PROFILE_CHARS = 5_000_000
COUNT_MAX = (1 << 16) - 1
KEY_BITS = 64
KEY_MASK = (1 << KEY_BITS) - 1
CONTEXT_FEATURE_BIN_WIDTH = 4
SEALED_REVIEW_TOKEN = "MAIN_AGENT_REVIEWED_GLIM3_105D"

DIRECTION_LEFT = 0
DIRECTION_RIGHT = 1
DIRECTION_NAMES = {DIRECTION_LEFT: "left", DIRECTION_RIGHT: "right"}
QUERY_TEMPLATE = "사람은"


# The 105B sealed families were inspected while choosing the atom policy, so
# they are audit_holdout only.  These declarations were created after the 105D
# card/atom policy was locked and remain completely untouched by the corpus,
# coverage, key and score paths until the explicit review token is supplied.
FRESH_SEALED_105D_FAMILIES = (
    relation105b.rf("reward", "보상했다", "보상받았다", "보상한 사람은 ", "수고의 대가를 준 사람은 ", "보상받은 사람은 ", "수고의 대가를 받은 사람은 "),
    relation105b.rf("sponsor", "후원했다", "후원받았다", "후원한 사람은 ", "활동 비용을 보탠 사람은 ", "후원받은 사람은 ", "활동 비용을 받은 사람은 "),
    relation105b.rf("warn", "경고했다", "경고받았다", "경고한 사람은 ", "위험을 미리 알린 사람은 ", "경고받은 사람은 ", "위험을 미리 들은 사람은 "),
    relation105b.rf("elect", "선출했다", "선출되었다", "선출한 사람은 ", "대표로 뽑은 사람은 ", "선출된 사람은 ", "대표로 뽑힌 사람은 "),
    relation105b.rf("release", "석방했다", "석방되었다", "석방한 사람은 ", "갇힌 이를 풀어 준 사람은 ", "석방된 사람은 ", "갇힌 곳에서 풀려난 사람은 "),
    relation105b.rf("betray", "배신했다", "배신당했다", "배신한 사람은 ", "믿음을 저버린 사람은 ", "배신당한 사람은 ", "믿음을 저버림당한 사람은 "),
    relation105b.rf("compensate", "배상했다", "배상받았다", "배상한 사람은 ", "손해를 물어 준 사람은 ", "배상받은 사람은 ", "손해를 돌려받은 사람은 "),
    relation105b.rf("nominate", "지명했다", "지명되었다", "지명한 사람은 ", "후보로 꼽은 사람은 ", "지명된 사람은 ", "후보로 꼽힌 사람은 "),
    relation105b.rf("adopt", "입양했다", "입양되었다", "입양한 사람은 ", "가족으로 맞은 사람은 ", "입양된 사람은 ", "새 가족을 얻은 사람은 "),
    relation105b.rf("commend", "표창했다", "표창받았다", "표창한 사람은 ", "공로를 높이 산 사람은 ", "표창받은 사람은 ", "공로를 인정받은 사람은 "),
    relation105b.rf("delegate", "위임했다", "위임받았다", "위임한 사람은 ", "권한을 맡긴 사람은 ", "위임받은 사람은 ", "권한을 넘겨받은 사람은 "),
    relation105b.rf("discipline", "징계했다", "징계받았다", "징계한 사람은 ", "잘못에 책임을 물은 사람은 ", "징계받은 사람은 ", "잘못의 책임을 진 사람은 "),
)

FRESH_SEALED_105D_ENTITIES = (
    "겨레", "누리", "도담", "로운", "미르", "하람", "샘", "솔", "으뜸", "찬솔",
    "푸름", "해솔", "가온", "다온", "라미", "마음", "별하", "새론", "윤슬", "해든",
)


@dataclass(frozen=True)
class AtomSpec:
    text: str
    length: int
    singleton_boundary: bool
    address: bytes


@dataclass(frozen=True)
class ContextFeature:
    direction: int
    context_id: int
    exact_count: int
    qppmi: int


@dataclass(frozen=True)
class EvaluationRow:
    family: str
    query_family: str
    voice: str
    style: str
    label: int
    event_phrase: str
    query_phrase: str
    semantic_near_negative: bool = False


@dataclass(frozen=True)
class PhraseAtoms:
    text: str
    atom_ids: tuple[int, ...]
    atom_weights: tuple[int, ...]
    raw_atom_addresses: tuple[bytes, ...]
    words: tuple[str, ...]
    valid: bool
    lookup_count: int


@dataclass(frozen=True)
class PhraseKey:
    reference_bits: np.ndarray
    packed: int
    valid: bool
    lookup_count: int


@dataclass
class CorpusGraph:
    words: list[str]
    word_addresses: list[bytes]
    word_to_id: dict[str, int]
    word_frequencies: np.ndarray
    total_words: int
    atoms: list[AtomSpec]
    atom_to_id: dict[bytes, int]
    atom_support: np.ndarray
    total_atom_occurrences: int
    word_atom_ids: list[tuple[int, ...]]
    atom_features: list[tuple[ContextFeature, ...]]
    atom_valid: np.ndarray
    atom_feature_counts: np.ndarray
    exact_word_selected: np.ndarray
    exact_word_features: dict[int, tuple[ContextFeature, ...]]
    exact_word_valid: np.ndarray
    corpus_stats: dict[str, Any]


@dataclass
class RelationRowPlan:
    rows_by_split: dict[str, list[EvaluationRow]]
    lofo_train_rows: dict[str, list[EvaluationRow]]
    audit: dict[str, Any]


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


def frequency_bin(count: int) -> int:
    return int(math.log2(max(1, int(count))))


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def atom_address(text: str, singleton_boundary: bool) -> bytes:
    if singleton_boundary and len(text) != 1:
        raise ValueError("boundary singleton atom must contain one character")
    if not singleton_boundary and len(text) != 2:
        raise ValueError("ordinary CSC64 atom must contain two characters")
    tag = b"S" if singleton_boundary else b"B"
    return tag + exact104a.exact_word_address(text)


def atom_candidates(word: str) -> list[AtomSpec]:
    if not word:
        return []
    if len(word) == 1:
        return [AtomSpec(word, 1, True, atom_address(word, True))]
    ordered: list[AtomSpec] = []
    seen: set[bytes] = set()
    for index in range(len(word) - 1):
        text = word[index : index + 2]
        address = atom_address(text, False)
        if address in seen:
            continue
        seen.add(address)
        ordered.append(AtomSpec(text, 2, False, address))
    if len(ordered) <= MAX_ATOMS_PER_WORD:
        return ordered
    boundary = [ordered[0]]
    if ordered[-1].address != ordered[0].address:
        boundary.append(ordered[-1])
    boundary_addresses = {atom.address for atom in boundary}
    interior = sorted(
        (atom for atom in ordered if atom.address not in boundary_addresses),
        key=lambda atom: atom.address,
    )
    selected = boundary + interior[: MAX_ATOMS_PER_WORD - len(boundary)]
    if len(selected) != MAX_ATOMS_PER_WORD:
        raise AssertionError("bounded atom selection did not return exactly eight")
    return selected


def phrase_words(phrase: str) -> tuple[str, ...]:
    words = tuple(
        event for event in exact104a.token_events(phrase) if event is not None
    )
    if len(words) > MAX_PHRASE_WORDS:
        raise ValueError(f"phrase exceeds six-word cap: {phrase!r}")
    return words


def strip_query_template(query: str) -> str:
    cleaned = query.strip()
    if not cleaned.endswith(QUERY_TEMPLATE):
        raise ValueError(f"registered actor query lacks 사람은 template: {query!r}")
    cleaned = cleaned[: -len(QUERY_TEMPLATE)].rstrip()
    if not cleaned or QUERY_TEMPLATE in phrase_words(cleaned):
        raise AssertionError("query template leaked into relation phrase")
    return cleaned


def exact_sequence_address(text: str) -> bytes:
    words = phrase_words(text)
    payload = bytearray(len(words).to_bytes(1, "little"))
    for word in words:
        address = exact104a.exact_word_address(word)
        payload.extend(len(address).to_bytes(2, "little"))
        payload.extend(address)
    return bytes(payload)


def read_train_region(corpus_path: Path, train_chars: int) -> str:
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(train_chars + 1)
    if len(text) < train_chars:
        raise RuntimeError(
            f"corpus region too short: {len(text):,} < {train_chars:,}"
        )
    train_end = text.rfind("\n", 0, train_chars)
    if train_end < int(train_chars * 0.95):
        train_end = train_chars
    return text[:train_end]


def current_process_rss() -> int | None:
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None


def build_pass1(
    text: str,
) -> tuple[
    list[str],
    list[bytes],
    dict[str, int],
    np.ndarray,
    int,
    list[AtomSpec],
    dict[bytes, int],
    np.ndarray,
    int,
    list[tuple[int, ...]],
    np.ndarray,
    dict[str, Any],
]:
    counts, total_words, boundaries = exact104a.word_frequencies(text)
    address_by_word = {word: exact104a.exact_word_address(word) for word in counts}
    words = sorted(counts, key=lambda word: address_by_word[word])
    word_addresses = [address_by_word[word] for word in words]
    if len(set(word_addresses)) != len(word_addresses):
        raise AssertionError("exact word address collision in corpus vocabulary")
    word_to_id = {word: index for index, word in enumerate(words)}
    word_frequencies = np.asarray([counts[word] for word in words], dtype=np.int64)

    support: Counter[bytes] = Counter()
    atom_specs: dict[bytes, AtomSpec] = {}
    total_atom_occurrences = 0
    for word, count in counts.items():
        atoms = atom_candidates(word)
        total_atom_occurrences += count * len(atoms)
        for atom in atoms:
            atom_specs[atom.address] = atom
            support[atom.address] += count
    eligible = [
        atom_specs[address]
        for address, count in support.items()
        if count >= MIN_SUPPORT
    ]
    eligible.sort(key=lambda atom: (-support[atom.address], atom.address))
    atoms = eligible[:MAX_ATOMS]
    atom_to_id = {atom.address: index for index, atom in enumerate(atoms)}
    atom_support = np.asarray(
        [support[atom.address] for atom in atoms], dtype=np.int64
    )
    word_atom_ids = []
    for word in words:
        word_atom_ids.append(
            tuple(
                atom_to_id[atom.address]
                for atom in atom_candidates(word)
                if atom.address in atom_to_id
            )
        )
    selected_exact_words = set(exact104a.select_vocabulary(counts))
    exact_word_selected = np.asarray(
        [word in selected_exact_words for word in words], dtype=np.bool_
    )
    return (
        words,
        word_addresses,
        word_to_id,
        word_frequencies,
        total_words,
        atoms,
        atom_to_id,
        atom_support,
        total_atom_occurrences,
        word_atom_ids,
        exact_word_selected,
        {
            "pass1_words": total_words,
            "pass1_boundaries": boundaries,
            "exact_word_types": len(words),
            "raw_atom_types": len(support),
            "support_eligible_atom_types": len(eligible),
            "selected_atom_types": len(atoms),
            "atom_cap_applied": len(eligible) > MAX_ATOMS,
            "total_atom_occurrences": total_atom_occurrences,
            "exact_word_anchor_types": int(exact_word_selected.sum()),
        },
    )


def counter_for(
    rows: dict[int, exact104a.BoundedTopKCounter], source: int
) -> exact104a.BoundedTopKCounter:
    counter = rows.get(source)
    if counter is None:
        counter = exact104a.BoundedTopKCounter(TOP_K)
        rows[source] = counter
    return counter


def adjacent_word_pairs(
    text: str, word_to_id: dict[str, int]
) -> Iterator[tuple[int, int]]:
    previous: int | None = None
    for event in exact104a.token_events(text):
        if event is None:
            previous = None
            continue
        current = word_to_id.get(event)
        if current is None:
            previous = None
            continue
        if previous is not None:
            yield previous, current
        previous = current


def build_pass2_candidates(
    text: str,
    word_to_id: dict[str, int],
    word_atom_ids: list[tuple[int, ...]],
    exact_word_selected: np.ndarray,
) -> tuple[
    dict[int, exact104a.BoundedTopKCounter],
    dict[int, exact104a.BoundedTopKCounter],
    dict[int, exact104a.BoundedTopKCounter],
    dict[int, exact104a.BoundedTopKCounter],
    dict[str, Any],
]:
    atom_left: dict[int, exact104a.BoundedTopKCounter] = {}
    atom_right: dict[int, exact104a.BoundedTopKCounter] = {}
    word_left: dict[int, exact104a.BoundedTopKCounter] = {}
    word_right: dict[int, exact104a.BoundedTopKCounter] = {}
    transitions = 0
    atom_updates = 0
    exact_word_updates = 0
    for left_word, right_word in adjacent_word_pairs(text, word_to_id):
        transitions += 1
        for atom_id in word_atom_ids[left_word]:
            counter_for(atom_right, atom_id).update(right_word)
            atom_updates += 1
        for atom_id in word_atom_ids[right_word]:
            counter_for(atom_left, atom_id).update(left_word)
            atom_updates += 1
        if exact_word_selected[left_word] and exact_word_selected[right_word]:
            counter_for(word_right, left_word).update(right_word)
            counter_for(word_left, right_word).update(left_word)
            exact_word_updates += 2
    for rows in (atom_left, atom_right, word_left, word_right):
        if any(len(counter.data) > TOP_K for counter in rows.values()):
            raise AssertionError("Space-Saving row exceeded top-K")
    return atom_left, atom_right, word_left, word_right, {
        "pass2_adjacent_transitions": transitions,
        "pass2_atom_context_updates": atom_updates,
        "pass2_exact_word_context_updates": exact_word_updates,
        "pass2_atom_candidate_edges": sum(
            len(counter.data) for rows in (atom_left, atom_right) for counter in rows.values()
        ),
        "pass2_exact_word_candidate_edges": sum(
            len(counter.data) for rows in (word_left, word_right) for counter in rows.values()
        ),
    }


def increment_candidate(
    exact_rows: dict[int, dict[int, int]],
    candidates: dict[int, exact104a.BoundedTopKCounter],
    source: int,
    context: int,
) -> None:
    candidate = candidates.get(source)
    if candidate is None or context not in candidate.data:
        return
    row = exact_rows.setdefault(source, {})
    row[context] = min(COUNT_MAX, row.get(context, 0) + 1)


def build_pass3_features(
    text: str,
    word_to_id: dict[str, int],
    word_atom_ids: list[tuple[int, ...]],
    exact_word_selected: np.ndarray,
    atom_count: int,
    word_count: int,
    atom_left_candidates: dict[int, exact104a.BoundedTopKCounter],
    atom_right_candidates: dict[int, exact104a.BoundedTopKCounter],
    word_left_candidates: dict[int, exact104a.BoundedTopKCounter],
    word_right_candidates: dict[int, exact104a.BoundedTopKCounter],
) -> tuple[
    list[tuple[ContextFeature, ...]],
    np.ndarray,
    np.ndarray,
    dict[int, tuple[ContextFeature, ...]],
    np.ndarray,
    dict[str, Any],
]:
    atom_exact = ({}, {})
    word_exact = ({}, {})
    # PPMI denominators are exact atom-update statistics, not word frequency
    # and not per-lane substitutes.  Direction is part of the context column.
    atom_row_totals = np.zeros(atom_count, dtype=np.int64)
    atom_column_totals = np.zeros((2, word_count), dtype=np.int64)
    atom_update_total = 0
    word_row_totals = np.zeros(word_count, dtype=np.int64)
    word_column_totals = np.zeros((2, word_count), dtype=np.int64)
    word_update_total = 0
    transitions = 0
    for left_word, right_word in adjacent_word_pairs(text, word_to_id):
        transitions += 1
        for atom_id in word_atom_ids[left_word]:
            atom_row_totals[atom_id] += 1
            atom_column_totals[DIRECTION_RIGHT, right_word] += 1
            atom_update_total += 1
            increment_candidate(
                atom_exact[DIRECTION_RIGHT],
                atom_right_candidates,
                atom_id,
                right_word,
            )
        for atom_id in word_atom_ids[right_word]:
            atom_row_totals[atom_id] += 1
            atom_column_totals[DIRECTION_LEFT, left_word] += 1
            atom_update_total += 1
            increment_candidate(
                atom_exact[DIRECTION_LEFT],
                atom_left_candidates,
                atom_id,
                left_word,
            )
        if exact_word_selected[left_word] and exact_word_selected[right_word]:
            word_row_totals[left_word] += 1
            word_column_totals[DIRECTION_RIGHT, right_word] += 1
            word_update_total += 1
            increment_candidate(
                word_exact[DIRECTION_RIGHT],
                word_right_candidates,
                left_word,
                right_word,
            )
            word_row_totals[right_word] += 1
            word_column_totals[DIRECTION_LEFT, left_word] += 1
            word_update_total += 1
            increment_candidate(
                word_exact[DIRECTION_LEFT],
                word_left_candidates,
                right_word,
                left_word,
            )

    atom_features: list[tuple[ContextFeature, ...]] = []
    atom_feature_counts = np.zeros(atom_count, dtype=np.int16)
    for atom_id in range(atom_count):
        features = []
        for direction in (DIRECTION_LEFT, DIRECTION_RIGHT):
            for context_id, count in sorted(
                atom_exact[direction].get(atom_id, {}).items()
            ):
                weight = context104c.quantized_ppmi(
                    count,
                    int(atom_update_total),
                    int(atom_row_totals[atom_id]),
                    int(atom_column_totals[direction, context_id]),
                )
                if weight:
                    features.append(
                        ContextFeature(direction, context_id, count, weight)
                    )
        if len(features) > 2 * TOP_K:
            raise AssertionError("atom exact recount exceeded two direction lanes")
        atom_features.append(tuple(features))
        atom_feature_counts[atom_id] = len(features)
    # The per-seed accumulator L1 condition is added while compiling keys.
    atom_valid = atom_feature_counts >= 4

    exact_word_features: dict[int, tuple[ContextFeature, ...]] = {}
    exact_word_valid = np.zeros(word_count, dtype=np.bool_)
    for word_id in np.flatnonzero(exact_word_selected):
        features = []
        for direction in (DIRECTION_LEFT, DIRECTION_RIGHT):
            for context_id, count in sorted(
                word_exact[direction].get(int(word_id), {}).items()
            ):
                weight = context104c.quantized_ppmi(
                    count,
                    int(word_update_total),
                    int(word_row_totals[word_id]),
                    int(word_column_totals[direction, context_id]),
                )
                if weight:
                    features.append(
                        ContextFeature(direction, context_id, count, weight)
                    )
        exact_word_features[int(word_id)] = tuple(features)
        exact_word_valid[word_id] = len(features) >= 4
    atom_edge_count = int(atom_feature_counts.sum())
    word_edge_count = sum(len(features) for features in exact_word_features.values())
    return (
        atom_features,
        atom_valid,
        atom_feature_counts,
        exact_word_features,
        exact_word_valid,
        {
            "pass3_adjacent_transitions": transitions,
            "pass3_atom_context_update_N": int(atom_update_total),
            "pass3_exact_word_context_update_N": int(word_update_total),
            "ppmi_row_total_source": "exact atom update count across both direction lanes",
            "ppmi_column_identity": "(direction, exact context word address)",
            "atom_positive_qppmi_edges": atom_edge_count,
            "exact_word_positive_qppmi_edges": word_edge_count,
            "atom_valid_count": int(atom_valid.sum()),
            "exact_word_valid_count": int(exact_word_valid.sum()),
            "atom_packed_graph_payload_bytes_id32_count16_weight4_direction2": atom_edge_count
            * 8,
            "atom_graph_payload_under_16_mib": atom_edge_count * 8 < 16 * 1024 * 1024,
        },
    )


def build_corpus_graph(text: str) -> CorpusGraph:
    started = time.perf_counter()
    pass1_started = time.perf_counter()
    (
        words,
        word_addresses,
        word_to_id,
        word_frequencies,
        total_words,
        atoms,
        atom_to_id,
        atom_support,
        total_atom_occurrences,
        word_atom_ids,
        exact_word_selected,
        pass1_stats,
    ) = build_pass1(text)
    pass1_seconds = time.perf_counter() - pass1_started
    print(
        f"[105D-PASS1] words={total_words:,} word_types={len(words):,} "
        f"atoms={len(atoms):,}/{pass1_stats['raw_atom_types']:,}"
    )
    pass2_started = time.perf_counter()
    (
        atom_left,
        atom_right,
        word_left,
        word_right,
        pass2_stats,
    ) = build_pass2_candidates(
        text, word_to_id, word_atom_ids, exact_word_selected
    )
    pass2_seconds = time.perf_counter() - pass2_started
    print(
        f"[105D-PASS2] transitions={pass2_stats['pass2_adjacent_transitions']:,} "
        f"atom_candidates={pass2_stats['pass2_atom_candidate_edges']:,}"
    )
    pass3_started = time.perf_counter()
    (
        atom_features,
        atom_valid,
        atom_feature_counts,
        exact_word_features,
        exact_word_valid,
        pass3_stats,
    ) = build_pass3_features(
        text,
        word_to_id,
        word_atom_ids,
        exact_word_selected,
        len(atoms),
        len(words),
        atom_left,
        atom_right,
        word_left,
        word_right,
    )
    pass3_seconds = time.perf_counter() - pass3_started
    print(
        f"[105D-PASS3] atom_edges={pass3_stats['atom_positive_qppmi_edges']:,} "
        f"valid={pass3_stats['atom_valid_count']:,}"
    )
    corpus_stats = {
        **pass1_stats,
        **pass2_stats,
        **pass3_stats,
        "pass1_seconds": pass1_seconds,
        "pass2_seconds": pass2_seconds,
        "pass3_seconds": pass3_seconds,
        "three_pass_elapsed_seconds": time.perf_counter() - started,
        "passes": 3,
        "sequence_complexity": "O(tokens * 8)",
        "vocabulary_pair_matrix": False,
        "global_pair_scan": False,
    }
    return CorpusGraph(
        words=words,
        word_addresses=word_addresses,
        word_to_id=word_to_id,
        word_frequencies=word_frequencies,
        total_words=total_words,
        atoms=atoms,
        atom_to_id=atom_to_id,
        atom_support=atom_support,
        total_atom_occurrences=total_atom_occurrences,
        word_atom_ids=word_atom_ids,
        atom_features=atom_features,
        atom_valid=atom_valid,
        atom_feature_counts=atom_feature_counts,
        exact_word_selected=exact_word_selected,
        exact_word_features=exact_word_features,
        exact_word_valid=exact_word_valid,
        corpus_stats=corpus_stats,
    )


def alternating_tie_mask(seed: int) -> int:
    return 0xAAAAAAAAAAAAAAAA if seed & 1 else 0x5555555555555555


def context_hash(direction: int, address: bytes, seed: int) -> int:
    payload = bytes((direction,)) + address
    digest = hashlib.blake2b(
        payload,
        digest_size=8,
        key=int(seed).to_bytes(8, "little", signed=False),
        person=b"GLIM105DCTX",
    ).digest()
    return int.from_bytes(digest, "little")


def used_contexts(graph: CorpusGraph) -> dict[int, set[int]]:
    result = {DIRECTION_LEFT: set(), DIRECTION_RIGHT: set()}
    for rows in (graph.atom_features, graph.exact_word_features.values()):
        iterable: Iterable[tuple[ContextFeature, ...]] = rows
        for features in iterable:
            for feature in features:
                result[feature.direction].add(feature.context_id)
    return result


def build_context_hash_arrays(
    graph: CorpusGraph, hash_seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    hashes = np.zeros((2, len(graph.words)), dtype=np.uint64)
    collision_map: dict[int, tuple[int, bytes]] = {}
    collisions = []
    contexts = used_contexts(graph)
    for direction in (DIRECTION_LEFT, DIRECTION_RIGHT):
        for context_id in sorted(contexts[direction]):
            address = graph.word_addresses[context_id]
            value = context_hash(direction, address, hash_seed)
            prior = collision_map.get(value)
            payload = (direction, address)
            if prior is not None and prior != payload:
                collisions.append((prior, payload, value))
            collision_map[value] = payload
            hashes[direction, context_id] = value
    return hashes, {
        "hash_seed": hash_seed,
        "hashed_context_identities": len(collision_map),
        "context_hash_collisions": len(collisions),
        "valid_seed": not collisions,
    }


def reference_weighted_accumulator(
    features: tuple[ContextFeature, ...],
    hashes: np.ndarray,
    context_mapping: np.ndarray | None = None,
) -> np.ndarray:
    accumulator = np.zeros(KEY_BITS, dtype=np.int32)
    for feature in features:
        context_id = (
            feature.context_id
            if context_mapping is None
            else int(context_mapping[feature.direction, feature.context_id])
        )
        value = int(hashes[feature.direction, context_id])
        bits = np.unpackbits(
            np.frombuffer(value.to_bytes(8, "little"), dtype=np.uint8),
            bitorder="little",
        ).astype(np.int16)
        accumulator += feature.qppmi * (bits * 2 - 1)
    return accumulator


def reference_weighted_key(
    features: tuple[ContextFeature, ...],
    hashes: np.ndarray,
    tie_mask: int,
    context_mapping: np.ndarray | None = None,
) -> np.ndarray:
    accumulator = reference_weighted_accumulator(
        features, hashes, context_mapping
    )
    tie_bits = np.unpackbits(
        np.frombuffer(tie_mask.to_bytes(8, "little"), dtype=np.uint8),
        bitorder="little",
    ).astype(np.bool_)
    return (accumulator > 0) | ((accumulator == 0) & tie_bits)


def packed_weighted_key(
    features: tuple[ContextFeature, ...],
    hashes: np.ndarray,
    tie_mask: int,
    context_mapping: np.ndarray | None = None,
) -> int:
    positive_weight = [0] * KEY_BITS
    total_weight = 0
    for feature in features:
        context_id = (
            feature.context_id
            if context_mapping is None
            else int(context_mapping[feature.direction, feature.context_id])
        )
        value = int(hashes[feature.direction, context_id])
        weight = int(feature.qppmi)
        total_weight += weight
        while value:
            lowest = value & -value
            bit = lowest.bit_length() - 1
            positive_weight[bit] += weight
            value ^= lowest
    packed = 0
    for bit, positive in enumerate(positive_weight):
        signed = 2 * positive - total_weight
        if signed > 0 or (signed == 0 and ((tie_mask >> bit) & 1)):
            packed |= 1 << bit
    return packed


def build_unit_keys(
    graph: CorpusGraph,
    hashes: np.ndarray,
    hash_seed: int,
) -> tuple[
    np.ndarray,
    dict[int, int],
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    tie_mask = alternating_tie_mask(hash_seed)
    atom_keys = np.zeros(len(graph.atoms), dtype=np.uint64)
    atom_seed_valid = np.zeros(len(graph.atoms), dtype=np.bool_)
    mismatch = 0
    atom_l1 = np.zeros(len(graph.atoms), dtype=np.int64)
    for atom_id, features in enumerate(graph.atom_features):
        accumulator = reference_weighted_accumulator(features, hashes)
        atom_l1[atom_id] = int(np.abs(accumulator).sum())
        atom_seed_valid[atom_id] = bool(
            graph.atom_valid[atom_id] and atom_l1[atom_id] > 0
        )
        reference = reference_weighted_key(features, hashes, tie_mask)
        packed = packed_weighted_key(features, hashes, tie_mask)
        reference_packed = int.from_bytes(
            np.packbits(reference, bitorder="little").tobytes(), "little"
        )
        mismatch += int(reference_packed != packed)
        atom_keys[atom_id] = packed
    exact_word_keys = {}
    exact_word_seed_valid = np.zeros(len(graph.words), dtype=np.bool_)
    exact_mismatch = 0
    for word_id, features in graph.exact_word_features.items():
        accumulator = reference_weighted_accumulator(features, hashes)
        exact_word_seed_valid[word_id] = bool(
            graph.exact_word_valid[word_id] and int(np.abs(accumulator).sum()) > 0
        )
        reference = reference_weighted_key(features, hashes, tie_mask)
        packed = packed_weighted_key(features, hashes, tie_mask)
        reference_packed = int.from_bytes(
            np.packbits(reference, bitorder="little").tobytes(), "little"
        )
        exact_mismatch += int(reference_packed != packed)
        exact_word_keys[word_id] = packed
    unique_rate = len({int(value) for value in atom_keys[atom_seed_valid]}) / max(
        1, int(atom_seed_valid.sum())
    )
    one_fraction = float(
        sum(int(value).bit_count() for value in atom_keys[atom_seed_valid])
        / max(1, int(atom_seed_valid.sum()) * KEY_BITS)
    )
    entropy = 0.0
    if 0.0 < one_fraction < 1.0:
        entropy = -one_fraction * math.log2(one_fraction) - (
            1.0 - one_fraction
        ) * math.log2(1.0 - one_fraction)
    return atom_keys, exact_word_keys, atom_seed_valid, exact_word_seed_valid, {
        "hash_seed": hash_seed,
        "atom_unit_key_mismatches": mismatch,
        "exact_word_unit_key_mismatches": exact_mismatch,
        "base_feature_valid_atoms": int(graph.atom_valid.sum()),
        "seed_accumulator_l1_valid_atoms": int(atom_seed_valid.sum()),
        "zero_l1_invalidated_atoms": int(
            np.sum(graph.atom_valid & ~atom_seed_valid)
        ),
        "atom_key_one_fraction": one_fraction,
        "atom_key_binary_entropy": entropy,
        "atom_key_unique_rate": unique_rate,
    }


def integer_idf(total: int, support: int) -> int:
    ratio = (int(total) + 1) / (int(support) + 1)
    return clamp(math.floor(math.log2(max(ratio, 1.0))), 1, 15)


def phrase_atoms(graph: CorpusGraph, phrase: str) -> PhraseAtoms:
    words = phrase_words(phrase)
    raw_specs = []
    for word in words:
        raw_specs.extend(atom_candidates(word))
    raw_addresses = tuple(dict.fromkeys(atom.address for atom in raw_specs))
    atom_ids = []
    weights = []
    seen = set()
    for address in raw_addresses:
        atom_id = graph.atom_to_id.get(address)
        if atom_id is None or not graph.atom_valid[atom_id] or atom_id in seen:
            continue
        seen.add(atom_id)
        atom_ids.append(atom_id)
        weights.append(
            min(
                integer_idf(
                    graph.total_atom_occurrences, int(graph.atom_support[atom_id])
                ),
                clamp(int(graph.atom_feature_counts[atom_id]), 1, 15),
            )
        )
    if len(raw_addresses) > MAX_PHRASE_LOOKUPS:
        raise AssertionError("phrase exceeded 48 bounded atom lookups")
    return PhraseAtoms(
        text=phrase,
        atom_ids=tuple(atom_ids),
        atom_weights=tuple(weights),
        raw_atom_addresses=raw_addresses,
        words=words,
        # Final validity is seed-specific and additionally requires >=2 IDs.
        valid=len(atom_ids) >= 2,
        # Every raw address probes atom-address -> ID, including misses and
        # atoms later rejected by support/feature validity.
        lookup_count=len(raw_addresses),
    )


def reference_phrase_key(
    phrase: PhraseAtoms,
    atom_keys: np.ndarray,
    tie_mask: int,
    atom_mapping: np.ndarray | None = None,
    atom_valid: np.ndarray | None = None,
) -> np.ndarray:
    accumulator = np.zeros(KEY_BITS, dtype=np.int32)
    for atom_id, weight in zip(phrase.atom_ids, phrase.atom_weights):
        if atom_valid is not None and not atom_valid[atom_id]:
            continue
        mapped = atom_id if atom_mapping is None else int(atom_mapping[atom_id])
        value = int(atom_keys[mapped])
        bits = np.unpackbits(
            np.frombuffer(value.to_bytes(8, "little"), dtype=np.uint8),
            bitorder="little",
        ).astype(np.int16)
        accumulator += int(weight) * (bits * 2 - 1)
    tie_bits = np.unpackbits(
        np.frombuffer(tie_mask.to_bytes(8, "little"), dtype=np.uint8),
        bitorder="little",
    ).astype(np.bool_)
    return (accumulator > 0) | ((accumulator == 0) & tie_bits)


def packed_phrase_key(
    phrase: PhraseAtoms,
    atom_keys: np.ndarray,
    tie_mask: int,
    atom_mapping: np.ndarray | None = None,
    atom_valid: np.ndarray | None = None,
) -> int:
    positive_weight = [0] * KEY_BITS
    total_weight = 0
    for atom_id, weight in zip(phrase.atom_ids, phrase.atom_weights):
        if atom_valid is not None and not atom_valid[atom_id]:
            continue
        mapped = atom_id if atom_mapping is None else int(atom_mapping[atom_id])
        value = int(atom_keys[mapped])
        weight = int(weight)
        total_weight += weight
        while value:
            lowest = value & -value
            bit = lowest.bit_length() - 1
            positive_weight[bit] += weight
            value ^= lowest
    packed = 0
    for bit, positive in enumerate(positive_weight):
        signed = 2 * positive - total_weight
        if signed > 0 or (signed == 0 and ((tie_mask >> bit) & 1)):
            packed |= 1 << bit
    return packed


def compose_phrase_key(
    phrase: PhraseAtoms,
    atom_keys: np.ndarray,
    hash_seed: int,
    atom_mapping: np.ndarray | None = None,
    atom_valid: np.ndarray | None = None,
    minimum_valid_units: int = 2,
) -> PhraseKey:
    tie_mask = alternating_tie_mask(hash_seed)
    reference = reference_phrase_key(
        phrase, atom_keys, tie_mask, atom_mapping, atom_valid
    )
    packed = packed_phrase_key(
        phrase, atom_keys, tie_mask, atom_mapping, atom_valid
    )
    reference_packed = int.from_bytes(
        np.packbits(reference, bitorder="little").tobytes(), "little"
    )
    if reference_packed != packed:
        raise AssertionError("reference/packed phrase key mismatch")
    usable = sum(
        atom_valid is None or bool(atom_valid[atom_id])
        for atom_id in phrase.atom_ids
    )
    return PhraseKey(
        reference,
        packed,
        usable >= minimum_valid_units,
        phrase.lookup_count,
    )


def exact_word_phrase_key(
    graph: CorpusGraph,
    phrase: str,
    word_keys: dict[int, int],
    hash_seed: int,
    exact_word_seed_valid: np.ndarray,
) -> PhraseKey:
    words = phrase_words(phrase)
    ids = []
    weights = []
    for word in words:
        word_id = graph.word_to_id.get(word)
        if (
            word_id is None
            or not graph.exact_word_selected[word_id]
            or not exact_word_seed_valid[word_id]
        ):
            continue
        ids.append(word_id)
        weights.append(
            integer_idf(graph.total_words, int(graph.word_frequencies[word_id]))
        )
    pseudo = PhraseAtoms(
        text=phrase,
        atom_ids=tuple(ids),
        atom_weights=tuple(weights),
        raw_atom_addresses=(),
        words=words,
        valid=bool(ids),
        lookup_count=len(words),
    )
    dense_keys = np.zeros(len(graph.words), dtype=np.uint64)
    for word_id in ids:
        dense_keys[word_id] = word_keys[word_id]
    return compose_phrase_key(
        pseudo, dense_keys, hash_seed, minimum_valid_units=1
    )


def packed_xnor_score(left: int, right: int) -> int:
    return ((~(int(left) ^ int(right))) & KEY_MASK).bit_count()


def reference_xnor_score(left: np.ndarray, right: np.ndarray) -> int:
    return int(np.sum(left == right))


def relation_negative_shifts(
    families: tuple[relation105b.RelationFamily, ...],
) -> dict[tuple[str, str], int]:
    if len(families) < 2:
        raise AssertionError("relation evaluation requires at least two families")
    valid_shifts = [
        shift
        for shift in range(1, len(families))
        if all(
            families[(index + shift) % len(families)].name != family.name
            and not relation105b.semantically_near(
                family.name,
                families[(index + shift) % len(families)].name,
            )
            for index, family in enumerate(families)
        )
    ]
    if not valid_shifts:
        raise AssertionError(
            "no complete cyclic relation-family derangement avoids semantic-near pairs"
        )
    strata = (
        ("active", "lexical"),
        ("active", "paraphrase"),
        ("receive", "lexical"),
        ("receive", "paraphrase"),
    )
    return {
        stratum: valid_shifts[index % len(valid_shifts)]
        for index, stratum in enumerate(strata)
    }


def evaluation_rows(
    families: tuple[relation105b.RelationFamily, ...],
) -> list[EvaluationRow]:
    """One exact positive and one bijective negative per family/voice/style."""
    shifts = relation_negative_shifts(families)
    rows: list[EvaluationRow] = []
    for family_index, family in enumerate(families):
        for voice, predicate in (
            ("active", family.active_predicate),
            ("receive", family.passive_predicate),
        ):
            for query_variant, style in enumerate(("lexical", "paraphrase")):
                positive_query = strip_query_template(
                    family.actor_queries[query_variant]
                )
                negative_family = families[
                    (family_index + shifts[(voice, style)]) % len(families)
                ]
                negative_query = strip_query_template(
                    negative_family.actor_queries[query_variant]
                )
                rows.append(
                    EvaluationRow(
                        family=family.name,
                        query_family=family.name,
                        voice=voice,
                        style=style,
                        label=1,
                        event_phrase=predicate,
                        query_phrase=positive_query,
                    )
                )
                rows.append(
                    EvaluationRow(
                        family=family.name,
                        query_family=negative_family.name,
                        voice=voice,
                        style=style,
                        label=0,
                        event_phrase=predicate,
                        query_phrase=negative_query,
                    )
                )
    expected = len(families) * 2 * 2 * 2
    if len(rows) != expected:
        raise AssertionError("direct relation evaluation row count changed")
    return rows


def semantic_near_rows(
    families: tuple[relation105b.RelationFamily, ...],
) -> list[EvaluationRow]:
    candidate_families = relation105b.TRAIN_FAMILIES + relation105b.DEV_FAMILIES
    rows = []
    for family in families:
        near = next(
            (
                other
                for other in candidate_families
                if other.name != family.name
                and relation105b.semantically_near(family.name, other.name)
            ),
            None,
        )
        if near is None:
            raise AssertionError(f"no registered semantic-near control for {family.name}")
        for voice, predicate in (
            ("active", family.active_predicate),
            ("receive", family.passive_predicate),
        ):
            rows.append(
                EvaluationRow(
                    family=family.name,
                    query_family=family.name,
                    voice=voice,
                    style="paraphrase",
                    label=1,
                    event_phrase=predicate,
                    query_phrase=strip_query_template(family.actor_queries[1]),
                    semantic_near_negative=True,
                )
            )
            rows.append(
                EvaluationRow(
                    family=family.name,
                    query_family=near.name,
                    voice=voice,
                    style="paraphrase",
                    label=0,
                    event_phrase=predicate,
                    query_phrase=strip_query_template(near.actor_queries[1]),
                    semantic_near_negative=True,
                )
            )
    return rows


def row_plan_digest(rows: list[EvaluationRow]) -> str:
    payload = [
        (
            row.family,
            row.query_family,
            row.voice,
            row.style,
            row.label,
            row.event_phrase,
            row.query_phrase,
        )
        for row in rows
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def build_relation_row_plan(sealed_enabled: bool) -> RelationRowPlan:
    rows_by_split = {
        "train": evaluation_rows(relation105b.TRAIN_FAMILIES),
        "dev": evaluation_rows(relation105b.DEV_FAMILIES),
        "semantic_near_dev": semantic_near_rows(relation105b.DEV_FAMILIES),
    }
    if sealed_enabled:
        rows_by_split["fresh_sealed_105D"] = evaluation_rows(
            FRESH_SEALED_105D_FAMILIES
        )

    lofo_train_rows: dict[str, list[EvaluationRow]] = {}
    fold_audits = {}
    train_family_order = [family.name for family in relation105b.TRAIN_FAMILIES]
    for heldout in relation105b.TRAIN_FAMILIES:
        remaining = tuple(
            family
            for family in relation105b.TRAIN_FAMILIES
            if family.name != heldout.name
        )
        shifts = relation_negative_shifts(remaining)
        fold_rows = evaluation_rows(remaining)
        lofo_train_rows[heldout.name] = fold_rows
        labels = Counter(row.label for row in fold_rows)
        stratum_labels = {
            f"{voice}/{style}": {
                str(label): sum(
                    row.voice == voice
                    and row.style == style
                    and row.label == label
                    for row in fold_rows
                )
                for label in (0, 1)
            }
            for voice in ("active", "receive")
            for style in ("lexical", "paraphrase")
        }
        endpoint_absent = all(
            row.family != heldout.name and row.query_family != heldout.name
            for row in fold_rows
        )
        negative_rows = [row for row in fold_rows if row.label == 0]
        permutation_sha = row_plan_digest(negative_rows)
        fold_audits[heldout.name] = {
            "heldout_family": heldout.name,
            "remaining_family_order": [family.name for family in remaining],
            "chosen_shift_by_voice_style": {
                f"{voice}/{style}": shift
                for (voice, style), shift in shifts.items()
            },
            "negative_permutation_sha256": permutation_sha,
            "rows": len(fold_rows),
            "label_counts": {str(label): labels[label] for label in (0, 1)},
            "stratum_label_counts": stratum_labels,
            "heldout_absent_from_both_endpoints": endpoint_absent,
            "expected_23_positive_23_negative_per_stratum": all(
                counts == {"0": 23, "1": 23}
                for counts in stratum_labels.values()
            ),
        }
        if (
            len(fold_rows) != 23 * 2 * 2 * 2
            or labels != Counter({0: 92, 1: 92})
            or not endpoint_absent
            or not fold_audits[heldout.name][
                "expected_23_positive_23_negative_per_stratum"
            ]
        ):
            raise AssertionError(
                f"dynamic two-sided LOFO fold invalid: {fold_audits[heldout.name]}"
            )

    canonical_audit = {
        split: {
            "rows": len(rows),
            "sha256": row_plan_digest(rows),
        }
        for split, rows in rows_by_split.items()
    }
    combined_digest = hashlib.sha256(
        json.dumps(
            {
                "canonical": canonical_audit,
                "folds": {
                    family: audit["negative_permutation_sha256"]
                    for family, audit in fold_audits.items()
                },
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    audit = {
        "construction": (
            "direct exact-balanced canonical rows plus dynamically rebuilt "
            "two-sided LOFO rows over F\\{heldout}"
        ),
        "train_family_order": train_family_order,
        "canonical": canonical_audit,
        "lofo_folds": fold_audits,
        "shared_row_plan_sha256": combined_digest,
    }
    return RelationRowPlan(rows_by_split, lofo_train_rows, audit)


def cache_phrase_atoms(
    graph: CorpusGraph, rows_by_split: dict[str, list[EvaluationRow]]
) -> dict[str, PhraseAtoms]:
    phrases = {
        phrase
        for rows in rows_by_split.values()
        for row in rows
        for phrase in (row.event_phrase, row.query_phrase)
    }
    return {phrase: phrase_atoms(graph, phrase) for phrase in sorted(phrases)}


def build_phrase_key_cache(
    phrase_cache: dict[str, PhraseAtoms],
    atom_keys: np.ndarray,
    hash_seed: int,
    atom_mapping: np.ndarray | None = None,
    atom_valid: np.ndarray | None = None,
) -> dict[str, PhraseKey]:
    return {
        phrase: compose_phrase_key(
            representation, atom_keys, hash_seed, atom_mapping, atom_valid
        )
        for phrase, representation in phrase_cache.items()
    }


def phrase_key_statistics(cache: dict[str, PhraseKey]) -> dict[str, Any]:
    valid = [key for key in cache.values() if key.valid]
    one_fraction = float(
        sum(key.packed.bit_count() for key in valid)
        / max(1, len(valid) * KEY_BITS)
    )
    entropy = 0.0
    if 0.0 < one_fraction < 1.0:
        entropy = -one_fraction * math.log2(one_fraction) - (
            1.0 - one_fraction
        ) * math.log2(1.0 - one_fraction)
    return {
        "phrases": len(cache),
        "valid_phrases": len(valid),
        "bit_one_fraction": one_fraction,
        "binary_entropy": entropy,
        "unique_rate": len({key.packed for key in valid}) / max(1, len(valid)),
    }


def score_rows(
    rows: list[EvaluationRow], key_cache: dict[str, PhraseKey]
) -> dict[str, Any]:
    scores = np.empty(len(rows), dtype=np.int16)
    reference_scores = np.empty(len(rows), dtype=np.int16)
    coverage = np.empty(len(rows), dtype=np.bool_)
    phrase_mismatch = 0
    score_mismatch = 0
    for index, row in enumerate(rows):
        event = key_cache[row.event_phrase]
        query = key_cache[row.query_phrase]
        event_reference = int.from_bytes(
            np.packbits(event.reference_bits, bitorder="little").tobytes(), "little"
        )
        query_reference = int.from_bytes(
            np.packbits(query.reference_bits, bitorder="little").tobytes(), "little"
        )
        phrase_mismatch += int(event_reference != event.packed)
        phrase_mismatch += int(query_reference != query.packed)
        reference_score = reference_xnor_score(
            event.reference_bits, query.reference_bits
        )
        packed_score = packed_xnor_score(event.packed, query.packed)
        score_mismatch += int(reference_score != packed_score)
        reference_scores[index] = reference_score
        scores[index] = packed_score
        coverage[index] = event.valid and query.valid
    return {
        "scores": scores,
        "reference_scores": reference_scores,
        "coverage": coverage,
        "phrase_key_mismatches": phrase_mismatch,
        "xnor_score_mismatches": score_mismatch,
    }


def balanced_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    classes = []
    for label in (0, 1):
        mask = labels == label
        classes.append(float(np.mean(predictions[mask] == label)))
    return float(np.mean(classes))


def optimal_integer_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    coverage: np.ndarray | None = None,
) -> int:
    if coverage is None:
        coverage = np.ones(len(scores), dtype=np.bool_)
    best_accuracy = -1.0
    best_threshold = 0
    for threshold in range(KEY_BITS + 2):
        accuracy = balanced_accuracy(labels, (scores >= threshold) & coverage)
        if accuracy > best_accuracy or (
            accuracy == best_accuracy and threshold > best_threshold
        ):
            best_accuracy = accuracy
            best_threshold = threshold
    return best_threshold


def train_lofo_threshold(
    rows: list[EvaluationRow],
    scored: dict[str, Any],
    key_cache: dict[str, PhraseKey],
    lofo_train_rows: dict[str, list[EvaluationRow]],
) -> dict[str, Any]:
    labels = np.asarray([row.label for row in rows], dtype=np.int8)
    scores = scored["scores"]
    coverage = scored["coverage"]
    families = list(lofo_train_rows)
    thresholds = []
    heldout_predictions = np.zeros(len(rows), dtype=np.bool_)
    family_accuracy = {}
    fold_audits = {}
    fold_phrase_mismatches = 0
    fold_score_mismatches = 0
    fold_action_mismatches = 0
    for family in families:
        fold_rows = lofo_train_rows[family]
        fold_scored = score_rows(fold_rows, key_cache)
        fold_labels = np.asarray([row.label for row in fold_rows], dtype=np.int8)
        threshold = optimal_integer_threshold(
            fold_scored["scores"], fold_labels, fold_scored["coverage"]
        )
        thresholds.append(threshold)
        holdout_mask = np.asarray([row.family == family for row in rows])
        prediction = (scores[holdout_mask] >= threshold) & coverage[holdout_mask]
        heldout_predictions[holdout_mask] = prediction
        family_accuracy[family] = balanced_accuracy(
            labels[holdout_mask], prediction
        )
        reference_fold_action = (
            fold_scored["reference_scores"] >= threshold
        ) & fold_scored["coverage"]
        packed_fold_action = (
            fold_scored["scores"] >= threshold
        ) & fold_scored["coverage"]
        fold_phrase_mismatches += int(fold_scored["phrase_key_mismatches"])
        fold_score_mismatches += int(fold_scored["xnor_score_mismatches"])
        fold_action_mismatches += int(
            np.sum(reference_fold_action != packed_fold_action)
        )
        fold_audits[family] = {
            "dynamic_training_rows": len(fold_rows),
            "dynamic_training_label_counts": {
                str(label): int(np.sum(fold_labels == label)) for label in (0, 1)
            },
            "heldout_event_rows": int(holdout_mask.sum()),
            "heldout_event_label_counts": {
                str(label): int(np.sum(labels[holdout_mask] == label))
                for label in (0, 1)
            },
            "canonical_rows_with_heldout_only_as_query_excluded": sum(
                row.query_family == family and row.family != family for row in rows
            ),
            "heldout_absent_from_dynamic_training_endpoints": all(
                row.family != family and row.query_family != family
                for row in fold_rows
            ),
            "dynamic_row_plan_sha256": row_plan_digest(fold_rows),
            "threshold": threshold,
        }
    sealed_threshold = sorted(thresholds)[len(thresholds) // 2]
    return {
        "family_thresholds": dict(zip(families, thresholds)),
        "family_order": families,
        "sealed_integer_median_threshold": int(sealed_threshold),
        "train_lofo_balanced_accuracy": balanced_accuracy(
            labels, heldout_predictions
        ),
        "train_lofo_family_accuracy": family_accuracy,
        "two_sided_dynamic_fold_rebuild": True,
        "fold_audits": fold_audits,
        "train_lofo_phrase_key_mismatches": fold_phrase_mismatches,
        "train_lofo_xnor_score_mismatches": fold_score_mismatches,
        "train_lofo_action_mismatches": fold_action_mismatches,
    }


def evaluate_scored_rows(
    rows: list[EvaluationRow],
    scored: dict[str, Any],
    threshold: int,
) -> dict[str, Any]:
    labels = np.asarray([row.label for row in rows], dtype=np.int8)
    predictions = (scored["scores"] >= threshold) & scored["coverage"]
    reference_predictions = (
        scored["reference_scores"] >= threshold
    ) & scored["coverage"]
    action_mismatches = int(np.sum(reference_predictions != predictions))
    family_accuracy = {}
    family_style_accuracy: dict[str, dict[str, float]] = defaultdict(dict)
    for family in sorted({row.family for row in rows}):
        mask = np.asarray([row.family == family for row in rows])
        family_accuracy[family] = balanced_accuracy(labels[mask], predictions[mask])
        for style in sorted({row.style for row in rows}):
            style_mask = np.asarray(
                [row.family == family and row.style == style for row in rows]
            )
            if style_mask.any():
                family_style_accuracy[style][family] = balanced_accuracy(
                    labels[style_mask], predictions[style_mask]
                )
    style_accuracy = {}
    for style in sorted({row.style for row in rows}):
        mask = np.asarray([row.style == style for row in rows])
        style_accuracy[style] = balanced_accuracy(labels[mask], predictions[mask])
    positive_mask = labels == 1
    negative_mask = labels == 0
    return {
        "rows": len(rows),
        "threshold": threshold,
        "balanced_accuracy": balanced_accuracy(labels, predictions),
        "family_accuracy": family_accuracy,
        "family_style_accuracy": dict(family_style_accuracy),
        "style_accuracy": style_accuracy,
        "row_packed_coverage": 1.0,
        "valid_opportunity_coverage": float(scored["coverage"].mean()),
        "positive_valid_coverage": float(scored["coverage"][positive_mask].mean()),
        "negative_valid_coverage": float(scored["coverage"][negative_mask].mean()),
        "positive_score_mean": float(scored["scores"][positive_mask].mean()),
        "negative_score_mean": float(scored["scores"][negative_mask].mean()),
        "phrase_key_mismatches": int(scored["phrase_key_mismatches"]),
        "xnor_score_mismatches": int(scored["xnor_score_mismatches"]),
        "match_action_mismatches": action_mismatches,
    }


def evaluate_one_key_system(
    rows_by_split: dict[str, list[EvaluationRow]],
    lofo_train_rows: dict[str, list[EvaluationRow]],
    phrase_cache: dict[str, PhraseAtoms],
    atom_keys: np.ndarray,
    hash_seed: int,
    atom_mapping: np.ndarray | None = None,
    atom_valid: np.ndarray | None = None,
) -> dict[str, Any]:
    key_cache = build_phrase_key_cache(
        phrase_cache, atom_keys, hash_seed, atom_mapping, atom_valid
    )
    scored = {
        split: score_rows(rows, key_cache) for split, rows in rows_by_split.items()
    }
    threshold = train_lofo_threshold(
        rows_by_split["train"],
        scored["train"],
        key_cache,
        lofo_train_rows,
    )
    sealed_threshold = threshold["sealed_integer_median_threshold"]
    metrics = {
        split: evaluate_scored_rows(rows, scored[split], sealed_threshold)
        for split, rows in rows_by_split.items()
    }
    return {
        "hash_seed": hash_seed,
        "threshold": threshold,
        "splits": metrics,
        "coverage_signatures": {
            split: hashlib.sha256(scored[split]["coverage"].tobytes()).hexdigest()
            for split in scored
        },
        "phrase_key_statistics": phrase_key_statistics(key_cache),
        "phrase_validity": {
            phrase: key.valid for phrase, key in key_cache.items()
        },
    }


def edge_rewiring_control(
    graph: CorpusGraph,
    seed: int,
    retained_atom_ids: set[int],
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Degree/weight/coverage-matched atom-context edge endpoint rewiring."""
    groups: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    original_contexts: list[np.ndarray] = []
    for atom_id, features in enumerate(graph.atom_features):
        row = np.asarray([feature.context_id for feature in features], dtype=np.int32)
        original_contexts.append(row)
        for local_index, feature in enumerate(features):
            groups[(feature.direction, feature.qppmi)].append(
                (atom_id, local_index)
            )
    total_edges = sum(len(row) for row in original_contexts)
    rng = random.Random(seed)
    best: tuple[float, int, int, int, list[np.ndarray]] | None = None
    successful_attempt = None
    attempts_run = 0

    # A cyclic rotation by the largest endpoint multiplicity is a maximum
    # multiset derangement.  When max_count <= n/2 it changes every endpoint;
    # otherwise exactly 2*max_count-n fixed endpoints are unavoidable.
    theoretical_changed = 0
    group_endpoint_blocks: dict[
        tuple[int, int], dict[int, list[tuple[int, int]]]
    ] = {}
    for stratum, slots in groups.items():
        blocks: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for atom_id, local_index in slots:
            blocks[int(original_contexts[atom_id][local_index])].append(
                (atom_id, local_index)
            )
        group_endpoint_blocks[stratum] = dict(blocks)
        maximum = max((len(block) for block in blocks.values()), default=0)
        unavoidable_fixed = max(0, 2 * maximum - len(slots))
        theoretical_changed += len(slots) - unavoidable_fixed
    theoretical_changed_fraction = theoretical_changed / max(1, total_edges)

    def duplicate_slots(assigned: list[np.ndarray]) -> list[tuple[int, int]]:
        duplicates = []
        for atom_id, features in enumerate(graph.atom_features):
            seen: set[tuple[int, int]] = set()
            for local_index, feature in enumerate(features):
                endpoint = int(assigned[atom_id][local_index])
                identity = (feature.direction, endpoint)
                if identity in seen:
                    duplicates.append((atom_id, local_index))
                else:
                    seen.add(identity)
        return duplicates

    def repair_row_duplicates(assigned: list[np.ndarray]) -> tuple[int, int]:
        swaps = 0
        passes = 0
        for repair_pass in range(16):
            bad_slots = duplicate_slots(assigned)
            if not bad_slots:
                return swaps, repair_pass
            passes = repair_pass + 1
            rng.shuffle(bad_slots)
            repaired_this_pass = 0
            for atom_id, local_index in bad_slots:
                feature = graph.atom_features[atom_id][local_index]
                current = int(assigned[atom_id][local_index])
                bad_other = {
                    int(assigned[atom_id][other_index])
                    for other_index, other_feature in enumerate(
                        graph.atom_features[atom_id]
                    )
                    if other_index != local_index
                    and other_feature.direction == feature.direction
                }
                if current not in bad_other:
                    continue
                stratum_slots = groups[(feature.direction, feature.qppmi)]
                if len(stratum_slots) <= 1:
                    continue
                start = rng.randrange(len(stratum_slots))
                original_bad = feature.context_id
                for offset in range(len(stratum_slots)):
                    partner_atom, partner_index = stratum_slots[
                        (start + offset) % len(stratum_slots)
                    ]
                    if partner_atom == atom_id:
                        continue
                    partner_feature = graph.atom_features[partner_atom][partner_index]
                    partner_value = int(assigned[partner_atom][partner_index])
                    if partner_value == current or partner_value in bad_other:
                        continue
                    partner_other = {
                        int(assigned[partner_atom][other_index])
                        for other_index, other_feature in enumerate(
                            graph.atom_features[partner_atom]
                        )
                        if other_index != partner_index
                        and other_feature.direction == partner_feature.direction
                    }
                    if current in partner_other:
                        continue
                    before_changed = int(current != original_bad) + int(
                        partner_value != partner_feature.context_id
                    )
                    after_changed = int(partner_value != original_bad) + int(
                        current != partner_feature.context_id
                    )
                    if after_changed < before_changed:
                        continue
                    assigned[atom_id][local_index] = partner_value
                    assigned[partner_atom][partner_index] = current
                    swaps += 1
                    repaired_this_pass += 1
                    break
            if repaired_this_pass == 0:
                break
        return swaps, passes

    # Whole-control retries change block order and slot assignment while
    # keeping the exact endpoint multiset.  No validity condition is relaxed.
    for attempt in range(64):
        attempts_run = attempt + 1
        assigned = [row.copy() for row in original_contexts]
        for stratum, slots in groups.items():
            if len(slots) <= 1:
                continue
            blocks = list(group_endpoint_blocks[stratum].items())
            rng.shuffle(blocks)
            ordered_slots: list[tuple[int, int]] = []
            ordered_endpoints: list[int] = []
            maximum = max(len(block) for _, block in blocks)
            for endpoint, block in blocks:
                local_slots = block.copy()
                rng.shuffle(local_slots)
                ordered_slots.extend(local_slots)
                ordered_endpoints.extend([endpoint] * len(local_slots))
            if maximum <= len(slots) // 2:
                shift = rng.randint(maximum, len(slots) - maximum)
            else:
                shift = maximum
            rotated = ordered_endpoints[shift:] + ordered_endpoints[:shift]
            for (atom_id, local_index), context_id in zip(
                ordered_slots, rotated
            ):
                assigned[atom_id][local_index] = context_id
        repair_swaps, repair_passes = repair_row_duplicates(assigned)
        duplicate_edges = len(duplicate_slots(assigned))
        changed_edges = 0
        for atom_id, features in enumerate(graph.atom_features):
            for local_index, feature in enumerate(features):
                context_id = int(assigned[atom_id][local_index])
                changed_edges += int(context_id != feature.context_id)
        changed_fraction = changed_edges / max(1, total_edges)
        quality = (changed_fraction, -duplicate_edges)
        if best is None or quality > (best[0], -best[1]):
            best = (
                changed_fraction,
                duplicate_edges,
                repair_swaps,
                repair_passes,
                assigned,
            )
        if changed_fraction >= 0.99 and duplicate_edges == 0:
            successful_attempt = attempt + 1
            best = (
                changed_fraction,
                duplicate_edges,
                repair_swaps,
                repair_passes,
                assigned,
            )
            break
        # No retry can beat the exact multiset upper bound.
        if theoretical_changed_fraction < 0.99:
            break
    assert best is not None
    (
        changed_fraction,
        duplicate_edges,
        repair_swaps,
        repair_passes,
        assigned,
    ) = best
    original_endpoint_multiset = Counter()
    rewired_endpoint_multiset = Counter()
    original_global_degree = Counter()
    rewired_global_degree = Counter()
    row_weight_preserved = True
    for atom_id, features in enumerate(graph.atom_features):
        original_weights = [feature.qppmi for feature in features]
        rewired_weights = [feature.qppmi for feature in features]
        row_weight_preserved &= original_weights == rewired_weights
        for local_index, feature in enumerate(features):
            stratum = (feature.direction, feature.qppmi)
            rewired_context = int(assigned[atom_id][local_index])
            original_endpoint_multiset[(stratum, feature.context_id)] += 1
            rewired_endpoint_multiset[(stratum, rewired_context)] += 1
            original_global_degree[(feature.direction, feature.context_id)] += 1
            rewired_global_degree[(feature.direction, rewired_context)] += 1
    endpoint_multiset_preserved = original_endpoint_multiset == rewired_endpoint_multiset
    global_degree_preserved = original_global_degree == rewired_global_degree
    valid = (
        changed_fraction >= 0.99
        and duplicate_edges == 0
        and endpoint_multiset_preserved
        and global_degree_preserved
        and row_weight_preserved
    )
    retained_rows = {
        atom_id: assigned[atom_id].copy() for atom_id in retained_atom_ids
    }
    return retained_rows, {
        "seed": seed,
        "stratum_definition": "(direction, exact qPPMI)",
        "strata": len(groups),
        "singleton_strata": sum(len(slots) == 1 for slots in groups.values()),
        "edge_slots": total_edges,
        "theoretical_max_changed_edge_fraction": theoretical_changed_fraction,
        "changed_edge_endpoint_fraction": changed_fraction,
        "nonself_at_least_99pct": changed_fraction >= 0.99,
        "duplicate_atom_direction_context_edges": duplicate_edges,
        "global_stratified_endpoint_multiset_preserved": endpoint_multiset_preserved,
        "global_context_endpoint_degree_preserved": global_degree_preserved,
        "context_frequency_and_length_marginals_preserved_by_endpoint_identity": global_degree_preserved,
        "atom_row_feature_count_preserved": True,
        "atom_row_qppmi_multiset_preserved": row_weight_preserved,
        "qppmi_recomputed": False,
        "duplicate_repair_swaps": repair_swaps,
        "duplicate_repair_passes": repair_passes,
        "whole_control_attempts": successful_attempt or attempts_run,
        "full_graph_assignment_audited_before_compaction": True,
        "retained_evaluation_atom_rows": len(retained_rows),
        "retained_evaluation_endpoints": sum(
            len(row) for row in retained_rows.values()
        ),
        "valid_rewire": valid,
    }


def rewired_control_atom_keys(
    graph: CorpusGraph,
    hashes: np.ndarray,
    hash_seed: int,
    rewired_contexts: dict[int, np.ndarray],
    needed_atom_ids: set[int],
    candidate_keys: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    keys = candidate_keys.copy()
    tie_mask = alternating_tie_mask(hash_seed)
    mismatches = 0
    for atom_id in needed_atom_ids:
        features = tuple(
            ContextFeature(
                feature.direction,
                int(rewired_contexts[atom_id][local_index]),
                feature.exact_count,
                feature.qppmi,
            )
            for local_index, feature in enumerate(graph.atom_features[atom_id])
        )
        reference = reference_weighted_key(features, hashes, tie_mask)
        packed = packed_weighted_key(features, hashes, tie_mask)
        reference_packed = int.from_bytes(
            np.packbits(reference, bitorder="little").tobytes(), "little"
        )
        mismatches += int(reference_packed != packed)
        keys[atom_id] = packed
    return keys, {
        "evaluated_rewired_atom_keys": len(needed_atom_ids),
        "rewired_unit_key_mismatches": mismatches,
    }


def atom_control_mapping(
    graph: CorpusGraph, seed: int, atom_seed_valid: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    mapping = np.arange(len(graph.atoms), dtype=np.int32)
    groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for atom_id, atom in enumerate(graph.atoms):
        if not atom_seed_valid[atom_id]:
            continue
        groups[
            (
                atom.length,
                frequency_bin(int(graph.atom_support[atom_id])),
                int(graph.atom_feature_counts[atom_id])
                // CONTEXT_FEATURE_BIN_WIDTH,
            )
        ].append(atom_id)
    rng = random.Random(seed)
    singleton_groups = 0
    valid_ids = np.flatnonzero(atom_seed_valid)
    for members in groups.values():
        if len(members) == 1:
            singleton_groups += 1
            continue
        shuffled = members.copy()
        rng.shuffle(shuffled)
        shift = rng.randrange(1, len(shuffled))
        for index, source in enumerate(shuffled):
            mapping[source] = shuffled[(index + shift) % len(shuffled)]
    nonself = float(np.mean(mapping[valid_ids] != valid_ids)) if len(valid_ids) else 0.0
    injective = len(set(mapping.tolist())) == len(mapping)
    preserved = all(
        graph.atoms[atom_id].length == graph.atoms[int(mapping[atom_id])].length
        and frequency_bin(int(graph.atom_support[atom_id]))
        == frequency_bin(int(graph.atom_support[int(mapping[atom_id])]))
        and int(graph.atom_feature_counts[atom_id]) // CONTEXT_FEATURE_BIN_WIDTH
        == int(graph.atom_feature_counts[int(mapping[atom_id])])
        // CONTEXT_FEATURE_BIN_WIDTH
        for atom_id in valid_ids
    )
    return mapping, {
        "seed": seed,
        "strata": len(groups),
        "singleton_strata": singleton_groups,
        "valid_atom_nonself_fraction": nonself,
        "nonself_at_least_99pct": nonself >= 0.99,
        "global_injective_bijection": injective,
        "length_support_feature_strata_preserved": preserved,
        "original_phrase_support_idf_carried_through_mapping": True,
        "valid_coverage_preserved_by_valid_only_bijection": True,
        "valid_control": nonself >= 0.99 and injective and preserved,
    }


def score_form_baseline(
    rows: list[EvaluationRow], phrase_cache: dict[str, PhraseAtoms]
) -> np.ndarray:
    scores = []
    for row in rows:
        event = set(phrase_cache[row.event_phrase].raw_atom_addresses)
        query = set(phrase_cache[row.query_phrase].raw_atom_addresses)
        union = event | query
        jaccard = len(event & query) / max(1, len(union))
        scores.append(int(round(jaccard * KEY_BITS)))
    return np.asarray(scores, dtype=np.int16)


def score_frequency_baseline(
    graph: CorpusGraph, rows: list[EvaluationRow]
) -> np.ndarray:
    def phrase_frequency_feature(phrase: str) -> int:
        return sum(
            frequency_bin(
                int(graph.word_frequencies[graph.word_to_id[word]])
                if word in graph.word_to_id
                else 0
            )
            for word in phrase_words(phrase)
        )

    return np.asarray(
        [
            KEY_BITS
            - min(
                KEY_BITS,
                abs(
                    phrase_frequency_feature(row.event_phrase)
                    - phrase_frequency_feature(row.query_phrase)
                ),
            )
            for row in rows
        ],
        dtype=np.int16,
    )


def evaluate_numeric_anchor(
    rows_by_split: dict[str, list[EvaluationRow]],
    scores_by_split: dict[str, np.ndarray],
    lofo_train_rows: dict[str, list[EvaluationRow]],
    fold_score_function: Callable[[list[EvaluationRow]], np.ndarray],
) -> dict[str, Any]:
    train_rows = rows_by_split["train"]
    labels = np.asarray([row.label for row in train_rows], dtype=np.int8)
    families = list(lofo_train_rows)
    thresholds = []
    lofo_predictions = np.zeros(len(train_rows), dtype=np.bool_)
    fold_audits = {}
    for family in families:
        fold_rows = lofo_train_rows[family]
        fold_scores = fold_score_function(fold_rows)
        fold_labels = np.asarray([row.label for row in fold_rows], dtype=np.int8)
        threshold = optimal_integer_threshold(fold_scores, fold_labels)
        thresholds.append(threshold)
        holdout = np.asarray([row.family == family for row in train_rows])
        lofo_predictions[holdout] = scores_by_split["train"][holdout] >= threshold
        fold_audits[family] = {
            "dynamic_training_rows": len(fold_rows),
            "dynamic_training_label_counts": {
                str(label): int(np.sum(fold_labels == label)) for label in (0, 1)
            },
            "heldout_event_rows": int(holdout.sum()),
            "heldout_absent_from_dynamic_training_endpoints": all(
                row.family != family and row.query_family != family
                for row in fold_rows
            ),
            "dynamic_row_plan_sha256": row_plan_digest(fold_rows),
            "threshold": threshold,
        }
    threshold = sorted(thresholds)[len(thresholds) // 2]
    result = {
        "train_lofo_balanced_accuracy": balanced_accuracy(labels, lofo_predictions),
        "sealed_integer_median_threshold": threshold,
        "two_sided_dynamic_fold_rebuild": True,
        "fold_audits": fold_audits,
        "splits": {},
    }
    for split, rows in rows_by_split.items():
        split_labels = np.asarray([row.label for row in rows], dtype=np.int8)
        prediction = scores_by_split[split] >= threshold
        family_accuracy = {}
        for family in sorted({row.family for row in rows}):
            mask = np.asarray([row.family == family for row in rows])
            family_accuracy[family] = balanced_accuracy(
                split_labels[mask], prediction[mask]
            )
        style_accuracy = {}
        for style in sorted({row.style for row in rows}):
            mask = np.asarray([row.style == style for row in rows])
            style_accuracy[style] = balanced_accuracy(
                split_labels[mask], prediction[mask]
            )
        result["splits"][split] = {
            "balanced_accuracy": balanced_accuracy(split_labels, prediction),
            "family_accuracy": family_accuracy,
            "style_accuracy": style_accuracy,
        }
    return result


def exact_word_anchor(
    graph: CorpusGraph,
    rows_by_split: dict[str, list[EvaluationRow]],
    lofo_train_rows: dict[str, list[EvaluationRow]],
    exact_word_keys: dict[int, int],
    hash_seed: int,
    exact_word_seed_valid: np.ndarray,
    candidate_atom_keys: np.ndarray,
    candidate_atom_valid: np.ndarray,
    phrase_cache: dict[str, PhraseAtoms],
) -> dict[str, Any]:
    phrases = {
        phrase
        for rows in rows_by_split.values()
        for row in rows
        for phrase in (row.event_phrase, row.query_phrase)
    }
    cache = {
        phrase: exact_word_phrase_key(
            graph, phrase, exact_word_keys, hash_seed, exact_word_seed_valid
        )
        for phrase in phrases
    }
    scored = {split: score_rows(rows, cache) for split, rows in rows_by_split.items()}
    threshold = train_lofo_threshold(
        rows_by_split["train"], scored["train"], cache, lofo_train_rows
    )
    final_threshold = threshold["sealed_integer_median_threshold"]
    candidate_cache = build_phrase_key_cache(
        phrase_cache, candidate_atom_keys, hash_seed, atom_valid=candidate_atom_valid
    )
    candidate_scored = {
        split: score_rows(rows, candidate_cache)
        for split, rows in rows_by_split.items()
    }
    candidate_threshold_audit = train_lofo_threshold(
        rows_by_split["train"],
        candidate_scored["train"],
        candidate_cache,
        lofo_train_rows,
    )
    candidate_threshold = candidate_threshold_audit[
        "sealed_integer_median_threshold"
    ]
    dev_rows = rows_by_split["dev"]
    dev_labels = np.asarray([row.label for row in dev_rows], dtype=np.int8)
    paraphrase = np.asarray([row.style == "paraphrase" for row in dev_rows])
    common = paraphrase & scored["dev"]["coverage"] & candidate_scored["dev"]["coverage"]
    exact_prediction = scored["dev"]["scores"] >= final_threshold
    candidate_prediction = candidate_scored["dev"]["scores"] >= candidate_threshold
    common_families = {
        row.family for row, eligible in zip(dev_rows, common) if eligible
    }
    common_has_both_labels = bool(common.any()) and set(dev_labels[common]) == {0, 1}
    required_families = {family.name for family in relation105b.DEV_FAMILIES}
    every_family_has_both_labels = all(
        set(
            dev_labels[
                common
                & np.asarray([row.family == family for row in dev_rows])
            ]
        )
        == {0, 1}
        for family in required_families
    )
    gate_applicable = (
        common_has_both_labels
        and common_families == required_families
        and every_family_has_both_labels
    )
    return {
        "hash_seed": hash_seed,
        "threshold": threshold,
        "candidate_common_threshold": candidate_threshold_audit,
        "splits": {
            split: evaluate_scored_rows(rows, scored[split], final_threshold)
            for split, rows in rows_by_split.items()
        },
        "common_eligible": {
            "rows": int(common.sum()),
            "families": len(common_families),
            "both_labels": common_has_both_labels,
            "every_dev_family_has_both_labels": every_family_has_both_labels,
            "quality_gate_applicable": gate_applicable,
            "candidate_balanced_accuracy": (
                balanced_accuracy(dev_labels[common], candidate_prediction[common])
                if common_has_both_labels
                else None
            ),
            "exact_word_balanced_accuracy": (
                balanced_accuracy(dev_labels[common], exact_prediction[common])
                if common_has_both_labels
                else None
            ),
        },
    }


def family_bootstrap(
    values: dict[str, float], seed: int, samples: int
) -> dict[str, float]:
    return relation105b.bootstrap_family_values(values, seed, samples)


def aggregate_seed_results(
    seed_results: list[dict[str, Any]], split: str, style: str, bootstrap_samples: int
) -> dict[str, Any]:
    values = []
    family_names = sorted(
        seed_results[0]["splits"][split]["family_style_accuracy"][style]
    )
    family_values = {family: [] for family in family_names}
    for result in seed_results:
        metric = result["splits"][split]
        values.append(metric["style_accuracy"].get(style, metric["balanced_accuracy"]))
        for family in family_names:
            family_values[family].append(
                metric["family_style_accuracy"][style][family]
            )
    family_mean = {
        family: float(np.mean(rows)) for family, rows in family_values.items()
    }
    return {
        "balanced_accuracy_mean": float(np.mean(values)),
        "balanced_accuracy_std": float(np.std(values)),
        "seed_balanced_accuracy": values,
        "family_accuracy": family_mean,
        "family_bootstrap": family_bootstrap(
            family_mean,
            SEED + 80_000 + (0 if style == "lexical" else 100),
            bootstrap_samples,
        ),
    }


def summarize_matched_controls(
    rows: list[dict[str, Any]],
    mapping_audits: list[dict[str, Any]],
    kind: str,
    candidate_seed_results: list[dict[str, Any]],
    candidate_coverage_signatures: dict[int, dict[str, str]],
    repeats: int,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    def fold_plan_signature(result: dict[str, Any]) -> str:
        fold_hashes = {
            family: audit["dynamic_row_plan_sha256"]
            for family, audit in result["threshold"]["fold_audits"].items()
        }
        return hashlib.sha256(
            json.dumps(
                fold_hashes, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()

    candidate_fold_signatures = {
        fold_plan_signature(result) for result in candidate_seed_results
    }
    control_fold_signatures = {fold_plan_signature(result) for result in rows}
    shared_dynamic_lofo_plan = (
        len(candidate_fold_signatures) == 1
        and control_fold_signatures == candidate_fold_signatures
    )
    family_names = sorted(
        candidate_seed_results[0]["splits"]["dev"]["family_style_accuracy"][
            "paraphrase"
        ]
    )
    by_repeat = {
        repeat: [row for row in rows if row["repeat"] == repeat]
        for repeat in range(repeats)
    }
    if any(len(group) != len(candidate_seed_results) for group in by_repeat.values()):
        raise AssertionError("control aggregation did not have five hash seeds per repeat")
    repeat_seed_mean_ba = [
        float(
            np.mean(
                [
                    row["splits"]["dev"]["style_accuracy"]["paraphrase"]
                    for row in by_repeat[repeat]
                ]
            )
        )
        for repeat in range(repeats)
    ]
    repeat_family_seed_mean = {
        repeat: {
            family: float(
                np.mean(
                    [
                        row["splits"]["dev"]["family_style_accuracy"][
                            "paraphrase"
                        ][family]
                        for row in by_repeat[repeat]
                    ]
                )
            )
            for family in family_names
        }
        for repeat in range(repeats)
    }
    family_mean = {
        family: float(
            np.mean(
                [repeat_family_seed_mean[repeat][family] for repeat in range(repeats)]
            )
        )
        for family in family_names
    }
    candidate_seed_family = [
        result["splits"]["dev"]["family_style_accuracy"]["paraphrase"]
        for result in candidate_seed_results
    ]
    rng = np.random.default_rng(seed)
    gap_samples = np.empty(bootstrap_samples, dtype=np.float64)
    for sample in range(bootstrap_samples):
        selected = rng.integers(0, len(family_names), size=len(family_names))
        chosen = [family_names[index] for index in selected]
        candidate_mean = float(
            np.mean(
                [
                    candidate_seed_family[seed_index][family]
                    for seed_index in range(len(candidate_seed_family))
                    for family in chosen
                ]
            )
        )
        control_repeat_means = [
            float(
                np.mean(
                    [repeat_family_seed_mean[repeat][family] for family in chosen]
                )
            )
            for repeat in range(repeats)
        ]
        control_p95 = float(
            np.quantile(control_repeat_means, 0.95, method="higher")
        )
        gap_samples[sample] = candidate_mean - control_p95
    coverage_identical = all(
        row["coverage_signatures"]
        == candidate_coverage_signatures[row["hash_seed"]]
        for row in rows
    )
    return {
        "kind": kind,
        "runs": len(rows),
        "repeats": repeats,
        "hash_seeds_per_repeat": len(candidate_seed_results),
        "aggregation_order": "family -> five-seed mean -> 32-repeat p95(method=higher)",
        "repeat_seed_mean_dev_paraphrase_ba": repeat_seed_mean_ba,
        "dev_paraphrase_ba_mean": float(np.mean(repeat_seed_mean_ba)),
        "dev_paraphrase_ba_p95": float(
            np.quantile(repeat_seed_mean_ba, 0.95, method="higher")
        ),
        "family_accuracy_mean": family_mean,
        "coverage_identical": coverage_identical,
        "candidate_dynamic_lofo_plan_signatures": sorted(
            candidate_fold_signatures
        ),
        "control_dynamic_lofo_plan_signatures": sorted(control_fold_signatures),
        "all_controls_share_candidate_dynamic_lofo_plan": shared_dynamic_lofo_plan,
        "mapping_audits": mapping_audits,
        "all_nonself_at_least_99pct": all(
            audit.get("nonself_at_least_99pct", False)
            for audit in mapping_audits
        ),
        "all_controls_valid": all(
            audit.get("valid_rewire", audit.get("valid_control", False))
            for audit in mapping_audits
        ),
        "candidate_minus_control_p95_family_bootstrap": {
            "samples": bootstrap_samples,
            "mean": float(gap_samples.mean()),
            "ci95_low": float(np.quantile(gap_samples, 0.025)),
            "ci95_high": float(np.quantile(gap_samples, 0.975)),
        },
    }


def aho_exact_matches(text: str, patterns: Iterable[str]) -> set[str]:
    return set().union(*aho_sentence_hits(text, patterns).values())


def aho_sentence_hits(text: str, patterns: Iterable[str]) -> dict[int, set[str]]:
    """Exact Hangul-token sequence matches, grouped by hard sentence boundary."""
    patterns = {pattern for pattern in patterns if pattern}
    transitions: list[dict[str, int]] = [{}]
    failure = [0]
    output: list[list[str]] = [[]]
    for pattern in sorted(patterns):
        state = 0
        tokens = phrase_words(pattern)
        if not tokens:
            continue
        for token in tokens:
            if token not in transitions[state]:
                transitions[state][token] = len(transitions)
                transitions.append({})
                failure.append(0)
                output.append([])
            state = transitions[state][token]
        output[state].append(pattern)
    queue = deque(transitions[0].values())
    while queue:
        state = queue.popleft()
        for token, next_state in transitions[state].items():
            queue.append(next_state)
            fallback = failure[state]
            while fallback and token not in transitions[fallback]:
                fallback = failure[fallback]
            failure[next_state] = transitions[fallback].get(token, 0)
            output[next_state].extend(output[failure[next_state]])
    hits: dict[int, set[str]] = defaultdict(set)
    sentence = 0
    state = 0
    for token in exact104a.token_events(text):
        if token is None:
            sentence += 1
            state = 0
            continue
        while state and token not in transitions[state]:
            state = failure[state]
        state = transitions[state].get(token, 0)
        if output[state]:
            hits[sentence].update(output[state])
    return dict(hits)


def empirical_balance_audit(
    graph: CorpusGraph,
    rows_by_split: dict[str, list[EvaluationRow]],
    phrase_cache: dict[str, PhraseAtoms],
) -> dict[str, Any]:
    """Audit the exact rows actually scored, never an upstream proxy dataset."""
    split_audits = {}
    for split, rows in rows_by_split.items():
        if split == "semantic_near_dev":
            continue

        def unit_signature(phrase: str) -> tuple[int, int, tuple[int, ...]]:
            item = phrase_cache[phrase]
            return (
                len(item.raw_atom_addresses),
                len(item.atom_ids),
                tuple(
                    sorted(
                        frequency_bin(int(graph.atom_support[atom_id]))
                        for atom_id in item.atom_ids
                    )
                ),
            )

        def conditional_ceiling(side: str) -> float:
            grouped: dict[str, list[int]] = defaultdict(list)
            for row in rows:
                phrase = row.event_phrase if side == "event" else row.query_phrase
                grouped[phrase].append(row.label)
            return sum(
                max(Counter(labels).values()) for labels in grouped.values()
            ) / max(1, len(rows))

        fields = (
            "event_phrase",
            "query_phrase",
            "voice_style",
            "family",
            "query_family",
            "event_atom_support",
            "query_atom_support",
            "event_voice_style_atom_support",
            "query_voice_style_atom_support",
        )
        by_label = {
            label: {field: Counter() for field in fields} for label in (0, 1)
        }
        label_counts = Counter(row.label for row in rows)
        cell_counts = Counter()
        prompts: dict[tuple[str, str], int] = {}
        conflicts = 0
        negative_maps: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
        negative_self_pairs = 0
        negative_semantic_near_pairs = 0
        for row in rows:
            event_signature = unit_signature(row.event_phrase)
            query_signature = unit_signature(row.query_phrase)
            counters = by_label[row.label]
            counters["event_phrase"][row.event_phrase] += 1
            counters["query_phrase"][row.query_phrase] += 1
            counters["voice_style"][(row.voice, row.style)] += 1
            counters["family"][row.family] += 1
            counters["query_family"][row.query_family] += 1
            counters["event_atom_support"][event_signature] += 1
            counters["query_atom_support"][query_signature] += 1
            counters["event_voice_style_atom_support"][(
                row.voice,
                row.style,
                event_signature,
            )] += 1
            counters["query_voice_style_atom_support"][(
                row.voice,
                row.style,
                query_signature,
            )] += 1
            prompt = (row.event_phrase, row.query_phrase)
            prior = prompts.setdefault(prompt, row.label)
            conflicts += int(prior != row.label)
            cell_counts[(row.family, row.voice, row.style, row.label)] += 1
            if row.label == 0:
                negative_maps[(row.voice, row.style)][row.family] = row.query_family
                negative_self_pairs += int(row.family == row.query_family)
                negative_semantic_near_pairs += int(
                    relation105b.semantically_near(row.family, row.query_family)
                )

        family_names = sorted({row.family for row in rows})
        exact_one_per_cell = all(
            cell_counts[(family, voice, style, label)] == 1
            for family in family_names
            for voice in ("active", "receive")
            for style in ("lexical", "paraphrase")
            for label in (0, 1)
        )
        bijective_by_stratum = len(negative_maps) == 4 and all(
            set(mapping) == set(family_names)
            and set(mapping.values()) == set(family_names)
            for mapping in negative_maps.values()
        )
        event_ceiling = conditional_ceiling("event")
        query_ceiling = conditional_ceiling("query")
        audit = {
            "actual_relation_rows": len(rows),
            "label_counts": {str(label): label_counts[label] for label in (0, 1)},
            "label_count_exact": label_counts[0] == label_counts[1],
            "exact_one_positive_and_negative_per_family_voice_style": exact_one_per_cell,
            "event_phrase_marginal_exact": by_label[1]["event_phrase"]
            == by_label[0]["event_phrase"],
            "query_phrase_marginal_exact": by_label[1]["query_phrase"]
            == by_label[0]["query_phrase"],
            "voice_style_marginal_exact": by_label[1]["voice_style"]
            == by_label[0]["voice_style"],
            "family_marginal_exact": by_label[1]["family"]
            == by_label[0]["family"],
            "query_family_marginal_exact": by_label[1]["query_family"]
            == by_label[0]["query_family"],
            "event_atom_count_support_marginal_exact": by_label[1]["event_atom_support"]
            == by_label[0]["event_atom_support"],
            "query_atom_count_support_marginal_exact": by_label[1]["query_atom_support"]
            == by_label[0]["query_atom_support"],
            "event_voice_style_atom_support_marginal_exact": by_label[1][
                "event_voice_style_atom_support"
            ]
            == by_label[0]["event_voice_style_atom_support"],
            "query_voice_style_atom_support_marginal_exact": by_label[1][
                "query_voice_style_atom_support"
            ]
            == by_label[0]["query_voice_style_atom_support"],
            "negative_query_mapping_bijective_per_voice_style": bijective_by_stratum,
            "negative_self_pairs": negative_self_pairs,
            "negative_semantic_near_pairs": negative_semantic_near_pairs,
            "event_only_empirical_bayes_ceiling": event_ceiling,
            "query_only_empirical_bayes_ceiling": query_ceiling,
            "conflicting_duplicate_prompts": conflicts,
            "negative_query_family_maps": {
                f"{voice}/{style}": mapping
                for (voice, style), mapping in sorted(negative_maps.items())
            },
        }
        required = (
            audit["label_count_exact"]
            and audit["exact_one_positive_and_negative_per_family_voice_style"]
            and audit["event_phrase_marginal_exact"]
            and audit["query_phrase_marginal_exact"]
            and audit["voice_style_marginal_exact"]
            and audit["family_marginal_exact"]
            and audit["query_family_marginal_exact"]
            and audit["event_atom_count_support_marginal_exact"]
            and audit["query_atom_count_support_marginal_exact"]
            and audit["event_voice_style_atom_support_marginal_exact"]
            and audit["query_voice_style_atom_support_marginal_exact"]
            and audit["negative_query_mapping_bijective_per_voice_style"]
            and audit["negative_self_pairs"] == 0
            and audit["negative_semantic_near_pairs"] == 0
            and event_ceiling == 0.5
            and query_ceiling == 0.5
            and conflicts == 0
        )
        audit["all_registered_balance_invariants_pass"] = required
        if not required:
            raise AssertionError(f"{split} direct relation balance failed: {audit}")
        split_audits[split] = audit
    return split_audits


def fresh_sealed_static_audit() -> dict[str, Any]:
    old_families = (
        relation105b.TRAIN_FAMILIES
        + relation105b.DEV_FAMILIES
        + relation105b.SEALED_FAMILIES
    )
    old_entities = set(
        relation105b.TRAIN_ENTITIES
        + relation105b.WITHIN_ENTITIES
        + relation105b.FAMILY_ENTITIES
        + relation105b.SEALED_ENTITIES
    )
    old_names = {family.name for family in old_families}
    old_predicates = {
        predicate
        for family in old_families
        for predicate in (family.active_predicate, family.passive_predicate)
    }
    old_queries = {
        query
        for family in old_families
        for query in family.actor_queries + family.patient_queries
    }
    fresh_names = {family.name for family in FRESH_SEALED_105D_FAMILIES}
    fresh_predicates = {
        predicate
        for family in FRESH_SEALED_105D_FAMILIES
        for predicate in (family.active_predicate, family.passive_predicate)
    }
    fresh_queries = {
        query
        for family in FRESH_SEALED_105D_FAMILIES
        for query in family.actor_queries + family.patient_queries
    }
    result = {
        "families": len(FRESH_SEALED_105D_FAMILIES),
        "entities": len(FRESH_SEALED_105D_ENTITIES),
        "name_overlap": len(old_names & fresh_names),
        "predicate_overlap": len(old_predicates & fresh_predicates),
        "query_overlap": len(old_queries & fresh_queries),
        "entity_overlap": len(old_entities & set(FRESH_SEALED_105D_ENTITIES)),
        "corpus_coverage_key_score_touched": False,
    }
    if any(result[name] for name in ("name_overlap", "predicate_overlap", "query_overlap", "entity_overlap")):
        raise AssertionError(f"fresh sealed static overlap: {result}")
    return result


def leakage_audit(
    text: str,
    split_families: dict[str, tuple[relation105b.RelationFamily, ...]],
    split_entities: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    overlap_rows = []
    for split, families in split_families.items():
        for family in families:
            for predicate in (family.active_predicate, family.passive_predicate):
                event_words = set(phrase_words(predicate))
                query_phrase = strip_query_template(family.actor_queries[1])
                query_words = set(phrase_words(query_phrase))
                event_atoms = {
                    atom.address
                    for word in event_words
                    for atom in atom_candidates(word)
                }
                query_atoms = {
                    atom.address
                    for word in query_words
                    for atom in atom_candidates(word)
                }
                overlap_rows.append(
                    {
                        "split": split,
                        "family": family.name,
                        "predicate": predicate,
                        "exact_word_overlap": len(event_words & query_words),
                        "two_char_atom_overlap": len(event_atoms & query_atoms),
                    }
                )
    all_families = tuple(
        family for families in split_families.values() for family in families
    )
    pairwise_overlap: dict[str, Any] = {}
    total_split_overlap = 0
    split_names = list(split_families)
    for left_index, left in enumerate(split_names):
        left_strings = relation105b.family_strings(split_families[left])
        for right in split_names[left_index + 1 :]:
            right_strings = relation105b.family_strings(split_families[right])
            fields = {
                field: sorted(left_strings[field] & right_strings[field])
                for field in ("names", "predicates", "queries")
            }
            fields["entities"] = sorted(
                set(split_entities[left]) & set(split_entities[right])
            )
            count = sum(len(values) for values in fields.values())
            total_split_overlap += count
            pairwise_overlap[f"{left}__{right}"] = {
                "total": count,
                **fields,
            }
    full_statements = set()
    query_phrases_by_split = {}
    positive_pairs_by_style: dict[str, list[tuple[str, str]]] = {
        "same_root_lexical": [],
        "root_disjoint_paraphrase": [],
    }
    for split, families in split_families.items():
        full_statements.update(
            row.statement.strip()
            for row in relation105b.build_role_examples(
                families, split_entities[split], 2
            )
        )
        query_phrases_by_split[split] = {
            strip_query_template(query)
            for family in families
            for query in family.actor_queries
        }
        for family in families:
            for predicate in (family.active_predicate, family.passive_predicate):
                positive_pairs_by_style["same_root_lexical"].append(
                    (predicate, strip_query_template(family.actor_queries[0]))
                )
                positive_pairs_by_style["root_disjoint_paraphrase"].append(
                    (predicate, strip_query_template(family.actor_queries[1]))
                )
    all_query_phrases = set().union(*query_phrases_by_split.values())
    leakage_patterns = (
        full_statements
        | all_query_phrases
        | {
            value
            for pairs in positive_pairs_by_style.values()
            for pair in pairs
            for value in pair
        }
    )
    sentence_hits = aho_sentence_hits(text, leakage_patterns)
    all_exact_hits = set().union(*sentence_hits.values())
    statement_duplicates = full_statements & all_exact_hits
    query_hits = all_query_phrases & all_exact_hits
    cooccurrences_by_style = {
        style: [
            pair
            for pair in pairs
            if any(
                pair[0] in hits and pair[1] in hits
                for hits in sentence_hits.values()
            )
        ]
        for style, pairs in positive_pairs_by_style.items()
    }
    query_template_leaks = sum(
        QUERY_TEMPLATE in phrase_words(strip_query_template(family.actor_queries[variant]))
        for family in all_families
        for variant in (0, 1)
    )
    upstream = relation105b.dataset_self_test()
    return {
        "event_paraphrase_exact_word_overlap": sum(
            row["exact_word_overlap"] for row in overlap_rows
        ),
        "event_paraphrase_two_char_atom_overlap": sum(
            row["two_char_atom_overlap"] for row in overlap_rows
        ),
        "overlap_rows": overlap_rows,
        "entity_voice_style_match_no_balance_exact": (
            upstream["event_only_conditional_bayes_ceiling"] == 0.5
            and upstream["query_only_conditional_bayes_ceiling"] == 0.5
        ),
        "train_dev_audit_holdout_family_query_entity_overlap": total_split_overlap,
        "split_pairwise_exact_overlap": pairwise_overlap,
        "synthetic_full_statement_exact_corpus_duplicates": len(statement_duplicates),
        "duplicate_full_statement_examples": sorted(statement_duplicates)[:20],
        "positive_root_disjoint_paraphrase_event_query_same_sentence_cooccurrences": len(
            cooccurrences_by_style["root_disjoint_paraphrase"]
        ),
        "positive_root_disjoint_paraphrase_event_query_same_sentence_examples": cooccurrences_by_style[
            "root_disjoint_paraphrase"
        ][:20],
        "positive_same_root_lexical_event_query_same_sentence_cooccurrences_report_only": len(
            cooccurrences_by_style["same_root_lexical"]
        ),
        "positive_same_root_lexical_event_query_same_sentence_examples_report_only": cooccurrences_by_style[
            "same_root_lexical"
        ][:20],
        "natural_query_phrase_corpus_hits": {
            split: {
                "hits": len(phrases & query_hits),
                "total": len(phrases),
                "examples": sorted(phrases & query_hits),
            }
            for split, phrases in query_phrases_by_split.items()
        },
        "query_template_atom_input": query_template_leaks,
        "corpus_contains_unsupervised_individual_words_allowed": True,
    }


def coverage_audit(
    graph: CorpusGraph,
    phrase_cache: dict[str, PhraseAtoms],
    rows_by_split: dict[str, list[EvaluationRow]],
) -> dict[str, Any]:
    result = {}
    split_family_map = {
        "train": relation105b.TRAIN_FAMILIES,
        "dev": relation105b.DEV_FAMILIES,
        "audit_holdout": relation105b.SEALED_FAMILIES,
    }
    for split, families in split_family_map.items():
        predicate_phrases = [
            predicate
            for family in families
            for predicate in (family.active_predicate, family.passive_predicate)
        ]
        query_phrases = [
            strip_query_template(query)
            for family in families
            for query in family.actor_queries
        ]
        local_phrases = {
            phrase: phrase_cache.get(phrase) or phrase_atoms(graph, phrase)
            for phrase in predicate_phrases + query_phrases
        }
        predicate_usable = sum(local_phrases[phrase].valid for phrase in predicate_phrases)
        query_usable = sum(local_phrases[phrase].valid for phrase in query_phrases)
        result[split] = {
            "predicate_usable_phrases": predicate_usable,
            "predicate_total_phrases": len(predicate_phrases),
            "predicate_usable_fraction": predicate_usable / len(predicate_phrases),
            "query_usable_phrases": query_usable,
            "query_total_phrases": len(query_phrases),
            "query_usable_fraction": query_usable / len(query_phrases),
        }
    for split, rows in rows_by_split.items():
        result.setdefault(split, {})["evaluation_event_valid_fraction"] = float(
            np.mean([phrase_cache[row.event_phrase].valid for row in rows])
        )
        result.setdefault(split, {})["evaluation_query_valid_fraction"] = float(
            np.mean([phrase_cache[row.query_phrase].valid for row in rows])
        )
        result.setdefault(split, {})["evaluation_joint_valid_fraction"] = float(
            np.mean(
                [
                    phrase_cache[row.event_phrase].valid
                    and phrase_cache[row.query_phrase].valid
                    for row in rows
                ]
            )
        )
    return result


def finalize_seed_coverage(
    coverage: dict[str, Any],
    candidate_seed_results: list[dict[str, Any]],
    rows_by_split: dict[str, list[EvaluationRow]],
) -> dict[str, Any]:
    output = json.loads(json.dumps(coverage))
    split_families = {
        "train": relation105b.TRAIN_FAMILIES,
        "dev": relation105b.DEV_FAMILIES,
    }
    if "fresh_sealed_105D" in rows_by_split:
        split_families["fresh_sealed_105D"] = FRESH_SEALED_105D_FAMILIES
    for split, families in split_families.items():
        predicate_phrases = [
            predicate
            for family in families
            for predicate in (family.active_predicate, family.passive_predicate)
        ]
        query_phrases = [
            strip_query_template(query)
            for family in families
            for query in family.actor_queries
        ]
        rows = rows_by_split[split]
        seed_rows = []
        for result in candidate_seed_results:
            validity = result["phrase_validity"]
            seed_rows.append(
                {
                    "hash_seed": result["hash_seed"],
                    "predicate_usable_phrases": sum(
                        validity[phrase] for phrase in predicate_phrases
                    ),
                    "query_usable_phrases": sum(
                        validity[phrase] for phrase in query_phrases
                    ),
                    "event_valid_fraction": float(
                        np.mean([validity[row.event_phrase] for row in rows])
                    ),
                    "query_valid_fraction": float(
                        np.mean([validity[row.query_phrase] for row in rows])
                    ),
                    "joint_valid_fraction": float(
                        np.mean(
                            [
                                validity[row.event_phrase]
                                and validity[row.query_phrase]
                                for row in rows
                            ]
                        )
                    ),
                }
            )
        output.setdefault(split, {})["final_per_hash_seed"] = seed_rows
        output[split]["predicate_usable_phrases_min"] = min(
            row["predicate_usable_phrases"] for row in seed_rows
        )
        output[split]["event_valid_fraction_min"] = min(
            row["event_valid_fraction"] for row in seed_rows
        )
        output[split]["query_valid_fraction_min"] = min(
            row["query_valid_fraction"] for row in seed_rows
        )
        output[split]["joint_valid_fraction_min"] = min(
            row["joint_valid_fraction"] for row in seed_rows
        )
    return output


def exact_identity_audit(
    rows_by_split: dict[str, list[EvaluationRow]],
    extra_entities: tuple[str, ...] = (),
) -> dict[str, Any]:
    phrases = {
        phrase
        for rows in rows_by_split.values()
        for row in rows
        for phrase in (row.event_phrase, row.query_phrase)
    }
    entities = set(
        relation105b.TRAIN_ENTITIES
        + relation105b.WITHIN_ENTITIES
        + relation105b.FAMILY_ENTITIES
        + relation105b.SEALED_ENTITIES
        + extra_entities
    )
    phrase_addresses = {phrase: exact_sequence_address(phrase) for phrase in phrases}
    entity_addresses = {
        entity: exact104a.exact_word_address(entity) for entity in entities
    }
    return {
        "exact_phrase_addresses": len(phrase_addresses),
        "exact_phrase_address_collisions": len(phrase_addresses)
        - len(set(phrase_addresses.values())),
        "exact_phrase_address_payload_bytes": sum(
            len(address) for address in phrase_addresses.values()
        ),
        "exact_entity_addresses": len(entity_addresses),
        "exact_entity_address_collisions": len(entity_addresses)
        - len(set(entity_addresses.values())),
        "exact_entity_address_payload_bytes": sum(
            len(address) for address in entity_addresses.values()
        ),
        "similarity_key_replaces_exact_identity": False,
    }


def self_test() -> dict[str, Any]:
    long_word = "가나다라마바사아자차카타파하"
    long_atoms = atom_candidates(long_word)
    if len(long_atoms) != MAX_ATOMS_PER_WORD:
        raise AssertionError("long word did not obey atom cap")
    if long_atoms[0].text != long_word[:2] or long_atoms[1].text != long_word[-2:]:
        raise AssertionError("boundary atoms were not retained first")
    singleton = atom_candidates("한")
    if len(singleton) != 1 or not singleton[0].singleton_boundary:
        raise AssertionError("singleton boundary atom failed")
    repeated = atom_candidates("가가가")
    if len(repeated) != 1:
        raise AssertionError("word-local atom deduplication failed")
    threshold = optimal_integer_threshold(
        np.asarray([32, 32], dtype=np.int16),
        np.asarray([1, 0], dtype=np.int8),
    )
    if threshold != KEY_BITS + 1:
        raise AssertionError("threshold tie did not prefer higher NO_READ boundary")
    synthetic_sentences = (
        "철수는 도왔다 영희를.",
        "민수는 도왔다 수진을.",
        "준호는 도왔다 미나를.",
        "상우는 도왔다 지영을.",
    )
    synthetic = " ".join(synthetic_sentences * 4)
    graph = build_corpus_graph(synthetic)
    hashes, hash_audit = build_context_hash_arrays(graph, HASH_SEEDS[0])
    (
        atom_keys,
        word_keys,
        atom_seed_valid,
        exact_word_seed_valid,
        key_audit,
    ) = build_unit_keys(graph, hashes, HASH_SEEDS[0])
    phrase = phrase_atoms(graph, "도왔다")
    composed = compose_phrase_key(
        phrase, atom_keys, HASH_SEEDS[0], atom_valid=atom_seed_valid
    )
    if not composed.valid or len(phrase.atom_ids) != 2:
        raise AssertionError("synthetic valid two-atom phrase was not compiled")
    if int.from_bytes(
        np.packbits(composed.reference_bits, bitorder="little").tobytes(), "little"
    ) != composed.packed:
        raise AssertionError("packed phrase self-test failed")
    if hash_audit["context_hash_collisions"] or key_audit["atom_unit_key_mismatches"]:
        raise AssertionError("unit-key self-test failed")
    rewired, rewiring_audit = edge_rewiring_control(
        graph, SEED + 700_000, set(phrase.atom_ids)
    )
    _, rewired_key_audit = rewired_control_atom_keys(
        graph,
        hashes,
        HASH_SEEDS[0],
        rewired,
        set(phrase.atom_ids),
        atom_keys,
    )
    if (
        not rewiring_audit["global_stratified_endpoint_multiset_preserved"]
        or not rewiring_audit["atom_row_qppmi_multiset_preserved"]
        or rewired_key_audit["rewired_unit_key_mismatches"]
    ):
        raise AssertionError("edge-rewiring invariant self-test failed")
    _, atom_control_audit = atom_control_mapping(
        graph, SEED + 800_000, atom_seed_valid
    )
    if not atom_control_audit["global_injective_bijection"]:
        raise AssertionError("atom-control injectivity self-test failed")
    relation_plan = build_relation_row_plan(False)
    if len(relation_plan.rows_by_split["train"]) != 192:
        raise AssertionError("direct canonical train row count changed")
    if not all(
        audit["heldout_absent_from_both_endpoints"]
        and audit["expected_23_positive_23_negative_per_stratum"]
        for audit in relation_plan.audit["lofo_folds"].values()
    ):
        raise AssertionError("two-sided dynamic LOFO self-test failed")
    relation_phrase_cache = cache_phrase_atoms(
        graph, relation_plan.rows_by_split
    )
    relation_balance = empirical_balance_audit(
        graph, relation_plan.rows_by_split, relation_phrase_cache
    )
    registered_args = argparse.Namespace(
        profile=False,
        train_chars=TRAIN_CHARS,
        hash_seed_count=len(HASH_SEEDS),
        context_controls=CONTEXT_CONTROL_REPEATS,
        atom_controls=ATOM_CONTROL_REPEATS,
        bootstrap_samples=BOOTSTRAP_SAMPLES,
    )
    registered_audit = registered_configuration_audit(
        registered_args, REGISTERED_CORPUS_SHA256
    )
    return {
        "upstream_relation_dataset": relation105b.dataset_self_test(),
        "fresh_sealed_105D_static": fresh_sealed_static_audit(),
        "ordinary_atom_example": [atom.text for atom in atom_candidates("평가했다")],
        "singleton_boundary_tag": singleton[0].address[:1].decode("ascii"),
        "long_word_atom_count": len(long_atoms),
        "long_word_boundary_atoms": [long_atoms[0].text, long_atoms[1].text],
        "word_local_duplicate_atoms_removed": True,
        "higher_threshold_tie_rule": threshold,
        "synthetic_three_pass_graph": graph.corpus_stats,
        "synthetic_hash_audit": hash_audit,
        "synthetic_key_audit": key_audit,
        "synthetic_phrase_key_parity": True,
        "synthetic_edge_rewiring_audit": rewiring_audit,
        "synthetic_rewired_key_audit": rewired_key_audit,
        "synthetic_atom_control_audit": atom_control_audit,
        "direct_relation_row_plan": {
            "canonical_train_rows": len(relation_plan.rows_by_split["train"]),
            "lofo_folds": len(relation_plan.lofo_train_rows),
            "shared_row_plan_sha256": relation_plan.audit[
                "shared_row_plan_sha256"
            ],
            "all_heldout_absent_from_both_endpoints": True,
            "all_folds_23_positive_23_negative_per_stratum": True,
            "actual_row_balance_all_pass": all(
                audit["all_registered_balance_invariants_pass"]
                for audit in relation_balance.values()
            ),
        },
        "valid_atom_rule": "support>=4 and qPPMI_features>=4 and seed_accumulator_L1>0",
        "valid_phrase_minimum_atoms": 2,
        "registered_full_configuration_self_test": registered_audit[
            "eligible_for_registered_research_verdict"
        ],
    }


def registered_configuration_audit(
    args: argparse.Namespace,
    corpus_sha256: str,
) -> dict[str, Any]:
    expected = {
        "train_chars": TRAIN_CHARS,
        "hash_seed_count": len(HASH_SEEDS),
        "context_controls": CONTEXT_CONTROL_REPEATS,
        "atom_controls": ATOM_CONTROL_REPEATS,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "corpus_sha256": REGISTERED_CORPUS_SHA256,
    }
    actual = {
        "train_chars": args.train_chars,
        "hash_seed_count": args.hash_seed_count,
        "context_controls": args.context_controls,
        "atom_controls": args.atom_controls,
        "bootstrap_samples": args.bootstrap_samples,
        "corpus_sha256": corpus_sha256,
    }
    exact = actual == expected
    audit = {
        "profile_exempt_from_full_configuration_gate": bool(args.profile),
        "expected": expected,
        "actual": actual,
        "exact_registered_configuration": exact,
        "eligible_for_registered_research_verdict": (not args.profile and exact),
    }
    if not args.profile and not exact:
        raise RuntimeError(f"unregistered 105D full configuration: {audit}")
    return audit


def validate_dev_pass_artifact(
    artifact_path: Path,
    corpus_sha256: str,
    code_sha256: str,
    card_sha256: str,
) -> dict[str, Any]:
    artifact_path = artifact_path.resolve()
    if not artifact_path.is_file():
        raise RuntimeError(f"dev-pass artifact not found: {artifact_path}")
    artifact_sha256 = sha256_file(artifact_path)
    try:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    except Exception as error:
        raise RuntimeError(f"invalid dev-pass JSON: {artifact_path}") from error
    source = artifact.get("source", {})
    configuration = artifact.get("configuration", {})
    checks = {
        "verdict_is_registered_dev_pass": artifact.get("verdict")
        == "GLIM_NATIVE_CSC64_RELATION_KEY_DEV_PASS",
        "fresh_sealed_was_locked": artifact.get("fresh_sealed_105D_status")
        == "LOCKED_NOT_TOUCHED_BY_COVERAGE_KEY_OR_SCORE",
        "sealed_was_disabled": configuration.get("sealed_enabled") is False,
        "profile_was_false": configuration.get("profile") is False,
        "registered_train_chars": configuration.get("train_chars") == TRAIN_CHARS,
        "registered_hash_seeds": configuration.get("hash_seeds")
        == list(HASH_SEEDS),
        "registered_context_controls": configuration.get(
            "context_control_repeats"
        )
        == CONTEXT_CONTROL_REPEATS,
        "registered_atom_controls": configuration.get("atom_control_repeats")
        == ATOM_CONTROL_REPEATS,
        "registered_bootstrap": configuration.get("bootstrap_samples")
        == BOOTSTRAP_SAMPLES,
        "registered_configuration_flag": configuration.get(
            "exact_registered_configuration"
        )
        is True,
        "corpus_sha_matches_registered_current": source.get("corpus_sha256")
        == corpus_sha256
        == REGISTERED_CORPUS_SHA256,
        "code_sha_matches_current": source.get("code_sha256") == code_sha256,
        "card_sha_matches_current": source.get("experiment_card_sha256")
        == card_sha256,
    }
    valid = all(checks.values())
    audit = {
        "path": str(artifact_path),
        "sha256": artifact_sha256,
        "checks": checks,
        "valid_bound_prior_dev_pass": valid,
    }
    if not valid:
        raise RuntimeError(f"dev-pass artifact provenance rejected: {audit}")
    return audit


def decide_verdict(
    profile: bool,
    coverage: dict[str, Any],
    leakage: dict[str, Any],
    candidate: dict[str, Any],
    context_controls: dict[str, Any],
    atom_controls: dict[str, Any],
    anchors: dict[str, Any],
    packed: dict[str, Any],
    efficiency: dict[str, Any],
    hash_seed_count: int,
) -> tuple[str, dict[str, Any]]:
    if profile:
        return "PROFILE_SMOKE_ONLY_NO_VERDICT", {
            "profile_only": True,
            "registered_25M_5seed_32plus32_gate_evaluated": False,
        }
    dev_paraphrase = candidate["dev_paraphrase"]
    dev_lexical = candidate["dev_lexical"]
    context_p95 = context_controls["dev_paraphrase_ba_p95"]
    atom_p95 = atom_controls["dev_paraphrase_ba_p95"]
    context_gap_bootstrap = context_controls[
        "candidate_minus_control_p95_family_bootstrap"
    ]
    atom_gap_bootstrap = atom_controls[
        "candidate_minus_control_p95_family_bootstrap"
    ]
    exact_common_applicable = anchors[
        "exact_word_common_quality_gate_applicable"
    ]
    exact_common_gap = anchors[
        "candidate_minus_exact_word_common_eligible_ba"
    ]
    gates = {
        "dev_predicate_usable_at_least_14_of_16": coverage["dev"][
            "predicate_usable_phrases_min"
        ]
        >= 14,
        "dev_event_phrase_valid_coverage_ge_090": coverage["dev"][
            "event_valid_fraction_min"
        ]
        >= 0.90,
        "dev_query_phrase_valid_coverage_ge_090": coverage["dev"][
            "query_valid_fraction_min"
        ]
        >= 0.90,
        "same_root_lexical_ba_ge_085": dev_lexical["balanced_accuracy_mean"] >= 0.85,
        "dev_paraphrase_ba_mean_ge_070": dev_paraphrase[
            "balanced_accuracy_mean"
        ]
        >= 0.70,
        "four_of_five_hash_seeds_ge_065": sum(
            value >= 0.65 for value in dev_paraphrase["seed_balanced_accuracy"]
        )
        >= 4
        and hash_seed_count == 5,
        "dev_family_bootstrap_low_gt_055": dev_paraphrase["family_bootstrap"][
            "ci95_low"
        ]
        > 0.55,
        "candidate_minus_context_control_p95_ge_010": dev_paraphrase[
            "balanced_accuracy_mean"
        ]
        - context_p95
        >= 0.10,
        "candidate_minus_atom_control_p95_ge_010": dev_paraphrase[
            "balanced_accuracy_mean"
        ]
        - atom_p95
        >= 0.10,
        "context_control_family_gap_ci_low_gt_0": context_gap_bootstrap[
            "ci95_low"
        ]
        > 0.0,
        "atom_control_family_gap_ci_low_gt_0": atom_gap_bootstrap["ci95_low"]
        > 0.0,
        "semantic_near_negative_ba_ge_060": candidate[
            "semantic_near_negative_ba_mean"
        ]
        >= 0.60,
        "form_only_paraphrase_ba_le_055": anchors["form_only"]["splits"]["dev"][
            "style_accuracy"
        ]["paraphrase"]
        <= 0.55,
        "candidate_minus_exact_word_common_eligible_ge_010_or_diagnostic": (
            not exact_common_applicable
            or (exact_common_gap is not None and exact_common_gap >= 0.10)
        ),
        "exact_word_common_quality_gate_applicable": exact_common_applicable,
        "context_control_nonself_each_ge_099": context_controls[
            "all_nonself_at_least_99pct"
        ],
        "atom_control_nonself_each_ge_099": atom_controls[
            "all_nonself_at_least_99pct"
        ],
        "all_controls_valid": context_controls["all_controls_valid"]
        and atom_controls["all_controls_valid"],
        "control_coverage_identical": context_controls["coverage_identical"]
        and atom_controls["coverage_identical"],
        "controls_share_candidate_dynamic_lofo_plan": context_controls[
            "all_controls_share_candidate_dynamic_lofo_plan"
        ]
        and atom_controls["all_controls_share_candidate_dynamic_lofo_plan"],
        "leakage_audit_pass": (
            leakage["event_paraphrase_exact_word_overlap"] == 0
            and leakage["event_paraphrase_two_char_atom_overlap"] == 0
            and leakage["train_dev_audit_holdout_family_query_entity_overlap"] == 0
            and leakage["synthetic_full_statement_exact_corpus_duplicates"] == 0
            and leakage[
                "positive_root_disjoint_paraphrase_event_query_same_sentence_cooccurrences"
            ]
            == 0
            and leakage["query_template_atom_input"] == 0
            and all(
                row["all_registered_balance_invariants_pass"]
                for row in leakage["empirical_balance"].values()
            )
        ),
        "packed_invariants_pass": all(
            packed[name] == 0
            for name in (
                "unit_key_mismatches",
                "phrase_key_mismatches",
                "xnor_score_mismatches",
                "match_action_mismatches",
            )
        )
        and packed["evaluation_row_packed_coverage"] == 1.0,
        "static_efficiency_bounds_pass": (
            efficiency["atom_key_support_flags_table_under_1_mib"]
            and efficiency["training_graph_payload_under_16_mib"]
            and efficiency["query_scratch_at_most_256_bytes"]
            and efficiency["phrase_lookup_at_most_48"]
            and efficiency["vocabulary_pair_storage"] == 0
            and efficiency["global_vocabulary_scan_at_inference"] == 0
        ),
        "context_control_family_gap_bootstrap": context_gap_bootstrap,
        "atom_control_family_gap_bootstrap": atom_gap_bootstrap,
    }
    coverage_pass = all(
        gates[name]
        for name in (
            "dev_predicate_usable_at_least_14_of_16",
            "dev_event_phrase_valid_coverage_ge_090",
            "dev_query_phrase_valid_coverage_ge_090",
        )
    )
    relation_pass = all(
        gates[name]
        for name in (
            "same_root_lexical_ba_ge_085",
            "dev_paraphrase_ba_mean_ge_070",
            "four_of_five_hash_seeds_ge_065",
            "dev_family_bootstrap_low_gt_055",
            "candidate_minus_context_control_p95_ge_010",
            "candidate_minus_atom_control_p95_ge_010",
            "context_control_family_gap_ci_low_gt_0",
            "atom_control_family_gap_ci_low_gt_0",
            "semantic_near_negative_ba_ge_060",
            "form_only_paraphrase_ba_le_055",
            "candidate_minus_exact_word_common_eligible_ge_010_or_diagnostic",
            "packed_invariants_pass",
            "static_efficiency_bounds_pass",
        )
    )
    if not gates["leakage_audit_pass"]:
        verdict = "EVALUATION_LEAKAGE_INVALID"
    elif not coverage_pass:
        verdict = "ATOM_POLICY_COVERAGE_FAIL"
    elif (
        not gates["control_coverage_identical"]
        or not gates["controls_share_candidate_dynamic_lofo_plan"]
        or not gates["context_control_nonself_each_ge_099"]
        or not gates["atom_control_nonself_each_ge_099"]
        or not gates["all_controls_valid"]
    ):
        verdict = "CAUSAL_CONTROL_INVALID"
    elif relation_pass:
        verdict = "GLIM_NATIVE_CSC64_RELATION_KEY_DEV_PASS"
    elif gates["same_root_lexical_ba_ge_085"]:
        verdict = "MORPHOLOGICAL_BACKOFF_ONLY"
    elif not gates["candidate_minus_context_control_p95_ge_010"]:
        verdict = "CONTEXT_SIGNAL_NOT_RELATION_MEANING"
    elif not gates["candidate_minus_atom_control_p95_ge_010"]:
        verdict = "ATOM_COVERAGE_ONLY"
    else:
        verdict = "CSC64_RELATION_KEY_FAIL"
    return verdict, gates


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print(f"[105D-SELF-TEST] {json.dumps(verification, ensure_ascii=False)}")
    if args.self_test:
        return {"code_version": CODE_VERSION, "verification": verification}

    if args.profile and args.allow_sealed:
        raise RuntimeError("profile smoke may not open sealed relations")
    sealed_enabled = bool(args.allow_sealed)
    if sealed_enabled:
        if args.sealed_review_token != SEALED_REVIEW_TOKEN:
            raise RuntimeError(
                "fresh sealed requires the explicit review token in addition to provenance"
            )
        if not args.dev_pass_artifact:
            raise RuntimeError(
                "fresh sealed requires --dev-pass-artifact; plaintext token alone is insufficient"
            )
    elif args.sealed_review_token or args.dev_pass_artifact:
        raise RuntimeError(
            "sealed review token/artifact supplied without --allow-sealed"
        )

    if not args.profile and args.profile_chars != DEFAULT_PROFILE_CHARS:
        raise ValueError("--profile-chars is only valid together with --profile")
    if args.profile and not (
        1 <= args.profile_chars <= min(MAX_PROFILE_CHARS, args.train_chars)
    ):
        raise ValueError(
            "--profile-chars must be in 1..min(5,000,000, --train-chars)"
        )
    train_chars = args.profile_chars if args.profile else args.train_chars
    context_repeats = 2 if args.profile else args.context_controls
    atom_repeats = 2 if args.profile else args.atom_controls
    hash_seed_count = 1 if args.profile else args.hash_seed_count
    bootstrap_samples = 200 if args.profile else args.bootstrap_samples
    if not (1 <= hash_seed_count <= len(HASH_SEEDS)):
        raise ValueError("hash seed count must be in 1..5")
    hash_seeds = HASH_SEEDS[:hash_seed_count]
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    pipeline_started = time.perf_counter()
    rss_stop = threading.Event()
    rss_phase = ["baseline"]
    rss_trace: list[tuple[str, int]] = []

    def record_rss(phase: str | None = None) -> int | None:
        value = current_process_rss()
        if value is not None:
            rss_trace.append((phase or rss_phase[0], value))
        return value

    def sample_rss() -> None:
        while not rss_stop.wait(0.01):
            record_rss()

    baseline_rss = record_rss("baseline")
    rss_thread = threading.Thread(target=sample_rss, daemon=True)
    rss_thread.start()
    rss_phase[0] = "pregraph"
    code_path = Path(__file__).resolve()
    card_path = EXPERIMENT_CARD_PATH.resolve()
    code_sha256 = sha256_file(code_path)
    card_sha256 = sha256_file(card_path)
    corpus_sha256 = sha256_file(corpus_path)
    registered_configuration = registered_configuration_audit(
        args, corpus_sha256
    )
    dev_pass_binding = None
    if sealed_enabled:
        dev_pass_binding = validate_dev_pass_artifact(
            Path(args.dev_pass_artifact),
            corpus_sha256,
            code_sha256,
            card_sha256,
        )
    print(f"[105D-DATA] reading registered train region chars={train_chars:,}")
    train_text = read_train_region(corpus_path, train_chars)
    train_region_sha256 = hashlib.sha256(train_text.encode("utf-8")).hexdigest()
    python_peak_bytes = None
    pregraph_retained_rss = record_rss("pregraph")
    graph_started = time.perf_counter()
    rss_phase[0] = "graph"
    graph = build_corpus_graph(train_text)
    graph_seconds = time.perf_counter() - graph_started
    graph_retained_rss = record_rss("graph_retained")
    rss_phase[0] = "postgraph"

    row_plan = build_relation_row_plan(sealed_enabled)
    rows_by_split = row_plan.rows_by_split
    phrase_cache = cache_phrase_atoms(graph, rows_by_split)
    static_families = {
        "train": relation105b.TRAIN_FAMILIES,
        "dev": relation105b.DEV_FAMILIES,
        "audit_holdout": relation105b.SEALED_FAMILIES,
    }
    static_entities = {
        "train": relation105b.TRAIN_ENTITIES,
        "dev": relation105b.FAMILY_ENTITIES,
        "audit_holdout": relation105b.SEALED_ENTITIES,
    }
    if sealed_enabled:
        static_families["fresh_sealed_105D"] = FRESH_SEALED_105D_FAMILIES
        static_entities["fresh_sealed_105D"] = FRESH_SEALED_105D_ENTITIES
    leakage = leakage_audit(train_text, static_families, static_entities)
    coverage = coverage_audit(graph, phrase_cache, rows_by_split)
    identity = exact_identity_audit(
        rows_by_split,
        FRESH_SEALED_105D_ENTITIES if sealed_enabled else (),
    )
    balance = empirical_balance_audit(graph, rows_by_split, phrase_cache)
    leakage["empirical_balance"] = balance
    needed_atom_ids = {
        atom_id
        for phrase in phrase_cache.values()
        for atom_id in phrase.atom_ids
    }

    candidate_seed_results = []
    exact_word_seed_results = []
    context_control_results = []
    atom_control_results = []
    hash_audits = []
    unit_key_audits = []
    context_mapping_audits = []
    atom_mapping_audits = []
    rewired_unit_key_audits = []
    total_phrase_mismatch = 0
    total_score_mismatch = 0
    total_action_mismatch = 0
    candidate_coverage_signatures = {}
    rewiring_controls = []
    c1_started = time.perf_counter()
    rss_phase[0] = "c1_generation"
    for repeat in range(context_repeats):
        control_seed = SEED + 100_000 + repeat
        rewired, audit = edge_rewiring_control(
            graph, control_seed, needed_atom_ids
        )
        rewiring_controls.append((rewired, audit))
    c1_generation_seconds = time.perf_counter() - c1_started
    c1_retained_rss = record_rss("c1_retained")
    key_scoring_started = time.perf_counter()
    rss_phase[0] = "key_scoring"
    for hash_seed in hash_seeds:
        print(f"[105D-HASH] seed={hash_seed}")
        hashes, hash_audit = build_context_hash_arrays(graph, hash_seed)
        hash_audits.append(hash_audit)
        if not hash_audit["valid_seed"]:
            raise RuntimeError(
                f"context hash collision invalidates entire 105D run: {hash_audit}"
            )
        (
            atom_keys,
            word_keys,
            atom_seed_valid,
            exact_word_seed_valid,
            unit_audit,
        ) = build_unit_keys(
            graph, hashes, hash_seed
        )
        unit_key_audits.append(unit_audit)
        candidate_result = evaluate_one_key_system(
            rows_by_split,
            row_plan.lofo_train_rows,
            phrase_cache,
            atom_keys,
            hash_seed,
            atom_valid=atom_seed_valid,
        )
        candidate_seed_results.append(candidate_result)
        candidate_coverage_signatures[hash_seed] = candidate_result[
            "coverage_signatures"
        ]
        exact_word_seed_results.append(
            exact_word_anchor(
                graph,
                rows_by_split,
                row_plan.lofo_train_rows,
                word_keys,
                hash_seed,
                exact_word_seed_valid,
                atom_keys,
                atom_seed_valid,
                phrase_cache,
            )
        )
        for split in candidate_result["splits"].values():
            total_phrase_mismatch += split["phrase_key_mismatches"]
            total_score_mismatch += split["xnor_score_mismatches"]
            total_action_mismatch += split["match_action_mismatches"]
        total_phrase_mismatch += candidate_result["threshold"][
            "train_lofo_phrase_key_mismatches"
        ]
        total_score_mismatch += candidate_result["threshold"][
            "train_lofo_xnor_score_mismatches"
        ]
        total_action_mismatch += candidate_result["threshold"][
            "train_lofo_action_mismatches"
        ]

        for repeat, (rewired, mapping_audit) in enumerate(rewiring_controls):
            control_seed = SEED + 100_000 + repeat
            context_mapping_audits.append(
                {"hash_seed": hash_seed, "repeat": repeat, **mapping_audit}
            )
            control_keys, rewired_key_audit = rewired_control_atom_keys(
                graph,
                hashes,
                hash_seed,
                rewired,
                needed_atom_ids,
                atom_keys,
            )
            rewired_unit_key_audits.append(
                {
                    "hash_seed": hash_seed,
                    "repeat": repeat,
                    **rewired_key_audit,
                }
            )
            result = evaluate_one_key_system(
                rows_by_split,
                row_plan.lofo_train_rows,
                phrase_cache,
                control_keys,
                hash_seed,
                atom_valid=atom_seed_valid,
            )
            result["repeat"] = repeat
            result["mapping_seed"] = control_seed
            context_control_results.append(result)
            for split_metric in result["splits"].values():
                total_phrase_mismatch += split_metric["phrase_key_mismatches"]
                total_score_mismatch += split_metric["xnor_score_mismatches"]
                total_action_mismatch += split_metric["match_action_mismatches"]
            total_phrase_mismatch += result["threshold"][
                "train_lofo_phrase_key_mismatches"
            ]
            total_score_mismatch += result["threshold"][
                "train_lofo_xnor_score_mismatches"
            ]
            total_action_mismatch += result["threshold"][
                "train_lofo_action_mismatches"
            ]

        for repeat in range(atom_repeats):
            control_seed = SEED + 200_000 + repeat
            mapping, mapping_audit = atom_control_mapping(
                graph, control_seed, atom_seed_valid
            )
            atom_mapping_audits.append(
                {"hash_seed": hash_seed, "repeat": repeat, **mapping_audit}
            )
            result = evaluate_one_key_system(
                rows_by_split,
                row_plan.lofo_train_rows,
                phrase_cache,
                atom_keys,
                hash_seed,
                atom_mapping=mapping,
                atom_valid=atom_seed_valid,
            )
            result["repeat"] = repeat
            result["mapping_seed"] = control_seed
            atom_control_results.append(result)
            for split_metric in result["splits"].values():
                total_phrase_mismatch += split_metric["phrase_key_mismatches"]
                total_score_mismatch += split_metric["xnor_score_mismatches"]
                total_action_mismatch += split_metric["match_action_mismatches"]
            total_phrase_mismatch += result["threshold"][
                "train_lofo_phrase_key_mismatches"
            ]
            total_score_mismatch += result["threshold"][
                "train_lofo_xnor_score_mismatches"
            ]
            total_action_mismatch += result["threshold"][
                "train_lofo_action_mismatches"
            ]

    if not candidate_seed_results:
        raise RuntimeError("all context hash seeds were invalidated by collision")

    coverage = finalize_seed_coverage(
        coverage, candidate_seed_results, rows_by_split
    )

    candidate_dev_para = aggregate_seed_results(
        candidate_seed_results, "dev", "paraphrase", bootstrap_samples
    )
    candidate_dev_lex = aggregate_seed_results(
        candidate_seed_results, "dev", "lexical", bootstrap_samples
    )
    semantic_near_values = [
        result["splits"]["semantic_near_dev"]["balanced_accuracy"]
        for result in candidate_seed_results
    ]
    candidate_summary = {
        "seeds": candidate_seed_results,
        "dev_paraphrase": candidate_dev_para,
        "dev_lexical": candidate_dev_lex,
        "semantic_near_negative_ba_mean": float(np.mean(semantic_near_values)),
        "semantic_near_negative_seed_ba": semantic_near_values,
        "train_lofo_ba_mean": float(
            np.mean(
                [
                    result["threshold"]["train_lofo_balanced_accuracy"]
                    for result in candidate_seed_results
                ]
            )
        ),
    }

    context_summary = summarize_matched_controls(
        context_control_results,
        context_mapping_audits,
        "atom_context_edge_rewiring",
        candidate_seed_results,
        candidate_coverage_signatures,
        context_repeats,
        bootstrap_samples,
        SEED + 91_000,
    )
    atom_summary = summarize_matched_controls(
        atom_control_results,
        atom_mapping_audits,
        "atom_membership_permutation",
        candidate_seed_results,
        candidate_coverage_signatures,
        atom_repeats,
        bootstrap_samples,
        SEED + 92_000,
    )

    form_scores = {
        split: score_form_baseline(rows, phrase_cache)
        for split, rows in rows_by_split.items()
    }
    frequency_scores = {
        split: score_frequency_baseline(graph, rows)
        for split, rows in rows_by_split.items()
    }
    form_anchor = evaluate_numeric_anchor(
        rows_by_split,
        form_scores,
        row_plan.lofo_train_rows,
        lambda rows: score_form_baseline(rows, phrase_cache),
    )
    frequency_anchor = evaluate_numeric_anchor(
        rows_by_split,
        frequency_scores,
        row_plan.lofo_train_rows,
        lambda rows: score_frequency_baseline(graph, rows),
    )
    exact_word_dev_values = [
        result["splits"]["dev"]["style_accuracy"]["paraphrase"]
        for result in exact_word_seed_results
    ]
    common_eligible_rows = [
        result["common_eligible"] for result in exact_word_seed_results
    ]
    applicable_common = [
        row for row in common_eligible_rows if row["quality_gate_applicable"]
    ]
    common_quality_gap = (
        float(
            np.mean(
                [
                    row["candidate_balanced_accuracy"]
                    - row["exact_word_balanced_accuracy"]
                    for row in applicable_common
                ]
            )
        )
        if applicable_common
        else None
    )
    dev_label_counts = balance["dev"]["label_counts"]
    dev_majority = max(dev_label_counts.values()) / sum(dev_label_counts.values())
    anchors = {
        "exact_word_only": exact_word_seed_results,
        "exact_word_only_dev_paraphrase_ba_mean": float(
            np.mean(exact_word_dev_values)
        ),
        "exact_word_common_eligible": common_eligible_rows,
        "exact_word_common_quality_gate_applicable": bool(applicable_common),
        "candidate_minus_exact_word_common_eligible_ba": common_quality_gap,
        "form_only": form_anchor,
        "unigram_frequency": frequency_anchor,
        "majority": dev_majority,
        "event_only_ceiling": balance["dev"][
            "event_only_empirical_bayes_ceiling"
        ],
        "query_only_ceiling": balance["dev"][
            "query_only_empirical_bayes_ceiling"
        ],
    }
    key_and_scoring_seconds = time.perf_counter() - key_scoring_started

    packed_audit = {
        "unit_key_mismatches": sum(
            audit["atom_unit_key_mismatches"]
            + audit["exact_word_unit_key_mismatches"]
            for audit in unit_key_audits
        )
        + sum(
            audit["rewired_unit_key_mismatches"]
            for audit in rewired_unit_key_audits
        ),
        "phrase_key_mismatches": total_phrase_mismatch
        + sum(
            split["phrase_key_mismatches"]
            for result in exact_word_seed_results
            for split in result["splits"].values()
        )
        + sum(
            result["threshold"]["train_lofo_phrase_key_mismatches"]
            for result in exact_word_seed_results
        ),
        "xnor_score_mismatches": total_score_mismatch
        + sum(
            split["xnor_score_mismatches"]
            for result in exact_word_seed_results
            for split in result["splits"].values()
        )
        + sum(
            result["threshold"]["train_lofo_xnor_score_mismatches"]
            for result in exact_word_seed_results
        ),
        "match_action_mismatches": total_action_mismatch
        + sum(
            split["match_action_mismatches"]
            for result in exact_word_seed_results
            for split in result["splits"].values()
        )
        + sum(
            result["threshold"]["train_lofo_action_mismatches"]
            for result in exact_word_seed_results
        ),
        "evaluation_row_packed_coverage": min(
            result["splits"][split]["row_packed_coverage"]
            for result in candidate_seed_results
            for split in result["splits"]
        ),
        "float_multiply_in_inference": 0,
    }

    atom_table_bytes = len(graph.atoms) * (8 + 4 + 1)
    atom_address_lookup_bytes = sum(
        len(atom.address) + 2 for atom in graph.atoms
    )
    row_header_offset_bytes = 2 * (len(graph.atoms) + 1) * 4
    context_exact_table_bytes = sum(
        len(address) + 8 for address in graph.word_addresses
    )
    context_hash_training_bytes_per_seed = 2 * len(graph.words) * 8
    exact_identity_payload_bytes = (
        identity["exact_phrase_address_payload_bytes"]
        + identity["exact_entity_address_payload_bytes"]
    )
    deployed_key_index_address_bytes = (
        atom_table_bytes + atom_address_lookup_bytes + exact_identity_payload_bytes
    )
    # int16 64-way accumulator + uint16 dedup IDs + packed output word.
    query_scratch_bytes = KEY_BITS * 2 + MAX_PHRASE_LOOKUPS * 2 + 8
    retained_control_rows = sum(
        len(rows) for rows, _ in rewiring_controls
    )
    retained_control_endpoints = sum(
        int(row.size)
        for rows, _ in rewiring_controls
        for row in rows.values()
    )
    rss_phase[0] = "end"
    end_retained_rss = record_rss("end")
    rss_stop.set()
    rss_thread.join()
    pipeline_seconds = time.perf_counter() - pipeline_started

    def peak_for(*phases: str) -> int | None:
        values = [value for phase, value in rss_trace if phase in phases]
        return max(values) if values else None

    def delta_from_baseline(value: int | None) -> int | None:
        if value is None or baseline_rss is None:
            return None
        return value - baseline_rss

    pregraph_peak_rss = peak_for("pregraph")
    graph_peak_rss = peak_for("graph", "graph_retained")
    c1_peak_rss = peak_for("c1_generation", "c1_retained")
    whole_peak_rss = peak_for(
        "baseline",
        "pregraph",
        "graph",
        "graph_retained",
        "postgraph",
        "c1_generation",
        "c1_retained",
        "key_scoring",
        "end",
    )
    phase_memory = {
        "sampler_interval_ms": 10,
        "baseline_bytes": baseline_rss,
        "pregraph_peak_bytes": pregraph_peak_rss,
        "pregraph_retained_bytes": pregraph_retained_rss,
        "graph_peak_bytes": graph_peak_rss,
        "graph_retained_bytes": graph_retained_rss,
        "c1_peak_bytes": c1_peak_rss,
        "c1_retained_bytes": c1_retained_rss,
        "end_retained_bytes": end_retained_rss,
        "whole_pipeline_peak_bytes": whole_peak_rss,
        "delta_from_baseline_bytes": {
            "pregraph_peak": delta_from_baseline(pregraph_peak_rss),
            "pregraph_retained": delta_from_baseline(pregraph_retained_rss),
            "graph_peak": delta_from_baseline(graph_peak_rss),
            "graph_retained": delta_from_baseline(graph_retained_rss),
            "c1_peak": delta_from_baseline(c1_peak_rss),
            "c1_retained": delta_from_baseline(c1_retained_rss),
            "end_retained": delta_from_baseline(end_retained_rss),
            "whole_pipeline_peak": delta_from_baseline(whole_peak_rss),
        },
    }
    phase_timings = {
        "pass1_seconds": graph.corpus_stats["pass1_seconds"],
        "pass2_seconds": graph.corpus_stats["pass2_seconds"],
        "pass3_seconds": graph.corpus_stats["pass3_seconds"],
        "graph_total_seconds": graph_seconds,
        "c1_generation_seconds": c1_generation_seconds,
        "key_and_scoring_seconds": key_and_scoring_seconds,
        "whole_pipeline_seconds_before_json_write": pipeline_seconds,
    }
    efficiency = {
        "atom_key_support_flags_table_bytes": atom_table_bytes,
        "atom_key_support_flags_table_under_1_mib": atom_table_bytes < 1024 * 1024,
        "training_graph_packed_payload_bytes": graph.corpus_stats[
            "atom_packed_graph_payload_bytes_id32_count16_weight4_direction2"
        ],
        "training_graph_payload_under_16_mib": graph.corpus_stats[
            "atom_graph_payload_under_16_mib"
        ],
        "deployed_key_index_address_bytes": deployed_key_index_address_bytes,
        "atom_address_to_id_lookup_bytes": atom_address_lookup_bytes,
        "exact_phrase_entity_identity_payload_bytes": exact_identity_payload_bytes,
        "context_exact_address_frequency_table_bytes": context_exact_table_bytes,
        "context_hash_training_bytes_per_seed": context_hash_training_bytes_per_seed,
        "row_header_offset_bytes": row_header_offset_bytes,
        "full_rewire_transient_endpoint_bytes_per_control": int(
            graph.corpus_stats["atom_positive_qppmi_edges"] * 4
        ),
        "full_rewire_transient_row_objects_per_control": len(graph.atoms),
        "retained_rewire_control_rows_all_repeats": retained_control_rows,
        "retained_rewire_control_endpoints_all_repeats": retained_control_endpoints,
        "retained_rewire_control_endpoint_bytes_all_repeats": int(
            retained_control_endpoints * 4
        ),
        "full_rewire_assignments_retained_across_repeats": False,
        "controls_generated_and_compacted_sequentially": True,
        "python_tracemalloc_peak_bytes": python_peak_bytes,
        "python_tracemalloc_status": "DISABLED_TO_AVOID_DISTORTING_REGISTERED_RUNTIME_AND_RSS",
        "training_peak_rss_sampled_bytes": whole_peak_rss,
        "training_peak_rss_measurement": "psutil 10ms phase sampler across pregraph, graph, C1, key compilation and scoring",
        "training_peak_rss_sampling_interval_ms": 10,
        "phase_memory": phase_memory,
        "phase_timings": phase_timings,
        "state_complexity_with_exact_context_table": "O(U*K + C)",
        "raw_variable_context_address_duplicated_per_edge": False,
        "query_scratch_bytes": query_scratch_bytes,
        "query_scratch_at_most_256_bytes": query_scratch_bytes <= 256,
        "maximum_phrase_lookup": max(
            phrase.lookup_count for phrase in phrase_cache.values()
        ),
        "phrase_lookup_at_most_48": all(
            phrase.lookup_count <= MAX_PHRASE_LOOKUPS
            for phrase in phrase_cache.values()
        ),
        "one_event_query_comparison": "1 uint64 XNOR + POPCNT",
        "vocabulary_pair_storage": 0,
        "global_vocabulary_scan_at_inference": 0,
        "backward": 0,
        "optimizer": 0,
        "float_inference": 0,
        "python_bit_count_timing_is_algorithm_gate": False,
        "compiled_uint64_latency_measured": False,
        "compiled_benchmark_protocol": (
            "CPU single thread; warmup=1000; measured=10000; batch=1; fixed input; median/p95; run only after meaning gate"
        ),
    }
    verdict, gates = decide_verdict(
        args.profile,
        coverage,
        leakage,
        candidate_summary,
        context_summary,
        atom_summary,
        anchors,
        packed_audit,
        efficiency,
        len(candidate_seed_results),
    )
    payload = {
        "code_version": CODE_VERSION,
        "objective": (
            "Test whether deterministic two-character atoms with adjacent exact-word corpus contexts form one-word 64-bit relation keys that transfer to root-disjoint event/query paraphrases."
        ),
        "experiment_card": {
            "question": (
                "Can subwords that lived in similar corpus neighborhoods connect unseen root-disjoint relation phrases?"
            ),
            "invariant": (
                "Same 25M 104F train region; deterministic reversible exact identities; train/dev plus audit_holdout split, with a separately locked fresh_sealed_105D split; no external model, BP, float inference, V^2 table, vocabulary scan, or output-logit injection."
            ),
            "branch": (
                "Three-pass bounded two-character atom graph, shrinked integer qPPMI, CSC64 context hash accumulation, support-IDF phrase composition and dynamically rebuilt two-sided train-LOFO integer threshold."
            ),
            "control": (
                "32 atom-context edge-endpoint rewirings and 32 atom-key membership derangements per five hash seeds, each with its own train-only LOFO threshold; exact-word, form and frequency anchors."
            ),
            "metrics": (
                "Coverage, lexical and root-disjoint BA, family bootstrap, semantic-near negatives, matched-control p95 gaps, packed parity, leakage and bytes."
            ),
            "gate": "The exact registered 105D dev gates; profile runs never issue a research verdict.",
            "claim_boundary": (
                "A pass is a dev CSC64 MATCH result only. It does not establish free generation, unsupervised general meaning, joint SLOT/address recovery, full packed 101, or world-best compiled latency."
            ),
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_file_bytes": corpus_path.stat().st_size,
            "corpus_sha256": corpus_sha256,
            "train_region_chars": len(train_text),
            "train_region_sha256": train_region_sha256,
            "code_path": str(code_path),
            "code_sha256": code_sha256,
            "experiment_card_path": str(card_path),
            "experiment_card_sha256": card_sha256,
            "bound_dev_pass_artifact": dev_pass_binding,
            "reused_104a": str(Path(exact104a.__file__).resolve()),
            "reused_104c": str(Path(context104c.__file__).resolve()),
            "reused_105b_relations": str(Path(relation105b.__file__).resolve()),
            "external_model": None,
            "external_embedding": None,
            "external_dictionary": None,
            "morphological_analyzer": None,
        },
        "configuration": {
            "seed": SEED,
            "hash_seeds": list(hash_seeds),
            "train_chars": train_chars,
            "profile": bool(args.profile),
            "profile_chars": args.profile_chars if args.profile else None,
            "maximum_profile_chars": MAX_PROFILE_CHARS,
            "max_atoms": MAX_ATOMS,
            "top_k_per_direction": TOP_K,
            "minimum_atom_support": MIN_SUPPORT,
            "maximum_atoms_per_word": MAX_ATOMS_PER_WORD,
            "maximum_phrase_words": MAX_PHRASE_WORDS,
            "maximum_phrase_lookups": MAX_PHRASE_LOOKUPS,
            "context_control_repeats": context_repeats,
            "atom_control_repeats": atom_repeats,
            "bootstrap_samples": bootstrap_samples,
            "exact_registered_configuration": registered_configuration[
                "eligible_for_registered_research_verdict"
            ],
            "registered_configuration_audit": registered_configuration,
            "sealed_enabled": sealed_enabled,
            "sealed_review_token_required": True,
            "dev_pass_artifact_required_for_sealed": True,
            "existing_105B_sealed_role": "AUDIT_HOLDOUT_ONLY_NOT_FINAL_SEALED_EVIDENCE",
            "fresh_sealed_105D_corpus_coverage_key_score_locked_until_review": not sealed_enabled,
            "threshold": (
                "24 dynamic two-sided F-minus-heldout balanced folds; "
                "upper integer median"
            ),
            "threshold_sweep_on_dev": False,
        },
        "verification": verification,
        "relation_row_plan": row_plan.audit,
        "corpus_graph": graph.corpus_stats,
        "leakage_audit": leakage,
        "coverage": coverage,
        "exact_identity_audit": identity,
        "context_hash_audits": hash_audits,
        "unit_key_audits": unit_key_audits,
        "rewired_control_unit_key_audits": rewired_unit_key_audits,
        "candidate": candidate_summary,
        "matched_context_controls": context_summary,
        "matched_atom_controls": atom_summary,
        "anchors": anchors,
        "packed_audit": packed_audit,
        "efficiency": efficiency,
        "gates": gates,
        "fresh_sealed_105D_status": (
            "EXECUTED_AFTER_EXPLICIT_REVIEW_NOT_AUTOMATICALLY_VALIDATED"
            if sealed_enabled
            else "LOCKED_NOT_TOUCHED_BY_COVERAGE_KEY_OR_SCORE"
        ),
        "audit_holdout_status": "105B_SEALED_REUSED_FOR_AUDIT_ONLY",
        "verdict": verdict,
        "mainline_promotion_authorized": False,
    }
    atomic_json_dump(payload, results_path)
    print(f"[105D-VERDICT] {verdict}")
    print(f"[105D-RESULTS] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument(
        "--profile-chars", type=int, default=DEFAULT_PROFILE_CHARS
    )
    parser.add_argument("--hash-seed-count", type=int, default=len(HASH_SEEDS))
    parser.add_argument(
        "--context-controls", type=int, default=CONTEXT_CONTROL_REPEATS
    )
    parser.add_argument("--atom-controls", type=int, default=ATOM_CONTROL_REPEATS)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--allow-sealed", action="store_true")
    parser.add_argument("--sealed-review-token", default="")
    parser.add_argument("--dev-pass-artifact", default="")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--profile", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
