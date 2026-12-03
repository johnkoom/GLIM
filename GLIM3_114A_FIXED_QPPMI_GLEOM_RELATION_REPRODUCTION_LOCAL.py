#!/usr/bin/env python3
"""GLIM3 114A: fixed-qPPMI exact-word-body relation reproduction."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104


CODE_VERSION = "GLIM3_114A_FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_LOCAL"
DEFAULT_CARD = Path("GLIM3_114A_실험카드.md")
DEFAULT_CORPUS = (
    Path.home()
    / "OneDrive"
    / "바탕 화면"
    / "AI경진대회(챔피언)"
    / "한글AI말평대회"
    / "korean_corpus.txt"
)
DEFAULT_KORLEX_ROOT = Path("external_eval") / "Korlex-Embedding-model"
DEFAULT_RESULTS = Path("glim3_114a_fixed_qppmi_gleom_relation_results.json")

RELATION_RELATIVE = (
    Path("Korlex")
    / "KorLex_API"
    / "transR"
    / "new_korean_simlex_shp_transR.txt"
)
INVENTORY_RELATIVE = (
    Path("Korlex")
    / "KorLex_API"
    / "KorLex_api"
    / "all_kwn_korean_synsets_vocab.json"
)

SEED = 114_010_101
TRAIN_CHARS = 200_000_000
ENDPOINT_CONTROLS = 64
BOOTSTRAP_REPEATS = 4_000
ALT_HASH_SEEDS = 8
LOG_Q_BITS = 40
LOG_WORK_BITS = 64
PRIMARY_RELATION_SCORE = Fraction(1, 2)
KNOWN_NEAR_SCORE = Fraction(1, 3)
PURE_HANGUL = re.compile(r"^[가-힣]{2,16}$")

MIN_VALID_UNDIRECTED_PAIRS = 40
MIN_VALID_ENDPOINTS = 60
MIN_COMPONENTS = 10
MIN_PRIMARY_GAP = 0.010
MIN_ALT_POSITIVE_SEEDS = 6
MIN_ALT_MEDIAN_GAP = 0.005


@dataclass(frozen=True)
class LabeledPair:
    left: int
    right: int
    group: int


@dataclass
class CompiledContext:
    signatures: np.ndarray
    packed: list[int]
    valid: np.ndarray
    feature_counts: np.ndarray
    positive_weight_edges: int


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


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


def percentile_higher(values: list[int], quantile: float) -> int:
    if not values:
        raise ValueError("cannot take percentile of an empty list")
    ordered = sorted(values)
    index = int(np.ceil(quantile * len(ordered))) - 1
    return int(ordered[max(0, min(index, len(ordered) - 1))])


def surface(entry: str) -> str:
    return entry.rsplit(".", 2)[0].replace("_", " ")


def parse_relation_line(line: str) -> tuple[str, str, Fraction] | None:
    value = ast.literal_eval(line)
    if not isinstance(value, str):
        return None
    fields = value.removeprefix("(").removesuffix(")").split(",")
    if len(fields) != 3:
        return None
    left_entry, right_entry, score = fields
    if ".n." not in left_entry or ".n." not in right_entry:
        return None
    try:
        relation_score = Fraction(score)
    except (ValueError, ZeroDivisionError):
        return None
    return surface(left_entry), surface(right_entry), relation_score


def root_disjoint(left: str, right: str) -> bool:
    return bool(left) and bool(right) and set(left).isdisjoint(right)


def load_external_labels(
    relation_path: Path, inventory_path: Path
) -> tuple[
    Counter[str],
    dict[tuple[str, str], Fraction],
    set[frozenset[str]],
    dict[str, Any],
]:
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    sense_counts: Counter[str] = Counter()
    for entry in inventory:
        if not isinstance(entry, str) or not re.search(r"\.[nvar]\.\d+$", entry):
            continue
        sense_counts[surface(entry)] += 1

    pair_scores: dict[tuple[str, str], Fraction] = {}
    known_near: set[frozenset[str]] = set()
    malformed = 0
    parsed_rows = 0
    with relation_path.open("r", encoding="utf-8") as source:
        for raw_line in source:
            line = raw_line.strip()
            if not line:
                continue
            parsed = parse_relation_line(line)
            if parsed is None:
                malformed += 1
                continue
            parsed_rows += 1
            left, right, score = parsed
            if left == right:
                continue
            key = tuple(sorted((left, right)))
            pair_scores[key] = max(score, pair_scores.get(key, Fraction(0)))
            if score >= KNOWN_NEAR_SCORE:
                known_near.add(frozenset((left, right)))

    return sense_counts, pair_scores, known_near, {
        "inventory_entries": len(inventory),
        "inventory_unique_surfaces": len(sense_counts),
        "relation_parsed_rows": parsed_rows,
        "relation_malformed_or_nontriple_rows": malformed,
        "relation_unique_surface_pairs": len(pair_scores),
        "known_near_surface_pairs_ge_one_third": len(known_near),
    }


def select_primary_pairs(
    pair_scores: dict[tuple[str, str], Fraction],
    sense_counts: Counter[str],
    frequencies: Counter[str],
) -> tuple[list[tuple[str, str]], dict[str, Any]]:
    stage_counts = Counter()
    selected: list[tuple[str, str]] = []
    for (left, right), score in sorted(pair_scores.items()):
        if score != PRIMARY_RELATION_SCORE:
            continue
        stage_counts["score_half"] += 1
        if not PURE_HANGUL.fullmatch(left) or not PURE_HANGUL.fullmatch(right):
            continue
        stage_counts["pure_hangul"] += 1
        if not root_disjoint(left, right):
            continue
        stage_counts["root_disjoint"] += 1
        if sense_counts[left] != 1 or sense_counts[right] != 1:
            continue
        stage_counts["monosemous"] += 1
        if (
            frequencies.get(left, 0) < a104.MIN_WORD_COUNT
            or frequencies.get(right, 0) < a104.MIN_WORD_COUNT
        ):
            continue
        stage_counts["frequency_covered"] += 1
        selected.append((left, right))
    endpoints = sorted({word for pair in selected for word in pair})
    return selected, {
        "stage_counts": dict(stage_counts),
        "selected_undirected_pairs": len(selected),
        "selected_endpoints": len(endpoints),
        "selected_endpoint_frequency_min": min(
            (frequencies[word] for word in endpoints), default=0
        ),
        "selected_endpoint_frequency_max": max(
            (frequencies[word] for word in endpoints), default=0
        ),
    }


def assign_components(
    words: list[str], undirected_pairs: list[tuple[str, str]]
) -> tuple[list[LabeledPair], dict[str, Any]]:
    word_to_id = {word: index for index, word in enumerate(words)}
    union = UnionFind(len(words))
    for left, right in undirected_pairs:
        union.union(word_to_id[left], word_to_id[right])
    roots = sorted({union.find(index) for index in range(len(words))})
    root_to_group = {root: group for group, root in enumerate(roots)}
    directed: list[LabeledPair] = []
    for left, right in undirected_pairs:
        left_id = word_to_id[left]
        right_id = word_to_id[right]
        group = root_to_group[union.find(left_id)]
        directed.append(LabeledPair(left_id, right_id, group))
        directed.append(LabeledPair(right_id, left_id, group))
    component_sizes = Counter(pair.group for pair in directed[::2])
    return directed, {
        "components": len(component_sizes),
        "component_pair_sizes": [
            component_sizes[index] for index in sorted(component_sizes)
        ],
    }


def valid_control_pair(
    left: int,
    right: int,
    original_right: int,
    words: list[str],
    known_near: set[frozenset[str]],
) -> bool:
    return (
        left != right
        and right != original_right
        and root_disjoint(words[left], words[right])
        and frozenset((words[left], words[right])) not in known_near
    )


def one_endpoint_derangement(
    positives: list[LabeledPair],
    words: list[str],
    known_near: set[frozenset[str]],
    seed: int,
) -> tuple[list[LabeledPair], tuple[int, ...]]:
    count = len(positives)
    rng = random.Random(seed)
    candidate_columns: list[list[int]] = []
    for row, pair in enumerate(positives):
        candidates = [
            column
            for column, source in enumerate(positives)
            if column != row
            and valid_control_pair(
                pair.left, source.right, pair.right, words, known_near
            )
        ]
        rng.shuffle(candidates)
        candidate_columns.append(candidates)
    if any(not candidates for candidates in candidate_columns):
        raise RuntimeError("endpoint derangement has an empty candidate row")

    row_order = list(range(count))
    random_ties = {row: rng.getrandbits(64) for row in row_order}
    row_order.sort(key=lambda row: (len(candidate_columns[row]), random_ties[row]))
    column_to_row = [-1] * count

    def augment(row: int, visited: list[bool]) -> bool:
        for column in candidate_columns[row]:
            if visited[column]:
                continue
            visited[column] = True
            owner = column_to_row[column]
            if owner < 0 or augment(owner, visited):
                column_to_row[column] = row
                return True
        return False

    for row in row_order:
        if not augment(row, [False] * count):
            raise RuntimeError("endpoint-multiset derangement has no perfect matching")

    row_to_column = [-1] * count
    for column, row in enumerate(column_to_row):
        row_to_column[row] = column
    if any(column < 0 for column in row_to_column):
        raise AssertionError("endpoint derangement left an unmatched row")

    control = [
        LabeledPair(
            pair.left,
            positives[row_to_column[row]].right,
            pair.group,
        )
        for row, pair in enumerate(positives)
    ]
    return control, tuple(row_to_column)


def build_endpoint_controls(
    positives: list[LabeledPair],
    words: list[str],
    known_near: set[frozenset[str]],
    repeats: int,
    seed: int,
) -> tuple[list[list[LabeledPair]], dict[str, Any]]:
    controls: list[list[LabeledPair]] = []
    mappings: set[tuple[int, ...]] = set()
    left_reference = Counter(pair.left for pair in positives)
    right_reference = Counter(pair.right for pair in positives)
    fixed_points = 0
    near_leaks = 0
    root_leaks = 0
    endpoint_multiset_mismatches = 0
    attempts = 0
    while len(controls) < repeats and attempts < repeats * 100:
        control, mapping = one_endpoint_derangement(
            positives, words, known_near, seed + attempts * 9973
        )
        attempts += 1
        if mapping in mappings:
            continue
        mappings.add(mapping)
        fixed_points += sum(
            control[index].right == positives[index].right
            for index in range(len(positives))
        )
        near_leaks += sum(
            frozenset((words[pair.left], words[pair.right])) in known_near
            for pair in control
        )
        root_leaks += sum(
            not root_disjoint(words[pair.left], words[pair.right])
            for pair in control
        )
        endpoint_multiset_mismatches += int(
            Counter(pair.left for pair in control) != left_reference
            or Counter(pair.right for pair in control) != right_reference
        )
        controls.append(control)
    if len(controls) != repeats:
        raise RuntimeError(
            f"only built {len(controls)}/{repeats} unique endpoint controls"
        )
    return controls, {
        "controls": len(controls),
        "unique_mappings": len(mappings),
        "fixed_points": fixed_points,
        "semantic_near_leaks": near_leaks,
        "root_overlap_leaks": root_leaks,
        "endpoint_multiset_mismatches": endpoint_multiset_mismatches,
        "attempts": attempts,
    }


def build_bounded_snapshot(
    train_text: str,
    forced_words: list[str],
    frequencies: Counter[str],
    train_words: int,
    boundaries: int,
) -> tuple[
    a104.ExactWordInterner,
    c104.ExactCandidateSnapshot,
    dict[str, Any],
]:
    selected = a104.select_vocabulary(frequencies)
    forced_set = set(forced_words)
    selected = forced_words + [word for word in selected if word not in forced_set]
    selected = selected[: a104.MAX_VOCAB]
    missing = [word for word in forced_words if word not in set(selected)]
    if missing:
        raise RuntimeError(f"forced evaluation endpoints missing from vocabulary: {missing}")
    interner = a104.ExactWordInterner.build(selected)

    ordered_out = a104.SparseTopKGraph(a104.TOP_K)
    ordered_in = a104.SparseTopKGraph(a104.TOP_K)
    previous: int | None = None
    in_vocab = 0
    candidate_transitions = 0
    print("[114A-GRAPH] Space-Saving K=16 candidate pass")
    for event in a104.token_events(train_text):
        if event is None:
            previous = None
            continue
        word_id = interner.word_to_id.get(event)
        if word_id is None:
            previous = None
            continue
        in_vocab += 1
        if previous is not None:
            ordered_out.update(previous, word_id)
            ordered_in.update(word_id, previous)
            candidate_transitions += 1
        previous = word_id
    ordered_out.assert_linear_bound(len(interner.words))
    ordered_in.assert_linear_bound(len(interner.words))

    outgoing_candidates = c104.candidate_sets(ordered_out)
    incoming_candidates = c104.candidate_sets(ordered_in)
    snapshot = c104.empty_snapshot(len(interner.words))
    previous = None
    print("[114A-GRAPH] exact candidate recount")
    for event in a104.token_events(train_text):
        if event is None:
            previous = None
            continue
        word_id = interner.word_to_id.get(event)
        if word_id is None:
            previous = None
            continue
        if previous is not None:
            c104.update_snapshot(
                snapshot,
                previous,
                word_id,
                outgoing_candidates,
                incoming_candidates,
            )
        previous = word_id

    candidate_out_slots = sum(
        len(counter.data) for counter in ordered_out.nodes.values()
    )
    candidate_in_slots = sum(
        len(counter.data) for counter in ordered_in.nodes.values()
    )
    row_max = max(
        max((len(row) for row in snapshot.outgoing), default=0),
        max((len(row) for row in snapshot.incoming), default=0),
    )
    audit = {
        "train_words": train_words,
        "boundaries": boundaries,
        "vocabulary": len(interner.words),
        "forced_endpoints": len(forced_words),
        "in_vocab_events_candidate_pass": in_vocab,
        "candidate_transitions": candidate_transitions,
        "exact_transitions": snapshot.transitions,
        "exact_outgoing_edges": snapshot.edges,
        "exact_incoming_edges": sum(len(row) for row in snapshot.incoming),
        "candidate_out_slots": candidate_out_slots,
        "candidate_in_slots": candidate_in_slots,
        "row_max": row_max,
        "top_k": a104.TOP_K,
        "max_outgoing_edges_bound": len(interner.words) * a104.TOP_K,
        "max_incoming_edges_bound": len(interner.words) * a104.TOP_K,
        "address_payload_bytes": interner.address_bytes,
        "address_collisions": len(interner.addresses) - len(set(interner.addresses)),
    }
    return interner, snapshot, audit


def log2_ratio_q40(numerator: int, denominator: int) -> int:
    """Integer binary logarithm of numerator/denominator in unsigned Q40."""
    if numerator <= denominator or numerator <= 0 or denominator <= 0:
        return 0
    exponent = numerator.bit_length() - denominator.bit_length()
    if numerator < (denominator << exponent):
        exponent -= 1
    if exponent < 0:
        raise AssertionError("positive log ratio produced a negative exponent")

    normalized = (numerator << LOG_WORK_BITS) // (denominator << exponent)
    one = 1 << LOG_WORK_BITS
    two = 2 << LOG_WORK_BITS
    if not (one <= normalized < two):
        raise AssertionError("fixed log normalization escaped [1,2)")

    result = exponent << LOG_Q_BITS
    value = normalized
    for index in range(LOG_Q_BITS):
        value = (value * value) >> LOG_WORK_BITS
        if value >= two:
            value >>= 1
            result |= 1 << (LOG_Q_BITS - 1 - index)
    return result


def round_ratio_ties_even(numerator: int, denominator: int) -> int:
    quotient, remainder = divmod(numerator, denominator)
    doubled = remainder * 2
    if doubled > denominator or (doubled == denominator and quotient & 1):
        quotient += 1
    return quotient


def fixed_quantized_ppmi(
    count: int,
    total: int,
    row_total: int,
    column_total: int,
) -> int:
    if (
        count < c104.MIN_EXACT_EDGE_COUNT
        or total <= 0
        or row_total <= 0
        or column_total <= 0
    ):
        return 0
    log_q = log2_ratio_q40(count * total, row_total * column_total)
    if log_q <= 0:
        return 0
    weighted_numerator = log_q * count * 2
    weighted_denominator = (count + c104.PPMI_SHRINK) << LOG_Q_BITS
    quantized = round_ratio_ties_even(weighted_numerator, weighted_denominator)
    return max(0, min(c104.PPMI_MAX_WEIGHT, quantized))


def edge_weight_parity(
    snapshot: c104.ExactCandidateSnapshot,
) -> dict[str, Any]:
    checks = 0
    mismatches = 0
    examples: list[dict[str, int]] = []
    for word_id, row in enumerate(snapshot.outgoing):
        for neighbor, count in row.items():
            fixed = fixed_quantized_ppmi(
                count,
                snapshot.transitions,
                int(snapshot.outgoing_totals[word_id]),
                int(snapshot.incoming_totals[neighbor]),
            )
            legacy = c104.quantized_ppmi(
                count,
                snapshot.transitions,
                int(snapshot.outgoing_totals[word_id]),
                int(snapshot.incoming_totals[neighbor]),
            )
            checks += 1
            if fixed != legacy:
                mismatches += 1
                if len(examples) < 16:
                    examples.append(
                        {
                            "word": word_id,
                            "neighbor": neighbor,
                            "count": count,
                            "fixed": fixed,
                            "legacy": legacy,
                        }
                    )
    for word_id, row in enumerate(snapshot.incoming):
        for neighbor, count in row.items():
            fixed = fixed_quantized_ppmi(
                count,
                snapshot.transitions,
                int(snapshot.incoming_totals[word_id]),
                int(snapshot.outgoing_totals[neighbor]),
            )
            legacy = c104.quantized_ppmi(
                count,
                snapshot.transitions,
                int(snapshot.incoming_totals[word_id]),
                int(snapshot.outgoing_totals[neighbor]),
            )
            checks += 1
            if fixed != legacy:
                mismatches += 1
                if len(examples) < 16:
                    examples.append(
                        {
                            "word": word_id,
                            "neighbor": neighbor,
                            "count": count,
                            "fixed": fixed,
                            "legacy": legacy,
                        }
                    )
    return {
        "checks": checks,
        "mismatches": mismatches,
        "mismatch_examples": examples,
        "fixed_format": f"Q{LOG_Q_BITS}",
        "work_fraction_bits": LOG_WORK_BITS,
    }


def build_compiled_context(
    snapshot: c104.ExactCandidateSnapshot,
    out_codes: np.ndarray,
    in_codes: np.ndarray,
    tie_codes: np.ndarray,
    weight_mode: str,
) -> CompiledContext:
    vocab_size = len(snapshot.outgoing)
    signatures = np.empty((vocab_size, c104.SIGNATURE_BITS), dtype=np.bool_)
    feature_counts = np.zeros(vocab_size, dtype=np.int16)
    positive_weight_edges = 0

    def edge_weight(
        count: int, row_total: int, column_total: int
    ) -> int:
        if count < c104.MIN_EXACT_EDGE_COUNT:
            return 0
        if weight_mode == "qppmi":
            return fixed_quantized_ppmi(
                count, snapshot.transitions, row_total, column_total
            )
        if weight_mode == "raw":
            return min(c104.PPMI_MAX_WEIGHT, count)
        if weight_mode == "presence":
            return 1
        raise ValueError(f"unknown weight mode: {weight_mode}")

    for word_id in range(vocab_size):
        accumulator = np.zeros(c104.SIGNATURE_BITS, dtype=np.int32)
        features = 0
        for neighbor, count in snapshot.outgoing[word_id].items():
            weight = edge_weight(
                count,
                int(snapshot.outgoing_totals[word_id]),
                int(snapshot.incoming_totals[neighbor]),
            )
            if weight:
                accumulator += weight * np.where(out_codes[neighbor], 1, -1)
                features += 1
        for neighbor, count in snapshot.incoming[word_id].items():
            weight = edge_weight(
                count,
                int(snapshot.incoming_totals[word_id]),
                int(snapshot.outgoing_totals[neighbor]),
            )
            if weight:
                accumulator += weight * np.where(in_codes[neighbor], 1, -1)
                features += 1
        feature_counts[word_id] = features
        positive_weight_edges += features
        signatures[word_id] = (accumulator > 0) | (
            (accumulator == 0) & tie_codes[word_id]
        )

    packed_bytes = np.packbits(signatures, axis=1, bitorder="little")
    packed = [int.from_bytes(row.tobytes(), "little") for row in packed_bytes]
    return CompiledContext(
        signatures=signatures,
        packed=packed,
        valid=feature_counts >= c104.MIN_PPMI_FEATURES,
        feature_counts=feature_counts,
        positive_weight_edges=positive_weight_edges,
    )


def code_triplet(
    interner: a104.ExactWordInterner, seed: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if seed is None:
        persons = (b"GLIM104C-OUT", b"GLIM104C-IN", b"GLIM104C-TIE")
    else:
        persons = (
            f"G114A-O-{seed:03d}".encode("ascii"),
            f"G114A-I-{seed:03d}".encode("ascii"),
            f"G114A-T-{seed:03d}".encode("ascii"),
        )
    return tuple(c104.binary_feature_codes(interner, person) for person in persons)  # type: ignore[return-value]


def pair_popcounts(
    pairs: list[LabeledPair], packed: list[int]
) -> np.ndarray:
    mask = (1 << c104.SIGNATURE_BITS) - 1
    return np.asarray(
        [
            c104.SIGNATURE_BITS
            - ((packed[pair.left] ^ packed[pair.right]) & mask).bit_count()
            for pair in pairs
        ],
        dtype=np.int16,
    )


def evaluate_gap(
    positives: list[LabeledPair],
    controls: list[list[LabeledPair]],
    packed: list[int],
) -> dict[str, Any]:
    positive_scores = pair_popcounts(positives, packed)
    positive_sum = int(positive_scores.sum())
    control_scores = [pair_popcounts(control, packed) for control in controls]
    control_sums = [int(row.sum()) for row in control_scores]
    p95_sum = percentile_higher(control_sums, 0.95)
    strongest = int(np.argmax(control_sums))
    denominator = len(positives) * c104.SIGNATURE_BITS
    return {
        "positive_mean": positive_sum / denominator,
        "control_means": [value / denominator for value in control_sums],
        "control_p95": p95_sum / denominator,
        "gap_vs_control_p95": (positive_sum - p95_sum) / denominator,
        "strongest_control_index": strongest,
        "positive_scores": positive_scores,
        "strongest_control_scores": control_scores[strongest],
        "positive_popcount_sum": positive_sum,
        "control_p95_popcount_sum": p95_sum,
        "integer_denominator": denominator,
    }


def component_bootstrap_gap(
    positives: list[LabeledPair],
    positive_scores: np.ndarray,
    control_scores: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    groups = sorted({pair.group for pair in positives})
    group_gaps = np.empty(len(groups), dtype=np.float64)
    for index, group in enumerate(groups):
        mask = np.asarray(
            [pair.group == group for pair in positives], dtype=np.bool_
        )
        group_gaps[index] = float(
            (positive_scores[mask] - control_scores[mask]).mean()
            / c104.SIGNATURE_BITS
        )
    rng = np.random.default_rng(seed)
    boot = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        sample = rng.integers(0, len(group_gaps), size=len(group_gaps))
        boot[repeat] = float(group_gaps[sample].mean())
    return {
        "components": len(groups),
        "samples": BOOTSTRAP_REPEATS,
        "mean": float(group_gaps.mean()),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "per_component_gap": group_gaps.tolist(),
    }


def public_gap(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if key not in {"positive_scores", "strongest_control_scores"}
    }


def sample_pairs(
    pairs: list[LabeledPair],
    words: list[str],
    packed: list[int],
    limit: int = 24,
) -> list[dict[str, Any]]:
    scores = pair_popcounts(pairs, packed)
    rows = [
        {
            "left": words[pair.left],
            "right": words[pair.right],
            "component": pair.group,
            "xnor_popcount": int(scores[index]),
            "xnor_fraction": int(scores[index]) / c104.SIGNATURE_BITS,
        }
        for index, pair in enumerate(pairs)
        if index % 2 == 0
    ]
    rows.sort(key=lambda row: (-row["xnor_popcount"], row["left"], row["right"]))
    return rows[:limit]


def self_test() -> dict[str, Any]:
    fixed_cases = (
        (2, 100, 10, 10),
        (3, 1000, 20, 30),
        (20, 1000, 40, 50),
        (20, 1000, 400, 500),
        (65535, 21_000_000, 100_000, 200_000),
    )
    parity = [
        fixed_quantized_ppmi(*case) == c104.quantized_ppmi(*case)
        for case in fixed_cases
    ]
    if not all(parity):
        raise AssertionError("fixed qPPMI deterministic cases diverged")
    if log2_ratio_q40(8, 4) != 1 << LOG_Q_BITS:
        raise AssertionError("fixed log2 exact power-of-two case failed")

    words = ["도서", "교재", "친구", "짝꿍", "음악", "선율"]
    positives = [
        LabeledPair(0, 1, 0),
        LabeledPair(1, 0, 0),
        LabeledPair(2, 3, 1),
        LabeledPair(3, 2, 1),
        LabeledPair(4, 5, 2),
        LabeledPair(5, 4, 2),
    ]
    controls, audit = build_endpoint_controls(
        positives,
        words,
        {frozenset((words[pair.left], words[pair.right])) for pair in positives},
        4,
        SEED + 900_000,
    )
    if (
        len(controls) != 4
        or audit["fixed_points"]
        or audit["semantic_near_leaks"]
        or audit["root_overlap_leaks"]
        or audit["endpoint_multiset_mismatches"]
    ):
        raise AssertionError("endpoint control self-test failed")

    left = int("10" * 128, 2)
    right = left
    score = c104.SIGNATURE_BITS - (left ^ right).bit_count()
    if score != c104.SIGNATURE_BITS:
        raise AssertionError("packed XNOR self-test failed")
    return {
        "fixed_qppmi_cases": len(fixed_cases),
        "fixed_qppmi_case_mismatches": len(parity) - sum(parity),
        "fixed_log2_power_of_two": True,
        "endpoint_control": True,
        "packed_xnor": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    verification = self_test()
    print(f"[114A-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    korlex_root = Path(args.korlex_root).resolve()
    relation_path = korlex_root / RELATION_RELATIVE
    inventory_path = korlex_root / INVENTORY_RELATIVE
    card_path = Path(args.card).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()
    for required in (
        corpus_path,
        relation_path,
        inventory_path,
        card_path,
    ):
        if not required.is_file():
            raise FileNotFoundError(required)

    print("[114A-LABELS] loading independent KorLex relation labels")
    sense_counts, pair_scores, known_near, label_audit = load_external_labels(
        relation_path, inventory_path
    )

    print(f"[114A-DATA] reading {args.train_chars:,} chars")
    with corpus_path.open("r", encoding="utf-8") as source:
        train_text = source.read(args.train_chars)
    if len(train_text) < args.train_chars:
        raise RuntimeError(
            f"corpus too short: {len(train_text):,} < {args.train_chars:,}"
        )

    print("[114A-DATA] frequency-only endpoint eligibility scan")
    frequencies, train_words, boundaries = a104.word_frequencies(train_text)
    primary_surface_pairs, selection_audit = select_primary_pairs(
        pair_scores, sense_counts, frequencies
    )
    if not primary_surface_pairs:
        raise RuntimeError("no primary external relation pairs survived preflight filters")
    endpoint_words = sorted(
        {word for pair in primary_surface_pairs for word in pair}
    )
    print(
        f"[114A-DATA] selected={len(primary_surface_pairs)} pairs "
        f"endpoints={len(endpoint_words)}"
    )

    interner, snapshot, graph_audit = build_bounded_snapshot(
        train_text,
        endpoint_words,
        frequencies,
        train_words,
        boundaries,
    )
    del train_text, frequencies
    gc.collect()

    print("[114A-FIXED] auditing integer qPPMI against registered legacy quantizer")
    weight_parity = edge_weight_parity(snapshot)
    print(
        f"[114A-FIXED] checks={weight_parity['checks']:,} "
        f"mismatches={weight_parity['mismatches']:,}"
    )

    out_codes, in_codes, tie_codes = code_triplet(interner, None)
    qppmi_context = build_compiled_context(
        snapshot, out_codes, in_codes, tie_codes, "qppmi"
    )
    legacy_context = c104.build_binary_context(
        snapshot, out_codes, in_codes, tie_codes
    )
    signature_mismatches = int(
        np.count_nonzero(qppmi_context.signatures != legacy_context.signatures)
    )
    raw_context = build_compiled_context(
        snapshot, out_codes, in_codes, tie_codes, "raw"
    )
    presence_context = build_compiled_context(
        snapshot, out_codes, in_codes, tie_codes, "presence"
    )
    del out_codes, in_codes, tie_codes, legacy_context
    gc.collect()

    endpoint_ids = [interner.word_to_id[word] for word in endpoint_words]
    endpoint_valid = {
        endpoint_words[index]: bool(qppmi_context.valid[word_id])
        for index, word_id in enumerate(endpoint_ids)
    }
    valid_surface_pairs = [
        pair
        for pair in primary_surface_pairs
        if endpoint_valid[pair[0]] and endpoint_valid[pair[1]]
    ]
    valid_words = sorted({word for pair in valid_surface_pairs for word in pair})
    local_word_to_id = {word: index for index, word in enumerate(valid_words)}
    local_pairs, component_audit = assign_components(
        valid_words, valid_surface_pairs
    )

    def remap_packed(context: CompiledContext) -> list[int]:
        return [
            context.packed[interner.word_to_id[word]]
            for word in valid_words
        ]

    qppmi_packed = remap_packed(qppmi_context)
    raw_packed = remap_packed(raw_context)
    presence_packed = remap_packed(presence_context)
    controls, control_audit = build_endpoint_controls(
        local_pairs,
        valid_words,
        known_near,
        ENDPOINT_CONTROLS,
        SEED + 10_000,
    )

    print(
        f"[114A-EVAL] valid={len(valid_surface_pairs)} undirected pairs "
        f"components={component_audit['components']}"
    )
    qppmi_gap = evaluate_gap(local_pairs, controls, qppmi_packed)
    raw_gap = evaluate_gap(local_pairs, controls, raw_packed)
    presence_gap = evaluate_gap(local_pairs, controls, presence_packed)
    bootstrap = component_bootstrap_gap(
        local_pairs,
        qppmi_gap["positive_scores"],
        qppmi_gap["strongest_control_scores"],
        SEED + 20_000,
    )

    packed_xnor_mismatches = 0
    for index, pair in enumerate(local_pairs):
        numpy_popcount = int(
            (
                qppmi_context.signatures[
                    interner.word_to_id[valid_words[pair.left]]
                ]
                == qppmi_context.signatures[
                    interner.word_to_id[valid_words[pair.right]]
                ]
            ).sum()
        )
        packed_popcount = int(qppmi_gap["positive_scores"][index])
        packed_xnor_mismatches += int(numpy_popcount != packed_popcount)

    print("[114A-ROBUST] evaluating 8 sealed hash mixers")
    alternate_seed_rows: list[dict[str, Any]] = []
    for alternate in range(ALT_HASH_SEEDS):
        alt_out, alt_in, alt_tie = code_triplet(interner, alternate)
        alt_context = build_compiled_context(
            snapshot, alt_out, alt_in, alt_tie, "qppmi"
        )
        alt_packed = [
            alt_context.packed[interner.word_to_id[word]]
            for word in valid_words
        ]
        alt_gap = evaluate_gap(local_pairs, controls, alt_packed)
        alternate_seed_rows.append(
            {
                "seed": alternate,
                "gap_vs_control_p95": alt_gap["gap_vs_control_p95"],
                "positive_mean": alt_gap["positive_mean"],
                "control_p95": alt_gap["control_p95"],
            }
        )
        del alt_out, alt_in, alt_tie, alt_context, alt_packed
        gc.collect()
    alternate_gaps = [
        row["gap_vs_control_p95"] for row in alternate_seed_rows
    ]
    positive_alternate_seeds = sum(gap > 0 for gap in alternate_gaps)
    alternate_median = float(np.median(alternate_gaps))

    controls_clean = (
        control_audit["controls"] == ENDPOINT_CONTROLS
        and control_audit["unique_mappings"] == ENDPOINT_CONTROLS
        and control_audit["fixed_points"] == 0
        and control_audit["semantic_near_leaks"] == 0
        and control_audit["root_overlap_leaks"] == 0
        and control_audit["endpoint_multiset_mismatches"] == 0
    )
    gates = {
        "qppmi_valid_undirected_pairs_ge_40": len(valid_surface_pairs)
        >= MIN_VALID_UNDIRECTED_PAIRS,
        "qppmi_valid_endpoints_ge_60": len(valid_words) >= MIN_VALID_ENDPOINTS,
        "semantic_components_ge_10": component_audit["components"]
        >= MIN_COMPONENTS,
        "endpoint_controls_64_exact_and_clean": controls_clean,
        "qppmi_gap_vs_endpoint_control_p95_ge_0010": qppmi_gap[
            "gap_vs_control_p95"
        ]
        >= MIN_PRIMARY_GAP,
        "component_bootstrap_ci95_low_gt_zero": bootstrap["ci95_low"] > 0,
        "alternate_hash_positive_seeds_ge_6_of_8": positive_alternate_seeds
        >= MIN_ALT_POSITIVE_SEEDS,
        "alternate_hash_median_gap_ge_0005": alternate_median
        >= MIN_ALT_MEDIAN_GAP,
        "fixed_legacy_qppmi_weight_mismatch_zero": weight_parity[
            "mismatches"
        ]
        == 0,
        "fixed_legacy_signature_bit_mismatch_zero": signature_mismatches == 0,
        "exact_gleom_address_collision_zero": graph_audit[
            "address_collisions"
        ]
        == 0,
        "packed_xnor_mismatch_zero": packed_xnor_mismatches == 0,
        "graph_rows_le_16": graph_audit["row_max"] <= a104.TOP_K,
        "no_v2_pair_table_or_persistent_addition": True,
        "no_learned_float_backward_or_optimizer": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_PASS"
        if gates["passed"]
        else "FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_FAIL"
    )
    debiasing_advantage = (
        qppmi_gap["gap_vs_control_p95"] > raw_gap["gap_vs_control_p95"]
        and qppmi_gap["gap_vs_control_p95"]
        > presence_gap["gap_vs_control_p95"]
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "A pass is limited to an external KorLex noun-relation evaluation "
            "of bounded adjacent exact-word-body qPPMI signatures. It does not "
            "establish free generation, BPC, binding, sentence understanding, "
            "event-gated writes, 101 integration, or general meaning."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "korlex_root": str(korlex_root),
            "korlex_commit": args.korlex_commit,
            "relation_labels": str(relation_path),
            "relation_labels_sha256": sha256_file(relation_path),
            "sense_inventory": str(inventory_path),
            "sense_inventory_sha256": sha256_file(inventory_path),
            "dependency_104a_sha256": sha256_file(Path(a104.__file__).resolve()),
            "dependency_104c_sha256": sha256_file(Path(c104.__file__).resolve()),
        },
        "configuration": {
            "train_chars": args.train_chars,
            "collision_definition": (
                "directed adjacent exact Hangul-run words; reset at sentence boundary"
            ),
            "vocabulary": a104.MAX_VOCAB,
            "top_k_per_direction": a104.TOP_K,
            "candidate_counter": "Space-Saving saturating uint16",
            "exact_recount": True,
            "qppmi_weight_bits": 4,
            "qppmi_log_fixed_format": f"Q{LOG_Q_BITS}",
            "signature_bits": c104.SIGNATURE_BITS,
            "endpoint_controls": ENDPOINT_CONTROLS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "alternate_hash_seeds": ALT_HASH_SEEDS,
        },
        "external_label_audit": label_audit,
        "selection": {
            **selection_audit,
            "train_words_frequency_scan": train_words,
            "boundaries_frequency_scan": boundaries,
            "qppmi_valid_undirected_pairs": len(valid_surface_pairs),
            "qppmi_valid_directed_pairs": len(local_pairs),
            "qppmi_valid_endpoints": len(valid_words),
            "invalid_endpoints": sorted(
                word for word, valid in endpoint_valid.items() if not valid
            ),
            "valid_pairs": [
                {"left": left, "right": right}
                for left, right in valid_surface_pairs
            ],
            "component_audit": component_audit,
        },
        "graph": graph_audit,
        "fixed_point_audit": {
            "weight_parity": weight_parity,
            "signature_bit_mismatches": signature_mismatches,
            "packed_xnor_mismatches": packed_xnor_mismatches,
        },
        "control_audit": control_audit,
        "semantic": {
            "qppmi": public_gap(qppmi_gap),
            "raw_count_clamped_15": public_gap(raw_gap),
            "presence_only": public_gap(presence_gap),
            "qppmi_minus_raw_gap": qppmi_gap["gap_vs_control_p95"]
            - raw_gap["gap_vs_control_p95"],
            "qppmi_minus_presence_gap": qppmi_gap["gap_vs_control_p95"]
            - presence_gap["gap_vs_control_p95"],
            "debiasing_advantage_over_both_diagnostics": debiasing_advantage,
            "component_bootstrap_vs_strongest_control": bootstrap,
            "alternate_hash_seeds": alternate_seed_rows,
            "alternate_hash_positive_seeds": positive_alternate_seeds,
            "alternate_hash_gap_median": alternate_median,
            "positive_pair_samples": sample_pairs(
                local_pairs, valid_words, qppmi_packed
            ),
        },
        "efficiency": {
            "signature_bytes_per_word": c104.SIGNATURE_BYTES,
            "candidate_slots_per_lane_per_word": a104.TOP_K,
            "candidate_graph_storage_order": "O(V*K)",
            "vocabulary_pair_table_entries": 0,
            "learned_float_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "persistent_hidden_or_logit_addition": 0,
            "runtime_similarity": "packed XNOR + popcount over 256 bits",
            "runtime_qppmi_weight": "4-bit integer",
            "float_log2_in_primary_compilation": 0,
            "legacy_float_log2_use": "parity audit only",
        },
        "verification": verification,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    atomic_json_dump(result, results_path)
    print(
        f"[114A-RESULT] verdict={verdict} "
        f"pairs={len(valid_surface_pairs)} "
        f"gap={qppmi_gap['gap_vs_control_p95']:+.6f} "
        f"bootstrap_low={bootstrap['ci95_low']:+.6f} "
        f"alt={positive_alternate_seeds}/{ALT_HASH_SEEDS} "
        f"median={alternate_median:+.6f}"
    )
    print(f"[114A-SAVED] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--korlex-root", default=str(DEFAULT_KORLEX_ROOT))
    parser.add_argument("--korlex-commit", default="d80fc8444e4aff125816820ce652fefb3f1da9ee")
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--self-test", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
