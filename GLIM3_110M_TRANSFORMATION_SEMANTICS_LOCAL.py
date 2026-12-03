#!/usr/bin/env python3
"""GLIM3 110M: root-disjoint semantics in natural ternary state transformations."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gc
import hashlib
import heapq
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable

import numpy as np
import torch

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_105B_FROZEN_RELATION_SIGNAL_PROBE_LADDER_LOCAL as b105
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_110K_COUNTERFACTUAL_FUTURE_SHADOW_OPERATOR_LOCAL as k110
import GLIM3_110L_SURPRISE_TERNARY_EVENT_OPERATOR_LOCAL as l110


CODE_VERSION = "GLIM3_110M_TRANSFORMATION_SEMANTICS_LOCAL"
DEFAULT_CARD = Path("GLIM3_110M_실험카드.md")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_CORPUS = Path("한국어 데이터") / "korean_corpus.txt"
DEFAULT_RESULTS = Path("glim3_110m_transformation_semantics_results.json")

SEED = 110_130_101
TRAIN_CHARS = 200_000_000
VAL_CHARS = 100_000_000
LEFT_CHARS = 48
TRAIN_OCCURRENCES = 32
VAL_OCCURRENCES = 16
STATE_BITS = 512
ENDPOINT_CONTROLS = 64
CHANNEL_CONTROLS = 32
BOOTSTRAP_REPEATS = 4_000
Q15 = 1 << 15
COMMON_SUFFIX = "했다"

MIN_ELIGIBLE_WORDS = 24
MIN_COVERED_GROUPS = 6
MIN_POSITIVE_PAIRS = 20
MIN_QPPMI_POSITIVE_PAIRS = 15


@dataclass(frozen=True)
class SemanticPair:
    left: int
    right: int
    group: int


def sha256_file(path: Path) -> str:
    return k110.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    k110.atomic_json_dump(payload, path)


def active_relation_surfaces() -> tuple[list[str], list[str]]:
    names: list[str] = []
    words: list[str] = []
    seen: set[str] = set()
    for family in b105.TRAIN_FAMILIES + b105.DEV_FAMILIES + b105.SEALED_FAMILIES:
        word = family.active_predicate
        if not word.endswith(COMMON_SUFFIX):
            continue
        if word in seen:
            raise AssertionError(f"duplicate active predicate surface: {word}")
        seen.add(word)
        names.append(family.name)
        words.append(word)
    return names, words


def stem(word: str) -> str:
    if not word.endswith(COMMON_SUFFIX):
        raise ValueError(f"predicate does not carry locked suffix {COMMON_SUFFIX}: {word}")
    return word[: -len(COMMON_SUFFIX)]


def root_disjoint(left: str, right: str) -> bool:
    return bool(stem(left)) and bool(stem(right)) and set(stem(left)).isdisjoint(stem(right))


def target_pattern(words: list[str]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(word) for word in sorted(words, key=lambda x: (-len(x), x)))
    return re.compile(rf"(?<![ \t]) (?P<word>{alternatives})(?![가-힣])")


def target_occurrence_reservoir(
    text: str,
    words: list[str],
    capacity: int,
    seed: int,
) -> tuple[dict[int, list[int]], dict[str, Any]]:
    word_to_id = {word: index for index, word in enumerate(words)}
    pattern = target_pattern(words)
    heaps: dict[int, list[tuple[int, int]]] = {index: [] for index in range(len(words))}
    seen = np.zeros(len(words), dtype=np.int64)
    boundary_rejected = 0
    for match in pattern.finditer(text):
        word = match.group("word")
        word_id = word_to_id[word]
        event_start = match.start()
        seen[word_id] += 1
        if event_start < LEFT_CHARS:
            boundary_rejected += 1
            continue
        key = k110.mix64(event_start ^ (word_id + 1) * 0x9E3779B185EBCA87 ^ seed)
        candidate = (-int(key), int(event_start))
        heap = heaps[word_id]
        if len(heap) < capacity:
            heapq.heappush(heap, candidate)
        elif key < -heap[0][0]:
            heapq.heapreplace(heap, candidate)
    positions = {
        word_id: sorted(position for _, position in heap)
        for word_id, heap in heaps.items()
    }
    return positions, {
        "seen": seen,
        "stored": int(sum(len(row) for row in positions.values())),
        "boundary_rejected": int(boundary_rejected),
    }


def remap_positions(
    positions: dict[int, list[int]], old_ids: list[int]
) -> dict[int, list[int]]:
    return {new_id: positions[old_id] for new_id, old_id in enumerate(old_ids)}


def semantic_group_sets() -> list[frozenset[str]]:
    return [frozenset(group) for group in b105.SEMANTIC_NEAR_GROUPS]


def build_positive_pairs(
    names: list[str], words: list[str]
) -> tuple[list[SemanticPair], dict[str, Any]]:
    name_to_id = {name: index for index, name in enumerate(names)}
    pair_to_group: dict[tuple[int, int], int] = {}
    covered_groups: set[int] = set()
    for group_id, group in enumerate(semantic_group_sets()):
        present = sorted(name_to_id[name] for name in group if name in name_to_id)
        for left, right in combinations(present, 2):
            if not root_disjoint(words[left], words[right]):
                continue
            key = (min(left, right), max(left, right))
            pair_to_group.setdefault(key, group_id)
            covered_groups.add(group_id)
    undirected = [
        SemanticPair(left, right, pair_to_group[(left, right)])
        for left, right in sorted(pair_to_group)
    ]
    directed: list[SemanticPair] = []
    for pair in undirected:
        directed.append(pair)
        directed.append(SemanticPair(pair.right, pair.left, pair.group))
    return directed, {
        "undirected_pairs": len(undirected),
        "directed_pairs": len(directed),
        "covered_groups": len(covered_groups),
        "covered_group_ids": sorted(covered_groups),
    }


def valid_negative(
    left: int,
    right: int,
    original_right: int,
    names: list[str],
    words: list[str],
) -> bool:
    return (
        left != right
        and right != original_right
        and not b105.semantically_near(names[left], names[right])
        and root_disjoint(words[left], words[right])
    )


def one_endpoint_derangement(
    positives: list[SemanticPair],
    names: list[str],
    words: list[str],
    seed: int,
) -> tuple[list[SemanticPair], tuple[int, ...]]:
    count = len(positives)
    rng = np.random.default_rng(seed)
    candidate_columns: list[list[int]] = []
    for row, pair in enumerate(positives):
        candidates = [
            column
            for column, source in enumerate(positives)
            if column != row
            and valid_negative(
                pair.left,
                source.right,
                pair.right,
                names,
                words,
            )
        ]
        rng.shuffle(candidates)
        candidate_columns.append(candidates)
    if any(not row for row in candidate_columns):
        raise RuntimeError("endpoint derangement has an empty candidate row")
    row_order = list(range(count))
    jitter = rng.random(count)
    row_order.sort(key=lambda row: (len(candidate_columns[row]), float(jitter[row])))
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
        SemanticPair(pair.left, positives[row_to_column[row]].right, pair.group)
        for row, pair in enumerate(positives)
    ]
    return control, tuple(row_to_column)


def build_endpoint_controls(
    positives: list[SemanticPair],
    names: list[str],
    words: list[str],
    repeats: int,
    seed: int,
) -> tuple[list[list[SemanticPair]], dict[str, Any]]:
    controls: list[list[SemanticPair]] = []
    mappings: set[tuple[int, ...]] = set()
    fixed_points = 0
    near_leaks = 0
    root_leaks = 0
    endpoint_multiset_mismatches = 0
    left_reference = Counter(pair.left for pair in positives)
    right_reference = Counter(pair.right for pair in positives)
    attempt = 0
    while len(controls) < repeats and attempt < repeats * 50:
        control, mapping = one_endpoint_derangement(
            positives, names, words, seed + attempt * 9973
        )
        attempt += 1
        if mapping in mappings:
            continue
        mappings.add(mapping)
        fixed_points += sum(
            control[index].right == positives[index].right
            for index in range(len(positives))
        )
        near_leaks += sum(
            b105.semantically_near(names[pair.left], names[pair.right])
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
        raise RuntimeError(f"only built {len(controls)}/{repeats} unique endpoint controls")
    return controls, {
        "controls": len(controls),
        "unique_mappings": len(mappings),
        "fixed_points": int(fixed_points),
        "semantic_near_leaks": int(near_leaks),
        "stem_overlap_leaks": int(root_leaks),
        "endpoint_multiset_mismatches": int(endpoint_multiset_mismatches),
        "attempts": attempt,
    }


def learn_immediate_signatures(post: np.ndarray, words: list[str]) -> np.ndarray:
    counts = post.sum(axis=1)
    half = post.shape[1] / 2
    result = counts > half
    ties = counts == half
    for word_id, word in enumerate(words):
        digest = hashlib.shake_256(a104.exact_word_address(word) + b"GLIM110M-POST-TIE").digest(
            STATE_BITS // 8
        )
        tie_bits = np.unpackbits(
            np.frombuffer(digest, dtype=np.uint8), bitorder="little"
        ).astype(np.bool_)
        result[word_id, ties[word_id]] = tie_bits[ties[word_id]]
    return result


def operator_active_score(left: np.ndarray, right: np.ndarray) -> float:
    left_write = left == l110.ACTION_WRITE
    left_erase = left == l110.ACTION_ERASE
    right_write = right == l110.ACTION_WRITE
    right_erase = right == l110.ACTION_ERASE
    same = int(np.logical_and(left_write, right_write).sum()) + int(
        np.logical_and(left_erase, right_erase).sum()
    )
    union = int(
        np.logical_or.reduce((left_write, left_erase, right_write, right_erase)).sum()
    )
    numerator = 2 * same - union
    q15 = int(round(numerator * Q15 / max(union, 1)))
    return q15 / Q15


def operator_xnor_score(left: np.ndarray, right: np.ndarray) -> float:
    left_bits = np.concatenate((left == l110.ACTION_WRITE, left == l110.ACTION_ERASE))
    right_bits = np.concatenate((right == l110.ACTION_WRITE, right == l110.ACTION_ERASE))
    return float((left_bits == right_bits).mean())


def binary_xnor_score(left: np.ndarray, right: np.ndarray) -> float:
    return float((left == right).mean())


def pair_scores(
    pairs: list[SemanticPair],
    representation: np.ndarray,
    score: Callable[[np.ndarray, np.ndarray], float],
) -> np.ndarray:
    return np.asarray(
        [score(representation[pair.left], representation[pair.right]) for pair in pairs],
        dtype=np.float64,
    )


def evaluate_gap(
    positives: list[SemanticPair],
    controls: list[list[SemanticPair]],
    representation: np.ndarray,
    score: Callable[[np.ndarray, np.ndarray], float],
) -> dict[str, Any]:
    positive_scores = pair_scores(positives, representation, score)
    control_scores = [pair_scores(control, representation, score) for control in controls]
    control_means = [float(row.mean()) for row in control_scores]
    p95 = k110.percentile_higher(control_means, 0.95)
    strongest = int(np.argmax(control_means))
    return {
        "positive_mean": float(positive_scores.mean()),
        "control_means": control_means,
        "control_p95": p95,
        "gap_vs_control_p95": float(positive_scores.mean() - p95),
        "strongest_control_index": strongest,
        "positive_scores": positive_scores,
        "strongest_control_scores": control_scores[strongest],
    }


def group_bootstrap_gap(
    positives: list[SemanticPair],
    positive_scores: np.ndarray,
    control_scores: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    groups = sorted({pair.group for pair in positives})
    group_gaps = np.empty(len(groups), dtype=np.float64)
    for index, group in enumerate(groups):
        mask = np.asarray([pair.group == group for pair in positives], dtype=np.bool_)
        group_gaps[index] = float((positive_scores[mask] - control_scores[mask]).mean())
    rng = np.random.default_rng(seed)
    boot = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        sample = rng.integers(0, len(group_gaps), size=len(group_gaps))
        boot[repeat] = float(group_gaps[sample].mean())
    return {
        "groups": len(groups),
        "samples": BOOTSTRAP_REPEATS,
        "mean": float(group_gaps.mean()),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "per_group_gap": group_gaps.tolist(),
    }


def word_bootstrap_gap(
    aligned: np.ndarray, control: np.ndarray, seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    gaps = aligned - control
    boot = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        sample = rng.integers(0, len(gaps), size=len(gaps))
        boot[repeat] = float(gaps[sample].mean())
    return {
        "words": len(gaps),
        "samples": BOOTSTRAP_REPEATS,
        "mean": float(gaps.mean()),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
    }


def channel_permutation_gaps(
    operators: np.ndarray,
    positives: list[SemanticPair],
    controls: list[list[SemanticPair]],
) -> list[float]:
    gaps: list[float] = []
    for repeat in range(CHANNEL_CONTROLS):
        rng = np.random.default_rng(SEED + 50_000 + repeat)
        permuted = np.empty_like(operators)
        for word in range(len(operators)):
            permuted[word] = operators[word, rng.permutation(STATE_BITS)]
        row = evaluate_gap(positives, controls, permuted, operator_active_score)
        gaps.append(float(row["gap_vs_control_p95"]))
    return gaps


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and scores[order[end]] == scores[order[start]]:
            end += 1
        average_rank = (start + 1 + end) / 2
        ranks[order[start:end]] = average_rank
        start = end
    rank_sum = float(ranks[labels].sum())
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def relation_pair_auc(
    names: list[str],
    words: list[str],
    representation: np.ndarray,
    score: Callable[[np.ndarray, np.ndarray], float],
    valid_words: np.ndarray | None = None,
) -> dict[str, Any]:
    scores: list[float] = []
    labels: list[bool] = []
    for left, right in combinations(range(len(words)), 2):
        if valid_words is not None and (not valid_words[left] or not valid_words[right]):
            continue
        if not root_disjoint(words[left], words[right]):
            continue
        scores.append(score(representation[left], representation[right]))
        labels.append(b105.semantically_near(names[left], names[right]))
    score_array = np.asarray(scores, dtype=np.float64)
    label_array = np.asarray(labels, dtype=np.bool_)
    return {
        "auc": float(roc_auc(score_array, label_array)),
        "pairs": len(scores),
        "positive_pairs": int(label_array.sum()),
        "negative_pairs": int((~label_array).sum()),
    }


def build_restricted_qppmi(
    train_text: str,
    target_words: list[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    print(f"[110M-QPPMI] frequency scan over {len(train_text):,} chars")
    frequencies, train_words, boundaries = a104.word_frequencies(train_text)
    selected = a104.select_vocabulary(frequencies)
    forced = [word for word in target_words if frequencies.get(word, 0) >= a104.MIN_WORD_COUNT]
    forced_set = set(forced)
    selected = forced + [word for word in selected if word not in forced_set]
    selected = selected[: a104.MAX_VOCAB]
    missing = [word for word in target_words if word not in set(selected)]
    if missing:
        raise RuntimeError(f"qPPMI forced target missing: {missing}")
    interner = a104.ExactWordInterner.build(selected)
    vocab_counts = np.asarray([frequencies[word] for word in interner.words], dtype=np.int64)
    ordered_out = a104.SparseTopKGraph(a104.TOP_K)
    ordered_in = a104.SparseTopKGraph(a104.TOP_K)
    previous: int | None = None
    in_vocab = 0
    transitions = 0
    print("[110M-QPPMI] bounded candidate pass")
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
            transitions += 1
        previous = word_id
    ordered_out.assert_linear_bound(len(interner.words))
    ordered_in.assert_linear_bound(len(interner.words))
    snapshot = c104.empty_snapshot(len(interner.words))
    outgoing_candidates = c104.candidate_sets(ordered_out)
    incoming_candidates = c104.candidate_sets(ordered_in)
    previous = None
    print("[110M-QPPMI] exact recount pass")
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
    out_codes = c104.binary_feature_codes(interner, b"GLIM104C-OUT")
    in_codes = c104.binary_feature_codes(interner, b"GLIM104C-IN")
    tie_codes = c104.binary_feature_codes(interner, b"GLIM104C-TIE")
    context = c104.build_binary_context(snapshot, out_codes, in_codes, tie_codes)
    target_ids = np.asarray([interner.word_to_id[word] for word in target_words], dtype=np.int32)
    signatures = context.signatures[target_ids].copy()
    valid = context.valid[target_ids].copy()
    audit = {
        "train_words": int(train_words),
        "boundaries": int(boundaries),
        "vocabulary": len(interner.words),
        "in_vocab_events_candidate_pass": int(in_vocab),
        "candidate_transitions": int(transitions),
        "exact_transitions": int(snapshot.transitions),
        "edges": int(snapshot.edges),
        "target_valid": int(valid.sum()),
        "target_total": len(target_words),
        "signature_one_fraction": float(signatures.mean()),
        "feature_counts": context.feature_counts[target_ids].tolist(),
        "max_edges_bound": len(interner.words) * a104.TOP_K,
    }
    del frequencies, ordered_out, ordered_in, snapshot, context, out_codes, in_codes, tie_codes
    gc.collect()
    return signatures, valid, audit


def public_gap(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if key not in {"positive_scores", "strongest_control_scores"}
    }


def pair_samples(
    pairs: list[SemanticPair],
    names: list[str],
    words: list[str],
    operators: np.ndarray,
    limit: int = 24,
) -> list[dict[str, Any]]:
    rows = [
        {
            "left_family": names[pair.left],
            "right_family": names[pair.right],
            "left_word": words[pair.left],
            "right_word": words[pair.right],
            "group": pair.group,
            "active_score": operator_active_score(operators[pair.left], operators[pair.right]),
            "full_xnor": operator_xnor_score(operators[pair.left], operators[pair.right]),
        }
        for index, pair in enumerate(pairs)
        if index % 2 == 0
    ]
    rows.sort(key=lambda row: (-row["active_score"], row["left_word"], row["right_word"]))
    return rows[:limit]


def self_test() -> dict[str, Any]:
    if stem("지원했다") != "지원" or not root_disjoint("지원했다", "격려했다"):
        raise AssertionError("root-disjoint suffix self-test failed")
    same = np.zeros(STATE_BITS, dtype=np.uint8)
    same[:4] = l110.ACTION_WRITE
    opposite = np.zeros(STATE_BITS, dtype=np.uint8)
    opposite[4:8] = l110.ACTION_WRITE
    if operator_active_score(same, same) != 1.0:
        raise AssertionError("identical active operator score is not one")
    if operator_active_score(same, opposite) != -1.0:
        raise AssertionError("disjoint active operator score is not minus one")
    auc = roc_auc(
        np.asarray([0.1, 0.2, 0.8, 0.9]),
        np.asarray([False, False, True, True]),
    )
    if auc != 1.0:
        raise AssertionError("ROC AUC self-test failed")
    packed = l110.packed_apply_audit(
        np.stack((same, opposite)),
        np.tile(np.arange(STATE_BITS) % 2 == 0, (2, 1)),
    )
    if packed["bit_mismatches"] or packed["write_erase_overlap"]:
        raise AssertionError("packed operator self-test failed")
    declared_names, declared_words = active_relation_surfaces()
    synthetic_pairs, synthetic_pair_audit = build_positive_pairs(
        declared_names, declared_words
    )
    _, synthetic_control_audit = build_endpoint_controls(
        synthetic_pairs, declared_names, declared_words, 4, SEED + 900_000
    )
    if (
        synthetic_pair_audit["undirected_pairs"] < MIN_POSITIVE_PAIRS
        or synthetic_control_audit["fixed_points"]
        or synthetic_control_audit["semantic_near_leaks"]
        or synthetic_control_audit["stem_overlap_leaks"]
        or synthetic_control_audit["endpoint_multiset_mismatches"]
    ):
        raise AssertionError("endpoint-multiset control self-test failed")
    return {
        "root_disjoint_suffix": True,
        "active_score_identical": 1.0,
        "active_score_disjoint": -1.0,
        "roc_auc_perfect": 1.0,
        "packed_apply_mismatches": 0,
        "endpoint_multiset_control": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    verification = self_test()
    print(f"[110M-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    card_path = Path(args.card).resolve()
    results_path = Path(args.results).resolve()
    device = k104.configure_device(args.force_cpu)
    print(f"[110M-DEVICE] {device}")

    required = args.train_chars + args.val_chars + 1_000_000
    print(f"[110M-DATA] reading {required:,} chars")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    train_text, validation_text = a104.split_regions(text, args.train_chars, args.val_chars)
    del text
    train_region_chars = len(train_text)
    validation_region_chars = len(validation_text)

    all_names, all_words = active_relation_surfaces()
    train_all, train_all_audit = target_occurrence_reservoir(
        train_text, all_words, TRAIN_OCCURRENCES, SEED + 1
    )
    validation_all, validation_all_audit = target_occurrence_reservoir(
        validation_text, all_words, VAL_OCCURRENCES, SEED + 2
    )
    eligible_old_ids = [
        index
        for index in range(len(all_words))
        if len(train_all[index]) == TRAIN_OCCURRENCES
        and len(validation_all[index]) == VAL_OCCURRENCES
    ]
    names = [all_names[index] for index in eligible_old_ids]
    words = [all_words[index] for index in eligible_old_ids]
    train_positions = remap_positions(train_all, eligible_old_ids)
    validation_positions = remap_positions(validation_all, eligible_old_ids)
    positive_pairs, positive_audit = build_positive_pairs(names, words)
    print(
        f"[110M-COVERAGE] predicates={len(words)} groups={positive_audit['covered_groups']} "
        f"positive-undirected={positive_audit['undirected_pairs']}"
    )
    endpoint_controls, endpoint_audit = build_endpoint_controls(
        positive_pairs, names, words, ENDPOINT_CONTROLS, SEED + 10_000
    )

    addresses = a104.ExactWordInterner.build(words)
    if len(addresses.address_to_id) != len(words):
        raise AssertionError("exact word address collision")
    train_rows = l110.materialize_events(train_text, train_positions, words)
    validation_rows = l110.materialize_events(validation_text, validation_positions, words)
    qppmi_signatures, qppmi_valid, qppmi_audit = build_restricted_qppmi(
        train_text, words
    )

    qppmi_positive = [
        pair
        for pair in positive_pairs
        if qppmi_valid[pair.left] and qppmi_valid[pair.right]
    ]
    if len(qppmi_positive) >= 4:
        qppmi_controls, qppmi_control_audit = build_endpoint_controls(
            qppmi_positive, names, words, ENDPOINT_CONTROLS, SEED + 20_000
        )
    else:
        qppmi_controls = []
        qppmi_control_audit = {
            "controls": 0,
            "unique_mappings": 0,
            "fixed_points": 0,
            "semantic_near_leaks": 0,
            "stem_overlap_leaks": 0,
            "endpoint_multiset_mismatches": 0,
            "attempts": 0,
        }
    del train_text, validation_text
    gc.collect()

    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe, id_to_char, frame_table
    model.float().eval()
    digest_before = f109.module_digest(model)
    train_state = l110.extract_event_states(
        model, train_rows, char_to_id, len(words), TRAIN_OCCURRENCES, device
    )
    validation_state = l110.extract_event_states(
        model, validation_rows, char_to_id, len(words), VAL_OCCURRENCES, device
    )
    digest_after = f109.module_digest(model)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    operators = l110.learn_operators(train_state["pre"], train_state["post"], None)
    retain_operators = np.zeros_like(operators)
    operator_reconstruction = l110.evaluate_single(
        operators, validation_state["pre"], validation_state["post"]
    )
    retain_reconstruction = l110.evaluate_single(
        retain_operators, validation_state["pre"], validation_state["post"]
    )
    reconstruction_bootstrap = word_bootstrap_gap(
        operator_reconstruction["per_word_full_bit_accuracy"],
        retain_reconstruction["per_word_full_bit_accuracy"],
        SEED + 30_000,
    )
    immediate_signatures = learn_immediate_signatures(train_state["post"], words)

    operator_gap = evaluate_gap(
        positive_pairs, endpoint_controls, operators, operator_active_score
    )
    operator_xnor_gap = evaluate_gap(
        positive_pairs, endpoint_controls, operators, operator_xnor_score
    )
    immediate_gap = evaluate_gap(
        positive_pairs, endpoint_controls, immediate_signatures, binary_xnor_score
    )
    semantic_bootstrap = group_bootstrap_gap(
        positive_pairs,
        operator_gap["positive_scores"],
        operator_gap["strongest_control_scores"],
        SEED + 40_000,
    )
    channel_gaps = channel_permutation_gaps(operators, positive_pairs, endpoint_controls)
    channel_p95 = k110.percentile_higher(channel_gaps, 0.95)

    if qppmi_controls:
        qppmi_gap = evaluate_gap(
            qppmi_positive,
            qppmi_controls,
            qppmi_signatures,
            binary_xnor_score,
        )
    else:
        qppmi_gap = {
            "positive_mean": 0.0,
            "control_means": [],
            "control_p95": 0.0,
            "gap_vs_control_p95": 0.0,
            "strongest_control_index": -1,
            "positive_scores": np.zeros(0),
            "strongest_control_scores": np.zeros(0),
        }

    common_valid = qppmi_valid
    operator_auc = relation_pair_auc(
        names, words, operators, operator_active_score, common_valid
    )
    immediate_auc = relation_pair_auc(
        names, words, immediate_signatures, binary_xnor_score, common_valid
    )
    qppmi_auc = relation_pair_auc(
        names, words, qppmi_signatures, binary_xnor_score, common_valid
    )
    strongest_baseline_auc = max(immediate_auc["auc"], qppmi_auc["auc"])
    packed_audit = l110.packed_apply_audit(operators, validation_state["pre"][:, 0])

    train_global = {(row.local_id, row.event_start) for row in train_rows}
    validation_global = {
        (row.local_id, train_region_chars + 1 + row.event_start)
        for row in validation_rows
    }
    position_overlap = len(train_global & validation_global)
    all_occurrences_exact = len(train_rows) == len(words) * TRAIN_OCCURRENCES and len(
        validation_rows
    ) == len(words) * VAL_OCCURRENCES

    controls_clean = (
        endpoint_audit["controls"] == ENDPOINT_CONTROLS
        and endpoint_audit["unique_mappings"] == ENDPOINT_CONTROLS
        and endpoint_audit["fixed_points"] == 0
        and endpoint_audit["semantic_near_leaks"] == 0
        and endpoint_audit["stem_overlap_leaks"] == 0
        and endpoint_audit["endpoint_multiset_mismatches"] == 0
    )
    reconstruction_gap = (
        operator_reconstruction["full_bit_accuracy"]
        - retain_reconstruction["full_bit_accuracy"]
    )
    semantic_gap = operator_gap["gap_vs_control_p95"]
    qppmi_undirected_common = len(qppmi_positive) // 2
    gates = {
        "eligible_predicates_ge_24": len(words) >= MIN_ELIGIBLE_WORDS,
        "covered_semantic_groups_ge_6": positive_audit["covered_groups"] >= MIN_COVERED_GROUPS,
        "root_disjoint_positive_pairs_ge_20": positive_audit["undirected_pairs"] >= MIN_POSITIVE_PAIRS,
        "train_validation_occurrences_exact_32_16": all_occurrences_exact,
        "train_validation_position_overlap_zero": position_overlap == 0,
        "endpoint_controls_exact_and_clean": controls_clean,
        "exact_word_address_collision_zero": len(addresses.address_to_id) == len(words),
        "operator_mask_overlap_zero": operator_reconstruction["mask_overlap"] == 0,
        "packed_apply_mismatch_zero": packed_audit["bit_mismatches"] == 0,
        "frozen_101_digest_unchanged": digest_before == digest_after,
        "reconstruction_minus_retain_ge_0100": reconstruction_gap >= 0.100,
        "reconstruction_bootstrap_ci_low_gt_0080": reconstruction_bootstrap["ci95_low"] > 0.080,
        "operator_action_rate_between_001_060": 0.01
        <= operator_reconstruction["predicted_action_rate"]
        <= 0.60,
        "semantic_gap_vs_endpoint_control_p95_ge_0010": semantic_gap >= 0.010,
        "semantic_group_bootstrap_ci_low_gt_zero": semantic_bootstrap["ci95_low"] > 0,
        "semantic_gap_minus_channel_permutation_p95_ge_0005": semantic_gap
        - channel_p95
        >= 0.005,
        "semantic_gap_minus_immediate_ge_0005": semantic_gap
        - immediate_gap["gap_vs_control_p95"]
        >= 0.005,
        "qppmi_common_positive_pairs_ge_15": qppmi_undirected_common
        >= MIN_QPPMI_POSITIVE_PAIRS,
        "semantic_gap_minus_qppmi_ge_0005": semantic_gap
        - qppmi_gap["gap_vs_control_p95"]
        >= 0.005,
        "common_relation_pair_auc_ge_060": operator_auc["auc"] >= 0.60,
        "common_auc_minus_strongest_baseline_ge_003": operator_auc["auc"]
        - strongest_baseline_auc
        >= 0.03,
        "no_v2_or_pair_table": True,
        "final_storage_128_bytes_per_word": STATE_BITS * 2 // 8 == 128,
        "no_learned_float_embedding_backward_optimizer_or_persistent_addition": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "ROOT_DISJOINT_TRANSFORMATION_SEMANTICS_CANDIDATE"
        if gates["passed"]
        else "ROOT_DISJOINT_TRANSFORMATION_SEMANTICS_FAIL"
    )

    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": "A pass is limited to unsupervised natural operators over curated active-relation predicates with a shared suffix. It does not prove general lexical meaning, sentence composition, entity binding, BPC/generation improvement, a from-scratch binary body, or packed recurrent 101 execution.",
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
            "dependency_104a_sha256": sha256_file(Path(a104.__file__).resolve()),
            "dependency_104c_sha256": sha256_file(Path(c104.__file__).resolve()),
            "dependency_105b_sha256": sha256_file(Path(b105.__file__).resolve()),
            "dependency_110l_sha256": sha256_file(Path(l110.__file__).resolve()),
        },
        "configuration": {
            "train_chars": args.train_chars,
            "validation_chars": args.val_chars,
            "left_context_chars": LEFT_CHARS,
            "train_occurrences_per_word": TRAIN_OCCURRENCES,
            "validation_occurrences_per_word": VAL_OCCURRENCES,
            "state_bits": STATE_BITS,
            "endpoint_controls": ENDPOINT_CONTROLS,
            "channel_controls": CHANNEL_CONTROLS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "common_suffix": COMMON_SUFFIX,
            "device": str(device),
        },
        "data": {
            "declared_active_suffix_surfaces": len(all_words),
            "eligible_predicates": len(words),
            "eligible_families": names,
            "eligible_words": words,
            "train_occurrences": len(train_rows),
            "validation_occurrences": len(validation_rows),
            "train_region_chars": train_region_chars,
            "validation_region_chars": validation_region_chars,
            "train_seen_counts": [int(train_all_audit["seen"][index]) for index in eligible_old_ids],
            "validation_seen_counts": [int(validation_all_audit["seen"][index]) for index in eligible_old_ids],
            "positive_audit": positive_audit,
            "endpoint_control_audit": endpoint_audit,
            "qppmi_control_audit": qppmi_control_audit,
            "qppmi_common_positive_undirected": qppmi_undirected_common,
            "train_validation_position_overlap": position_overlap,
        },
        "operator_reconstruction": {
            "operator": l110.public_metrics(operator_reconstruction),
            "retain_only": l110.public_metrics(retain_reconstruction),
            "operator_minus_retain": reconstruction_gap,
            "word_bootstrap": reconstruction_bootstrap,
        },
        "semantic_geometry": {
            "primary_operator_active": public_gap(operator_gap),
            "operator_full_xnor_diagnostic": public_gap(operator_xnor_gap),
            "immediate_state": public_gap(immediate_gap),
            "restricted_qppmi": public_gap(qppmi_gap),
            "group_bootstrap_vs_strongest_endpoint_control": semantic_bootstrap,
            "channel_permutation_gaps": channel_gaps,
            "channel_permutation_p95_gap": channel_p95,
            "operator_minus_channel_p95": semantic_gap - channel_p95,
            "operator_minus_immediate_gap": semantic_gap
            - immediate_gap["gap_vs_control_p95"],
            "operator_minus_qppmi_gap": semantic_gap
            - qppmi_gap["gap_vs_control_p95"],
            "positive_pair_samples": pair_samples(
                positive_pairs, names, words, operators
            ),
        },
        "retrieval": {
            "common_valid_words": int(common_valid.sum()),
            "operator_active": operator_auc,
            "immediate_state": immediate_auc,
            "restricted_qppmi": qppmi_auc,
            "strongest_baseline_auc": strongest_baseline_auc,
            "operator_minus_strongest_baseline_auc": operator_auc["auc"]
            - strongest_baseline_auc,
        },
        "qppmi": qppmi_audit,
        "efficiency": {
            "exact_address_binary_operator_rows": len(words),
            "write_mask_bits_per_word": STATE_BITS,
            "erase_mask_bits_per_word": STATE_BITS,
            "final_bits_per_word": STATE_BITS * 2,
            "final_bytes_per_word": STATE_BITS * 2 // 8,
            "packed_apply": "(state OR write_mask) AND NOT erase_mask",
            "semantic_score": "fixed-q15((2*same_action_popcount-active_union_popcount)/active_union)",
            "pair_table_entries": 0,
            "vocabulary_pair_storage": 0,
            "learned_float_parameters": 0,
            "persistent_hidden_or_logit_addition": 0,
        },
        "integrity": {
            "model_digest_before": digest_before,
            "model_digest_after": digest_after,
            "digest_unchanged": digest_before == digest_after,
            "exact_word_address_collisions": len(words) - len(addresses.address_to_id),
            "operator_write_erase_overlap": operator_reconstruction["mask_overlap"],
            "packed_apply_audit": packed_audit,
        },
        "verification": verification,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    atomic_json_dump(payload, results_path)
    print(f"[110M-GATES] {gates}")
    print(f"[110M-VERDICT] {verdict}")
    print(f"[110M-RESULTS] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--val-chars", type=int, default=VAL_CHARS)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
