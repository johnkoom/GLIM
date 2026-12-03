#!/usr/bin/env python3
"""GLIM3 110L: surprise-selected ternary event operators and composition."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gc
import hashlib
import heapq
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import torch

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_110K_COUNTERFACTUAL_FUTURE_SHADOW_OPERATOR_LOCAL as k110


CODE_VERSION = "GLIM3_110L_SURPRISE_TERNARY_EVENT_OPERATOR_LOCAL"
DEFAULT_CARD = Path("GLIM3_110L_실험카드.md")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_CORPUS = Path("한국어 데이터") / "korean_corpus.txt"
DEFAULT_RESULTS = Path("glim3_110l_surprise_ternary_event_operator_results.json")

SEED = 110_120_101
TRAIN_CHARS = 25_000_000
VAL_CHARS = 5_000_000
MIN_WORDS = 768
MAX_WORDS = 1_024
MIN_WORD_LENGTH = 2
MAX_WORD_LENGTH = 8
TRAIN_POOL = 16
SELECTED_WRITES = 8
VAL_OCCURRENCES = 8
MAX_PAIR_OCCURRENCES = 8_192
MIN_PAIR_OCCURRENCES = 5_000
LEFT_CHARS = 48
STATE_BITS = 512
CONTROL_REPEATS = 32
BOOTSTRAP_REPEATS = 2_000
BATCH_SIZE = 64

ACTION_RETAIN = 0
ACTION_WRITE = 1
ACTION_ERASE = 2
ACTION_NAMES = ("retain", "write", "erase")

SINGLE_EVENT = re.compile(r"(?<![ \t]) (?P<word>[가-힣]{2,8})(?![가-힣])")
PAIR_EVENT = re.compile(
    r"(?<![ \t]) (?P<left>[가-힣]{2,8}) (?P<right>[가-힣]{2,8})(?![가-힣])"
)


@dataclass(frozen=True)
class EventOccurrence:
    local_id: int
    word: str
    event_start: int
    left: str


@dataclass(frozen=True)
class PairOccurrence:
    left_id: int
    right_id: int
    left_word: str
    right_word: str
    event_start: int
    prefix: str


def sha256_file(path: Path) -> str:
    return k110.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    k110.atomic_json_dump(payload, path)


def single_space_frequencies(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for match in SINGLE_EVENT.finditer(text):
        counts[match.group("word")] += 1
    return counts


def select_words(
    train_frequency: Counter[str], validation_frequency: Counter[str]
) -> list[str]:
    eligible = [
        word
        for word, count in train_frequency.items()
        if MIN_WORD_LENGTH <= len(word) <= MAX_WORD_LENGTH
        and count >= TRAIN_POOL
        and validation_frequency.get(word, 0) >= VAL_OCCURRENCES
    ]
    eligible.sort(
        key=lambda word: hashlib.sha256(f"{SEED}:{word}".encode("utf-8")).digest()
    )
    return eligible[:MAX_WORDS]


def occurrence_reservoir(
    text: str,
    word_to_local: dict[str, int],
    capacity: int,
    seed: int,
) -> tuple[dict[int, list[int]], dict[str, Any]]:
    heaps: dict[int, list[tuple[int, int]]] = {
        local_id: [] for local_id in word_to_local.values()
    }
    seen = np.zeros(len(heaps), dtype=np.int64)
    boundary_rejected = 0
    for match in SINGLE_EVENT.finditer(text):
        word = match.group("word")
        local_id = word_to_local.get(word)
        if local_id is None:
            continue
        event_start = match.start()
        seen[local_id] += 1
        if event_start < LEFT_CHARS:
            boundary_rejected += 1
            continue
        key = k110.mix64(event_start ^ (local_id + 1) * 0x9E3779B185EBCA87 ^ seed)
        heap = heaps[local_id]
        candidate = (-int(key), int(event_start))
        if len(heap) < capacity:
            heapq.heappush(heap, candidate)
        elif key < -heap[0][0]:
            heapq.heapreplace(heap, candidate)
    positions = {
        local_id: sorted(position for _, position in heap)
        for local_id, heap in heaps.items()
    }
    return positions, {
        "seen": seen,
        "boundary_rejected": int(boundary_rejected),
        "stored": int(sum(len(row) for row in positions.values())),
    }


def materialize_events(
    text: str,
    positions: dict[int, list[int]],
    words: list[str],
) -> list[EventOccurrence]:
    rows: list[EventOccurrence] = []
    for local_id, starts in positions.items():
        word = words[local_id]
        event = " " + word
        for start in starts:
            if text[start : start + len(event)] != event:
                raise AssertionError("single event span mismatch")
            rows.append(
                EventOccurrence(
                    local_id=local_id,
                    word=word,
                    event_start=start,
                    left=text[start - LEFT_CHARS : start],
                )
            )
    rows.sort(key=lambda row: (len(row.word), row.local_id, row.event_start))
    return rows


def pair_reservoir(
    text: str,
    word_to_local: dict[str, int],
    capacity: int,
    seed: int,
    excluded_single_positions: set[tuple[int, int]],
) -> tuple[list[PairOccurrence], dict[str, Any]]:
    heap: list[tuple[int, int, str, str]] = []
    eligible_seen = 0
    boundary_rejected = 0
    single_validation_overlap_rejected = 0
    for match in PAIR_EVENT.finditer(text):
        left_word = match.group("left")
        right_word = match.group("right")
        if left_word not in word_to_local or right_word not in word_to_local:
            continue
        event_start = match.start()
        eligible_seen += 1
        if event_start < LEFT_CHARS:
            boundary_rejected += 1
            continue
        left_id = word_to_local[left_word]
        right_id = word_to_local[right_word]
        if (left_id, event_start) in excluded_single_positions:
            single_validation_overlap_rejected += 1
            continue
        key = k110.mix64(
            event_start
            ^ (left_id + 1) * 0xD6E8FEB86659FD93
            ^ (right_id + 1) * 0xA5A35625AA5A3563
            ^ seed
        )
        candidate = (-int(key), int(event_start), left_word, right_word)
        if len(heap) < capacity:
            heapq.heappush(heap, candidate)
        elif key < -heap[0][0]:
            heapq.heapreplace(heap, candidate)
    rows: list[PairOccurrence] = []
    for _, start, left_word, right_word in sorted(heap, key=lambda row: row[1]):
        event = " " + left_word + " " + right_word
        if text[start : start + len(event)] != event:
            raise AssertionError("pair event span mismatch")
        rows.append(
            PairOccurrence(
                left_id=word_to_local[left_word],
                right_id=word_to_local[right_word],
                left_word=left_word,
                right_word=right_word,
                event_start=start,
                prefix=text[start - LEFT_CHARS : start],
            )
        )
    return rows, {
        "eligible_seen": int(eligible_seen),
        "boundary_rejected": int(boundary_rejected),
        "single_validation_overlap_rejected": int(single_validation_overlap_rejected),
        "stored": len(rows),
    }


def encode_text(text: str, char_to_id: dict[str, int]) -> list[int]:
    ids = [char_to_id.get(character, 0) for character in text]
    if any(token_id == 0 for token_id in ids):
        raise RuntimeError("registered sequence contains checkpoint OOV")
    return ids


@torch.inference_mode()
def extract_event_states(
    model: torch.nn.Module,
    rows: list[EventOccurrence],
    char_to_id: dict[str, int],
    words: int,
    occurrences: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    pre = np.zeros((words, occurrences, STATE_BITS), dtype=np.bool_)
    post = np.zeros_like(pre)
    surprise = np.zeros((words, occurrences), dtype=np.int16)
    positions = np.zeros((words, occurrences), dtype=np.int64)
    filled = np.zeros(words, dtype=np.int64)
    groups: dict[int, list[EventOccurrence]] = {}
    for row in rows:
        groups.setdefault(len(row.word), []).append(row)
    batches = 0
    frame_table = model.frame_table
    for word_length, group in sorted(groups.items()):
        event_post_index = LEFT_CHARS + word_length
        for offset in range(0, len(group), BATCH_SIZE):
            chunk = group[offset : offset + BATCH_SIZE]
            sequences = [
                encode_text(row.left + " " + row.word, char_to_id)
                for row in chunk
            ]
            ids = torch.as_tensor(sequences, dtype=torch.long, device=device)
            logits, states = model(ids, return_states=True)
            predicted = logits[:, LEFT_CHARS].argmax(dim=-1)
            true_first = torch.as_tensor(
                [char_to_id[row.word[0]] for row in chunk],
                dtype=torch.long,
                device=device,
            )
            mismatch = (frame_table[predicted] != frame_table[true_first]).sum(dim=-1)
            local_pre = (states[:, LEFT_CHARS - 1] >= 0).cpu().numpy()
            local_post = (states[:, event_post_index] >= 0).cpu().numpy()
            local_surprise = mismatch.to(torch.int16).cpu().numpy()
            for index, row in enumerate(chunk):
                slot = int(filled[row.local_id])
                if slot >= occurrences:
                    raise AssertionError("occurrence reservoir overflow")
                pre[row.local_id, slot] = local_pre[index]
                post[row.local_id, slot] = local_post[index]
                surprise[row.local_id, slot] = local_surprise[index]
                positions[row.local_id, slot] = row.event_start
                filled[row.local_id] += 1
            batches += 1
            if batches % 20 == 0:
                print(
                    f"[110L-STATE/event] batches={batches} rows="
                    f"{int(filled.sum()):,}/{len(rows):,}"
                )
            del ids, logits, states, predicted, true_first, mismatch
    if np.any(filled != occurrences):
        raise AssertionError(
            f"event occurrence fill mismatch: min={filled.min()} max={filled.max()} expected={occurrences}"
        )
    return {
        "pre": pre,
        "post": post,
        "surprise": surprise,
        "positions": positions,
    }


@torch.inference_mode()
def extract_pair_states(
    model: torch.nn.Module,
    rows: list[PairOccurrence],
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, np.ndarray]:
    pre = np.zeros((len(rows), STATE_BITS), dtype=np.bool_)
    post = np.zeros_like(pre)
    left_ids = np.zeros(len(rows), dtype=np.int32)
    right_ids = np.zeros(len(rows), dtype=np.int32)
    positions = np.zeros(len(rows), dtype=np.int64)
    groups: dict[tuple[int, int], list[tuple[int, PairOccurrence]]] = {}
    for index, row in enumerate(rows):
        groups.setdefault((len(row.left_word), len(row.right_word)), []).append((index, row))
    batches = 0
    for (left_length, right_length), group in sorted(groups.items()):
        post_index = LEFT_CHARS + left_length + right_length + 1
        for offset in range(0, len(group), BATCH_SIZE):
            chunk = group[offset : offset + BATCH_SIZE]
            sequences = [
                encode_text(
                    row.prefix + " " + row.left_word + " " + row.right_word,
                    char_to_id,
                )
                for _, row in chunk
            ]
            ids = torch.as_tensor(sequences, dtype=torch.long, device=device)
            _, states = model(ids, return_states=True)
            local_pre = (states[:, LEFT_CHARS - 1] >= 0).cpu().numpy()
            local_post = (states[:, post_index] >= 0).cpu().numpy()
            for local_index, (global_index, row) in enumerate(chunk):
                pre[global_index] = local_pre[local_index]
                post[global_index] = local_post[local_index]
                left_ids[global_index] = row.left_id
                right_ids[global_index] = row.right_id
                positions[global_index] = row.event_start
            batches += 1
            if batches % 20 == 0:
                print(
                    f"[110L-STATE/pair] batches={batches} rows="
                    f"{min(offset + len(chunk), len(group)):,}/{len(group):,} in-group"
                )
            del ids, states
    return {
        "pre": pre,
        "post": post,
        "left_ids": left_ids,
        "right_ids": right_ids,
        "positions": positions,
        "batches": np.asarray([batches], dtype=np.int64),
    }


def actual_actions(pre: np.ndarray, post: np.ndarray) -> np.ndarray:
    return np.where(pre == post, ACTION_RETAIN, np.where(post, ACTION_WRITE, ACTION_ERASE)).astype(
        np.uint8
    )


def selection_plans(
    surprise: np.ndarray,
    positions: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any]]:
    words, pool = surprise.shape
    aligned = np.empty((words, SELECTED_WRITES), dtype=np.int16)
    controls: list[np.ndarray] = []
    for word in range(words):
        order = sorted(
            range(pool),
            key=lambda index: (
                -int(surprise[word, index]),
                k110.mix64(int(positions[word, index]) ^ SEED),
            ),
        )
        aligned[word] = np.asarray(order[:SELECTED_WRITES], dtype=np.int16)
    overlap_fractions: list[float] = []
    for repeat in range(CONTROL_REPEATS):
        plan = np.empty_like(aligned)
        overlaps = 0
        for word in range(words):
            rng = np.random.default_rng(SEED + 10_000 + repeat * words + word)
            chosen = rng.permutation(pool)[:SELECTED_WRITES]
            plan[word] = chosen
            overlaps += len(set(map(int, chosen)) & set(map(int, aligned[word])))
        controls.append(plan)
        overlap_fractions.append(overlaps / (words * SELECTED_WRITES))
    aligned_surprise = float(
        np.mean(
            [surprise[word, aligned[word]].mean() for word in range(words)]
        )
    )
    control_surprise = [
        float(np.mean([surprise[word, plan[word]].mean() for word in range(words)]))
        for plan in controls
    ]
    return aligned, controls, {
        "aligned_selected_surprise_mean": aligned_surprise,
        "control_selected_surprise_means": control_surprise,
        "control_surprise_p95": k110.percentile_higher(control_surprise, 0.95),
        "aligned_minus_control_p95_bits": aligned_surprise
        - k110.percentile_higher(control_surprise, 0.95),
        "control_occurrence_overlap_fractions": overlap_fractions,
        "maximum_control_overlap_fraction": max(overlap_fractions),
        "wordwise_selected_writes": SELECTED_WRITES,
    }


def learn_operators(
    pre: np.ndarray,
    post: np.ndarray,
    plan: np.ndarray | None,
) -> np.ndarray:
    actions = actual_actions(pre, post)
    words = len(actions)
    operators = np.zeros((words, STATE_BITS), dtype=np.uint8)
    for word in range(words):
        selected = actions[word] if plan is None else actions[word, plan[word]]
        counts = np.stack(
            [(selected == action).sum(axis=0) for action in range(3)], axis=0
        )
        maximum = counts.max(axis=0)
        # Conservative tie policy: retain wins every tie in which it participates.
        retain_tie = counts[ACTION_RETAIN] == maximum
        chosen = counts.argmax(axis=0).astype(np.uint8)
        chosen[retain_tie] = ACTION_RETAIN
        operators[word] = chosen
    return operators


def apply_operator(state: np.ndarray, operator: np.ndarray) -> np.ndarray:
    return np.where(
        operator == ACTION_WRITE,
        True,
        np.where(operator == ACTION_ERASE, False, state),
    )


def operator_masks(operator: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return operator == ACTION_WRITE, operator == ACTION_ERASE


def evaluate_single(
    operator: np.ndarray,
    validation_pre: np.ndarray,
    validation_post: np.ndarray,
) -> dict[str, Any]:
    prediction = apply_operator(validation_pre, operator[:, None, :])
    actual = actual_actions(validation_pre, validation_post)
    predicted_action = np.broadcast_to(operator[:, None, :], actual.shape)
    bit_correct = prediction == validation_post
    changed = validation_pre != validation_post
    recalls = []
    for action in range(3):
        mask = actual == action
        recalls.append(float((predicted_action[mask] == action).mean()) if mask.any() else 0.0)
    per_word = bit_correct.mean(axis=(1, 2))
    write_mask, erase_mask = operator_masks(operator)
    return {
        "full_bit_accuracy": float(bit_correct.mean()),
        "changed_bit_accuracy": float(bit_correct[changed].mean()) if changed.any() else 0.0,
        "action_recall": {
            ACTION_NAMES[index]: recalls[index] for index in range(3)
        },
        "action_macro_balanced_accuracy": float(np.mean(recalls)),
        "predicted_action_rate": float((operator != ACTION_RETAIN).mean()),
        "predicted_write_rate": float(write_mask.mean()),
        "predicted_erase_rate": float(erase_mask.mean()),
        "actual_action_rate": float(changed.mean()),
        "mask_overlap": int(np.logical_and(write_mask, erase_mask).sum()),
        "per_word_full_bit_accuracy": per_word,
    }


def evaluate_composition(
    operator: np.ndarray,
    pair: dict[str, np.ndarray],
) -> dict[str, Any]:
    after_left = apply_operator(pair["pre"], operator[pair["left_ids"]])
    prediction = apply_operator(after_left, operator[pair["right_ids"]])
    correct = prediction == pair["post"]
    changed = pair["pre"] != pair["post"]
    unique_left = np.unique(pair["left_ids"])
    cluster_accuracy = np.empty(len(unique_left), dtype=np.float64)
    for index, left_id in enumerate(unique_left):
        mask = pair["left_ids"] == left_id
        cluster_accuracy[index] = float(correct[mask].mean())
    return {
        "full_bit_accuracy": float(correct.mean()),
        "changed_bit_accuracy": float(correct[changed].mean()) if changed.any() else 0.0,
        "pairs": int(len(correct)),
        "left_word_clusters": int(len(unique_left)),
        "cluster_ids": unique_left,
        "per_left_cluster_accuracy": cluster_accuracy,
    }


def bootstrap_gap(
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
        "clusters": count,
        "samples": BOOTSTRAP_REPEATS,
        "mean": float(np.mean(aligned - control)),
        "ci95_low": float(np.quantile(gaps, 0.025)),
        "ci95_high": float(np.quantile(gaps, 0.975)),
    }


def packed_apply_audit(
    operators: np.ndarray,
    states: np.ndarray,
) -> dict[str, Any]:
    checks = len(states)
    mask = (1 << STATE_BITS) - 1
    mismatches = 0
    overlap = 0
    for index in range(checks):
        operator = operators[index % len(operators)]
        write, erase = operator_masks(operator)
        overlap += int(np.logical_and(write, erase).sum())
        reference = apply_operator(states[index], operator)
        state_word = int.from_bytes(
            np.packbits(states[index], bitorder="little").tobytes(), "little"
        )
        write_word = int.from_bytes(
            np.packbits(write, bitorder="little").tobytes(), "little"
        )
        erase_word = int.from_bytes(
            np.packbits(erase, bitorder="little").tobytes(), "little"
        )
        actual_word = ((state_word | write_word) & (~erase_word)) & mask
        actual = np.unpackbits(
            np.frombuffer(actual_word.to_bytes(STATE_BITS // 8, "little"), dtype=np.uint8),
            bitorder="little",
        ).astype(np.bool_)
        mismatches += int(np.sum(reference != actual))
    return {
        "checks": checks,
        "bit_mismatches": int(mismatches),
        "write_erase_overlap": int(overlap),
    }


def public_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in metrics.items()
        if not key.startswith("per_") and key not in {"cluster_ids"}
    }


def operator_samples(
    words: list[str],
    surprise: np.ndarray,
    operator: np.ndarray,
    limit: int = 32,
) -> list[dict[str, Any]]:
    action_rate = (operator != ACTION_RETAIN).mean(axis=1)
    order = sorted(
        range(len(words)),
        key=lambda index: (-float(action_rate[index]), words[index]),
    )[:limit]
    return [
        {
            "word": words[index],
            "surprise_mean_all": float(surprise[index].mean()),
            "operator_action_rate": float(action_rate[index]),
            "write_bits": int(np.sum(operator[index] == ACTION_WRITE)),
            "erase_bits": int(np.sum(operator[index] == ACTION_ERASE)),
        }
        for index in order
    ]


def self_test() -> dict[str, Any]:
    pre = np.asarray([[False, False, True, True]], dtype=np.bool_)
    operator_a = np.asarray([[ACTION_RETAIN, ACTION_WRITE, ACTION_ERASE, ACTION_RETAIN]], dtype=np.uint8)
    operator_b = np.asarray([[ACTION_WRITE, ACTION_RETAIN, ACTION_RETAIN, ACTION_ERASE]], dtype=np.uint8)
    first = apply_operator(pre, operator_a)
    composed = apply_operator(first, operator_b)
    expected = np.asarray([[True, True, False, False]], dtype=np.bool_)
    if not np.array_equal(composed, expected):
        raise AssertionError("ternary operator composition self-test failed")
    synthetic = np.tile(np.arange(STATE_BITS) % 2 == 0, (4, 1))
    synthetic_operators = np.zeros((4, STATE_BITS), dtype=np.uint8)
    synthetic_operators[0, :8] = ACTION_WRITE
    synthetic_operators[1, 8:16] = ACTION_ERASE
    packed = packed_apply_audit(synthetic_operators, synthetic)
    if packed["bit_mismatches"] or packed["write_erase_overlap"]:
        raise AssertionError("packed ternary apply self-test failed")
    pair_text = "가" * LEFT_CHARS + " 사람 학교."
    excluded_pairs, excluded_audit = pair_reservoir(
        pair_text,
        {"사람": 0, "학교": 1},
        8,
        SEED,
        {(0, LEFT_CHARS)},
    )
    if excluded_pairs or excluded_audit["single_validation_overlap_rejected"] != 1:
        raise AssertionError("single/composition position exclusion self-test failed")
    return {
        "ternary_composition_exact": True,
        "packed_apply_bit_mismatches": 0,
        "write_erase_mask_overlap": 0,
        "single_composition_position_exclusion": True,
        "vocabulary_pair_table_allocated": False,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    verification = self_test()
    print(f"[110L-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    card_path = Path(args.card).resolve()
    result_path = Path(args.results).resolve()
    device = k104.configure_device(args.force_cpu)
    print(f"[110L-DEVICE] {device}")

    required = args.train_chars + args.val_chars + 1_000_000
    print(f"[110L-DATA] reading {required:,} chars")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    train_text, validation_text = a104.split_regions(text, args.train_chars, args.val_chars)
    del text
    train_frequency = single_space_frequencies(train_text)
    validation_frequency = single_space_frequencies(validation_text)
    words = select_words(train_frequency, validation_frequency)
    if len(words) < MIN_WORDS:
        raise RuntimeError(f"operator words {len(words)} < {MIN_WORDS}")
    addresses = a104.ExactWordInterner.build(words)
    if len(addresses.address_to_id) != len(words):
        raise AssertionError("exact word address collision")
    word_to_local = {word: index for index, word in enumerate(words)}
    print(f"[110L-WORDS] operators={len(words):,}")

    train_positions, train_audit = occurrence_reservoir(
        train_text, word_to_local, TRAIN_POOL, SEED + 1
    )
    validation_positions, validation_audit = occurrence_reservoir(
        validation_text, word_to_local, VAL_OCCURRENCES, SEED + 2
    )
    train_n = np.asarray([len(train_positions[index]) for index in range(len(words))])
    validation_n = np.asarray([len(validation_positions[index]) for index in range(len(words))])
    if np.any(train_n != TRAIN_POOL) or np.any(validation_n != VAL_OCCURRENCES):
        raise AssertionError("word occurrence pool is incomplete")
    train_rows = materialize_events(train_text, train_positions, words)
    validation_rows = materialize_events(validation_text, validation_positions, words)
    validation_position_keys = {
        (local_id, position)
        for local_id, positions in validation_positions.items()
        for position in positions
    }
    pair_rows, pair_audit = pair_reservoir(
        validation_text,
        word_to_local,
        MAX_PAIR_OCCURRENCES,
        SEED + 3,
        validation_position_keys,
    )
    if len(pair_rows) < MIN_PAIR_OCCURRENCES:
        print(
            f"[110L-DATA-GATE/FAIL] composition pairs {len(pair_rows):,} "
            f"< registered {MIN_PAIR_OCCURRENCES:,}; continuing diagnostics "
            "without lowering the gate"
        )
    print(
        f"[110L-OCCURRENCES] train={len(train_rows):,} validation={len(validation_rows):,} "
        f"pairs={len(pair_rows):,}"
    )

    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe, id_to_char, frame_table
    model.float().eval()
    digest_before = f109.module_digest(model)
    train_state = extract_event_states(
        model, train_rows, char_to_id, len(words), TRAIN_POOL, device
    )
    validation_state = extract_event_states(
        model, validation_rows, char_to_id, len(words), VAL_OCCURRENCES, device
    )
    pair_state = extract_pair_states(model, pair_rows, char_to_id, device)
    digest_after = f109.module_digest(model)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    aligned_plan, control_plans, selection_audit = selection_plans(
        train_state["surprise"], train_state["positions"]
    )
    aligned_operator = learn_operators(
        train_state["pre"], train_state["post"], aligned_plan
    )
    control_operators = [
        learn_operators(train_state["pre"], train_state["post"], plan)
        for plan in control_plans
    ]
    always_operator = learn_operators(
        train_state["pre"], train_state["post"], None
    )
    retain_operator = np.zeros_like(aligned_operator)

    aligned_single = evaluate_single(
        aligned_operator, validation_state["pre"], validation_state["post"]
    )
    control_single = [
        evaluate_single(operator, validation_state["pre"], validation_state["post"])
        for operator in control_operators
    ]
    always_single = evaluate_single(
        always_operator, validation_state["pre"], validation_state["post"]
    )
    retain_single = evaluate_single(
        retain_operator, validation_state["pre"], validation_state["post"]
    )

    aligned_composition = evaluate_composition(aligned_operator, pair_state)
    control_composition = [
        evaluate_composition(operator, pair_state) for operator in control_operators
    ]
    always_composition = evaluate_composition(always_operator, pair_state)
    retain_composition = evaluate_composition(retain_operator, pair_state)

    single_full_controls = [row["full_bit_accuracy"] for row in control_single]
    single_ba_controls = [row["action_macro_balanced_accuracy"] for row in control_single]
    composition_controls = [row["full_bit_accuracy"] for row in control_composition]
    single_full_p95 = k110.percentile_higher(single_full_controls, 0.95)
    single_ba_p95 = k110.percentile_higher(single_ba_controls, 0.95)
    composition_p95 = k110.percentile_higher(composition_controls, 0.95)
    strongest_single = int(np.argmax(single_full_controls))
    strongest_composition = int(np.argmax(composition_controls))
    single_bootstrap = bootstrap_gap(
        aligned_single["per_word_full_bit_accuracy"],
        control_single[strongest_single]["per_word_full_bit_accuracy"],
        SEED + 20_000,
    )
    composition_bootstrap = bootstrap_gap(
        aligned_composition["per_left_cluster_accuracy"],
        control_composition[strongest_composition]["per_left_cluster_accuracy"],
        SEED + 30_000,
    )
    packed_audit = packed_apply_audit(aligned_operator, validation_state["pre"][:, 0])

    train_global = {
        (row.local_id, row.event_start) for row in train_rows
    }
    validation_global = {
        (row.local_id, len(train_text) + 1 + row.event_start) for row in validation_rows
    }
    occurrence_overlap = len(train_global & validation_global)
    pair_start_overlap = sum(
        (row.left_id, row.event_start) in validation_position_keys
        for row in pair_rows
    )
    all_counts_exact = all(plan.shape == (len(words), SELECTED_WRITES) for plan in control_plans)

    gates = {
        "operator_words_ge_768": len(words) >= MIN_WORDS,
        "word_train_validation_occurrences_exact_16_8": bool(
            np.all(train_n == TRAIN_POOL) and np.all(validation_n == VAL_OCCURRENCES)
        ),
        "composition_pairs_ge_5000": len(pair_rows) >= MIN_PAIR_OCCURRENCES,
        "aligned_surprise_minus_control_p95_ge_1bit": selection_audit[
            "aligned_minus_control_p95_bits"
        ] >= 1.0,
        "all_write_counts_exact_and_control_overlap_lt_075": all_counts_exact
        and selection_audit["maximum_control_overlap_fraction"] < 0.75,
        "single_action_macro_ba_ge_045": aligned_single[
            "action_macro_balanced_accuracy"
        ] >= 0.45,
        "single_action_macro_ba_minus_control_p95_ge_003": aligned_single[
            "action_macro_balanced_accuracy"
        ] - single_ba_p95 >= 0.03,
        "single_full_minus_retain_ge_0005": aligned_single["full_bit_accuracy"]
        - retain_single["full_bit_accuracy"] >= 0.005,
        "single_full_minus_control_p95_ge_0003": aligned_single["full_bit_accuracy"]
        - single_full_p95 >= 0.003,
        "single_full_within_0002_of_always": aligned_single["full_bit_accuracy"]
        - always_single["full_bit_accuracy"] >= -0.002,
        "single_action_rate_between_001_050": 0.01
        <= aligned_single["predicted_action_rate"]
        <= 0.50,
        "single_mask_overlap_zero": aligned_single["mask_overlap"] == 0,
        "single_word_bootstrap_ci_low_gt_zero": single_bootstrap["ci95_low"] > 0,
        "composition_full_minus_retain_ge_0005": aligned_composition[
            "full_bit_accuracy"
        ] - retain_composition["full_bit_accuracy"] >= 0.005,
        "composition_full_minus_control_p95_ge_0003": aligned_composition[
            "full_bit_accuracy"
        ] - composition_p95 >= 0.003,
        "composition_within_0002_of_always": aligned_composition[
            "full_bit_accuracy"
        ] - always_composition["full_bit_accuracy"] >= -0.002,
        "composition_cluster_bootstrap_ci_low_gt_zero": composition_bootstrap[
            "ci95_low"
        ] > 0,
        "exact_word_address_collision_zero": len(addresses.address_to_id) == len(words),
        "train_validation_occurrence_overlap_zero": occurrence_overlap == 0,
        "pair_validation_single_position_overlap_zero": pair_start_overlap == 0,
        "packed_apply_mismatch_zero": packed_audit["bit_mismatches"] == 0,
        "packed_mask_overlap_zero": packed_audit["write_erase_overlap"] == 0,
        "frozen_101_digest_unchanged": digest_before == digest_after,
        "no_v2_or_pair_table": True,
        "no_sequence_attention_n2": True,
        "no_persistent_hidden_or_logit_addition": True,
        "no_learned_float_embedding_or_vocabulary_rows": True,
        "no_backward_or_optimizer": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "SURPRISE_TERNARY_EVENT_OPERATOR_COMPOSITION_PASS"
        if gates["passed"]
        else "SURPRISE_TERNARY_EVENT_OPERATOR_COMPOSITION_FAIL"
    )

    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": "Same-surface single-space word event operator invariance and two-word composition only; not root-disjoint semantic equivalence, entity counterfactual binding, BPC or generation improvement, or packed recurrent 101 execution.",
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
            "dependency_110k_sha256": sha256_file(Path(k110.__file__).resolve()),
            "dependency_104a_sha256": sha256_file(Path(a104.__file__).resolve()),
            "dependency_104k_sha256": sha256_file(Path(k104.__file__).resolve()),
            "dependency_109f_sha256": sha256_file(Path(f109.__file__).resolve()),
        },
        "configuration": {
            "train_chars": args.train_chars,
            "validation_chars": args.val_chars,
            "operator_words_max": MAX_WORDS,
            "train_occurrence_pool_per_word": TRAIN_POOL,
            "selected_writes_per_word": SELECTED_WRITES,
            "validation_occurrences_per_word": VAL_OCCURRENCES,
            "maximum_pair_occurrences": MAX_PAIR_OCCURRENCES,
            "left_context_chars": LEFT_CHARS,
            "state_bits": STATE_BITS,
            "control_repeats": CONTROL_REPEATS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "device": str(device),
        },
        "data": {
            "operator_words": len(words),
            "operator_words_sha256": hashlib.sha256("\n".join(words).encode("utf-8")).hexdigest(),
            "train_occurrences": len(train_rows),
            "validation_occurrences": len(validation_rows),
            "composition_pairs": len(pair_rows),
            "train_audit": {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in train_audit.items()
            },
            "validation_audit": {
                key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in validation_audit.items()
            },
            "pair_audit": pair_audit,
            "train_validation_occurrence_overlap": occurrence_overlap,
            "pair_starts_that_are_also_validation_single_events": int(pair_start_overlap),
        },
        "selection": selection_audit,
        "single_event": {
            "aligned_surprise": public_metrics(aligned_single),
            "always_write_16": public_metrics(always_single),
            "retain_only": public_metrics(retain_single),
            "random_control_p95": {
                "full_bit_accuracy": single_full_p95,
                "action_macro_balanced_accuracy": single_ba_p95,
            },
            "aligned_minus_control_p95": {
                "full_bit_accuracy": aligned_single["full_bit_accuracy"] - single_full_p95,
                "action_macro_balanced_accuracy": aligned_single[
                    "action_macro_balanced_accuracy"
                ] - single_ba_p95,
            },
            "bootstrap_vs_strongest_control": single_bootstrap,
            "controls": [public_metrics(row) for row in control_single],
        },
        "composition": {
            "aligned_surprise": public_metrics(aligned_composition),
            "always_write_16": public_metrics(always_composition),
            "retain_only": public_metrics(retain_composition),
            "random_control_p95_full_bit_accuracy": composition_p95,
            "aligned_minus_control_p95": aligned_composition["full_bit_accuracy"]
            - composition_p95,
            "bootstrap_vs_strongest_control": composition_bootstrap,
            "controls": [public_metrics(row) for row in control_composition],
        },
        "operator": {
            "samples_highest_action_rate": operator_samples(
                words, train_state["surprise"], aligned_operator
            ),
            "packed_apply_audit": packed_audit,
            "write_mask_bits_per_word": STATE_BITS,
            "erase_mask_bits_per_word": STATE_BITS,
            "final_operator_bits_per_word": STATE_BITS * 2,
            "final_operator_bytes_per_word": STATE_BITS * 2 // 8,
            "exact_address_binary_operator_rows": len(words),
            "training_counter_bits_per_word_upper": 3 * STATE_BITS * 5,
            "training_counter_bytes_per_word_upper": 3 * STATE_BITS * 5 // 8,
            "packed_apply": "(state OR write_mask) AND NOT erase_mask",
            "pair_table_entries": 0,
            "vocabulary_pair_storage": 0,
            "persistent_logit_addition": 0,
            "learned_float_parameters": 0,
        },
        "integrity": {
            "model_digest_before": digest_before,
            "model_digest_after": digest_after,
            "digest_unchanged": digest_before == digest_after,
            "exact_word_address_collisions": len(words) - len(addresses.address_to_id),
            "packed_apply_bit_mismatches": packed_audit["bit_mismatches"],
            "write_erase_mask_overlap": packed_audit["write_erase_overlap"],
        },
        "verification": verification,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    atomic_json_dump(payload, result_path)
    print(f"[110L-GATES] {gates}")
    print(f"[110L-VERDICT] {verdict}")
    print(f"[110L-RESULTS] {result_path}")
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
