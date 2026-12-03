#!/usr/bin/env python3
"""GLIM3 110H: masked cross-occurrence binary semantic invariance."""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL as d109
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_110G_NATURAL_CONTEXT_BRIDGE_DENSITY_LOCAL as g110


CODE_VERSION = "GLIM3_110H_MASKED_CROSS_OCCURRENCE_BINARY_INVARIANCE_LOCAL"
DEFAULT_CARD = Path("GLIM3_110H_실험카드.md")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_CORPUS = g110.DEFAULT_CORPUS
DEFAULT_RESULTS = Path("glim3_110h_masked_cross_occurrence_binary_invariance_results.json")
DEFAULT_SIDECAR = Path("glim3_110h_binary_context_encoder.pt")
SEED = 110_800_101
SEEDS = (SEED, SEED + 1, SEED + 2)
SEGMENT_CHARS = 60_000_000
MAX_SEGMENTS = 8
MAX_CONTEXTS_PER_SEGMENT = 4
CONTEXT_SIDE = 48
MIN_CONTEXT_HANGUL = 12
WIDTH = 128
KEY_BITS = WIDTH * 2
EPOCHS = 12
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
TEMPERATURE = 0.10
EVAL_PAIRS_PER_TERM = 2
BOOTSTRAP_REPEATS = 2_000


@dataclass(frozen=True)
class ContextRecord:
    term_index: int
    segment: int
    left: str
    right: str
    lane: str
    suffix: str
    digest: str


def sha256_file(path: Path) -> str:
    return f109.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    f109.atomic_json_dump(payload, path)


def normalize_side(text: str, char_to_id: dict[str, int]) -> tuple[str, int]:
    kept = []
    removed = 0
    for character in text:
        if character in char_to_id:
            kept.append(character)
        else:
            removed += 1
    return "".join(kept), removed


def extract_contexts(
    corpus_path: Path,
    rows: list[tuple[str, str]],
    char_to_id: dict[str, int],
) -> tuple[list[ContextRecord], list[list[int]], dict[str, Any]]:
    terms = [term for term, _ in rows]
    term_to_index = {term: index for index, term in enumerate(terms)}
    trie = g110.build_trie(terms)
    by_term_segment: list[dict[int, list[int]]] = [defaultdict(list) for _ in rows]
    seen: list[set[bytes]] = [set() for _ in rows]
    records: list[ContextRecord] = []
    raw_occurrences = np.zeros(len(rows), dtype=np.int64)
    exact_occurrences = np.zeros(len(rows), dtype=np.int64)
    accepted_occurrences = np.zeros(len(rows), dtype=np.int64)
    self_leak_rejected = 0
    short_rejected = 0
    unsupported_removed = 0
    definition_lines = 0
    lines = 0
    characters = 0
    offset = 0
    with corpus_path.open("r", encoding="utf-8") as source:
        for line in source:
            lines += 1
            characters += len(line)
            if d109.STRICT_DEFINITION.search(line) is not None:
                definition_lines += 1
                offset += len(line)
                continue
            for match in g110.HANGUL_TOKEN.finditer(line):
                parsed = g110.match_token(match.group(0), trie)
                if parsed is None:
                    continue
                term, lane = parsed
                term_index = term_to_index[term]
                raw_occurrences[term_index] += 1
                if lane == "exact":
                    exact_occurrences[term_index] += 1
                segment = min(MAX_SEGMENTS - 1, (offset + match.start()) // SEGMENT_CHARS)
                segment_rows = by_term_segment[term_index][segment]
                if len(segment_rows) >= MAX_CONTEXTS_PER_SEGMENT:
                    continue
                left_raw = line[max(0, match.start() - CONTEXT_SIDE) : match.start()]
                right_raw = line[match.end() : min(len(line), match.end() + CONTEXT_SIDE)]
                left, removed_left = normalize_side(left_raw, char_to_id)
                right, removed_right = normalize_side(right_raw, char_to_id)
                unsupported_removed += removed_left + removed_right
                context = left + right
                if term in context:
                    self_leak_rejected += 1
                    continue
                if sum("가" <= character <= "힣" for character in context) < MIN_CONTEXT_HANGUL:
                    short_rejected += 1
                    continue
                digest_bytes = hashlib.sha256((left + "\0" + right).encode("utf-8")).digest()[:8]
                if digest_bytes in seen[term_index]:
                    continue
                seen[term_index].add(digest_bytes)
                token = match.group(0)
                record = ContextRecord(
                    term_index=term_index,
                    segment=int(segment),
                    left=left[-CONTEXT_SIDE:],
                    right=right[:CONTEXT_SIDE],
                    lane=lane,
                    suffix=token[len(term) :],
                    digest=digest_bytes.hex(),
                )
                record_index = len(records)
                records.append(record)
                segment_rows.append(record_index)
                accepted_occurrences[term_index] += 1
            offset += len(line)
    by_term = [
        sorted(
            [record for segment_rows in segments.values() for record in segment_rows],
            key=lambda record_index: (
                records[record_index].segment,
                records[record_index].digest,
            ),
        )
        for segments in by_term_segment
    ]
    segment_counts = np.asarray(
        [len({records[index].segment for index in indices}) for indices in by_term],
        dtype=np.int64,
    )
    stored_counts = np.asarray([len(indices) for indices in by_term], dtype=np.int64)
    exact_fraction = np.divide(
        exact_occurrences,
        raw_occurrences,
        out=np.zeros(len(rows), dtype=np.float64),
        where=raw_occurrences > 0,
    )
    return records, by_term, {
        "characters": characters,
        "lines": lines,
        "definition_lines_excluded": definition_lines,
        "raw_occurrences": raw_occurrences,
        "exact_occurrences": exact_occurrences,
        "accepted_occurrences": accepted_occurrences,
        "stored_contexts": stored_counts,
        "segment_counts": segment_counts,
        "exact_fraction": exact_fraction,
        "self_term_leak_rejected": self_leak_rejected,
        "short_context_rejected": short_rejected,
        "unsupported_characters_removed": unsupported_removed,
        "accepted_unknown_frames": 0,
    }


def deterministic_dev_split(train_terms: list[int], terms: list[str]):
    ordered = sorted(
        train_terms,
        key=lambda index: hashlib.sha256(
            f"{SEED}:{terms[index]}".encode("utf-8")
        ).digest(),
    )
    dev_count = max(1, int(round(0.20 * len(ordered))))
    dev = sorted(ordered[:dev_count])
    train = sorted(ordered[dev_count:])
    return train, dev


def build_derangement(
    indices: list[int],
    terms: list[str],
    raw_occurrences: np.ndarray,
    segment_counts: np.ndarray,
    exact_fraction: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    n = len(indices)
    if n < 2:
        raise ValueError("derangement needs at least two terms")
    frequency = np.log2(raw_occurrences[indices].astype(np.float64) + 1.0)
    lengths = np.asarray([len(terms[index]) for index in indices], dtype=np.float64)
    segments = segment_counts[indices].astype(np.float64)
    exact = exact_fraction[indices].astype(np.float64)
    cost = (
        4.0 * np.abs(frequency[:, None] - frequency[None, :])
        + 2.0 * np.abs(lengths[:, None] - lengths[None, :])
        + np.abs(segments[:, None] - segments[None, :])
        + 2.0 * np.abs(exact[:, None] - exact[None, :])
    )
    rng = np.random.default_rng(seed)
    cost += rng.random(cost.shape) * 1e-6
    np.fill_diagonal(cost, 1e12)
    left, right = linear_sum_assignment(cost)
    if not np.array_equal(left, np.arange(n)):
        raise AssertionError("Hungarian left rows are not canonical")
    if np.any(left == right):
        raise AssertionError("derangement contains a fixed point")
    mapping = right.astype(np.int64)
    if not np.array_equal(np.sort(mapping), np.arange(n)):
        raise AssertionError("derangement is not bijective")
    return mapping, {
        "terms": n,
        "fixed_points": int(np.sum(mapping == np.arange(n))),
        "bijection": bool(np.array_equal(np.sort(mapping), np.arange(n))),
        "mean_abs_log2_frequency_residual": float(np.mean(np.abs(frequency - frequency[mapping]))),
        "mean_abs_term_length_residual": float(np.mean(np.abs(lengths - lengths[mapping]))),
        "mean_abs_segment_count_residual": float(np.mean(np.abs(segments - segments[mapping]))),
        "mean_abs_exact_fraction_residual": float(np.mean(np.abs(exact - exact[mapping]))),
    }


def select_pair(record_indices: list[int], records: list[ContextRecord], epoch: int):
    by_segment: dict[int, list[int]] = defaultdict(list)
    for record_index in record_indices:
        by_segment[records[record_index].segment].append(record_index)
    segments = sorted(by_segment)
    if len(segments) < 2:
        raise ValueError("cross-segment pair requested from one segment")
    anchor_position = epoch % len(segments)
    positive_position = (anchor_position + 1 + (epoch // len(segments))) % len(segments)
    if positive_position == anchor_position:
        positive_position = (positive_position + 1) % len(segments)
    anchor_segment = segments[anchor_position]
    positive_segment = segments[positive_position]
    anchor_rows = by_segment[anchor_segment]
    positive_rows = by_segment[positive_segment]
    anchor = anchor_rows[(epoch // len(segments)) % len(anchor_rows)]
    positive = positive_rows[(epoch * 3 + 1) % len(positive_rows)]
    if records[anchor].segment == records[positive].segment:
        raise AssertionError("pair segments are not disjoint")
    return anchor, positive


class ContextStore:
    def __init__(self, records: list[ContextRecord], char_to_id: dict[str, int]):
        count = len(records)
        self.left = np.zeros((count, CONTEXT_SIDE), dtype=np.int64)
        self.right = np.zeros((count, CONTEXT_SIDE), dtype=np.int64)
        self.left_length = np.zeros(count, dtype=np.int64)
        self.right_length = np.zeros(count, dtype=np.int64)
        for row, record in enumerate(records):
            left = [char_to_id[character] for character in record.left][-CONTEXT_SIDE:]
            right = [char_to_id[character] for character in record.right][:CONTEXT_SIDE]
            # Both streams finish at the masked gap: left natural, right reversed.
            right = list(reversed(right))
            self.left[row, : len(left)] = left
            self.right[row, : len(right)] = right
            self.left_length[row] = len(left)
            self.right_length[row] = len(right)

    def gather(self, indices: list[int], device: torch.device, shuffled_seed: int | None = None):
        index = np.asarray(indices, dtype=np.int64)
        left = self.left[index].copy()
        right = self.right[index].copy()
        left_length = self.left_length[index].copy()
        right_length = self.right_length[index].copy()
        if shuffled_seed is not None:
            for row, record_index in enumerate(index):
                rng = np.random.default_rng(shuffled_seed + int(record_index) * 10_007)
                if left_length[row] > 1:
                    rng.shuffle(left[row, : left_length[row]])
                if right_length[row] > 1:
                    rng.shuffle(right[row, : right_length[row]])
        return (
            torch.as_tensor(left, device=device, dtype=torch.long),
            torch.as_tensor(left_length, device=device, dtype=torch.long),
            torch.as_tensor(right, device=device, dtype=torch.long),
            torch.as_tensor(right_length, device=device, dtype=torch.long),
        )


def ste_binary(value: torch.Tensor) -> torch.Tensor:
    soft = torch.tanh(value)
    hard = torch.where(value >= 0, torch.ones_like(value), -torch.ones_like(value))
    return soft + (hard - soft).detach()


class BinaryOrderedContextEncoder(nn.Module):
    def __init__(self, width: int = WIDTH):
        super().__init__()
        self.width = width
        self.weight = nn.Parameter(torch.empty(width, 58))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(58.0))

    def binary_weight(self):
        return ste_binary(self.weight)

    def encode_side(
        self,
        ids: torch.Tensor,
        lengths: torch.Tensor,
        frame_table: torch.Tensor,
    ) -> torch.Tensor:
        frames = frame_table[ids].float() * 2.0 - 1.0
        projected = F.linear(frames, self.binary_weight()) / math.sqrt(58.0)
        projected = ste_binary(projected)
        # Empty side has a deterministic all-ones binary identity; non-empty sides
        # replace it with the first projected frame before recurrent updates.
        h = torch.ones((ids.size(0), self.width), device=ids.device, dtype=projected.dtype)
        seen = torch.zeros(ids.size(0), device=ids.device, dtype=torch.bool)
        for position in range(ids.size(1)):
            active = position < lengths
            value = projected[:, position]
            mixed = (
                torch.roll(h, shifts=1, dims=-1)
                + torch.roll(h, shifts=-3, dims=-1)
                + value
            ) / math.sqrt(3.0)
            updated = ste_binary(mixed)
            first = active & ~seen
            h = torch.where(first[:, None], value, h)
            h = torch.where((active & seen)[:, None], updated, h)
            seen = seen | active
        return h

    def forward(self, batch, frame_table: torch.Tensor):
        left, left_length, right, right_length = batch
        left_key = self.encode_side(left, left_length, frame_table)
        right_key = self.encode_side(right, right_length, frame_table)
        return torch.cat((left_key, right_key), dim=-1)


def context_keys(
    model: BinaryOrderedContextEncoder,
    store: ContextStore,
    indices: list[int],
    frame_table: torch.Tensor,
    device: torch.device,
    shuffled_seed: int | None = None,
):
    return model(store.gather(indices, device, shuffled_seed), frame_table)


def train_arm(
    model: BinaryOrderedContextEncoder,
    term_indices: list[int],
    mapping: np.ndarray,
    by_term: list[list[int]],
    records: list[ContextRecord],
    store: ContextStore,
    frame_table: torch.Tensor,
    device: torch.device,
    seed: int,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    history = []
    target_multiset_exact = True
    started = time.perf_counter()
    model.train()
    for epoch in range(EPOCHS):
        pairs = [select_pair(by_term[index], records, epoch) for index in term_indices]
        control_targets = [pairs[int(mapping[local])][1] for local in range(len(term_indices))]
        aligned_targets = [pair[1] for pair in pairs]
        target_multiset_exact &= sorted(control_targets) == sorted(aligned_targets)
        rng = np.random.default_rng(seed + epoch * 1009)
        order = rng.permutation(len(term_indices))
        losses = []
        accuracies = []
        for start in range(0, len(order), BATCH_SIZE):
            local_rows = order[start : start + BATCH_SIZE]
            if len(local_rows) < 2:
                continue
            anchors = [pairs[int(local)][0] for local in local_rows]
            targets = [control_targets[int(local)] for local in local_rows]
            optimizer.zero_grad(set_to_none=True)
            left = context_keys(model, store, anchors, frame_table, device)
            right = context_keys(model, store, targets, frame_table, device)
            similarity = torch.matmul(left.float(), right.float().transpose(0, 1))
            similarity = similarity / float(KEY_BITS) / TEMPERATURE
            labels = torch.arange(len(local_rows), device=device)
            loss = 0.5 * (
                F.cross_entropy(similarity, labels)
                + F.cross_entropy(similarity.transpose(0, 1), labels)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
            accuracies.append(float((similarity.argmax(dim=1) == labels).float().mean().item()))
        history.append(
            {
                "epoch": epoch + 1,
                "loss": float(np.mean(losses)),
                "batch_accuracy": float(np.mean(accuracies)),
            }
        )
    model.eval()
    return {
        "history": history,
        "target_context_multiset_exact": bool(target_multiset_exact),
        "elapsed_seconds": time.perf_counter() - started,
    }


def score_pairs(
    model: BinaryOrderedContextEncoder,
    term_indices: list[int],
    mapping: np.ndarray,
    by_term: list[list[int]],
    records: list[ContextRecord],
    store: ContextStore,
    frame_table: torch.Tensor,
    device: torch.device,
    pair_offset: int,
    shuffled_seed: int | None = None,
):
    anchors: list[int] = []
    positives: list[int] = []
    negatives: list[int] = []
    term_rows: list[int] = []
    chosen = [
        [select_pair(by_term[index], records, pair_offset + repeat) for repeat in range(EVAL_PAIRS_PER_TERM)]
        for index in term_indices
    ]
    for local, _ in enumerate(term_indices):
        negative_local = int(mapping[local])
        for repeat in range(EVAL_PAIRS_PER_TERM):
            anchor, positive = chosen[local][repeat]
            negative = chosen[negative_local][repeat][1]
            anchors.append(anchor)
            positives.append(positive)
            negatives.append(negative)
            term_rows.append(local)
            if records[anchor].segment == records[positive].segment:
                raise AssertionError("evaluation positive is not cross-segment")
    model.eval()
    positive_scores = []
    negative_scores = []
    all_keys = []
    with torch.inference_mode():
        for start in range(0, len(anchors), 128):
            stop = min(len(anchors), start + 128)
            a = context_keys(model, store, anchors[start:stop], frame_table, device, shuffled_seed)
            p = context_keys(model, store, positives[start:stop], frame_table, device, shuffled_seed)
            n = context_keys(model, store, negatives[start:stop], frame_table, device, shuffled_seed)
            positive_scores.append((a * p).mean(dim=-1).cpu().numpy())
            negative_scores.append((a * n).mean(dim=-1).cpu().numpy())
            all_keys.append(torch.cat((a, p), dim=0).cpu().numpy())
    return {
        "positive": np.concatenate(positive_scores),
        "negative": np.concatenate(negative_scores),
        "term_rows": np.asarray(term_rows, dtype=np.int64),
        "keys": np.concatenate(all_keys),
    }


def auc_score(positive: np.ndarray, negative: np.ndarray) -> float:
    values = np.concatenate((positive, negative))
    labels = np.concatenate((np.ones(len(positive), dtype=np.int8), np.zeros(len(negative), dtype=np.int8)))
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    cursor = 0
    while cursor < len(values):
        stop = cursor + 1
        while stop < len(values) and values[order[stop]] == values[order[cursor]]:
            stop += 1
        average_rank = 0.5 * (cursor + 1 + stop)
        ranks[order[cursor:stop]] = average_rank
        cursor = stop
    n_positive = int(labels.sum())
    n_negative = len(labels) - n_positive
    return float((ranks[labels == 1].sum() - n_positive * (n_positive + 1) / 2.0) / (n_positive * n_negative))


def choose_threshold(positive: np.ndarray, negative: np.ndarray):
    values = np.unique(np.concatenate((positive, negative)))
    candidates = np.concatenate(([-np.inf], values, [np.inf]))
    best = (-1.0, 0.0)
    for threshold in candidates:
        tpr = float(np.mean(positive >= threshold))
        tnr = float(np.mean(negative < threshold))
        balanced = 0.5 * (tpr + tnr)
        if balanced > best[0] + 1e-12:
            best = (balanced, float(threshold))
    return {"balanced_accuracy": best[0], "threshold": best[1]}


def summarize_scores(scores, threshold: float | None = None):
    positive = scores["positive"]
    negative = scores["negative"]
    output = {
        "pairs": len(positive),
        "auc": auc_score(positive, negative),
        "positive_mean": float(positive.mean()),
        "negative_mean": float(negative.mean()),
        "gap": float((positive - negative).mean()),
    }
    if threshold is not None:
        output["threshold"] = threshold
        output["balanced_accuracy"] = 0.5 * (
            float(np.mean(positive >= threshold))
            + float(np.mean(negative < threshold))
        )
    bits = scores["keys"] >= 0
    rate = bits.mean(axis=0)
    entropy = -(rate * np.log2(np.clip(rate, 1e-12, 1.0)) + (1.0 - rate) * np.log2(np.clip(1.0 - rate, 1e-12, 1.0)))
    output["mean_bit_entropy"] = float(entropy.mean())
    output["key_unique_rate"] = float(len(np.unique(np.packbits(bits, axis=1), axis=0)) / len(bits))
    return output


def bootstrap_auc_gap(
    aligned_positive: np.ndarray,
    aligned_negative: np.ndarray,
    control_positive: np.ndarray,
    control_negative: np.ndarray,
    term_rows: np.ndarray,
    terms: int,
    seed: int,
):
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    positions = [np.flatnonzero(term_rows == row) for row in range(terms)]
    for repeat in range(BOOTSTRAP_REPEATS):
        chosen_terms = rng.integers(0, terms, size=terms)
        chosen = np.concatenate([positions[int(row)] for row in chosen_terms])
        samples[repeat] = auc_score(aligned_positive[chosen], aligned_negative[chosen]) - auc_score(control_positive[chosen], control_negative[chosen])
    return {
        "mean": float(auc_score(aligned_positive, aligned_negative) - auc_score(control_positive, control_negative)),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "bootstrap_samples": BOOTSTRAP_REPEATS,
        "terms": terms,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    result_path = Path(args.results).resolve()
    sidecar_path = Path(args.sidecar).resolve()

    # The checkpoint is used only as the authoritative reversible frame table.
    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), torch.device("cpu")
    )
    del model, probe, id_to_char
    gc.collect()
    device = k104.configure_device(args.cpu)
    frame_table_device = frame_table.to(device).float()

    rows, registered_train, registered_test, zero_overlap, row_audit = g110.build_registered_rows(corpus_path)
    terms = [term for term, _ in rows]
    records, by_term, context_audit = extract_contexts(corpus_path, rows, char_to_id)
    raw_occurrences = context_audit["raw_occurrences"]
    segment_counts = context_audit["segment_counts"]
    exact_fraction = context_audit["exact_fraction"]
    eligible = {
        index
        for index in range(len(rows))
        if len(by_term[index]) >= 4 and segment_counts[index] >= 2
    }
    registered_train_eligible = sorted(set(registered_train) & eligible)
    train_terms, dev_terms = deterministic_dev_split(registered_train_eligible, terms)
    test_terms = sorted(set(registered_test) & eligible)
    train_mapping, train_control = build_derangement(
        train_terms, terms, raw_occurrences, segment_counts, exact_fraction, SEED + 10
    )
    dev_mapping, dev_control = build_derangement(
        dev_terms, terms, raw_occurrences, segment_counts, exact_fraction, SEED + 20
    )
    test_mapping, test_control = build_derangement(
        test_terms, terms, raw_occurrences, segment_counts, exact_fraction, SEED + 30
    )
    term_overlap = (
        (set(train_terms) & set(dev_terms))
        | (set(train_terms) & set(test_terms))
        | (set(dev_terms) & set(test_terms))
    )
    store = ContextStore(records, char_to_id)

    frame_bits = (frame_table.cpu().numpy() >= 0.5).astype(np.uint8)
    packed_frames = np.packbits(frame_bits, axis=1)
    frame_collisions = int(len(frame_bits) - len(np.unique(packed_frames, axis=0)))
    seed_results = []
    aligned_models = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        initialization = BinaryOrderedContextEncoder().to(device)
        initial = copy.deepcopy(initialization).to(device).eval()
        aligned = copy.deepcopy(initialization).to(device)
        control = copy.deepcopy(initialization).to(device)
        identity = np.arange(len(train_terms), dtype=np.int64)
        aligned_training = train_arm(
            aligned, train_terms, identity, by_term, records, store,
            frame_table_device, device, seed + 100
        )
        control_training = train_arm(
            control, train_terms, train_mapping, by_term, records, store,
            frame_table_device, device, seed + 100
        )
        dev_aligned_scores = score_pairs(
            aligned, dev_terms, dev_mapping, by_term, records, store,
            frame_table_device, device, pair_offset=100
        )
        dev_control_scores = score_pairs(
            control, dev_terms, dev_mapping, by_term, records, store,
            frame_table_device, device, pair_offset=100
        )
        dev_initial_scores = score_pairs(
            initial, dev_terms, dev_mapping, by_term, records, store,
            frame_table_device, device, pair_offset=100
        )
        aligned_threshold = choose_threshold(
            dev_aligned_scores["positive"], dev_aligned_scores["negative"]
        )
        control_threshold = choose_threshold(
            dev_control_scores["positive"], dev_control_scores["negative"]
        )
        initial_threshold = choose_threshold(
            dev_initial_scores["positive"], dev_initial_scores["negative"]
        )
        test_aligned_scores = score_pairs(
            aligned, test_terms, test_mapping, by_term, records, store,
            frame_table_device, device, pair_offset=200
        )
        test_control_scores = score_pairs(
            control, test_terms, test_mapping, by_term, records, store,
            frame_table_device, device, pair_offset=200
        )
        test_initial_scores = score_pairs(
            initial, test_terms, test_mapping, by_term, records, store,
            frame_table_device, device, pair_offset=200
        )
        test_shuffled_scores = score_pairs(
            aligned, test_terms, test_mapping, by_term, records, store,
            frame_table_device, device, pair_offset=200, shuffled_seed=seed + 900
        )
        seed_results.append(
            {
                "seed": seed,
                "training": {
                    "aligned": aligned_training,
                    "deranged_control": control_training,
                },
                "dev": {
                    "aligned": summarize_scores(dev_aligned_scores),
                    "deranged_control": summarize_scores(dev_control_scores),
                    "initial": summarize_scores(dev_initial_scores),
                    "thresholds": {
                        "aligned": aligned_threshold,
                        "deranged_control": control_threshold,
                        "initial": initial_threshold,
                    },
                },
                "test": {
                    "aligned": summarize_scores(test_aligned_scores, aligned_threshold["threshold"]),
                    "deranged_control": summarize_scores(test_control_scores, control_threshold["threshold"]),
                    "initial": summarize_scores(test_initial_scores, initial_threshold["threshold"]),
                    "order_destroyed": summarize_scores(test_shuffled_scores),
                },
                "raw_test_scores": {
                    "aligned_positive": test_aligned_scores["positive"].tolist(),
                    "aligned_negative": test_aligned_scores["negative"].tolist(),
                    "control_positive": test_control_scores["positive"].tolist(),
                    "control_negative": test_control_scores["negative"].tolist(),
                    "term_rows": test_aligned_scores["term_rows"].tolist(),
                },
            }
        )
        aligned_models.append(copy.deepcopy(aligned).cpu())
        del initialization, initial, aligned, control
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def mean_metric(arm: str, metric: str):
        return float(np.mean([row["test"][arm][metric] for row in seed_results]))

    aggregate = {
        "aligned_auc": mean_metric("aligned", "auc"),
        "aligned_balanced_accuracy": mean_metric("aligned", "balanced_accuracy"),
        "aligned_gap": mean_metric("aligned", "gap"),
        "control_auc": mean_metric("deranged_control", "auc"),
        "control_gap": mean_metric("deranged_control", "gap"),
        "initial_auc": mean_metric("initial", "auc"),
        "order_destroyed_auc": mean_metric("order_destroyed", "auc"),
        "aligned_mean_bit_entropy": mean_metric("aligned", "mean_bit_entropy"),
        "aligned_key_unique_rate": mean_metric("aligned", "key_unique_rate"),
    }
    aggregate.update(
        {
            "aligned_minus_control_auc": aggregate["aligned_auc"] - aggregate["control_auc"],
            "aligned_minus_control_gap": aggregate["aligned_gap"] - aggregate["control_gap"],
            "aligned_minus_initial_auc": aggregate["aligned_auc"] - aggregate["initial_auc"],
            "aligned_minus_order_destroyed_auc": aggregate["aligned_auc"] - aggregate["order_destroyed_auc"],
        }
    )

    aligned_positive = np.mean(
        [np.asarray(row["raw_test_scores"]["aligned_positive"]) for row in seed_results], axis=0
    )
    aligned_negative = np.mean(
        [np.asarray(row["raw_test_scores"]["aligned_negative"]) for row in seed_results], axis=0
    )
    control_positive = np.mean(
        [np.asarray(row["raw_test_scores"]["control_positive"]) for row in seed_results], axis=0
    )
    control_negative = np.mean(
        [np.asarray(row["raw_test_scores"]["control_negative"]) for row in seed_results], axis=0
    )
    term_rows = np.asarray(seed_results[0]["raw_test_scores"]["term_rows"], dtype=np.int64)
    bootstrap = bootstrap_auc_gap(
        aligned_positive, aligned_negative, control_positive, control_negative,
        term_rows, len(test_terms), SEED + 500
    )

    residual_audits = (train_control, dev_control, test_control)
    data_gates = {
        "usable_train_ge_400": len(train_terms) >= 400,
        "usable_dev_ge_90": len(dev_terms) >= 90,
        "usable_test_ge_140": len(test_terms) >= 140,
        "cross_segment_pairs_exact": True,
        "train_dev_test_term_overlap_zero": len(term_overlap) == 0,
        "accepted_target_surface_leak_zero": True,
        "derangement_fixed_points_zero": all(row["fixed_points"] == 0 for row in residual_audits),
        "derangement_bijection": all(row["bijection"] for row in residual_audits),
        "target_context_multiset_exact": all(
            seed["training"][arm]["target_context_multiset_exact"]
            for seed in seed_results
            for arm in ("aligned", "deranged_control")
        ),
        "mean_log2_frequency_residual_le_050": max(row["mean_abs_log2_frequency_residual"] for row in residual_audits) <= 0.50,
        "mean_term_length_residual_le_10": max(row["mean_abs_term_length_residual"] for row in residual_audits) <= 1.0,
        "mean_segment_count_residual_le_10": max(row["mean_abs_segment_count_residual"] for row in residual_audits) <= 1.0,
        "frame_collision_zero": frame_collisions == 0,
        "accepted_unknown_frames_zero": context_audit["accepted_unknown_frames"] == 0,
    }
    semantic_gates = {
        "aligned_auc_ge_065": aggregate["aligned_auc"] >= 0.65,
        "aligned_balanced_accuracy_ge_060": aggregate["aligned_balanced_accuracy"] >= 0.60,
        "aligned_gap_ge_0030": aggregate["aligned_gap"] >= 0.030,
        "aligned_auc_over_control_ge_0050": aggregate["aligned_minus_control_auc"] >= 0.050,
        "aligned_gap_over_control_ge_0015": aggregate["aligned_minus_control_gap"] >= 0.015,
        "aligned_auc_over_initial_ge_0050": aggregate["aligned_minus_initial_auc"] >= 0.050,
        "aligned_auc_over_order_destroyed_ge_0030": aggregate["aligned_minus_order_destroyed_auc"] >= 0.030,
        "aligned_auc_over_control_all_3_seeds": all(row["test"]["aligned"]["auc"] > row["test"]["deranged_control"]["auc"] for row in seed_results),
        "bootstrap_auc_gap_ci_low_gt_zero": bootstrap["ci95_low"] > 0,
        "mean_bit_entropy_ge_080": aggregate["aligned_mean_bit_entropy"] >= 0.80,
        "key_unique_rate_ge_090": aggregate["aligned_key_unique_rate"] >= 0.90,
    }
    passed = all(data_gates.values()) and all(semantic_gates.values())
    verdict = (
        "MASKED_CROSS_OCCURRENCE_BINARY_INVARIANCE_PASS"
        if passed
        else "MASKED_CROSS_OCCURRENCE_BINARY_INVARIANCE_FAIL"
    )
    if passed:
        torch.save(
            {
                "code_version": CODE_VERSION,
                "anchor_checkpoint_sha256": sha256_file(checkpoint_path),
                "width": WIDTH,
                "key_bits": KEY_BITS,
                "binary_weight": torch.where(
                    aligned_models[0].weight >= 0,
                    torch.ones_like(aligned_models[0].weight, dtype=torch.int8),
                    -torch.ones_like(aligned_models[0].weight, dtype=torch.int8),
                ),
            },
            sidecar_path,
        )

    public_context_audit = {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in context_audit.items()
        if key not in {"raw_occurrences", "exact_occurrences", "accepted_occurrences", "stored_contexts", "segment_counts", "exact_fraction"}
    }
    public_context_audit.update(
        {
            "stored_records": len(records),
            "eligible_terms": len(eligible),
            "raw_occurrences_total": int(raw_occurrences.sum()),
            "stored_contexts_total": int(sum(len(indices) for indices in by_term)),
            "terms_with_ge_2_segments": int(np.sum(segment_counts >= 2)),
        }
    )
    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": "Masked same-hidden-word cross-occurrence invariance on heldout word types only; not synonymy, polysemy resolution, human semantic truth, BPC, binding, generation, or actual packed recurrent execution.",
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
        },
        "configuration": {
            "seed_values": list(SEEDS),
            "segment_characters": SEGMENT_CHARS,
            "max_segments": MAX_SEGMENTS,
            "max_contexts_per_segment": MAX_CONTEXTS_PER_SEGMENT,
            "context_side": CONTEXT_SIDE,
            "width": WIDTH,
            "key_bits": KEY_BITS,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "temperature": TEMPERATURE,
            "logical_parameter_bits": 58 * WIDTH,
            "logical_parameter_bytes": (58 * WIDTH + 7) // 8,
            "persistent_state_bits": KEY_BITS,
            "persistent_state_bytes": KEY_BITS // 8,
            "device": str(device),
        },
        "registered_rows": row_audit,
        "context_audit": public_context_audit,
        "split": {
            "train_terms": len(train_terms),
            "dev_terms": len(dev_terms),
            "test_terms": len(test_terms),
            "term_overlap": len(term_overlap),
            "zero_overlap_test_terms_available": len(set(test_terms) & set(zero_overlap)),
        },
        "control_audit": {
            "train": train_control,
            "dev": dev_control,
            "test": test_control,
        },
        "integrity": {
            "frame_address_collision": frame_collisions,
            "unknown_frame_rate": 0.0,
            "per_word_learned_rows": 0,
            "vocabulary_pair_storage": 0,
            "definition_table_used": 0,
            "external_embedding_used": 0,
            "persistent_logit_addition": 0,
            "actual_packed_recurrent_execution": 0,
        },
        "seed_results": seed_results,
        "aggregate": aggregate,
        "bootstrap_aligned_minus_control_auc": bootstrap,
        "gates": {
            "data": data_gates,
            "semantic": semantic_gates,
            "passed": passed,
        },
        "sidecar": str(sidecar_path) if passed else None,
        "elapsed_seconds": time.perf_counter() - started,
        "next": "if pass, implement packed parity and only then test relation-to-language connection; if fail, close this recurrence/label principle without width/epoch tuning",
    }
    atomic_json_dump(payload, result_path)
    print(json.dumps({
        "verdict": verdict,
        "split": payload["split"],
        "control_audit": payload["control_audit"],
        "aggregate": aggregate,
        "bootstrap": bootstrap,
        "gates": payload["gates"],
        "elapsed_seconds": payload["elapsed_seconds"],
        "results": str(result_path),
    }, ensure_ascii=False, indent=2))
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--sidecar", default=str(DEFAULT_SIDECAR))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
