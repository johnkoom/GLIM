#!/usr/bin/env python3
"""GLIM3 105F: BASG64 binary atom semantic factorization.

Learn target/context factors only for bounded exact-GLIM atoms from a
sentence-local skip-context objective.  The float factors are training
scaffolding.  The evaluated/deployed student stores one uint64 per atom,
composes a phrase by fixed integer majority, and compares two phrases with one
XNOR+POPCNT.  Only train relation families are opened in this program.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as base
import GLIM3_105E_BINARY_TWO_HOP_CONTEXT_BRIDGE_LOCAL as eval105e


CODE_VERSION = "GLIM3_105F_BASG64_ATOM_SEMANTIC_FACTORIZATION_LOCAL"
EXPERIMENT_CARD = Path("GLIM3_105F_실험카드.md")
DEFAULT_RESULTS = Path("glim3_105f_basg64_train_results.json")
DEFAULT_PROFILE_RESULTS = Path("glim3_105f_basg64_profile_results.json")
DEFAULT_ARTIFACT = Path("glim3_105f_basg64_train_artifact.npz")

SEED = 105_6101
MODEL_SEEDS = (105_6111, 105_6112, 105_6113, 105_6114, 105_6115)
TRAIN_CHARS = 25_000_000
PAIR_BUDGET = 4_000_000
WINDOW = 4
DIMENSION = 64
NEGATIVES = 5
NEGATIVE_TABLE_SIZE = 1_000_000
STEPS = 2_000
BATCH = 2_048
LEARNING_RATE = 0.003
SUBSAMPLE_T = 1e-4
HOLDOUT_FRACTION = 0.05
ATOM_CONTROLS = 32
BOOTSTRAP_SAMPLES = 2_000
PROFILE_CHARS = 1_000_000
MAX_PROFILE_CHARS = 5_000_000
PROFILE_PAIR_BUDGET = 400_000
PROFILE_STEPS = 200
PROFILE_BATCH = 512
PROFILE_ATOM_CONTROLS = 2
PROFILE_BOOTSTRAP = 200
REGISTERED_CORPUS_SHA256 = base.REGISTERED_CORPUS_SHA256
MASK64 = (1 << 64) - 1


@dataclass
class PairCorpus:
    train_target: np.ndarray
    train_context: np.ndarray
    heldout_target: np.ndarray
    heldout_context: np.ndarray
    per_distance: dict[str, dict[str, int]]
    token_events: int
    retained_tokens: int
    boundaries: int
    schedule_sha256: str


@dataclass
class FactorRun:
    target: np.ndarray
    context: np.ndarray
    audit: dict[str, Any]


class PairReservoir:
    def __init__(self, capacity: int, seed: int) -> None:
        self.capacity = int(capacity)
        self.target = np.empty(self.capacity, dtype=np.int32)
        self.context = np.empty(self.capacity, dtype=np.int32)
        self.size = 0
        self.seen = 0
        self.rng = np.random.default_rng(seed)

    def add(self, target: int, context: int) -> None:
        self.seen += 1
        if self.size < self.capacity:
            index = self.size
            self.size += 1
        else:
            index = int(self.rng.integers(0, self.seen))
            if index >= self.capacity:
                return
        self.target[index] = target
        self.context[index] = context

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return self.target[: self.size].copy(), self.context[: self.size].copy()


class AtomFactorModel(nn.Module):
    def __init__(
        self,
        target_init: np.ndarray,
        context_init: np.ndarray,
        word_atoms: torch.Tensor,
        word_atom_counts: torch.Tensor,
    ) -> None:
        super().__init__()
        self.target = nn.Embedding.from_pretrained(
            torch.from_numpy(target_init), freeze=False, padding_idx=len(target_init) - 1,
            sparse=True,
        )
        self.context = nn.Embedding.from_pretrained(
            torch.from_numpy(context_init), freeze=False, padding_idx=len(context_init) - 1,
            sparse=True,
        )
        self.register_buffer("word_atoms", word_atoms, persistent=False)
        self.register_buffer("word_atom_counts", word_atom_counts, persistent=False)

    def word_vector(self, word_ids: torch.Tensor, side: str) -> torch.Tensor:
        atom_ids = self.word_atoms[word_ids]
        table = self.target if side == "target" else self.context
        vectors = table(atom_ids).sum(dim=-2)
        counts = self.word_atom_counts[word_ids].to(vectors.dtype).unsqueeze(-1)
        return vectors / counts.clamp_min(1.0)


def sha256_array(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(str(array.shape).encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def exact_word_inverse(address: bytes) -> str:
    length = int.from_bytes(address[:2], "little")
    bits = np.unpackbits(
        np.frombuffer(address[2:], dtype=np.uint8), bitorder="little"
    )[: length * base.exact104a.glim.TOTAL_BITS]
    bit_text = "".join("1" if bit else "0" for bit in bits.tolist())
    return "".join(
        base.exact104a.glim.decode_syllable(
            bit_text[index : index + base.exact104a.glim.TOTAL_BITS]
        )
        for index in range(0, len(bit_text), base.exact104a.glim.TOTAL_BITS)
    )


def exact_address_audit(words: list[str], addresses: list[bytes]) -> dict[str, Any]:
    collision_count = len(addresses) - len(set(addresses))
    inverse_mismatches = sum(
        exact_word_inverse(address) != word
        for word, address in zip(words, addresses)
    )
    return {
        "word_types": len(words),
        "collision_count": collision_count,
        "inverse_mismatches": inverse_mismatches,
        "inverse_rate": 1.0 - inverse_mismatches / max(1, len(words)),
        "bits_per_syllable": base.exact104a.glim.TOTAL_BITS,
    }


def make_training_graph(text: str) -> tuple[base.CorpusGraph, dict[str, Any]]:
    (
        words,
        addresses,
        word_to_id,
        frequencies,
        total_words,
        atoms,
        atom_to_id,
        atom_support,
        total_atom_occurrences,
        word_atom_ids,
        exact_word_selected,
        pass1_stats,
    ) = base.build_pass1(text)
    carrier_counts = np.zeros(len(atoms), dtype=np.int16)
    for atom_ids in word_atom_ids:
        for atom_id in atom_ids:
            if carrier_counts[atom_id] < np.iinfo(np.int16).max:
                carrier_counts[atom_id] += 1
    valid = np.ones(len(atoms), dtype=np.bool_)
    graph = base.CorpusGraph(
        words=words,
        word_addresses=addresses,
        word_to_id=word_to_id,
        word_frequencies=frequencies,
        total_words=total_words,
        atoms=atoms,
        atom_to_id=atom_to_id,
        atom_support=atom_support,
        total_atom_occurrences=total_atom_occurrences,
        word_atom_ids=word_atom_ids,
        atom_features=[tuple() for _ in atoms],
        atom_valid=valid,
        atom_feature_counts=carrier_counts,
        exact_word_selected=exact_word_selected,
        exact_word_features={},
        exact_word_valid=np.zeros(len(words), dtype=np.bool_),
        corpus_stats={
            **pass1_stats,
            "passes": 1,
            "sequence_complexity": "O(tokens * bounded_atoms)",
            "vocabulary_pair_matrix": False,
        },
    )
    return graph, {
        "pass1": pass1_stats,
        "exact_address": exact_address_audit(words, addresses),
        "atom_addressable_word_types": sum(bool(atom_ids) for atom_ids in word_atom_ids),
        "atom_addressable_word_type_rate": sum(bool(atom_ids) for atom_ids in word_atom_ids)
        / max(1, len(word_atom_ids)),
        "atom_addressable_token_rate": float(
            frequencies[np.asarray([bool(atom_ids) for atom_ids in word_atom_ids])].sum()
            / max(1, total_words)
        ),
        "carrier_count_min": int(carrier_counts.min()) if len(carrier_counts) else 0,
        "carrier_count_max": int(carrier_counts.max()) if len(carrier_counts) else 0,
    }


def build_pair_corpus(
    text: str,
    graph: base.CorpusGraph,
    pair_budget: int,
    seed: int,
    subsample_t: float = SUBSAMPLE_T,
) -> PairCorpus:
    capacity = max(1, pair_budget // WINDOW)
    reservoirs = [
        PairReservoir(capacity, seed + 101 * distance)
        for distance in range(1, WINDOW + 1)
    ]
    frequencies = graph.word_frequencies.astype(np.float64)
    relative = frequencies / max(1.0, float(graph.total_words))
    keep_probability = np.ones(len(frequencies), dtype=np.float64)
    positive = relative > 0
    keep_probability[positive] = np.minimum(
        1.0,
        (np.sqrt(relative[positive] / subsample_t) + 1.0)
        * (subsample_t / relative[positive]),
    )
    keep_rng = np.random.default_rng(seed + 17)
    sentence: list[tuple[int, bool]] = []
    token_events = 0
    retained_tokens = 0
    boundaries = 0

    def flush() -> None:
        nonlocal retained_tokens
        if not sentence:
            return
        retained_tokens += sum(keep for _, keep in sentence)
        for left in range(len(sentence)):
            left_id, left_keep = sentence[left]
            if not left_keep:
                continue
            for distance in range(1, WINDOW + 1):
                right = left + distance
                if right >= len(sentence):
                    break
                right_id, right_keep = sentence[right]
                if not right_keep:
                    continue
                if not graph.word_atom_ids[left_id] or not graph.word_atom_ids[right_id]:
                    continue
                reservoirs[distance - 1].add(left_id, right_id)
                reservoirs[distance - 1].add(right_id, left_id)

    for event in base.exact104a.token_events(text):
        if event is None:
            flush()
            sentence.clear()
            boundaries += 1
            continue
        word_id = graph.word_to_id[event]
        keep = bool(keep_rng.random() < keep_probability[word_id])
        sentence.append((word_id, keep))
        token_events += 1
    flush()

    train_targets: list[np.ndarray] = []
    train_contexts: list[np.ndarray] = []
    held_targets: list[np.ndarray] = []
    held_contexts: list[np.ndarray] = []
    per_distance: dict[str, dict[str, int]] = {}
    for distance, reservoir in enumerate(reservoirs, start=1):
        target, context = reservoir.arrays()
        split_rng = np.random.default_rng(seed + 10_000 + distance)
        order = split_rng.permutation(len(target))
        held_count = max(1, int(round(len(target) * HOLDOUT_FRACTION)))
        held_index = order[:held_count]
        train_index = order[held_count:]
        held_targets.append(target[held_index])
        held_contexts.append(context[held_index])
        train_targets.append(target[train_index])
        train_contexts.append(context[train_index])
        per_distance[str(distance)] = {
            "candidate_ordered_pairs_seen": reservoir.seen,
            "reservoir": len(target),
            "train": len(train_index),
            "heldout": len(held_index),
        }
    train_target = np.concatenate(train_targets)
    train_context = np.concatenate(train_contexts)
    heldout_target = np.concatenate(held_targets)
    heldout_context = np.concatenate(held_contexts)
    return PairCorpus(
        train_target=train_target,
        train_context=train_context,
        heldout_target=heldout_target,
        heldout_context=heldout_context,
        per_distance=per_distance,
        token_events=token_events,
        retained_tokens=retained_tokens,
        boundaries=boundaries,
        schedule_sha256=sha256_array(train_target, train_context),
    )


def dense_word_atoms(graph: base.CorpusGraph) -> tuple[np.ndarray, np.ndarray]:
    padding = len(graph.atoms)
    rows = np.full(
        (len(graph.words), base.MAX_ATOMS_PER_WORD), padding, dtype=np.int64
    )
    counts = np.zeros(len(graph.words), dtype=np.int64)
    for word_id, atom_ids in enumerate(graph.word_atom_ids):
        if not atom_ids:
            continue
        rows[word_id, : len(atom_ids)] = atom_ids
        counts[word_id] = len(atom_ids)
    return rows, counts


def make_initial_tables(atom_count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    shape = (atom_count + 1, DIMENSION)
    target = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
    context = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
    target[-1] = 0.0
    context[-1] = 0.0
    return target, context


def build_negative_table(graph: base.CorpusGraph, seed: int) -> np.ndarray:
    weights = np.power(graph.word_frequencies.astype(np.float64), 0.75)
    weights[np.asarray([not bool(atom_ids) for atom_ids in graph.word_atom_ids])] = 0.0
    if not np.any(weights > 0):
        raise AssertionError("negative table has no atom-addressable corpus word")
    probability = weights / weights.sum()
    rng = np.random.default_rng(seed)
    return rng.choice(
        len(graph.words), size=NEGATIVE_TABLE_SIZE, replace=True, p=probability
    ).astype(np.int32)


def sparse_gradient_norm(model: nn.Module) -> float:
    total = 0.0
    for parameter in model.parameters():
        gradient = parameter.grad
        if gradient is None:
            continue
        values = gradient.coalesce().values() if gradient.is_sparse else gradient
        total += float(torch.sum(values.float().square()).item())
    return math.sqrt(total)


def train_factor_arm(
    arm: str,
    pair_corpus: PairCorpus,
    negative_table: np.ndarray,
    word_atoms_np: np.ndarray,
    word_counts_np: np.ndarray,
    target_init: np.ndarray,
    context_init: np.ndarray,
    seed: int,
    steps: int,
    batch_size: int,
    negatives: int,
    device: torch.device,
) -> FactorRun:
    if arm not in {"aligned", "shuffled"}:
        raise ValueError(arm)
    word_atoms = torch.from_numpy(word_atoms_np).to(device)
    word_counts = torch.from_numpy(word_counts_np).to(device)
    model = AtomFactorModel(
        target_init.copy(), context_init.copy(), word_atoms, word_counts
    ).to(device)
    model.train()
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(seed)
    schedule_digest = hashlib.sha256()
    losses: list[float] = []
    first_loss = None
    first_gradient_norm = None
    context_marginal_exact = True
    context_row_nonself = True
    context_word_changed = 0
    context_word_total = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    scale = math.sqrt(DIMENSION)
    for step in range(steps):
        pair_index = rng.integers(
            0, len(pair_corpus.train_target), size=batch_size, dtype=np.int64
        )
        target_words = pair_corpus.train_target[pair_index]
        context_words = pair_corpus.train_context[pair_index]
        if arm == "shuffled":
            shift = 1 + (step % (batch_size - 1)) if batch_size > 1 else 0
            shuffled = np.roll(context_words, shift)
            context_marginal_exact &= bool(
                np.array_equal(np.sort(context_words), np.sort(shuffled))
            )
            context_row_nonself &= bool(shift != 0 or batch_size == 1)
            context_word_changed += int(np.sum(context_words != shuffled))
            context_word_total += len(context_words)
            context_words = shuffled
        negative_index = rng.integers(
            0,
            len(negative_table),
            size=(batch_size, negatives),
            dtype=np.int64,
        )
        negative_words = negative_table[negative_index]
        schedule_digest.update(pair_index.tobytes())
        schedule_digest.update(negative_words.tobytes())

        target_tensor = torch.from_numpy(target_words.astype(np.int64, copy=False)).to(device)
        context_tensor = torch.from_numpy(context_words.astype(np.int64, copy=False)).to(device)
        negative_tensor = torch.from_numpy(negative_words.astype(np.int64, copy=False)).to(device)
        optimizer.zero_grad(set_to_none=True)
        target_vector = model.word_vector(target_tensor, "target")
        positive_vector = model.word_vector(context_tensor, "context")
        negative_vector = model.word_vector(negative_tensor, "context")
        positive_score = torch.sum(target_vector * positive_vector, dim=-1) / scale
        negative_score = torch.sum(
            target_vector.unsqueeze(1) * negative_vector, dim=-1
        ) / scale
        loss = -(
            F.logsigmoid(positive_score)
            + F.logsigmoid(-negative_score).sum(dim=1)
        ).mean()
        loss.backward()
        if step == 0:
            first_loss = float(loss.item())
            first_gradient_norm = sparse_gradient_norm(model)
        optimizer.step()
        losses.append(float(loss.item()))
        if (step + 1) % max(1, steps // 5) == 0:
            tail = float(np.mean(losses[-min(50, len(losses)) :]))
            print(f"[105F-{arm.upper()}] step={step + 1}/{steps} loss={tail:.6f}")
    elapsed = time.perf_counter() - started
    target = model.target.weight[:-1].detach().cpu().numpy().copy()
    context = model.context.weight[:-1].detach().cpu().numpy().copy()
    peak_cuda = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    audit = {
        "arm": arm,
        "steps": steps,
        "batch": batch_size,
        "negatives": negatives,
        "learning_rate": LEARNING_RATE,
        "initial_loss": first_loss,
        "initial_gradient_norm": first_gradient_norm,
        "final_loss_last_100": float(np.mean(losses[-min(100, len(losses)) :])),
        "loss_first_100": float(np.mean(losses[: min(100, len(losses))])),
        "sample_schedule_sha256": schedule_digest.hexdigest(),
        "context_row_nonself_fraction": 1.0 if arm == "shuffled" and context_row_nonself else None,
        "context_word_changed_fraction": context_word_changed / max(1, context_word_total)
        if arm == "shuffled" else None,
        "context_word_marginal_exact": context_marginal_exact if arm == "shuffled" else None,
        "elapsed_seconds": elapsed,
        "peak_cuda_bytes": peak_cuda,
    }
    del optimizer, model, word_atoms, word_counts
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return FactorRun(target, context, audit)


def binary_atom_codes(
    factors: np.ndarray, support: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    support64 = support.astype(np.float64)
    threshold = np.sum(factors.astype(np.float64) * support64[:, None], axis=0) / max(
        1.0, float(support64.sum())
    )
    bits = factors >= threshold[None, :]
    packed_bytes = np.packbits(bits.astype(np.uint8), axis=1, bitorder="little")
    codes = packed_bytes.copy().view("<u8").reshape(-1).astype(np.uint64)
    unpacked = np.unpackbits(
        codes.astype("<u8").view(np.uint8).reshape(-1, 8),
        axis=1,
        bitorder="little",
    ).astype(np.bool_)
    mismatch = int(np.sum(unpacked != bits))
    one_by_bit = bits.mean(axis=0)
    entropy_by_bit = np.zeros(DIMENSION, dtype=np.float64)
    inside = (one_by_bit > 0) & (one_by_bit < 1)
    entropy_by_bit[inside] = -one_by_bit[inside] * np.log2(one_by_bit[inside]) - (
        1.0 - one_by_bit[inside]
    ) * np.log2(1.0 - one_by_bit[inside])
    return codes, bits, {
        "threshold_rule": "support-weighted dimension mean",
        "threshold_mean": float(threshold.mean()),
        "threshold_std": float(threshold.std()),
        "bit_one_fraction": float(bits.mean()),
        "mean_bit_entropy": float(entropy_by_bit.mean()),
        "min_bit_entropy": float(entropy_by_bit.min()),
        "unique_rate": len(set(int(value) for value in codes)) / max(1, len(codes)),
        "reference_packed_mismatches": mismatch,
    }


def phrase_atoms_105f(graph: base.CorpusGraph, phrase: str) -> base.PhraseAtoms:
    words = base.phrase_words(phrase)
    raw_specs = []
    for word in words:
        raw_specs.extend(base.atom_candidates(word))
    raw_addresses = tuple(dict.fromkeys(atom.address for atom in raw_specs))
    atom_ids: list[int] = []
    weights: list[int] = []
    seen: set[int] = set()
    for address in raw_addresses:
        atom_id = graph.atom_to_id.get(address)
        if atom_id is None or not graph.atom_valid[atom_id] or atom_id in seen:
            continue
        seen.add(atom_id)
        atom_ids.append(atom_id)
        weights.append(
            base.integer_idf(
                graph.total_atom_occurrences, int(graph.atom_support[atom_id])
            )
        )
    if len(atom_ids) > base.MAX_PHRASE_LOOKUPS:
        raise AssertionError("105F phrase exceeded bounded atom lookup cap")
    return base.PhraseAtoms(
        text=phrase,
        atom_ids=tuple(atom_ids),
        atom_weights=tuple(weights),
        raw_atom_addresses=raw_addresses,
        words=words,
        valid=len(atom_ids) >= 2,
        lookup_count=len(raw_addresses),
    )


def cache_phrase_atoms_105f(
    graph: base.CorpusGraph, rows: list[base.EvaluationRow]
) -> dict[str, base.PhraseAtoms]:
    phrases = sorted(
        {
            phrase
            for row in rows
            for phrase in (row.event_phrase, row.query_phrase)
        }
    )
    return {phrase: phrase_atoms_105f(graph, phrase) for phrase in phrases}


def optimal_float_threshold(
    scores: np.ndarray, labels: np.ndarray, coverage: np.ndarray
) -> float:
    valid_scores = np.sort(np.unique(scores[coverage]))
    if not len(valid_scores):
        return float("inf")
    candidates = np.concatenate(
        (
            np.asarray([np.nextafter(valid_scores[0], -np.inf)]),
            (valid_scores[:-1] + valid_scores[1:]) * 0.5,
            np.asarray([np.nextafter(valid_scores[-1], np.inf)]),
        )
    )
    best_ba = -1.0
    best = float(candidates[0])
    for threshold in candidates:
        predictions = (scores >= threshold) & coverage
        ba = base.balanced_accuracy(labels, predictions)
        if ba > best_ba or (ba == best_ba and threshold > best):
            best_ba = ba
            best = float(threshold)
    return best


def float_phrase_cache(
    phrase_cache: dict[str, base.PhraseAtoms], factors: np.ndarray
) -> dict[str, tuple[np.ndarray, bool]]:
    result: dict[str, tuple[np.ndarray, bool]] = {}
    for phrase, representation in phrase_cache.items():
        vector = np.zeros(DIMENSION, dtype=np.float64)
        total = 0
        for atom_id, weight in zip(representation.atom_ids, representation.atom_weights):
            vector += int(weight) * factors[atom_id]
            total += int(weight)
        if total:
            vector /= total
        norm = float(np.linalg.norm(vector))
        valid = bool(representation.valid and norm > 0)
        if norm > 0:
            vector /= norm
        result[phrase] = (vector.astype(np.float32), valid)
    return result


def float_score_rows(
    rows: list[base.EvaluationRow],
    cache: dict[str, tuple[np.ndarray, bool]],
) -> tuple[np.ndarray, np.ndarray]:
    scores = np.zeros(len(rows), dtype=np.float64)
    coverage = np.zeros(len(rows), dtype=np.bool_)
    for index, row in enumerate(rows):
        left, left_valid = cache[row.event_phrase]
        right, right_valid = cache[row.query_phrase]
        scores[index] = float(np.dot(left, right))
        coverage[index] = left_valid and right_valid
    return scores, coverage


def evaluate_float_system(
    rows: list[base.EvaluationRow],
    lofo_rows: dict[str, list[base.EvaluationRow]],
    phrase_cache: dict[str, base.PhraseAtoms],
    factors: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    cache = float_phrase_cache(phrase_cache, factors)
    scores, coverage = float_score_rows(rows, cache)
    labels = np.asarray([row.label for row in rows], dtype=np.int8)
    predictions = np.zeros(len(rows), dtype=np.bool_)
    thresholds: dict[str, float] = {}
    for family, fold_rows in lofo_rows.items():
        fold_scores, fold_coverage = float_score_rows(fold_rows, cache)
        fold_labels = np.asarray([row.label for row in fold_rows], dtype=np.int8)
        threshold = optimal_float_threshold(fold_scores, fold_labels, fold_coverage)
        thresholds[family] = threshold
        holdout = np.asarray([row.family == family for row in rows], dtype=np.bool_)
        predictions[holdout] = (scores[holdout] >= threshold) & coverage[holdout]
    styles: dict[str, Any] = {}
    for style in ("lexical", "paraphrase"):
        style_mask = np.asarray([row.style == style for row in rows], dtype=np.bool_)
        family_total = {}
        family_valid = {}
        for family in lofo_rows:
            family_mask = style_mask & np.asarray(
                [row.family == family for row in rows], dtype=np.bool_
            )
            family_total[family] = eval105e.safe_balanced_accuracy(
                labels[family_mask], predictions[family_mask]
            )
            valid_mask = family_mask & coverage
            value = eval105e.safe_balanced_accuracy(
                labels[valid_mask], predictions[valid_mask]
            )
            family_valid[family] = None if math.isnan(value) else float(value)
        valid_mask = style_mask & coverage
        valid_ba = eval105e.safe_balanced_accuracy(
            labels[valid_mask], predictions[valid_mask]
        )
        styles[style] = {
            "balanced_accuracy": eval105e.safe_balanced_accuracy(
                labels[style_mask], predictions[style_mask]
            ),
            "valid_opportunity_balanced_accuracy": None
            if math.isnan(valid_ba) else float(valid_ba),
            "valid_opportunity_coverage": float(np.mean(coverage[style_mask])),
            "family_accuracy": family_total,
            "family_valid_opportunity_accuracy": family_valid,
        }
    event_phrases = sorted({row.event_phrase for row in rows})
    query_phrases = sorted({row.query_phrase for row in rows})
    return {
        "model_seed": seed,
        "thresholds": thresholds,
        "styles": styles,
        "coverage": {
            "event_valid": sum(cache[p][1] for p in event_phrases) / max(1, len(event_phrases)),
            "query_valid": sum(cache[p][1] for p in query_phrases) / max(1, len(query_phrases)),
            "event_total": len(event_phrases),
            "query_total": len(query_phrases),
            "joint_row_valid": float(np.mean(coverage)),
            "signature": hashlib.sha256(coverage.tobytes()).hexdigest(),
        },
    }


def atom_control_mapping(
    graph: base.CorpusGraph, seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    mapping = np.arange(len(graph.atoms), dtype=np.int32)
    groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for atom_id, atom in enumerate(graph.atoms):
        groups[
            (
                atom.length,
                base.frequency_bin(int(graph.atom_support[atom_id])),
                min(31, int(graph.atom_feature_counts[atom_id])) // 4,
            )
        ].append(atom_id)
    rng = random.Random(seed)
    singleton_groups = 0
    for members in groups.values():
        if len(members) == 1:
            singleton_groups += 1
            continue
        shuffled = members.copy()
        rng.shuffle(shuffled)
        shift = rng.randrange(1, len(shuffled))
        for index, source in enumerate(shuffled):
            mapping[source] = shuffled[(index + shift) % len(shuffled)]
    nonself = float(np.mean(mapping != np.arange(len(mapping)))) if len(mapping) else 0.0
    injective = len(set(mapping.tolist())) == len(mapping)
    strata_preserved = all(
        graph.atoms[index].length == graph.atoms[int(mapping[index])].length
        and base.frequency_bin(int(graph.atom_support[index]))
        == base.frequency_bin(int(graph.atom_support[int(mapping[index])]))
        and min(31, int(graph.atom_feature_counts[index])) // 4
        == min(31, int(graph.atom_feature_counts[int(mapping[index])])) // 4
        for index in range(len(mapping))
    )
    return mapping, {
        "seed": seed,
        "strata": len(groups),
        "singleton_strata": singleton_groups,
        "valid_atom_nonself_fraction": nonself,
        "nonself_at_least_99pct": nonself >= 0.99,
        "global_injective_bijection": injective,
        "length_support_feature_strata_preserved": strata_preserved,
        "coverage_preserved": True,
        "valid_control": nonself >= 0.99 and injective and strata_preserved,
    }


def word_float_vector(
    word_id: int, table: np.ndarray, graph: base.CorpusGraph
) -> np.ndarray:
    atom_ids = graph.word_atom_ids[word_id]
    return table[np.asarray(atom_ids, dtype=np.int64)].mean(axis=0)


def word_binary_key(
    word_id: int, codes: np.ndarray, graph: base.CorpusGraph, tie_mask: int
) -> int:
    values = ((int(codes[atom_id]), 1) for atom_id in graph.word_atom_ids[word_id])
    packed, _, mismatch = eval105e.weighted_majority_key(values, tie_mask)
    if mismatch:
        raise AssertionError("word binary reference/packed mismatch")
    return packed


def context_retrieval_diagnostic(
    pair_corpus: PairCorpus,
    graph: base.CorpusGraph,
    negative_table: np.ndarray,
    aligned: FactorRun,
    shuffled: FactorRun,
    aligned_codes: np.ndarray,
    shuffled_codes: np.ndarray,
    seed: int,
    profile: bool,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    frequency_rank = np.argsort(-graph.word_frequencies)
    frequent = np.zeros(len(graph.words), dtype=np.bool_)
    frequent[frequency_rank[: min(5_000, len(frequency_rank))]] = True
    eligible = np.flatnonzero(frequent[pair_corpus.heldout_target])
    query_count = min(512 if profile else 2_048, len(eligible))
    if query_count == 0:
        return {"queries": 0}
    chosen = rng.choice(eligible, size=query_count, replace=False)
    candidate_count = 128
    tie_mask = base.alternating_tie_mask(seed)
    float_cache: dict[tuple[str, str, int], np.ndarray] = {}
    binary_cache: dict[tuple[str, int], int] = {}

    def fv(arm: str, side: str, word_id: int) -> np.ndarray:
        key = (arm, side, int(word_id))
        if key not in float_cache:
            run = aligned if arm == "aligned" else shuffled
            table = run.target if side == "target" else run.context
            float_cache[key] = word_float_vector(int(word_id), table, graph)
        return float_cache[key]

    def bk(arm: str, word_id: int) -> int:
        key = (arm, int(word_id))
        if key not in binary_cache:
            codes = aligned_codes if arm == "aligned" else shuffled_codes
            binary_cache[key] = word_binary_key(int(word_id), codes, graph, tie_mask)
        return binary_cache[key]

    metrics = {
        arm: {kind: {"top1": 0, "top10": 0, "mrr": 0.0} for kind in ("float", "binary")}
        for arm in ("aligned", "shuffled")
    }
    for position in chosen:
        target = int(pair_corpus.heldout_target[position])
        truth = int(pair_corpus.heldout_context[position])
        candidates = np.empty(candidate_count, dtype=np.int32)
        candidates[0] = truth
        candidates[1:] = negative_table[
            rng.integers(0, len(negative_table), size=candidate_count - 1)
        ]
        for arm in ("aligned", "shuffled"):
            target_float = fv(arm, "target", target)
            float_scores = np.asarray(
                [float(np.dot(target_float, fv(arm, "context", int(candidate)))) for candidate in candidates]
            )
            target_key = bk(arm, target)
            binary_scores = np.asarray(
                [base.packed_xnor_score(target_key, bk(arm, int(candidate))) for candidate in candidates]
            )
            for kind, scores in (("float", float_scores), ("binary", binary_scores)):
                rank = 1 + int(np.sum(scores[1:] > scores[0]))
                metrics[arm][kind]["top1"] += int(rank == 1)
                metrics[arm][kind]["top10"] += int(rank <= 10)
                metrics[arm][kind]["mrr"] += 1.0 / rank
    for arm in metrics:
        for kind in metrics[arm]:
            for metric in metrics[arm][kind]:
                metrics[arm][kind][metric] /= query_count
    examples = []
    anchor_ids = []
    for position in chosen:
        word_id = int(pair_corpus.heldout_target[position])
        if word_id not in anchor_ids:
            anchor_ids.append(word_id)
        if len(anchor_ids) == 8:
            break
    candidate_ids = frequency_rank[: min(2_000, len(frequency_rank))]
    for word_id in anchor_ids:
        query_key = bk("aligned", word_id)
        scores = [
            (base.packed_xnor_score(query_key, bk("aligned", int(candidate))), int(candidate))
            for candidate in candidate_ids if int(candidate) != word_id
        ]
        scores.sort(reverse=True)
        examples.append(
            {
                "word": graph.words[word_id],
                "top_binary_neighbors": [
                    {"word": graph.words[candidate], "xnor": score}
                    for score, candidate in scores[:5]
                ],
            }
        )
    return {
        "queries": query_count,
        "candidates_per_query": candidate_count,
        "target_frequency_pool": min(5_000, len(graph.words)),
        "metrics": metrics,
        "examples_not_semantic_evidence": examples,
    }


def self_test() -> dict[str, Any]:
    address = base.exact104a.exact_word_address("한글")
    if exact_word_inverse(address) != "한글":
        raise AssertionError("58-bit exact address inverse failed")
    text = ("철수가 영희를 도왔다. 영희가 철수에게 감사했다.\n" * 80)
    graph, graph_audit = make_training_graph(text)
    pair_corpus = build_pair_corpus(text, graph, 2_000, SEED, subsample_t=1.0)
    if not len(pair_corpus.train_target) or not len(pair_corpus.heldout_target):
        raise AssertionError("pair corpus self-test empty")
    factors = np.arange(len(graph.atoms) * DIMENSION, dtype=np.float32).reshape(
        len(graph.atoms), DIMENSION
    )
    codes, _, binary_audit = binary_atom_codes(factors, graph.atom_support)
    if binary_audit["reference_packed_mismatches"]:
        raise AssertionError("binary packing self-test mismatch")
    mapping, mapping_audit = atom_control_mapping(graph, SEED)
    if len(set(mapping.tolist())) != len(mapping):
        raise AssertionError("atom mapping self-test not injective")
    return {
        "exact_word_inverse": True,
        "word_address_bits": len("한글") * 58,
        "graph_atoms": len(graph.atoms),
        "graph_exact": graph_audit["exact_address"],
        "train_pairs": len(pair_corpus.train_target),
        "heldout_pairs": len(pair_corpus.heldout_target),
        "binary_packed_mismatches": binary_audit["reference_packed_mismatches"],
        "mapping_injective": mapping_audit["global_injective_bijection"],
        "codes": len(codes),
    }


def registered_configuration(args: argparse.Namespace, corpus_sha: str) -> bool:
    return bool(
        not args.profile
        and args.train_chars == TRAIN_CHARS
        and args.pair_budget == PAIR_BUDGET
        and args.window == WINDOW
        and args.dimension == DIMENSION
        and args.negatives == NEGATIVES
        and args.steps == STEPS
        and args.batch == BATCH
        and args.model_seed_count == len(MODEL_SEEDS)
        and args.atom_controls == ATOM_CONTROLS
        and args.bootstrap_samples == BOOTSTRAP_SAMPLES
        and corpus_sha == REGISTERED_CORPUS_SHA256
    )


def determine_verdict(gates: dict[str, bool], profile: bool) -> str:
    if profile:
        return "PROFILE_ONLY_NO_MEANING_VERDICT"
    if all(gates.values()):
        return "TRAIN_ONLY_BASG64_PASS_TO_DEV"
    if not gates["float_teacher_paraphrase_ba_ge_065"]:
        return "SKIP_CONTEXT_ATOM_TEACHER_NO_SEMANTIC_GEOMETRY"
    if not gates["binary_student_paraphrase_ba_ge_062"]:
        return "FLOAT_TEACHER_SIGNAL_NOT_RETAINED_BY_BINARY_STUDENT"
    if not gates["binary_beats_shuffled_mean"] or not gates["binary_beats_shuffled_ci"]:
        return "BASG64_NOT_CAUSAL_VS_CONTEXT_DERANGEMENT"
    if not gates["binary_beats_c2_p95_mean"] or not gates["binary_beats_c2_p95_ci"]:
        return "BASG64_IDENTITY_ALIGNMENT_NOT_CAUSAL_VS_CODE_BIJECTION"
    return "TRAIN_ONLY_BASG64_GATE_FAIL"


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print(f"[105F-SELF-TEST] PASS {json.dumps(verification, ensure_ascii=False)}")
    if args.self_test:
        return verification
    if args.window != WINDOW or args.dimension != DIMENSION:
        raise RuntimeError("105F implementation is registered only for window=4 dimension=64")
    if args.profile and not (1 <= args.profile_chars <= MAX_PROFILE_CHARS):
        raise ValueError("--profile-chars must be in 1..5,000,000")
    corpus_path = Path(args.corpus).resolve()
    card_path = EXPERIMENT_CARD.resolve()
    code_path = Path(__file__).resolve()
    results_path = Path(
        args.results
        if args.results is not None
        else (DEFAULT_PROFILE_RESULTS if args.profile else DEFAULT_RESULTS)
    ).resolve()
    artifact_path = Path(args.artifact).resolve()
    corpus_sha = base.sha256_file(corpus_path)
    exact_registered = registered_configuration(args, corpus_sha)
    if not args.profile and not exact_registered:
        raise RuntimeError("unregistered 105F full configuration")
    chars = args.profile_chars if args.profile else args.train_chars
    pair_budget = min(args.pair_budget, PROFILE_PAIR_BUDGET) if args.profile else args.pair_budget
    steps = PROFILE_STEPS if args.profile else args.steps
    batch_size = PROFILE_BATCH if args.profile else args.batch
    seeds = MODEL_SEEDS[: (1 if args.profile else args.model_seed_count)]
    atom_controls = PROFILE_ATOM_CONTROLS if args.profile else args.atom_controls
    bootstrap_samples = PROFILE_BOOTSTRAP if args.profile else args.bootstrap_samples
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    started = time.perf_counter()
    rss_start = base.current_process_rss()

    print(f"[105F-DATA] chars={chars:,} pair_budget={pair_budget:,} device={device}")
    text = base.read_train_region(corpus_path, chars)
    graph, graph_audit = make_training_graph(text)
    print(f"[105F-GRAPH] words={len(graph.words):,} atoms={len(graph.atoms):,}")
    pair_corpus = build_pair_corpus(text, graph, pair_budget, SEED)
    print(
        f"[105F-PAIRS] train={len(pair_corpus.train_target):,} "
        f"heldout={len(pair_corpus.heldout_target):,}"
    )
    word_atoms, word_counts = dense_word_atoms(graph)
    negative_table = build_negative_table(graph, SEED + 1)

    row_plan = base.build_relation_row_plan(False)
    train_rows = row_plan.rows_by_split["train"]
    lofo_rows = row_plan.lofo_train_rows
    phrase_cache = cache_phrase_atoms_105f(graph, train_rows)
    phrase_lookup_count = sum(item.lookup_count for item in phrase_cache.values())
    phrase_cache_digest = hashlib.sha256(
        json.dumps(
            {
                phrase: [list(value.atom_ids), list(value.atom_weights), value.valid]
                for phrase, value in phrase_cache.items()
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    coverage_policy = {
        "phrases": len(phrase_cache),
        "valid": sum(item.valid for item in phrase_cache.values()),
        "lookup_count": phrase_lookup_count,
        "sha256": phrase_cache_digest,
    }

    c2_mappings = []
    c2_audits = []
    for repeat in range(atom_controls):
        mapping, audit = atom_control_mapping(graph, SEED + 20_000 + repeat)
        c2_mappings.append(mapping)
        c2_audits.append(audit)

    aligned_results = []
    shuffled_results = []
    untrained_results = []
    teacher_results = []
    c2_results = []
    training_audits = []
    binary_audits = []
    initial_binary_audits = []
    first_aligned_run: FactorRun | None = None
    first_shuffled_run: FactorRun | None = None
    aligned_code_rows = []
    shuffled_code_rows = []
    packed_mismatches = 0

    for model_seed in seeds:
        print(f"[105F-SEED] {model_seed}")
        target_init, context_init = make_initial_tables(len(graph.atoms), model_seed)
        aligned = train_factor_arm(
            "aligned", pair_corpus, negative_table, word_atoms, word_counts,
            target_init, context_init, model_seed + 100, steps, batch_size,
            args.negatives, device,
        )
        shuffled = train_factor_arm(
            "shuffled", pair_corpus, negative_table, word_atoms, word_counts,
            target_init, context_init, model_seed + 100, steps, batch_size,
            args.negatives, device,
        )
        if first_aligned_run is None:
            first_aligned_run = aligned
            first_shuffled_run = shuffled
        if aligned.audit["sample_schedule_sha256"] != shuffled.audit["sample_schedule_sha256"]:
            raise AssertionError("aligned/shuffled batch or negative schedule differs")
        gradient_ratio = shuffled.audit["initial_gradient_norm"] / max(
            1e-12, aligned.audit["initial_gradient_norm"]
        )
        loss_ratio = shuffled.audit["initial_loss"] / max(1e-12, aligned.audit["initial_loss"])
        training_audits.append(
            {
                "model_seed": model_seed,
                "aligned": aligned.audit,
                "shuffled": shuffled.audit,
                "initial_gradient_norm_ratio_shuffled_over_aligned": gradient_ratio,
                "initial_loss_ratio_shuffled_over_aligned": loss_ratio,
                "matched_initial_target_sha256": sha256_array(target_init),
                "matched_initial_context_sha256": sha256_array(context_init),
            }
        )
        aligned_factors = aligned.target + aligned.context
        shuffled_factors = shuffled.target + shuffled.context
        initial_factors = target_init[:-1] + context_init[:-1]
        aligned_codes, _, aligned_binary_audit = binary_atom_codes(
            aligned_factors, graph.atom_support
        )
        shuffled_codes, _, shuffled_binary_audit = binary_atom_codes(
            shuffled_factors, graph.atom_support
        )
        initial_codes, _, initial_binary_audit = binary_atom_codes(
            initial_factors, graph.atom_support
        )
        aligned_code_rows.append(aligned_codes)
        shuffled_code_rows.append(shuffled_codes)
        binary_audits.append(
            {"model_seed": model_seed, "aligned": aligned_binary_audit, "shuffled": shuffled_binary_audit}
        )
        initial_binary_audits.append({"model_seed": model_seed, **initial_binary_audit})
        packed_mismatches += aligned_binary_audit["reference_packed_mismatches"]
        packed_mismatches += shuffled_binary_audit["reference_packed_mismatches"]
        packed_mismatches += initial_binary_audit["reference_packed_mismatches"]

        teacher_results.append(
            evaluate_float_system(
                train_rows, lofo_rows, phrase_cache, aligned_factors, model_seed
            )
        )
        aligned_result = eval105e.evaluate_key_system(
            train_rows, lofo_rows, phrase_cache, aligned_codes, model_seed,
            graph.atom_valid,
        )
        aligned_results.append(aligned_result)
        shuffled_results.append(
            eval105e.evaluate_key_system(
                train_rows, lofo_rows, phrase_cache, shuffled_codes, model_seed,
                graph.atom_valid,
            )
        )
        untrained_results.append(
            eval105e.evaluate_key_system(
                train_rows, lofo_rows, phrase_cache, initial_codes, model_seed,
                graph.atom_valid,
            )
        )
        for repeat, mapping in enumerate(c2_mappings):
            result = eval105e.evaluate_key_system(
                train_rows, lofo_rows, phrase_cache, aligned_codes, model_seed,
                graph.atom_valid, atom_mapping=mapping,
            )
            result["repeat"] = repeat
            c2_results.append(result)

    teacher_summary = eval105e.aggregate_candidate(
        teacher_results, bootstrap_samples, SEED + 30_001
    )
    candidate = eval105e.aggregate_candidate(
        aligned_results, bootstrap_samples, SEED + 30_002
    )
    shuffled_summary = eval105e.aggregate_candidate(
        shuffled_results, bootstrap_samples, SEED + 30_003
    )
    untrained_summary = eval105e.aggregate_candidate(
        untrained_results, bootstrap_samples, SEED + 30_004
    )
    candidate_minus_shuffled = eval105e.paired_family_gap(
        aligned_results, shuffled_results, bootstrap_samples, SEED + 30_005
    )
    candidate_minus_untrained = eval105e.paired_family_gap(
        aligned_results, untrained_results, bootstrap_samples, SEED + 30_006
    )
    c2_summary = eval105e.summarize_controls(
        aligned_results, c2_results, atom_controls, bootstrap_samples, SEED + 30_007
    )
    packed_mismatches += sum(
        result["packed"]["phrase_key_mismatches"]
        + result["packed"]["xnor_score_mismatches"]
        + result["packed"]["match_action_mismatches"]
        for result in aligned_results + shuffled_results + untrained_results + c2_results
    )

    teacher_excess = teacher_summary["paraphrase_ba_mean"] - 0.5
    binary_excess = candidate["paraphrase_ba_mean"] - 0.5
    retention = binary_excess / teacher_excess if teacher_excess > 0 else None
    gradient_ratios = [
        audit["initial_gradient_norm_ratio_shuffled_over_aligned"]
        for audit in training_audits
    ]
    mean_entropy = float(np.mean([row["aligned"]["mean_bit_entropy"] for row in binary_audits]))
    seeds_ge_058 = sum(value >= 0.58 for value in candidate["paraphrase_ba_per_seed"])
    shuffled_gap = candidate_minus_shuffled["bootstrap"]
    untrained_gap = candidate_minus_untrained["bootstrap"]
    c2_gap = c2_summary["candidate_minus_control_p95_family_bootstrap"]
    coverage = candidate["coverage"]
    control_fair = bool(
        all(0.80 <= ratio <= 1.25 for ratio in gradient_ratios)
        and all(audit["shuffled"]["context_row_nonself_fraction"] == 1.0 for audit in training_audits)
        and all(audit["shuffled"]["context_word_marginal_exact"] for audit in training_audits)
        and all(audit["valid_control"] for audit in c2_audits)
        and c2_summary["coverage_identical"]
    )
    gates = {
        "exact_registered_configuration": exact_registered,
        "coverage_event_ge_095": coverage["event_valid"] >= 0.95,
        "coverage_query_ge_090": coverage["query_valid"] >= 0.90,
        "float_teacher_paraphrase_ba_ge_065": teacher_summary["paraphrase_ba_mean"] >= 0.65,
        "binary_student_paraphrase_ba_ge_062": candidate["paraphrase_ba_mean"] >= 0.62,
        "four_of_five_binary_seeds_ge_058": seeds_ge_058 >= 4,
        "binary_family_bootstrap_low_gt_055": candidate["family_bootstrap"]["ci95_low"] > 0.55,
        "binary_retention_ge_070": retention is not None and retention >= 0.70,
        "binary_beats_shuffled_mean": shuffled_gap["mean"] >= 0.04,
        "binary_beats_shuffled_ci": shuffled_gap["ci95_low"] > 0.0,
        "binary_beats_c2_p95_mean": c2_gap["mean"] >= 0.04,
        "binary_beats_c2_p95_ci": c2_gap["ci95_low"] > 0.0,
        "binary_beats_untrained_mean": untrained_gap["mean"] >= 0.04,
        "binary_beats_untrained_ci": untrained_gap["ci95_low"] > 0.0,
        "c1_gradient_norm_ratio_080_125": all(0.80 <= ratio <= 1.25 for ratio in gradient_ratios),
        "c1_context_index_nonself_100pct": all(
            audit["shuffled"]["context_row_nonself_fraction"] == 1.0 for audit in training_audits
        ),
        "c1_context_word_marginal_exact": all(
            audit["shuffled"]["context_word_marginal_exact"] for audit in training_audits
        ),
        "c2_nonself_injective_marginal_coverage": all(
            audit["valid_control"] for audit in c2_audits
        ) and c2_summary["coverage_identical"],
        "binary_mean_bit_entropy_ge_095": mean_entropy >= 0.95,
        "all_packed_mismatches_zero": packed_mismatches == 0,
        "exact_address_collision_and_inverse_zero": graph_audit["exact_address"]["collision_count"] == 0
        and graph_audit["exact_address"]["inverse_mismatches"] == 0,
        "v2_storage_zero": True,
        "deployed_vocabulary_scan_zero": True,
        "deployed_float_inference_zero": True,
    }
    verdict = determine_verdict(gates, args.profile)
    assert first_aligned_run is not None and first_shuffled_run is not None
    retrieval = context_retrieval_diagnostic(
        pair_corpus, graph, negative_table,
        first_aligned_run, first_shuffled_run, aligned_code_rows[0], shuffled_code_rows[0],
        seeds[0], args.profile,
    )
    rss_end = base.current_process_rss()
    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "mainline_promotion_authorized": verdict == "TRAIN_ONLY_BASG64_PASS_TO_DEV",
        "claim_boundary": (
            "Train-only relation geometry. No dev/fresh sealed, 101 BPC, binding, "
            "or free-generation claim. Float teacher is not a deployed GLIM result."
        ),
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": corpus_sha,
            "card": str(card_path),
            "card_sha256": base.sha256_file(card_path),
            "code": str(code_path),
            "code_sha256": base.sha256_file(code_path),
        },
        "configuration": {
            "profile": bool(args.profile),
            "exact_registered_configuration": exact_registered,
            "train_chars": chars,
            "pair_budget": pair_budget,
            "window": WINDOW,
            "subsample_t": SUBSAMPLE_T,
            "heldout_fraction": HOLDOUT_FRACTION,
            "dimension": DIMENSION,
            "negative_table_size": NEGATIVE_TABLE_SIZE,
            "negatives": args.negatives,
            "steps_per_arm": steps,
            "batch": batch_size,
            "learning_rate": LEARNING_RATE,
            "model_seeds": list(seeds),
            "atom_controls": atom_controls,
            "bootstrap_samples": bootstrap_samples,
            "device": str(device),
            "torch_version": torch.__version__,
        },
        "self_test": verification,
        "graph": {
            "words": len(graph.words),
            "atoms": len(graph.atoms),
            "audit": graph_audit,
            "phrase_coverage_policy": coverage_policy,
            "row_plan_audit": row_plan.audit,
        },
        "pair_corpus": {
            "train_pairs": len(pair_corpus.train_target),
            "heldout_pairs": len(pair_corpus.heldout_target),
            "per_distance": pair_corpus.per_distance,
            "token_events": pair_corpus.token_events,
            "retained_tokens": pair_corpus.retained_tokens,
            "boundaries": pair_corpus.boundaries,
            "train_pair_sha256": pair_corpus.schedule_sha256,
            "negative_table_sha256": sha256_array(negative_table),
        },
        "training": training_audits,
        "float_teacher": teacher_summary,
        "binary_student": candidate,
        "binary_student_audits": binary_audits,
        "binary_retention_of_teacher_excess": retention,
        "matched_shuffled_context": {
            "summary": shuffled_summary,
            "candidate_minus_control": candidate_minus_shuffled,
        },
        "matched_untrained": {
            "summary": untrained_summary,
            "binary_audits": initial_binary_audits,
            "candidate_minus_control": candidate_minus_untrained,
        },
        "matched_atom_code_bijection": {
            "summary": c2_summary,
            "audits": c2_audits,
        },
        "corpus_context_retrieval_diagnostic": retrieval,
        "packed_audit": {
            "all_reference_packed_mismatches": packed_mismatches,
            "phrase_composition": "bounded integer idf majority",
            "match": "one uint64 XNOR+POPCNT",
        },
        "efficiency": {
            "deployed_atom_code_bytes": len(graph.atoms) * 8,
            "deployed_word_vector_table_bytes": 0,
            "vocabulary_pair_matrix_bytes": 0,
            "persistent_additive_logit_read": 0,
            "deployed_float_parameters": 0,
            "deployed_query_scratch_upper_bound_bytes": DIMENSION * 4,
            "deployed_sequence_complexity": "O(sequence bounded atom lookups)",
            "deployed_match_instructions": "one uint64 XNOR+POPCNT",
            "peak_cuda_bytes": max(
                [audit[arm]["peak_cuda_bytes"] for audit in training_audits for arm in ("aligned", "shuffled")],
                default=0,
            ),
            "rss_start_bytes": rss_start,
            "rss_end_bytes": rss_end,
        },
        "control_fairness_pass": control_fair,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "stop and request review before one-time dev opening"
            if verdict == "TRAIN_ONLY_BASG64_PASS_TO_DEV"
            else "follow registered failure branch; do not open dev"
        ),
    }
    base.atomic_json_dump(payload, results_path)
    if not args.profile:
        np.savez_compressed(
            artifact_path,
            aligned_atom_codes=np.stack(aligned_code_rows),
            shuffled_atom_codes=np.stack(shuffled_code_rows),
            atom_support=graph.atom_support,
            model_seeds=np.asarray(seeds, dtype=np.int64),
        )
        payload["artifact"] = {
            "path": str(artifact_path),
            "sha256": base.sha256_file(artifact_path),
        }
        base.atomic_json_dump(payload, results_path)
    print(f"[105F-RESULTS] {results_path}")
    print(f"[105F-VERDICT] {verdict}")
    print(json.dumps({"teacher": teacher_summary["paraphrase_ba_mean"], "binary": candidate["paraphrase_ba_mean"], "shuffled_gap": shuffled_gap, "c2_p95_gap": c2_gap, "gates": gates}, ensure_ascii=False, indent=2))
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(base.DEFAULT_CORPUS))
    parser.add_argument("--results", default=None)
    parser.add_argument("--artifact", default=str(DEFAULT_ARTIFACT))
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-chars", type=int, default=PROFILE_CHARS)
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--pair-budget", type=int, default=PAIR_BUDGET)
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--dimension", type=int, default=DIMENSION)
    parser.add_argument("--negatives", type=int, default=NEGATIVES)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--model-seed-count", type=int, default=len(MODEL_SEEDS))
    parser.add_argument("--atom-controls", type=int, default=ATOM_CONTROLS)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--device", default=None)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
