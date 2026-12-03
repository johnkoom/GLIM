#!/usr/bin/env python3
"""GLIM3 112A: label-free bounded binary sense cells on frozen 105B transitions."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable
import zipfile

import numpy as np
import torch

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as exact104a
import GLIM3_111A_J25_WSD_REPECHAGE_LOCAL as a111


CODE_VERSION = "GLIM3_112A_UNSUPERVISED_BINARY_SENSE_CELLS_LOCAL"
CARD_PATH = Path("GLIM3_112A_실험카드.md")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_ARCHIVE = Path(
    r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip"
)
DEFAULT_RESULTS = Path("glim3_112a_unsupervised_binary_sense_cells_results.json")

SEED = 112_101
SPLIT_SALT = "GLIM3_112A_DOCUMENT_FOLD"
FOLDS = 5
MAX_PAIRS = 1_024
MAX_PAIRS_PER_GROUP_FOLD = 4
MAX_TRAIN_PER_FORM_FOLD = 16
MAX_CELLS = 4
KMODES_PASSES = 3
MIN_PAIRS = 512
MIN_GROUPS = 128
CONTROL_REPEATS = 32
BOOTSTRAP_REPEATS = 2_000
LEFT_CHARS = a111.LEFT_CHARS
RIGHT_CHARS = a111.RIGHT_CHARS
BATCH_SIZE = 64
STATE_DIM = 512
BITS_PER_CHANNEL = 6
SIGNATURE_BITS = STATE_DIM * BITS_PER_CHANNEL
PRIMARY = "105b_transition_q3_bits"
BASELINE = "101_endpoint_q3_bits"


@dataclass(frozen=True)
class Occurrence:
    uid: str
    document_id: str
    fold: int
    source: str
    form: str
    pos: str
    sense: str
    sentence_length: int
    actual: str

    @property
    def group(self) -> tuple[str, str, str]:
        return self.form, self.pos, self.source


@dataclass(frozen=True)
class Pair:
    fold: int
    group: tuple[str, str, str]
    anchor: str
    positive: str
    negative: str


@dataclass
class CellBank:
    prototypes: np.ndarray
    counters: np.ndarray
    support: np.ndarray
    seed_indices: list[int]


def stable_int(*parts: str) -> int:
    body = "\x1f".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(body).digest()[:8], "big")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def document_fold(document_id: str) -> int:
    return stable_int(SPLIT_SALT, document_id) % FOLDS


def collect_occurrences(
    archive_path: Path, char_to_id: dict[str, int]
) -> tuple[list[Occurrence], dict[str, Any]]:
    rows: list[Occurrence] = []
    documents: set[str] = set()
    counts: dict[str, int] = defaultdict(int)
    with zipfile.ZipFile(archive_path) as archive:
        entries = sorted(
            entry for entry in archive.namelist() if entry.lower().endswith(".json")
        )
        for entry_name in entries:
            source = Path(entry_name).name[:1]
            payload = json.loads(archive.read(entry_name).decode("utf-8-sig"))
            for document in payload.get("document", []):
                document_id = str(document.get("id", ""))
                fold = document_fold(document_id)
                documents.add(document_id)
                for sentence_index, sentence in enumerate(document.get("sentence", [])):
                    text = str(sentence.get("form", ""))
                    for wsd_index, item in enumerate(sentence.get("WSD", [])):
                        counts["raw_wsd"] += 1
                        form = str(item.get("form", ""))
                        pos = str(item.get("pos", ""))
                        sense = str(item.get("sense_id", ""))
                        begin = int(item.get("begin", -1))
                        end = int(item.get("end", -1))
                        if not (2 <= len(form) <= 8):
                            counts["excluded_length"] += 1
                            continue
                        if not (0 <= begin < end <= len(text)) or text[begin:end] != form:
                            counts["excluded_bad_span"] += 1
                            continue
                        actual, _ = a111.padded_window(text, begin, end)
                        if any(character not in char_to_id for character in actual):
                            counts["excluded_oov"] += 1
                            continue
                        if sense == "888":
                            counts["unknown_888_retained_for_training"] += 1
                        uid = f"{document_id}:{sentence_index}:{wsd_index}:{begin}:{end}"
                        rows.append(
                            Occurrence(
                                uid=uid,
                                document_id=document_id,
                                fold=fold,
                                source=source,
                                form=form,
                                pos=pos,
                                sense=sense,
                                sentence_length=len(text),
                                actual=actual,
                            )
                        )
    fold_counts = {
        str(fold): sum(row.fold == fold for row in rows) for fold in range(FOLDS)
    }
    return rows, {
        **dict(counts),
        "documents": len(documents),
        "eligible_occurrences": len(rows),
        "fold_occurrences": fold_counts,
    }


def choose_nearest(
    anchor: Occurrence, candidates: Iterable[Occurrence], salt: str
) -> Occurrence | None:
    valid = [row for row in candidates if row.document_id != anchor.document_id]
    if not valid:
        return None
    valid.sort(
        key=lambda row: (
            abs(row.sentence_length - anchor.sentence_length),
            stable_int(salt, anchor.uid, row.uid),
        )
    )
    return valid[0]


def build_crossfit_pairs(
    occurrences: list[Occurrence], max_pairs: int
) -> tuple[list[Pair], dict[str, Any]]:
    grouped: dict[
        tuple[int, tuple[str, str, str]], dict[str, list[Occurrence]]
    ] = defaultdict(lambda: defaultdict(list))
    training_support: dict[tuple[int, str], int] = {}
    by_form_fold: dict[tuple[str, int], int] = defaultdict(int)
    for row in occurrences:
        by_form_fold[(row.form, row.fold)] += 1
        if row.sense != "888":
            grouped[(row.fold, row.group)][row.sense].append(row)
    forms = {row.form for row in occurrences}
    total_by_form = {
        form: sum(count for (candidate, _), count in by_form_fold.items() if candidate == form)
        for form in forms
    }
    for form in forms:
        for fold in range(FOLDS):
            training_support[(fold, form)] = total_by_form[form] - by_form_fold[(form, fold)]

    pair_buckets: dict[tuple[int, tuple[str, str, str]], list[Pair]] = {}
    eligible_group_folds = 0
    for (fold, group), by_sense in sorted(grouped.items()):
        if training_support[(fold, group[0])] < MAX_CELLS:
            continue
        live = {
            sense: sorted(rows, key=lambda row: stable_int("eval-row", row.uid))
            for sense, rows in by_sense.items()
            if len({row.document_id for row in rows}) >= 2
        }
        if len(live) < 2:
            continue
        eligible_group_folds += 1
        bucket: list[Pair] = []
        for sense, anchors in sorted(live.items()):
            negatives = [
                row for other_sense, values in live.items()
                if other_sense != sense for row in values
            ]
            for anchor in anchors:
                positive = choose_nearest(anchor, live[sense], "positive")
                negative = choose_nearest(anchor, negatives, "negative")
                if positive is None or negative is None:
                    continue
                if positive.document_id == negative.document_id:
                    alternatives = [
                        row for row in negatives
                        if row.document_id
                        not in {anchor.document_id, positive.document_id}
                    ]
                    replacement = choose_nearest(anchor, alternatives, "negative-2")
                    if replacement is not None:
                        negative = replacement
                if len(
                    {
                        anchor.document_id,
                        positive.document_id,
                        negative.document_id,
                    }
                ) != 3:
                    continue
                bucket.append(
                    Pair(fold, group, anchor.uid, positive.uid, negative.uid)
                )
        bucket.sort(
            key=lambda pair: stable_int(
                "bucket", str(pair.fold), pair.anchor, pair.positive, pair.negative
            )
        )
        if bucket:
            pair_buckets[(fold, group)] = bucket[:MAX_PAIRS_PER_GROUP_FOLD]

    # Round-robin prevents high-frequency groups from consuming the global cap.
    selected: list[Pair] = []
    keys = sorted(
        pair_buckets,
        key=lambda key: stable_int("group-fold", str(key[0]), *key[1]),
    )
    for rank in range(MAX_PAIRS_PER_GROUP_FOLD):
        for key in keys:
            bucket = pair_buckets[key]
            if rank < len(bucket):
                selected.append(bucket[rank])
                if len(selected) >= max_pairs:
                    break
        if len(selected) >= max_pairs:
            break
    by_uid = {row.uid: row for row in occurrences}
    same_group = all(
        by_uid[pair.anchor].group
        == by_uid[pair.positive].group
        == by_uid[pair.negative].group
        == pair.group
        for pair in selected
    )
    same_fold = all(
        by_uid[pair.anchor].fold
        == by_uid[pair.positive].fold
        == by_uid[pair.negative].fold
        == pair.fold
        for pair in selected
    )
    documents_disjoint = all(
        len(
            {
                by_uid[pair.anchor].document_id,
                by_uid[pair.positive].document_id,
                by_uid[pair.negative].document_id,
            }
        )
        == 3
        for pair in selected
    )
    return selected, {
        "eligible_group_folds_before_cap": eligible_group_folds,
        "scored_pairs": len(selected),
        "scored_group_folds": len({(pair.fold, pair.group) for pair in selected}),
        "scored_groups": len({pair.group for pair in selected}),
        "scored_forms": len({pair.group[0] for pair in selected}),
        "same_surface_pos_source_fraction": 1.0 if same_group else 0.0,
        "same_fold_fraction": 1.0 if same_fold else 0.0,
        "three_document_disjoint_fraction": 1.0 if documents_disjoint else 0.0,
    }


def select_training_and_evaluation_rows(
    occurrences: list[Occurrence], pairs: list[Pair]
) -> tuple[list[Occurrence], dict[tuple[int, str], list[str]], dict[str, Any]]:
    by_uid = {row.uid: row for row in occurrences}
    by_form: dict[str, list[Occurrence]] = defaultdict(list)
    for row in occurrences:
        by_form[row.form].append(row)
    bank_keys = sorted({(pair.fold, pair.group[0]) for pair in pairs})
    training_uids: dict[tuple[int, str], list[str]] = {}
    selected_uids = {
        uid for pair in pairs for uid in (pair.anchor, pair.positive, pair.negative)
    }
    for fold, form in bank_keys:
        candidates = [row for row in by_form[form] if row.fold != fold]
        candidates.sort(
            key=lambda row: stable_int("train-without-sense", str(fold), form, row.uid)
        )
        chosen = candidates[:MAX_TRAIN_PER_FORM_FOLD]
        training_uids[(fold, form)] = [row.uid for row in chosen]
        selected_uids.update(row.uid for row in chosen)
    selected_rows = [by_uid[uid] for uid in sorted(selected_uids)]
    training_senses = [
        by_uid[uid].sense for values in training_uids.values() for uid in values
    ]
    return selected_rows, training_uids, {
        "bank_keys": len(bank_keys),
        "unique_encoded_rows": len(selected_rows),
        "training_references": sum(len(values) for values in training_uids.values()),
        "training_unknown_888_references": sum(sense == "888" for sense in training_senses),
        "sense_used_by_training_algorithm": False,
    }


def int6_bitplanes(values: np.ndarray) -> np.ndarray:
    values_i16 = values.astype(np.int16, copy=False)
    encoded = np.bitwise_and(values_i16, 63).astype(np.uint8)
    shifts = np.arange(BITS_PER_CHANNEL, dtype=np.uint8)
    return ((encoded[..., None] >> shifts) & 1).reshape(len(values), -1).astype(np.bool_)


@torch.inference_mode()
def encode_representations(
    model: torch.nn.Module,
    occurrences: list[Occurrence],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    endpoint_q3 = np.zeros((len(occurrences), STATE_DIM), dtype=np.int8)
    transition_q3 = np.zeros_like(endpoint_q3)
    groups: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(occurrences):
        groups[len(row.form)].append(index)
    batches = 0
    fixed_grid_mismatches = 0
    completed = 0
    started = time.perf_counter()
    for form_length, indices in sorted(groups.items()):
        end_index = LEFT_CHARS + form_length - 1
        for offset in range(0, len(indices), BATCH_SIZE):
            selected = indices[offset : offset + BATCH_SIZE]
            actual_ids = [
                [char_to_id[character] for character in occurrences[index].actual]
                for index in selected
            ]
            ids = torch.as_tensor(actual_ids, dtype=torch.long, device=device)
            with gen.autocast_context(device):
                _, states = model(ids, return_states=True)
            scaled = states.float() * 8.0
            fixed_grid_mismatches += int(
                (scaled != torch.round(scaled)).sum().cpu()
            )
            quantized = torch.round(scaled).clamp(-32, 31).to(torch.int16)
            endpoint = quantized[:, end_index]
            before = quantized[:, LEFT_CHARS - 1]
            transition = torch.floor_divide(endpoint - before, 2).clamp(-32, 31)
            endpoint_q3[selected] = endpoint.cpu().numpy().astype(np.int8)
            transition_q3[selected] = transition.cpu().numpy().astype(np.int8)
            batches += 1
            completed += len(selected)
            if batches % 20 == 0 or completed == len(occurrences):
                print(
                    f"[112A-STATE] batches={batches} "
                    f"rows={completed:,}/{len(occurrences):,}"
                )
            del ids, states, scaled, quantized, endpoint, before, transition
    arms = {
        BASELINE: int6_bitplanes(endpoint_q3),
        PRIMARY: int6_bitplanes(transition_q3),
    }
    return arms, {
        "rows": len(occurrences),
        "batches": batches,
        "seconds": time.perf_counter() - started,
        "fixed_grid_mismatches": fixed_grid_mismatches,
        "arm_bits": {name: int(values.shape[1]) for name, values in arms.items()},
        "actual_only_forward": True,
    }


def similarities(rows: np.ndarray, prototypes: np.ndarray) -> np.ndarray:
    return np.sum(rows[:, None, :] == prototypes[None, :, :], axis=2, dtype=np.int32)


def fit_cell_bank(
    signatures: np.ndarray,
    train_indices: list[int],
    reverse_order: bool = False,
) -> CellBank:
    if not train_indices:
        raise ValueError("empty cell-bank training set")
    order = list(train_indices)
    if reverse_order:
        order.reverse()
    target_cells = min(MAX_CELLS, len(order))
    seeds = [order[0]]
    while len(seeds) < target_cells:
        candidate_indices = [index for index in order if index not in seeds]
        candidate_rows = signatures[candidate_indices]
        seed_rows = signatures[seeds]
        nearest_similarity = similarities(candidate_rows, seed_rows).max(axis=1)
        selected_position = int(np.argmin(nearest_similarity))
        seeds.append(candidate_indices[selected_position])
    prototypes = signatures[seeds].copy()
    counters = np.where(prototypes, 1, -1).astype(np.int8)
    support = np.ones(len(seeds), dtype=np.int32)
    rows = signatures[order]
    for _ in range(KMODES_PASSES):
        assigned = np.argmax(similarities(rows, prototypes), axis=1)
        next_prototypes = prototypes.copy()
        next_counters = np.zeros_like(counters)
        next_support = np.zeros_like(support)
        bipolar = np.where(rows, 1, -1).astype(np.int16)
        for cell in range(len(seeds)):
            selected = bipolar[assigned == cell]
            next_support[cell] = len(selected)
            if len(selected) == 0:
                next_counters[cell] = counters[cell]
                continue
            summed = selected.sum(axis=0)
            clipped = np.clip(summed, -31, 31).astype(np.int8)
            next_counters[cell] = clipped
            positive = clipped > 0
            tied = clipped == 0
            positive[tied] = prototypes[cell, tied]
            next_prototypes[cell] = positive
        prototypes = next_prototypes
        counters = next_counters
        support = next_support
    return CellBank(prototypes, counters, support, seeds)


def assign_cells(
    signatures: np.ndarray, indices: list[int], bank: CellBank
) -> tuple[np.ndarray, int]:
    rows = signatures[indices]
    reference_scores = similarities(rows, bank.prototypes)
    assignments = np.argmax(reference_scores, axis=1).astype(np.int16)
    packed_rows = np.packbits(rows, axis=1, bitorder="little")
    packed_prototypes = np.packbits(bank.prototypes, axis=1, bitorder="little")
    packed_scores = np.zeros_like(reference_scores)
    for row_index in range(len(rows)):
        xor = np.bitwise_xor(packed_prototypes, packed_rows[row_index])
        different = np.unpackbits(xor, axis=1, bitorder="little").sum(axis=1)
        packed_scores[row_index] = SIGNATURE_BITS - different
    packed_assignments = np.argmax(packed_scores, axis=1).astype(np.int16)
    mismatches = int(np.sum(assignments != packed_assignments))
    return assignments, mismatches


def build_assignments(
    signatures: np.ndarray,
    occurrences: list[Occurrence],
    training_uids: dict[tuple[int, str], list[str]],
    pairs: list[Pair],
    reverse_order: bool = False,
) -> tuple[dict[tuple[int, str, str], int], dict[str, Any], dict[tuple[int, str], CellBank]]:
    uid_to_index = {row.uid: index for index, row in enumerate(occurrences)}
    eval_uids: dict[tuple[int, str], set[str]] = defaultdict(set)
    for pair in pairs:
        key = (pair.fold, pair.group[0])
        eval_uids[key].update((pair.anchor, pair.positive, pair.negative))
    assignments: dict[tuple[int, str, str], int] = {}
    banks: dict[tuple[int, str], CellBank] = {}
    packed_mismatches = 0
    empty_cells = 0
    cell_support = []
    for key in sorted(training_uids):
        train_indices = [uid_to_index[uid] for uid in training_uids[key]]
        bank = fit_cell_bank(signatures, train_indices, reverse_order)
        banks[key] = bank
        test_uids = sorted(eval_uids[key])
        test_indices = [uid_to_index[uid] for uid in test_uids]
        assigned, mismatches = assign_cells(signatures, test_indices, bank)
        packed_mismatches += mismatches
        for uid, cell in zip(test_uids, assigned.tolist()):
            assignments[(key[0], key[1], uid)] = int(cell)
        empty_cells += int(np.sum(bank.support == 0))
        cell_support.extend(bank.support.tolist())
    return assignments, {
        "banks": len(banks),
        "cells": sum(len(bank.prototypes) for bank in banks.values()),
        "empty_training_cells": empty_cells,
        "packed_assignment_mismatches": packed_mismatches,
        "mean_training_cell_support": float(np.mean(cell_support)),
        "max_abs_counter": max(
            int(np.max(np.abs(bank.counters.astype(np.int16))))
            for bank in banks.values()
        ),
    }, banks


def pair_metrics(
    assignments: dict[tuple[int, str, str], int],
    pairs: list[Pair],
) -> tuple[dict[str, float], dict[tuple[str, str, str], list[float]]]:
    same_sense_co_cell = []
    different_sense_separated = []
    outcomes = []
    by_group: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for pair in pairs:
        form = pair.group[0]
        anchor = assignments[(pair.fold, form, pair.anchor)]
        positive = assignments[(pair.fold, form, pair.positive)]
        negative = assignments[(pair.fold, form, pair.negative)]
        positive_same = float(anchor == positive)
        negative_separated = float(anchor != negative)
        outcome = 0.5 * (positive_same + negative_separated)
        same_sense_co_cell.append(positive_same)
        different_sense_separated.append(negative_separated)
        outcomes.append(outcome)
        by_group[pair.group].append(outcome)
    return {
        "balanced_accuracy": float(np.mean(outcomes)),
        "paired_preference": float(np.mean(outcomes)),
        "same_sense_co_cell": float(np.mean(same_sense_co_cell)),
        "different_sense_separated": float(np.mean(different_sense_separated)),
    }, by_group


def cluster_bootstrap(
    by_group: dict[tuple[str, str, str], list[float]], seed: int
) -> dict[str, float]:
    keys = sorted(by_group)
    values = [np.asarray(by_group[key], dtype=np.float64) for key in keys]
    rng = np.random.default_rng(seed)
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        selected = rng.integers(0, len(values), size=len(values))
        merged = np.concatenate([values[index] for index in selected])
        samples[repeat] = merged.mean()
    return {
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
    }


def dominance_metrics(
    assignments: dict[tuple[int, str, str], int], pairs: list[Pair]
) -> dict[str, float]:
    grouped: dict[tuple[int, str], set[str]] = defaultdict(set)
    for pair in pairs:
        key = (pair.fold, pair.group[0])
        grouped[key].update((pair.anchor, pair.positive, pair.negative))
    dominant = []
    used = []
    for (fold, form), uids in grouped.items():
        cells = np.asarray(
            [assignments[(fold, form, uid)] for uid in sorted(uids)], dtype=np.int16
        )
        counts = np.bincount(cells, minlength=MAX_CELLS)
        dominant.append(float(counts.max() / counts.sum()))
        used.append(float(np.sum(counts > 0)))
    return {
        "median_dominant_cell_fraction": float(np.median(dominant)),
        "mean_used_test_cells": float(np.mean(used)),
        "banks_with_single_test_cell_fraction": float(np.mean(np.asarray(used) == 1.0)),
    }


def deranged_assignment_control(
    base_assignments: dict[tuple[int, str, str], int],
    pairs: list[Pair],
    seed: int,
) -> tuple[dict[tuple[int, str, str], int], dict[str, Any]]:
    groups: dict[tuple[int, tuple[str, str, str]], set[str]] = defaultdict(set)
    for pair in pairs:
        groups[(pair.fold, pair.group)].update(
            (pair.anchor, pair.positive, pair.negative)
        )
    output = dict(base_assignments)
    rng = np.random.default_rng(seed)
    changed = 0
    total = 0
    for (fold, group), uid_set in groups.items():
        uids = sorted(uid_set)
        if len(uids) < 2:
            continue
        order = np.asarray(uids, dtype=object)[rng.permutation(len(uids))].tolist()
        shifted = order[1:] + order[:1]
        form = group[0]
        for target_uid, source_uid in zip(order, shifted):
            old = base_assignments[(fold, form, target_uid)]
            new = base_assignments[(fold, form, source_uid)]
            output[(fold, form, target_uid)] = new
            changed += int(old != new)
            total += 1
    return output, {
        "assignment_value_changed_fraction": float(changed / max(1, total)),
        "rows_considered": total,
        "histogram_preserved_within_group": True,
    }


def order_stability(
    normal: dict[tuple[int, str, str], int],
    reverse: dict[tuple[int, str, str], int],
    pairs: list[Pair],
) -> float:
    agreements = []
    for pair in pairs:
        form = pair.group[0]
        normal_anchor = normal[(pair.fold, form, pair.anchor)]
        reverse_anchor = reverse[(pair.fold, form, pair.anchor)]
        for uid in (pair.positive, pair.negative):
            normal_relation = normal_anchor == normal[(pair.fold, form, uid)]
            reverse_relation = reverse_anchor == reverse[(pair.fold, form, uid)]
            agreements.append(normal_relation == reverse_relation)
    return float(np.mean(agreements))


def exact_address_audit(occurrences: list[Occurrence]) -> dict[str, Any]:
    address_to_form: dict[bytes, str] = {}
    collisions = 0
    for form in sorted({row.form for row in occurrences}):
        address = exact104a.exact_word_address(form)
        prior = address_to_form.get(address)
        if prior is not None and prior != form:
            collisions += 1
        address_to_form[address] = form
    return {
        "unique_forms": len(address_to_form),
        "collisions": collisions,
        "bits_per_syllable": exact104a.glim.TOTAL_BITS,
    }


def self_test() -> dict[str, Any]:
    source = np.asarray([[-32, -1, 0, 1, 31]], dtype=np.int8)
    bits = int6_bitplanes(source)
    if bits.shape != (1, 30):
        raise AssertionError("int6 bitplane width")
    if int(bits.sum()) != sum((int(value) & 63).bit_count() for value in source[0]):
        raise AssertionError("int6 bitplane values")
    toy = np.asarray(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 0],
        ],
        dtype=np.bool_,
    )
    global SIGNATURE_BITS
    original_bits = SIGNATURE_BITS
    SIGNATURE_BITS = 4
    try:
        bank = fit_cell_bank(toy, [0, 1, 2, 3])
        assigned, mismatch = assign_cells(toy, [0, 1, 2, 3], bank)
    finally:
        SIGNATURE_BITS = original_bits
    if mismatch != 0 or len(assigned) != 4:
        raise AssertionError("packed assignment parity")
    if document_fold("same-document") != document_fold("same-document"):
        raise AssertionError("document fold determinism")
    return {
        "int6_bitplanes": True,
        "packed_assignment": True,
        "document_fold_deterministic": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    verification = self_test()
    checkpoint = Path(args.checkpoint).resolve()
    archive = Path(args.archive).resolve()
    results_path = Path(args.results).resolve()
    card = CARD_PATH.resolve()
    for path in (checkpoint, archive, card):
        if not path.is_file():
            raise FileNotFoundError(path)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model, metadata, char_to_id, _ = gen.load_checkpoint(checkpoint, device)
    model.eval()
    print(f"[112A-MODEL] device={device} BPC={metadata['validation_bpc']:.4f}")
    occurrences_all, data_audit = collect_occurrences(archive, char_to_id)
    pairs, pair_audit = build_crossfit_pairs(occurrences_all, args.max_pairs)
    if not pairs:
        raise RuntimeError("no registered cross-fit WSD pairs")
    occurrences, training_uids, selection_audit = select_training_and_evaluation_rows(
        occurrences_all, pairs
    )
    del occurrences_all
    gc.collect()
    print(
        f"[112A-DATA] pairs={len(pairs):,} groups={pair_audit['scored_groups']:,} "
        f"banks={selection_audit['bank_keys']:,} rows={len(occurrences):,}"
    )
    arms, state_audit = encode_representations(
        model, occurrences, char_to_id, device
    )
    del model
    gc.collect()

    arm_results: dict[str, Any] = {}
    assignment_maps: dict[str, dict[tuple[int, str, str], int]] = {}
    banks_by_arm: dict[str, dict[tuple[int, str], CellBank]] = {}
    packed_mismatches = 0
    for arm_index, name in enumerate((BASELINE, PRIMARY)):
        assignments, cell_audit, banks = build_assignments(
            arms[name], occurrences, training_uids, pairs
        )
        metric, by_group = pair_metrics(assignments, pairs)
        metric["cluster_bootstrap"] = cluster_bootstrap(
            by_group, SEED + 1_000 + arm_index
        )
        metric["dominance"] = dominance_metrics(assignments, pairs)
        metric["cell_audit"] = cell_audit
        arm_results[name] = metric
        assignment_maps[name] = assignments
        banks_by_arm[name] = banks
        packed_mismatches += cell_audit["packed_assignment_mismatches"]

    reverse_assignments, reverse_audit, _ = build_assignments(
        arms[PRIMARY], occurrences, training_uids, pairs, reverse_order=True
    )
    packed_mismatches += reverse_audit["packed_assignment_mismatches"]
    stability = order_stability(
        assignment_maps[PRIMARY], reverse_assignments, pairs
    )
    control_scores = []
    first_control_audit = None
    for repeat in range(CONTROL_REPEATS):
        deranged, audit = deranged_assignment_control(
            assignment_maps[PRIMARY], pairs, SEED + 20_000 + repeat
        )
        if first_control_audit is None:
            first_control_audit = audit
        metric, _ = pair_metrics(deranged, pairs)
        control_scores.append(metric["balanced_accuracy"])
    control_p95 = float(np.quantile(control_scores, 0.95))

    primary = arm_results[PRIMARY]
    baseline = arm_results[BASELINE]
    address_audit = exact_address_audit(occurrences)
    candidate_cells = sum(
        len(bank.prototypes) for bank in banks_by_arm[PRIMARY].values()
    )
    deployed_prototype_bytes_cv = candidate_cells * SIGNATURE_BITS // 8
    gates = {
        "enough_pairs": len(pairs) >= MIN_PAIRS,
        "enough_groups": pair_audit["scored_groups"] >= MIN_GROUPS,
        "same_surface_pos_source": pair_audit["same_surface_pos_source_fraction"] == 1.0,
        "same_fold": pair_audit["same_fold_fraction"] == 1.0,
        "three_document_disjoint": pair_audit["three_document_disjoint_fraction"] == 1.0,
        "bootstrap_low_above_chance": primary["cluster_bootstrap"]["ci95_low"] > 0.5,
        "balanced_accuracy_at_least_0p54": primary["balanced_accuracy"] >= 0.54,
        "beats_endpoint_by_0p01": (
            primary["balanced_accuracy"] - baseline["balanced_accuracy"] >= 0.01
        ),
        "beats_derangement_p95_by_0p02": (
            primary["balanced_accuracy"] - control_p95 >= 0.02
        ),
        "same_sense_co_cell_at_least_0p35": primary["same_sense_co_cell"] >= 0.35,
        "different_sense_separation_at_least_0p55": (
            primary["different_sense_separated"] >= 0.55
        ),
        "median_dominant_cell_at_most_0p90": (
            primary["dominance"]["median_dominant_cell_fraction"] <= 0.90
        ),
        "order_stability_at_least_0p85": stability >= 0.85,
        "fixed_grid_exact": state_audit["fixed_grid_mismatches"] == 0,
        "packed_xnor_exact": packed_mismatches == 0,
        "exact_address_collision_free": address_audit["collisions"] == 0,
        "v_squared_storage_zero": True,
    }
    core_signal = (
        gates["bootstrap_low_above_chance"]
        and gates["balanced_accuracy_at_least_0p54"]
        and gates["beats_derangement_p95_by_0p02"]
    )
    clustering_stable = (
        gates["median_dominant_cell_at_most_0p90"]
        and gates["order_stability_at_least_0p85"]
    )
    if all(gates.values()):
        verdict = "UNSUPERVISED_BINARY_SENSE_CELL_PASS"
    elif core_signal and not gates["beats_endpoint_by_0p01"]:
        verdict = "SENSE_CELL_SIGNAL_NO_ADDED_VALUE"
    elif core_signal and not clustering_stable:
        verdict = "SENSE_CELL_CLUSTERING_UNSTABLE"
    else:
        verdict = "UNSUPERVISED_BINARY_SENSE_CELL_FAIL"
    payload = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "path": str(card),
            "sha256": sha256_file(card),
            "written_before_scoring": True,
        },
        "inputs": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "checkpoint_bpc": metadata["validation_bpc"],
            "archive": str(archive),
            "archive_sha256": sha256_file(archive),
            "device": str(device),
        },
        "registration": {
            "split_salt": SPLIT_SALT,
            "folds": FOLDS,
            "max_pairs": args.max_pairs,
            "max_pairs_per_group_fold": MAX_PAIRS_PER_GROUP_FOLD,
            "max_train_per_form_fold": MAX_TRAIN_PER_FORM_FOLD,
            "max_cells": MAX_CELLS,
            "kmodes_passes": KMODES_PASSES,
            "control_repeats": CONTROL_REPEATS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "primary": PRIMARY,
            "baseline": BASELINE,
        },
        "verification": verification,
        "data_audit": data_audit,
        "pair_audit": pair_audit,
        "selection_audit": selection_audit,
        "state_audit": state_audit,
        "address_audit": address_audit,
        "arms": arm_results,
        "controls": {
            "one_cell_theoretical_balanced_accuracy": 0.5,
            "matched_derangement_balanced_accuracy_p95": control_p95,
            "matched_derangement_scores": control_scores,
            "first_control_audit": first_control_audit,
        },
        "comparison": {
            "primary_minus_endpoint": (
                primary["balanced_accuracy"] - baseline["balanced_accuracy"]
            ),
            "primary_minus_derangement_p95": (
                primary["balanced_accuracy"] - control_p95
            ),
            "normal_reverse_pairwise_relation_agreement": stability,
        },
        "compute": {
            "inference_xnor_popcounts_per_occurrence_max": MAX_CELLS,
            "signature_bits": SIGNATURE_BITS,
            "deployed_prototype_bytes_crossfit_artifact": deployed_prototype_bytes_cv,
            "counter_training_only": True,
            "storage_growth": "O(V*K)",
            "v_squared_table": False,
            "actual_packed_xnor_assignment_verified": True,
            "packed_xnor_recurrent_body_executed": False,
        },
        "gates": gates,
        "verdict": verdict,
        "claims": {
            "unsupervised_cell_learning": True,
            "sense_labels_used_for_evaluation_only": True,
            "bpc_or_generation_tested": False,
            "relation_binding_tested": False,
            "external_model": None,
            "meaning_names_learned": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json_dump(payload, results_path)
    print(f"[112A-VERDICT] {verdict}")
    print(json.dumps(payload["comparison"], ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                PRIMARY: arm_results[PRIMARY],
                BASELINE: arm_results[BASELINE],
                "control_p95": control_p95,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"[112A-SAVE] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-pairs", type=int, default=MAX_PAIRS)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

