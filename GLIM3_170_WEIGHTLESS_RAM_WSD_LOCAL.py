#!/usr/bin/env python3
"""GLIM3 170: 가중치 없는 58비트 기억표로 동형어 뜻주소를 학습한다."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import gc
import json
import math
import pickle
from pathlib import Path
import time
from typing import Any, Iterable

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

import glim_encoder as glim
import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as exact104a
import GLIM3_112A_UNSUPERVISED_BINARY_SENSE_CELLS_LOCAL as a112
import GLIM3_113_NEURO_RELATION_TRILOGY_LOCAL as a113


CODE_VERSION = "GLIM3_170_WEIGHTLESS_RAM_WSD_LOCAL"
CARD_PATH = Path("GLIM3_170_가중치없는기억표_동형어뜻쓰기_실험카드.md")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_ARCHIVE = Path(
    r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip"
)
DEFAULT_RESULTS = Path("glim3_170_weightless_ram_wsd_results.json")

SEED = 170_101
FOLDS = 5
CONTEXT_WORDS = 6
SYLLABLES_PER_WORD = 4
FRAME_BITS = 58
RAM_NODES = 32
RAM_ADDRESS_BITS = 4
RAM_ADDRESSES = 1 << RAM_ADDRESS_BITS
MAPPING_SEEDS = (17011, 17023, 17041, 17053, 17077)
SHUFFLE_REPEATS = 32
BOOTSTRAP_REPEATS = 2_000
MAX_PAIRS = 1_024


@dataclass
class Bank:
    senses: tuple[str, ...]
    tables: np.ndarray  # bool[sense, node, address]
    priors: np.ndarray


def stable_int(*parts: str) -> int:
    return a112.stable_int(*parts)


def load_vocab(checkpoint: Path) -> tuple[dict[str, int], dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("code_version") != "GLIM3_101_ROLE_ASSEMBLY_100M_200M_EP1":
        raise AssertionError("101 체크포인트 계보가 다르다")
    if payload.get("complete") is not True or int(payload.get("data_m", -1)) != 100:
        raise AssertionError("완주한 101 100M 체크포인트가 아니다")
    char_to_id = payload.get("char2idx")
    if not isinstance(char_to_id, dict) or char_to_id.get("<UNK>") != 0:
        raise AssertionError("101 어휘표가 유효하지 않다")
    final = payload["track_result"]["final"]
    metadata = {
        "code_version": payload["code_version"],
        "validation_bpc_reference_only": float(final["validation"]["glim_bpc"]),
        "checkpoint_forward_executed": False,
    }
    del payload
    gc.collect()
    return char_to_id, metadata


def make_structured_mapping(seed: int, cells: int) -> np.ndarray:
    """한 음절틀 안의 이웃한 네 비트를 한 RAM 주소선으로 묶는다."""
    candidates = np.asarray(
        [(cell, start) for cell in range(cells) for start in range(FRAME_BITS - 3)],
        dtype=np.int16,
    )
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(candidates))[:RAM_NODES]
    return candidates[order]


def word_grid(word: str) -> np.ndarray:
    grid = np.zeros((SYLLABLES_PER_WORD, FRAME_BITS), dtype=np.uint8)
    syllables = word[-SYLLABLES_PER_WORD:]
    offset = SYLLABLES_PER_WORD - len(syllables)
    for index, character in enumerate(syllables):
        encoded = glim.encode_syllable(character)
        if len(encoded) != FRAME_BITS or glim.decode_syllable(encoded) != character:
            raise AssertionError(f"58비트 왕복 실패: {character!r}")
        grid[offset + index] = np.fromiter(
            (bit == "1" for bit in encoded), dtype=np.uint8, count=FRAME_BITS
        )
    return grid


def context_grid(words: tuple[str, ...], cache: dict[str, np.ndarray]) -> np.ndarray:
    grid = np.zeros(
        (CONTEXT_WORDS * SYLLABLES_PER_WORD, FRAME_BITS), dtype=np.uint8
    )
    selected = words[-CONTEXT_WORDS:]
    word_offset = CONTEXT_WORDS - len(selected)
    for index, word in enumerate(selected):
        start = (word_offset + index) * SYLLABLES_PER_WORD
        grid[start : start + SYLLABLES_PER_WORD] = cache[word]
    return grid


def addresses_from_grid(
    grid: np.ndarray, mapping: np.ndarray, frame_permutation: np.ndarray | None = None
) -> np.ndarray:
    if frame_permutation is not None:
        grid = grid[:, frame_permutation]
    output = np.zeros(RAM_NODES, dtype=np.uint8)
    for node, (cell, start) in enumerate(mapping):
        bits = grid[int(cell), int(start) : int(start) + RAM_ADDRESS_BITS]
        output[node] = int(sum(int(bit) << shift for shift, bit in enumerate(bits)))
    return output


def build_address_matrices(
    rows: list[a112.Occurrence],
    events_by_uid: dict[str, a113.RelationEvent],
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    words = {row.form for row in rows}
    for event in events_by_uid.values():
        words.update(event.left_words)
    cache = {word: word_grid(word) for word in sorted(words)}
    context_grids = [context_grid(events_by_uid[row.uid].left_words, cache) for row in rows]
    target_grids = [cache[row.form] for row in rows]
    primary: list[np.ndarray] = []
    permuted: list[np.ndarray] = []
    current: list[np.ndarray] = []
    permutations: list[list[int]] = []
    for seed in MAPPING_SEEDS:
        context_mapping = make_structured_mapping(
            seed, CONTEXT_WORDS * SYLLABLES_PER_WORD
        )
        target_mapping = make_structured_mapping(seed, SYLLABLES_PER_WORD)
        permutation = np.random.default_rng(seed + 580_000).permutation(FRAME_BITS)
        permutations.append(permutation.tolist())
        primary.append(
            np.stack(
                [addresses_from_grid(grid, context_mapping) for grid in context_grids]
            )
        )
        permuted.append(
            np.stack(
                [
                    addresses_from_grid(grid, context_mapping, permutation)
                    for grid in context_grids
                ]
            )
        )
        current.append(
            np.stack(
                [addresses_from_grid(grid, target_mapping) for grid in target_grids]
            )
        )
    del context_grids, target_grids
    return primary, permuted, current, {
        "unique_frame_words": len(cache),
        "roundtrip_mismatches": 0,
        "frame_bits": FRAME_BITS,
        "context_grid_bits": CONTEXT_WORDS * SYLLABLES_PER_WORD * FRAME_BITS,
        "selected_input_bits": RAM_NODES * RAM_ADDRESS_BITS,
        "consistent_frame_permutations_by_mapping_seed": permutations,
    }


def build_banks(
    indices: Iterable[int],
    addresses: np.ndarray,
    rows: list[a112.Occurrence],
    labels: dict[int, str] | None = None,
) -> dict[str, Bank]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        grouped[rows[index].form].append(index)
    banks: dict[str, Bank] = {}
    node_ids = np.arange(RAM_NODES)
    for group, members in grouped.items():
        senses = tuple(
            sorted(
                {
                    (labels[index] if labels is not None else rows[index].sense)
                    for index in members
                    if (labels[index] if labels is not None else rows[index].sense)
                    != "888"
                }
            )
        )
        if not senses:
            continue
        sense_to_id = {sense: value for value, sense in enumerate(senses)}
        tables = np.zeros(
            (len(senses), RAM_NODES, RAM_ADDRESSES), dtype=np.bool_
        )
        priors = np.zeros(len(senses), dtype=np.int32)
        for index in members:
            sense = labels[index] if labels is not None else rows[index].sense
            if sense == "888":
                continue
            sense_id = sense_to_id[sense]
            tables[sense_id, node_ids, addresses[index]] = True
            priors[sense_id] += 1
        banks[group] = Bank(senses=senses, tables=tables, priors=priors)
    return banks


def valid_indices(
    indices: Iterable[int],
    banks: dict[str, Bank],
    rows: list[a112.Occurrence],
) -> list[int]:
    output = []
    for index in indices:
        row = rows[index]
        bank = banks.get(row.form)
        if bank is None or len(bank.senses) < 2 or row.sense not in bank.senses:
            continue
        output.append(index)
    return output


def predict_banks(
    indices: Iterable[int],
    addresses: np.ndarray,
    banks: dict[str, Bank],
    rows: list[a112.Occurrence],
    source_indices: dict[int, int] | None = None,
) -> dict[int, str]:
    predictions: dict[int, str] = {}
    node_ids = np.arange(RAM_NODES)
    for index in indices:
        row = rows[index]
        bank = banks[row.form]
        source = source_indices[index] if source_indices is not None else index
        scores = bank.tables[:, node_ids, addresses[source]].sum(axis=1)
        best = sorted(
            range(len(bank.senses)),
            key=lambda sense_id: (
                -int(scores[sense_id]),
                -int(bank.priors[sense_id]),
                bank.senses[sense_id],
            ),
        )[0]
        predictions[index] = bank.senses[best]
    return predictions


def metrics(
    indices: Iterable[int], predictions: dict[int, str], rows: list[a112.Occurrence]
) -> dict[str, Any]:
    used = [index for index in indices if index in predictions]
    by_group: dict[str, list[int]] = defaultdict(list)
    for index in used:
        by_group[rows[index].form].append(index)
    group_f1: dict[str, float] = {}
    for group, members in by_group.items():
        truth = [rows[index].sense for index in members]
        predicted = [predictions[index] for index in members]
        labels = sorted(set(truth) | set(predicted))
        label_scores = []
        for label in labels:
            true_positive = sum(
                actual == label and guess == label
                for actual, guess in zip(truth, predicted)
            )
            false_positive = sum(
                actual != label and guess == label
                for actual, guess in zip(truth, predicted)
            )
            false_negative = sum(
                actual == label and guess != label
                for actual, guess in zip(truth, predicted)
            )
            denominator = 2 * true_positive + false_positive + false_negative
            label_scores.append(
                0.0 if denominator == 0 else 2 * true_positive / denominator
            )
        group_f1[group] = float(np.mean(label_scores)) if label_scores else 0.0
    form_scores = group_f1
    correct = [predictions[index] == rows[index].sense for index in used]
    return {
        "rows": len(used),
        "groups": len(by_group),
        "forms": len(form_scores),
        "documents": len({rows[index].document_id for index in used}),
        "accuracy": float(np.mean(correct)) if correct else 0.0,
        "macro_f1_by_form": float(np.mean(list(form_scores.values())))
        if form_scores
        else 0.0,
    }


def deranged_sources(indices: list[int], rows: list[a112.Occurrence], salt: str) -> dict[int, int]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        grouped[rows[index].form].append(index)
    output: dict[int, int] = {}
    for group, members in grouped.items():
        ordered = sorted(members, key=lambda index: rows[index].uid)
        if len(ordered) == 1:
            output[ordered[0]] = ordered[0]
            continue
        shift = 1 + stable_int(salt, group) % (len(ordered) - 1)
        for position, index in enumerate(ordered):
            output[index] = ordered[(position + shift) % len(ordered)]
    return output


def shuffled_labels(
    indices: list[int], rows: list[a112.Occurrence], repeat: int
) -> dict[int, str]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        grouped[rows[index].form].append(index)
    output: dict[int, str] = {}
    for group, members in grouped.items():
        ordered = sorted(members, key=lambda index: rows[index].uid)
        values = [rows[index].sense for index in ordered]
        rng = np.random.default_rng(stable_int("170-label", str(repeat), group))
        shuffled = list(np.asarray(values, dtype=object)[rng.permutation(len(values))])
        output.update(zip(ordered, shuffled))
    return output


def exact_neighbor_predictions(
    train_indices: list[int],
    test_indices: list[int],
    rows: list[a112.Occurrence],
    events_by_uid: dict[str, a113.RelationEvent],
    banks: dict[str, Bank],
) -> dict[int, str]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index in train_indices:
        row = rows[index]
        if row.form in banks and row.sense in banks[row.form].senses:
            grouped[row.form].append(index)
    contexts = {
        index: frozenset(events_by_uid[rows[index].uid].left_words)
        for index in set(train_indices) | set(test_indices)
    }
    output: dict[int, str] = {}
    for index in test_indices:
        row = rows[index]
        target = contexts[index]
        bank = banks[row.form]
        prior = {sense: int(bank.priors[i]) for i, sense in enumerate(bank.senses)}
        ranked = []
        for candidate in grouped[row.form]:
            other = contexts[candidate]
            denominator = len(target) + len(other)
            score = 1.0 if denominator == 0 else 2.0 * len(target & other) / denominator
            ranked.append(
                (-score, -prior[rows[candidate].sense], rows[candidate].sense, rows[candidate].uid)
            )
        output[index] = min(ranked)[2]
    return output


def linear_predictions(
    train_indices: list[int],
    test_indices: list[int],
    addresses: np.ndarray,
    rows: list[a112.Occurrence],
    banks: dict[str, Bank],
    seed: int,
) -> dict[int, str]:
    grouped_train: dict[str, list[int]] = defaultdict(list)
    grouped_test: dict[str, list[int]] = defaultdict(list)
    for index in train_indices:
        if rows[index].form in banks and rows[index].sense in banks[rows[index].form].senses:
            grouped_train[rows[index].form].append(index)
    for index in test_indices:
        grouped_test[rows[index].form].append(index)
    shifts = np.arange(RAM_ADDRESS_BITS, dtype=np.uint8)
    output: dict[int, str] = {}
    for group, test_members in grouped_test.items():
        train_members = grouped_train[group]
        x_train = ((addresses[train_members, :, None] >> shifts) & 1).reshape(
            len(train_members), -1
        )
        x_test = ((addresses[test_members, :, None] >> shifts) & 1).reshape(
            len(test_members), -1
        )
        y_train = np.asarray([rows[index].sense for index in train_members])
        model = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=200,
            random_state=seed,
        )
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        output.update((index, str(value)) for index, value in zip(test_members, predicted))
    return output


def bank_storage_audit(banks: dict[str, Bank]) -> dict[str, int]:
    table_bits = sum(bank.tables.size for bank in banks.values())
    senses = sum(len(bank.senses) for bank in banks.values())
    if any(int(bank.priors.max(initial=0)) > 65_535 for bank in banks.values()):
        raise AssertionError("동점해결 빈도가 uint16 범위를 넘었다")
    components = {
        "packed_table_bytes": math.ceil(table_bits / 8),
        "target_word_index_bytes": 2 * len(banks),
        "sense_id_bytes": sum(
            1 + len(sense.encode("utf-8"))
            for bank in banks.values()
            for sense in bank.senses
        ),
        "uint16_prior_bytes": 2 * senses,
        "selected_mapping_bytes": RAM_NODES * 2 + 8,
    }
    return {
        **components,
        "logical_learning_state_bytes": sum(components.values()),
        "python_pickle_bytes_uncompressed": len(
            pickle.dumps(banks, protocol=pickle.HIGHEST_PROTOCOL)
        ),
        "immutable_glim_word_address_table_bytes_excluded": 0,
    }


def bank_health(
    banks: dict[str, Bank],
    train_indices: list[int],
    test_indices: list[int],
    addresses: np.ndarray,
    rows: list[a112.Occurrence],
) -> dict[str, float | int]:
    written = sum(int(bank.tables.sum()) for bank in banks.values())
    total = sum(int(bank.tables.size) for bank in banks.values())
    ambiguous = 0
    saturated = 0
    group_cells = 0
    for bank in banks.values():
        per_cell = bank.tables.sum(axis=0)
        ambiguous += int((per_cell > 1).sum())
        saturated += int((per_cell == len(bank.senses)).sum())
        group_cells += int(per_cell.size)
    unique_train_addresses = {
        (rows[index].form, node, int(addresses[index, node]))
        for index in train_indices
        for node in range(RAM_NODES)
        if rows[index].form in banks
    }
    train_address_observations = sum(
        RAM_NODES for index in train_indices if rows[index].form in banks
    )
    unseen = 0
    test_observations = 0
    for index in test_indices:
        bank = banks[rows[index].form]
        for node in range(RAM_NODES):
            unseen += int(not bank.tables[:, node, addresses[index, node]].any())
            test_observations += 1
    return {
        "table_bits": total,
        "written_bits": written,
        "written_occupancy": written / max(total, 1),
        "ram_address_collision_rate": 1.0
        - len(unique_train_addresses) / max(train_address_observations, 1),
        "cross_sense_ambiguous_cell_rate": ambiguous / max(group_cells, 1),
        "all_sense_saturated_cell_rate": saturated / max(group_cells, 1),
        "test_unseen_ram_address_rate": unseen / max(test_observations, 1),
    }


def paired_document_bootstrap(
    indices: list[int],
    primary: dict[int, str],
    baseline: dict[int, str],
    rows: list[a112.Occurrence],
    salt: int,
) -> dict[str, float]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        grouped[rows[index].document_id].append(index)
    documents = sorted(grouped)
    rng = np.random.default_rng(SEED + salt)
    scores = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        sampled = rng.integers(0, len(documents), size=len(documents))
        sampled_indices: list[int] = []
        for doc_index in sampled:
            sampled_indices.extend(grouped[documents[int(doc_index)]])
        scores[repeat] = (
            metrics(sampled_indices, primary, rows)["macro_f1_by_form"]
            - metrics(sampled_indices, baseline, rows)["macro_f1_by_form"]
        )
    return {
        "mean": float(np.mean(scores)),
        "ci95_low": float(np.quantile(scores, 0.025)),
        "ci95_high": float(np.quantile(scores, 0.975)),
    }


def address_audit(words: Iterable[str]) -> dict[str, Any]:
    by_address: dict[bytes, str] = {}
    collisions = 0
    total_bytes = 0
    for word in sorted(set(words)):
        address = exact104a.exact_word_address(word)
        total_bytes += len(address)
        prior = by_address.get(address)
        if prior is not None and prior != word:
            collisions += 1
        by_address[address] = word
    return {
        "unique_words": len(by_address),
        "collisions": collisions,
        "exact_address_bytes": total_bytes,
    }


def self_test() -> dict[str, bool]:
    mapping = make_structured_mapping(1, 4)
    grid = np.zeros((4, FRAME_BITS), dtype=np.uint8)
    cell, start = mapping[0]
    grid[int(cell), int(start) : int(start) + 4] = (1, 0, 1, 1)
    address = addresses_from_grid(grid, mapping)
    if int(address[0]) != 13:
        raise AssertionError("4비트 RAM 주소 조립 실패")
    if glim.decode_syllable(glim.encode_syllable("글")) != "글":
        raise AssertionError("58비트 왕복 실패")
    return {
        "ram_address_little_endian": True,
        "glim_58bit_roundtrip": True,
        "test_time_update": False,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    checkpoint = Path(args.checkpoint).resolve()
    archive = Path(args.archive).resolve()
    card = CARD_PATH.resolve()
    result_path = Path(args.results).resolve()
    for path in (checkpoint, archive, card):
        if not path.is_file():
            raise FileNotFoundError(path)
    verification = self_test()
    char_to_id, checkpoint_meta = load_vocab(checkpoint)
    occurrences, data_audit = a112.collect_occurrences(archive, char_to_id)
    occurrences = [row for row in occurrences if a113.is_hangul_word(row.form)]
    pairs, pair_audit = a112.build_crossfit_pairs(occurrences, MAX_PAIRS)
    selected_forms = {pair.group[0] for pair in pairs}
    rows = [
        row
        for row in occurrences
        if row.form in selected_forms and row.sense != "888"
    ]
    del occurrences, char_to_id
    gc.collect()
    eligible = {row.uid: row for row in rows}
    events, relation_audit = a113.collect_relation_events(archive, eligible)
    events_by_uid = {event.uid: event for event in events}
    if len(events_by_uid) != len(rows):
        raise AssertionError("WSD 발생과 인과 문맥 수가 다르다")
    all_words = {row.form for row in rows}
    for event in events:
        all_words.update(event.left_words)
    exact_audit = address_audit(all_words)
    if exact_audit["collisions"] != 0:
        raise AssertionError("정확 글림주소 충돌")
    print(
        f"[170-DATA] rows={len(rows):,} target_forms={len(selected_forms):,} "
        f"forms={len({row.form for row in rows}):,} docs={len({row.document_id for row in rows}):,}"
    )

    # 점수를 만들기 전에 뜻 수만으로 32KiB 가능 여부를 먼저 확인한다.
    zero_addresses = np.zeros((len(rows), RAM_NODES), dtype=np.uint8)
    preflight_storage = []
    for test_fold in range(FOLDS):
        train_indices = [
            index for index, row in enumerate(rows) if row.fold != test_fold
        ]
        preflight_storage.append(
            bank_storage_audit(build_banks(train_indices, zero_addresses, rows))
        )
    del zero_addresses
    print(
        "[170-PREFLIGHT] logical_max_bytes="
        + str(
            max(
                row["logical_learning_state_bytes"]
                for row in preflight_storage
            )
        )
    )

    primary_addresses, permuted_addresses, current_addresses, frame_audit = (
        build_address_matrices(rows, events_by_uid)
    )
    print(
        f"[170-BITS] words={frame_audit['unique_frame_words']:,} "
        f"input={frame_audit['context_grid_bits']} selected={frame_audit['selected_input_bits']}"
    )

    indices_by_fold = {
        fold: [index for index, row in enumerate(rows) if row.fold == fold]
        for fold in range(FOLDS)
    }
    fold_audit: dict[str, Any] = {}
    selected_primary: dict[int, str] = {}
    selected_current: dict[int, str] = {}
    selected_deranged: dict[int, str] = {}
    selected_permuted: dict[int, str] = {}
    selected_exact: dict[int, str] = {}
    selected_linear: dict[int, str] = {}
    seed_primary = [dict() for _ in MAPPING_SEEDS]
    seed_deranged = [dict() for _ in MAPPING_SEEDS]
    seed_permuted = [dict() for _ in MAPPING_SEEDS]
    seed_current = [dict() for _ in MAPPING_SEEDS]
    seed_linear = [dict() for _ in MAPPING_SEEDS]
    shuffle_predictions = [dict() for _ in range(SHUFFLE_REPEATS)]
    all_valid: list[int] = []
    eligible_outer_rows = 0
    storage_per_fold: list[dict[str, int]] = []
    health_per_fold: list[dict[str, float | int]] = []

    for test_fold in range(FOLDS):
        dev_fold = (test_fold + 1) % FOLDS
        base_train = [
            index
            for fold in range(FOLDS)
            if fold not in {test_fold, dev_fold}
            for index in indices_by_fold[fold]
        ]
        full_train = [
            index
            for fold in range(FOLDS)
            if fold != test_fold
            for index in indices_by_fold[fold]
        ]
        dev_indices = indices_by_fold[dev_fold]
        test_indices = indices_by_fold[test_fold]
        development_scores = {
            "primary": [],
            "permuted": [],
            "current": [],
            "linear": [],
        }
        for seed_index in range(len(MAPPING_SEEDS)):
            primary_dev_bank = build_banks(
                base_train, primary_addresses[seed_index], rows
            )
            valid_dev = valid_indices(dev_indices, primary_dev_bank, rows)
            primary_dev = predict_banks(
                valid_dev, primary_addresses[seed_index], primary_dev_bank, rows
            )
            development_scores["primary"].append(
                metrics(valid_dev, primary_dev, rows)["macro_f1_by_form"]
            )
            permuted_dev_bank = build_banks(
                base_train, permuted_addresses[seed_index], rows
            )
            permuted_dev = predict_banks(
                valid_dev, permuted_addresses[seed_index], permuted_dev_bank, rows
            )
            development_scores["permuted"].append(
                metrics(valid_dev, permuted_dev, rows)["macro_f1_by_form"]
            )
            current_dev_bank = build_banks(
                base_train, current_addresses[seed_index], rows
            )
            current_dev = predict_banks(
                valid_dev, current_addresses[seed_index], current_dev_bank, rows
            )
            development_scores["current"].append(
                metrics(valid_dev, current_dev, rows)["macro_f1_by_form"]
            )
            linear_dev = linear_predictions(
                base_train,
                valid_dev,
                primary_addresses[seed_index],
                rows,
                primary_dev_bank,
                MAPPING_SEEDS[seed_index],
            )
            development_scores["linear"].append(
                metrics(valid_dev, linear_dev, rows)["macro_f1_by_form"]
            )
        selected_by_arm = {
            arm: sorted(
                range(len(MAPPING_SEEDS)),
                key=lambda index: (-scores[index], index),
            )[0]
            for arm, scores in development_scores.items()
        }

        final_banks_by_seed = []
        valid_test: list[int] | None = None
        deranged = None
        for seed_index in range(len(MAPPING_SEEDS)):
            banks = build_banks(full_train, primary_addresses[seed_index], rows)
            final_banks_by_seed.append(banks)
            candidate_valid = valid_indices(test_indices, banks, rows)
            if valid_test is None:
                valid_test = candidate_valid
                deranged = deranged_sources(
                    valid_test, rows, f"170-test-{test_fold}-{seed_index}"
                )
            elif candidate_valid != valid_test:
                raise AssertionError("씨앗별 시험 분모가 달라졌다")
            seed_primary[seed_index].update(
                predict_banks(valid_test, primary_addresses[seed_index], banks, rows)
            )
            seed_deranged[seed_index].update(
                predict_banks(
                    valid_test,
                    primary_addresses[seed_index],
                    banks,
                    rows,
                    deranged,
                )
            )
            permuted_banks = build_banks(
                full_train, permuted_addresses[seed_index], rows
            )
            seed_permuted[seed_index].update(
                predict_banks(
                    valid_test,
                    permuted_addresses[seed_index],
                    permuted_banks,
                    rows,
                )
            )
            current_banks = build_banks(
                full_train, current_addresses[seed_index], rows
            )
            seed_current[seed_index].update(
                predict_banks(
                    valid_test,
                    current_addresses[seed_index],
                    current_banks,
                    rows,
                )
            )
            seed_linear[seed_index].update(
                linear_predictions(
                    full_train,
                    valid_test,
                    primary_addresses[seed_index],
                    rows,
                    banks,
                    MAPPING_SEEDS[seed_index],
                )
            )
        assert valid_test is not None and deranged is not None
        eligible_outer_rows += sum(
            rows[index].sense != "888" for index in test_indices
        )
        all_valid.extend(valid_test)
        selected_seed = selected_by_arm["primary"]
        selected_bank = final_banks_by_seed[selected_seed]
        storage = bank_storage_audit(selected_bank)
        storage_per_fold.append(storage)
        health = bank_health(
            selected_bank,
            full_train,
            valid_test,
            primary_addresses[selected_seed],
            rows,
        )
        health_per_fold.append(health)
        selected_primary.update(
            {index: seed_primary[selected_seed][index] for index in valid_test}
        )
        selected_deranged.update(
            {index: seed_deranged[selected_seed][index] for index in valid_test}
        )
        selected_permuted.update(
            {
                index: seed_permuted[selected_by_arm["permuted"]][index]
                for index in valid_test
            }
        )
        selected_current.update(
            {
                index: seed_current[selected_by_arm["current"]][index]
                for index in valid_test
            }
        )
        selected_exact.update(
            exact_neighbor_predictions(
                full_train, valid_test, rows, events_by_uid, selected_bank
            )
        )
        selected_linear.update(
            {
                index: seed_linear[selected_by_arm["linear"]][index]
                for index in valid_test
            }
        )
        for repeat in range(SHUFFLE_REPEATS):
            labels = shuffled_labels(full_train, rows, repeat)
            shuffled_bank = build_banks(
                full_train, primary_addresses[selected_seed], rows, labels
            )
            shuffle_predictions[repeat].update(
                predict_banks(
                    valid_test,
                    primary_addresses[selected_seed],
                    shuffled_bank,
                    rows,
                )
            )
        fold_audit[str(test_fold)] = {
            "development_fold": dev_fold,
            "base_train_rows": len(base_train),
            "full_train_rows": len(full_train),
            "test_rows_raw": len(test_indices),
            "test_rows_scored": len(valid_test),
            "development_seed_scores_by_arm": development_scores,
            "selected_seed_index_by_arm": selected_by_arm,
            "selected_seed_by_arm": {
                arm: MAPPING_SEEDS[index] for arm, index in selected_by_arm.items()
            },
            "storage": storage,
            "ram_health": health,
        }
        print(
            f"[170-FOLD] test={test_fold} dev={dev_fold} "
            f"seed={MAPPING_SEEDS[selected_seed]} scored={len(valid_test):,} "
            f"bytes={storage['logical_learning_state_bytes']:,}"
        )

    primary_metric = metrics(all_valid, selected_primary, rows)
    current_metric = metrics(all_valid, selected_current, rows)
    deranged_metric = metrics(all_valid, selected_deranged, rows)
    permuted_metric = metrics(all_valid, selected_permuted, rows)
    exact_metric = metrics(all_valid, selected_exact, rows)
    linear_metric = metrics(all_valid, selected_linear, rows)
    shuffle_scores = [
        metrics(all_valid, predictions, rows)["macro_f1_by_form"]
        for predictions in shuffle_predictions
    ]
    shuffle_p95 = float(np.quantile(shuffle_scores, 0.95))
    seed_rows = []
    for seed_index, seed in enumerate(MAPPING_SEEDS):
        primary_seed_metric = metrics(all_valid, seed_primary[seed_index], rows)
        deranged_seed_metric = metrics(all_valid, seed_deranged[seed_index], rows)
        permuted_seed_metric = metrics(all_valid, seed_permuted[seed_index], rows)
        current_seed_metric = metrics(all_valid, seed_current[seed_index], rows)
        linear_seed_metric = metrics(all_valid, seed_linear[seed_index], rows)
        seed_rows.append(
            {
                "seed": seed,
                "primary_macro_f1": primary_seed_metric["macro_f1_by_form"],
                "deranged_macro_f1": deranged_seed_metric["macro_f1_by_form"],
                "permuted_macro_f1": permuted_seed_metric["macro_f1_by_form"],
                "current_macro_f1": current_seed_metric["macro_f1_by_form"],
                "linear_macro_f1": linear_seed_metric["macro_f1_by_form"],
                "primary_minus_deranged": primary_seed_metric["macro_f1_by_form"]
                - deranged_seed_metric["macro_f1_by_form"],
                "primary_minus_permuted": primary_seed_metric["macro_f1_by_form"]
                - permuted_seed_metric["macro_f1_by_form"],
            }
        )
    paired_ci = paired_document_bootstrap(
        all_valid, selected_primary, selected_exact, rows, 900
    )
    structure_ci = paired_document_bootstrap(
        all_valid, selected_primary, selected_permuted, rows, 901
    )
    comparisons = {
        "primary_minus_current": primary_metric["macro_f1_by_form"]
        - current_metric["macro_f1_by_form"],
        "primary_minus_deranged": primary_metric["macro_f1_by_form"]
        - deranged_metric["macro_f1_by_form"],
        "primary_minus_shuffle_p95": primary_metric["macro_f1_by_form"] - shuffle_p95,
        "primary_minus_exact_neighbor": primary_metric["macro_f1_by_form"]
        - exact_metric["macro_f1_by_form"],
        "primary_minus_permuted": primary_metric["macro_f1_by_form"]
        - permuted_metric["macro_f1_by_form"],
    }
    gates = {
        "test_rows_at_least_1024": primary_metric["rows"] >= 1_024,
        "forms_at_least_100": primary_metric["forms"] >= 100,
        "documents_at_least_300": primary_metric["documents"] >= 300,
        "closed_set_coverage_at_least_0p70": len(all_valid)
        / max(eligible_outer_rows, 1)
        >= 0.70,
        "beats_current_by_0p05": comparisons["primary_minus_current"] >= 0.05,
        "beats_deranged_by_0p05": comparisons["primary_minus_deranged"] >= 0.05,
        "beats_shuffle_p95_by_0p10": comparisons["primary_minus_shuffle_p95"] >= 0.10,
        "beats_exact_neighbor_by_0p05": comparisons["primary_minus_exact_neighbor"] >= 0.05,
        "document_bootstrap_low_above_zero": paired_ci["ci95_low"] > 0.0,
        "five_seed_deranged_mean_positive": float(
            np.mean([row["primary_minus_deranged"] for row in seed_rows])
        )
        > 0.0,
        "four_of_five_seed_deranged_positive": sum(
            row["primary_minus_deranged"] > 0.0 for row in seed_rows
        )
        >= 4,
        "logical_learning_state_max_le_32kib": max(
            row["logical_learning_state_bytes"] for row in storage_per_fold
        )
        <= 32 * 1024,
        "test_time_updates_zero": True,
        "external_model_zero": True,
        "glim_roundtrip_mismatch_zero": frame_audit["roundtrip_mismatches"] == 0,
        "exact_address_collision_zero": exact_audit["collisions"] == 0,
    }
    structure_gates = {
        "primary_beats_permuted_by_0p01": comparisons["primary_minus_permuted"] >= 0.01,
        "four_of_five_seed_permuted_positive": sum(
            row["primary_minus_permuted"] > 0.0 for row in seed_rows
        )
        >= 4,
        "document_bootstrap_vs_permuted_low_above_zero": structure_ci["ci95_low"]
        > 0.0,
    }
    main_pass = all(gates.values())
    structure_pass = all(structure_gates.values())
    if main_pass and structure_pass:
        verdict = "GLIM3_170_GLIM_BIT_WISARD_WSD_CANDIDATE_PASS__REQUIRE_180"
    elif main_pass:
        verdict = "GLIM3_170_GENERIC_BINARY_CONTEXT_PASS__DO_NOT_PROMOTE_GLIM_STRUCTURE"
    else:
        verdict = "GLIM3_170_WEIGHTLESS_RAM_WSD_FAIL__STOP_WISARD_FAMILY"

    payload = {
        "code_version": CODE_VERSION,
        "inputs": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": a112.sha256_file(checkpoint),
            "archive": str(archive),
            "archive_sha256": a112.sha256_file(archive),
            **checkpoint_meta,
        },
        "registration": {
            "folds": FOLDS,
            "context_words": CONTEXT_WORDS,
            "syllables_per_word": SYLLABLES_PER_WORD,
            "ram_nodes": RAM_NODES,
            "ram_address_bits": RAM_ADDRESS_BITS,
            "mapping_seeds": MAPPING_SEEDS,
            "shuffle_repeats": SHUFFLE_REPEATS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
        },
        "data_audit": data_audit,
        "pair_audit_inherited_113_stage": pair_audit,
        "relation_audit": relation_audit,
        "frame_audit": frame_audit,
        "exact_address_audit": exact_audit,
        "storage_preflight_before_scores": preflight_storage,
        "fold_audit": fold_audit,
        "arms": {
            "glim_structured_weightless_ram": primary_metric,
            "current_word_only": current_metric,
            "context_deranged": deranged_metric,
            "label_shuffle_p95": shuffle_p95,
            "label_shuffle_scores": shuffle_scores,
            "exact_neighbor_113_style": exact_metric,
            "within_frame_permuted": permuted_metric,
            "matched_linear_gradient_reference": linear_metric,
        },
        "mapping_seed_results": seed_rows,
        "paired_document_bootstrap_vs_exact": paired_ci,
        "paired_document_bootstrap_vs_permuted": structure_ci,
        "comparisons": comparisons,
        "storage": {
            "per_fold": storage_per_fold,
            "logical_learning_state_max_bytes": max(
                row["logical_learning_state_bytes"] for row in storage_per_fold
            ),
            "crossfit_duplicate_logical_bytes_sum": sum(
                row["logical_learning_state_bytes"] for row in storage_per_fold
            ),
            "immutable_glim_word_address_table_excluded": True,
        },
        "ram_health_per_fold": health_per_fold,
        "closed_set_coverage": len(all_valid) / max(eligible_outer_rows, 1),
        "gates": gates,
        "glim_structure_gates": structure_gates,
        "claim_boundary": {
            "supervised_wsd": True,
            "weightless_binary_address_learning": True,
            "backprop_in_primary": False,
            "backprop_reference_only": True,
            "test_time_updates": 0,
            "external_model": None,
            "checkpoint_forward_executed": False,
            "bpc_or_generation_tested": False,
            "natural_event_boundary_tested": False,
            "packed_xnor_matrix_executed": False,
        },
        "verification": verification,
        "experiment_card": {
            "path": str(card),
            "sha256": a112.sha256_file(card),
            "locked_before_all_170_scores": True,
        },
        "runtime_seconds": time.perf_counter() - started,
        "verdict": verdict,
    }
    a112.atomic_json_dump(payload, result_path)
    print("[170-METRIC] " + json.dumps(payload["arms"], ensure_ascii=False))
    print("[170-COMPARE] " + json.dumps(comparisons, ensure_ascii=False))
    print(f"[170-VERDICT] {verdict}")
    print(f"[170-RESULTS] {result_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
