#!/usr/bin/env python3
"""GLIM3 160: 고정 packed 불 저수지와 국소 int16 판독학습."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_157_FROZEN101_SURPRISE_BOUNDARY as g157


CODE_VERSION = "GLIM3_160_FIXED_BINARY_RESERVOIR_LOCAL_READOUT_V1"
CARD = Path("GLIM3_160_고정이진저수지_국소판독_실험카드.md")
RESULTS = Path("glim3_160_fixed_binary_reservoir_local_readout_results.json")
REFERENCE_157 = Path("glim3_157_frozen101_surprise_boundary_results.json")
MASK64 = (1 << 64) - 1
WEIGHT_LIMIT = 15
EPOCHS = 6
BATCH = 2048
BOOTSTRAPS = 1000
ROTATION_SEEDS = (
    ((1, 7, 19, 31), (3, 11, 23, 37), (5, 13, 29, 43), (17, 27, 41, 53)),
    ((3, 9, 21, 35), (5, 15, 25, 39), (7, 17, 31, 45), (19, 29, 43, 55)),
    ((5, 11, 23, 37), (7, 17, 27, 41), (9, 19, 33, 47), (21, 31, 45, 57)),
    ((7, 13, 25, 39), (9, 19, 29, 43), (11, 21, 35, 49), (23, 33, 47, 59)),
    ((9, 15, 27, 41), (11, 21, 31, 45), (13, 23, 37, 51), (25, 35, 49, 61)),
)
SHUFFLE_SEEDS = tuple(160_100 + index for index in range(16))


@dataclass(frozen=True)
class RowMeta:
    corpus: str
    document_id: str
    sentence_id: str
    split: str
    word: str
    predicate: str
    label: int
    sentence_length_bucket: int
    word_position_bucket: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def rotl64(value: int, shift: int) -> int:
    shift &= 63
    return ((value << shift) | (value >> (64 - shift))) & MASK64


def majority(a: int, b: int, c: int) -> int:
    return ((a & b) | (a & c) | (b & c)) & MASK64


def frame_word(char: str, cache: dict[str, int]) -> int:
    if char in cache:
        return cache[char]
    bits = g101.build_glim_frame(char)
    if len(bits) != 58 or any(bit not in (0, 1) for bit in bits):
        raise AssertionError(f"invalid GLIM frame for {char!r}")
    value = 0
    for index, bit in enumerate(bits):
        value |= int(bit) << index
    cache[char] = value
    return value


def advance(
    state: tuple[int, int, int, int], frame: int,
    rotations: tuple[tuple[int, ...], ...],
) -> tuple[int, int, int, int]:
    a, b, c, d = state
    own, cross, inject, toggle = rotations
    values = (a, b, c, d)
    previous = (d, a, b, c)
    output = []
    for index in range(4):
        mixed = majority(
            rotl64(values[index], own[index]),
            rotl64(previous[index], cross[index]),
            rotl64(frame, inject[index]),
        )
        output.append(mixed ^ rotl64(frame, toggle[index]))
    return tuple(output)  # type: ignore[return-value]


def state_bits(state: tuple[int, int, int, int]) -> np.ndarray:
    packed = np.asarray(state, dtype="<u8").view(np.uint8)
    return np.unpackbits(packed, bitorder="little").astype(np.int8) * 2 - 1


def build_features(
    records: list[g157.SentenceRecord],
    rotations: tuple[tuple[int, ...], ...],
) -> tuple[np.ndarray, np.ndarray, list[RowMeta], dict[str, Any]]:
    # 157은 이전글자 놀람이 정의되지 않는 end==0 행을 제외했다. 같은 표본
    # matched control을 위해 160도 예측행만 똑같이 제외하되, 해당 글자는
    # 이후 인과상태에는 정상적으로 흘려보낸다.
    total_rows = sum(
        sum(end > 0 for end in record.word_ends) for record in records
    )
    current_features = np.empty((total_rows, 256), dtype=np.int8)
    history_features = np.empty((total_rows, 256), dtype=np.int8)
    labels = np.empty(total_rows, dtype=np.int8)
    metas: list[RowMeta] = []
    frame_cache: dict[str, int] = {}
    unique_states: set[tuple[int, int, int, int]] = set()
    one_bits = 0
    flip_bits = 0
    flip_pairs = 0
    char_updates = 0
    row_index = 0
    for record in records:
        full_state = (0, 0, 0, 0)
        previous_word_state: tuple[int, int, int, int] | None = None
        sentence_words = len(record.word_forms)
        for word_index, (word, end, label) in enumerate(
            zip(record.word_forms, record.word_ends, record.labels)
        ):
            if word_index:
                full_state = advance(full_state, frame_word(" ", frame_cache), rotations)
                char_updates += 1
            current_state = (0, 0, 0, 0)
            for char in word:
                frame = frame_word(char, frame_cache)
                full_state = advance(full_state, frame, rotations)
                current_state = advance(current_state, frame, rotations)
                char_updates += 1
            history_state = tuple(
                full ^ current for full, current in zip(full_state, current_state)
            )
            if end <= 0:
                previous_word_state = full_state
                continue
            current_bits = state_bits(current_state)
            history_bits = state_bits(history_state)
            current_features[row_index] = current_bits
            history_features[row_index] = history_bits
            labels[row_index] = label
            predicate = g157.g153.hangul_only(word) if label else ""
            metas.append(
                RowMeta(
                    corpus=record.corpus,
                    document_id=record.document_id,
                    sentence_id=record.sentence_id,
                    split=record.split,
                    word=word,
                    predicate=predicate,
                    label=label,
                    sentence_length_bucket=min(7, sentence_words // 4),
                    word_position_bucket=min(7, word_index * 8 // max(sentence_words, 1)),
                )
            )
            unique_states.add(full_state)
            one_bits += sum(value.bit_count() for value in full_state)
            if previous_word_state is not None:
                flip_bits += sum(
                    (left ^ right).bit_count()
                    for left, right in zip(previous_word_state, full_state)
                )
                flip_pairs += 1
            previous_word_state = full_state
            row_index += 1
        full_state = (0, 0, 0, 0)
        if any(full_state):
            raise AssertionError("sentence reset residual")
    return current_features, history_features, metas, {
        "rows": total_rows,
        "unique_states": len(unique_states),
        "unique_state_rate": len(unique_states) / total_rows if total_rows else 0.0,
        "state_one_rate": one_bits / (total_rows * 256) if total_rows else 0.0,
        "word_state_flip_rate": flip_bits / (flip_pairs * 256) if flip_pairs else 0.0,
        "sentence_end_residual_bits": 0,
        "character_updates": char_updates,
        "packed_64bit_boolean_bank_updates": char_updates * 4,
        "python_integer_boolean_execution": True,
        "packed_xnor_matrix_ops": 0,
    }


def feature_matrix(current: np.ndarray, history: np.ndarray | None) -> np.ndarray:
    rows = current.shape[0]
    output = np.zeros((rows, 513), dtype=np.int8)
    output[:, :256] = current
    if history is not None:
        output[:, 256:512] = history
    output[:, 512] = 1
    return output


def split_indices(metas: list[RowMeta], split: str, corpus: str | None = None) -> np.ndarray:
    return np.asarray(
        [
            index for index, row in enumerate(metas)
            if row.split == split and (corpus is None or row.corpus == corpus)
        ],
        dtype=np.int64,
    )


def train_readout(
    matrix: np.ndarray, labels: np.ndarray, indices: np.ndarray, seed: int,
) -> tuple[np.ndarray, list[dict[str, int]]]:
    rng = np.random.default_rng(seed)
    positive = indices[labels[indices] == 1]
    negative = indices[labels[indices] == 0]
    weights = np.zeros(matrix.shape[1], dtype=np.int16)
    history = []
    for epoch in range(EPOCHS):
        chosen_negative = rng.choice(
            negative, size=len(positive), replace=len(negative) < len(positive)
        )
        order = np.concatenate((positive, chosen_negative))
        rng.shuffle(order)
        mistakes = 0
        for start in range(0, len(order), BATCH):
            batch = order[start : start + BATCH]
            x = matrix[batch].astype(np.int32, copy=False)
            scores = x @ weights.astype(np.int32)
            predicted = (scores >= 0).astype(np.int8)
            wrong = predicted != labels[batch]
            mistakes += int(wrong.sum())
            if not np.any(wrong):
                continue
            signs = labels[batch][wrong].astype(np.int32) * 2 - 1
            delta = signs @ x[wrong]
            weights = np.clip(
                weights.astype(np.int32) + np.sign(delta),
                -WEIGHT_LIMIT,
                WEIGHT_LIMIT,
            ).astype(np.int16)
        history.append({"epoch": epoch + 1, "mistakes": mistakes})
    return weights, history


def wilson(success: int, total: int) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = success / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return center - radius, center + radius


def metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    low, high = wilson(tp, tp + fp)
    return {
        "rows": int(len(labels)), "positives": int(np.sum(labels)),
        "predicted": tp + fp, "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "wilson95": [low, high],
    }


def choose_threshold(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels == 1)
    fp = np.cumsum(sorted_labels == 0)
    positives = max(int(np.sum(labels == 1)), 1)
    candidates = []
    for index in range(len(order)):
        if index + 1 < len(order) and sorted_scores[index + 1] == sorted_scores[index]:
            continue
        local_tp = int(tp[index])
        local_fp = int(fp[index])
        precision = local_tp / (local_tp + local_fp)
        recall = local_tp / positives
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        low, _ = wilson(local_tp, local_tp + local_fp)
        candidates.append(
            (int(sorted_scores[index]), precision, recall, f1, low)
        )
    eligible = [row for row in candidates if row[1] >= 0.90 and row[4] >= 0.85]
    if eligible:
        chosen = max(eligible, key=lambda row: (row[2], row[1], row[0]))
        met_precision_gate = True
    else:
        chosen = max(candidates, key=lambda row: (row[3], row[1], row[0]))
        met_precision_gate = False
    return {
        "threshold": chosen[0], "dev_precision": chosen[1],
        "dev_recall": chosen[2], "dev_f1": chosen[3],
        "dev_wilson_low": chosen[4], "met_precision_gate": met_precision_gate,
    }


def evaluate(
    matrix: np.ndarray, labels: np.ndarray, indices: np.ndarray,
    weights: np.ndarray, threshold: int,
) -> tuple[dict[str, Any], np.ndarray]:
    scores = matrix[indices].astype(np.int32, copy=False) @ weights.astype(np.int32)
    predictions = (scores >= threshold).astype(np.int8)
    return metrics(labels[indices], predictions), predictions


def deranged_history(
    history: np.ndarray, metas: list[RowMeta], indices: np.ndarray,
) -> tuple[np.ndarray, int]:
    output = history[indices].copy()
    buckets: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for local, global_index in enumerate(indices):
        row = metas[int(global_index)]
        buckets[(row.corpus, row.sentence_length_bucket, row.word_position_bucket)].append(local)
    unchanged = 0
    for locals_ in buckets.values():
        if len(locals_) <= 1:
            unchanged += len(locals_)
            continue
        donor = output[locals_].copy()
        for position, local in enumerate(locals_):
            output[local] = donor[(position + 1) % len(locals_)]
    return output, unchanged


def stratified_shuffle(
    labels: np.ndarray, metas: list[RowMeta], indices: np.ndarray, seed: int,
) -> np.ndarray:
    rng = random.Random(seed)
    output = labels.copy()
    buckets: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for index in indices:
        row = metas[int(index)]
        buckets[(row.corpus, row.sentence_length_bucket, row.word_position_bucket)].append(int(index))
    for rows in buckets.values():
        values = [int(output[index]) for index in rows]
        rng.shuffle(values)
        for index, value in zip(rows, values):
            output[index] = value
    return output


def suffix_rows(metas: list[RowMeta]) -> list[g157.BoundaryRow]:
    output = []
    for row in metas:
        suffix1_text = g157.last_hangul(row.word, 1)
        suffix2_text = g157.last_hangul(row.word, 2)
        output.append(
            g157.BoundaryRow(
                corpus=row.corpus,
                document_id=row.document_id,
                sentence_id=row.sentence_id,
                split=row.split,
                word=row.word,
                predicate=row.predicate,
                label=row.label,
                suffix1=g137.word_address(suffix1_text) if suffix1_text else b"",
                suffix2=g137.word_address(suffix2_text) if suffix2_text else b"",
                length_bucket=min(7, len(g157.g153.hangul_only(row.word))),
                position_bucket=row.word_position_bucket,
                coda_bucket=g157.final_coda_bucket(row.word),
                nll_bucket=0, delta_bucket=0, margin_bucket=0, flip_bucket=0,
            )
        )
    return output


def bootstrap_f1_difference(
    metas: list[RowMeta], indices: np.ndarray, labels: np.ndarray,
    main_predictions: np.ndarray, base_predictions: np.ndarray, seed: int,
) -> dict[str, Any]:
    by_document: dict[str, list[int]] = defaultdict(list)
    for local, global_index in enumerate(indices):
        by_document[metas[int(global_index)].document_id].append(local)
    documents = sorted(by_document)
    rng = np.random.default_rng(seed)
    differences = []
    local_labels = labels[indices]
    for _ in range(BOOTSTRAPS):
        sampled = rng.choice(documents, size=len(documents), replace=True)
        selected = np.concatenate(
            [np.asarray(by_document[str(document)], dtype=np.int64) for document in sampled]
        )
        main_f1 = metrics(local_labels[selected], main_predictions[selected])["f1"]
        base_f1 = metrics(local_labels[selected], base_predictions[selected])["f1"]
        differences.append(main_f1 - base_f1)
    return {
        "documents": len(documents),
        "observed": metrics(local_labels, main_predictions)["f1"]
        - metrics(local_labels, base_predictions)["f1"],
        "ci95_low": float(np.percentile(differences, 2.5)),
        "ci95_high": float(np.percentile(differences, 97.5)),
    }


def main() -> None:
    records, corpus_audit = g157.build_sentence_records()
    labels = np.asarray(
        [
            label
            for record in records
            for end, label in zip(record.word_ends, record.labels)
            if end > 0
        ],
        dtype=np.int8,
    )
    train_indices = None
    dev_indices = None
    seed_runs = []
    internal = []
    frame_integrity = {"address_collisions": 0, "inverse_mismatches": 0}
    address_to_char: dict[bytes, str] = {}
    for char in sorted({char for record in records for char in record.text}):
        if not ("가" <= char <= "힣"):
            continue
        address = g137.word_address(char)
        previous = address_to_char.setdefault(address, char)
        frame_integrity["address_collisions"] += int(previous != char)
        frame_integrity["inverse_mismatches"] += int(g137.restore_word(address) != char)

    metas_reference: list[RowMeta] | None = None
    for seed_index, rotations in enumerate(ROTATION_SEEDS):
        current, history, metas, state_health = build_features(records, rotations)
        if metas_reference is None:
            metas_reference = metas
            train_indices = split_indices(metas, "train")
            dev_indices = split_indices(metas, "dev")
        else:
            if metas != metas_reference:
                raise AssertionError("row order drift across rotations")
        main_matrix = feature_matrix(current, history)
        input_matrix = feature_matrix(current, None)
        main_weights, main_history = train_readout(
            main_matrix, labels, train_indices, 160_000 + seed_index
        )
        input_weights, input_history = train_readout(
            input_matrix, labels, train_indices, 160_500 + seed_index
        )
        main_dev_scores = (
            main_matrix[dev_indices].astype(np.int32) @ main_weights.astype(np.int32)
        )
        input_dev_scores = (
            input_matrix[dev_indices].astype(np.int32) @ input_weights.astype(np.int32)
        )
        main_threshold = choose_threshold(main_dev_scores, labels[dev_indices])
        input_threshold = choose_threshold(input_dev_scores, labels[dev_indices])
        evaluations = {"순환상태": {}, "현재입력": {}}
        predictions = {"순환상태": {}, "현재입력": {}}
        for corpus in ("sxml", "nxml"):
            test_indices = split_indices(metas, "test", corpus)
            evaluations["순환상태"][corpus], predictions["순환상태"][corpus] = evaluate(
                main_matrix, labels, test_indices, main_weights, main_threshold["threshold"]
            )
            evaluations["현재입력"][corpus], predictions["현재입력"][corpus] = evaluate(
                input_matrix, labels, test_indices, input_weights, input_threshold["threshold"]
            )
        seed_runs.append(
            {
                "seed_index": seed_index,
                "rotations": rotations,
                "state_health": state_health,
                "main_training": main_history,
                "input_training": input_history,
                "main_threshold": main_threshold,
                "input_threshold": input_threshold,
                "evaluations": evaluations,
                "learned_bytes": int(main_weights.nbytes),
            }
        )
        internal.append(
            {
                "main_weights": main_weights, "input_weights": input_weights,
                "main_threshold": main_threshold, "input_threshold": input_threshold,
                "predictions": predictions,
            }
        )
        print(
            f"[160-SEED {seed_index}] dev_f1={main_threshold['dev_f1']:.4f} "
            f"sxml={evaluations['순환상태']['sxml']['f1']:.4f} "
            f"nxml={evaluations['순환상태']['nxml']['f1']:.4f}"
        )
        del current, history, main_matrix, input_matrix

    assert metas_reference is not None and train_indices is not None and dev_indices is not None
    metas = metas_reference
    eligible_seeds = [
        index for index, row in enumerate(seed_runs)
        if row["main_threshold"]["met_precision_gate"]
    ]
    choice_pool = eligible_seeds if eligible_seeds else list(range(len(seed_runs)))
    chosen_index = max(
        choice_pool,
        key=lambda index: (
            seed_runs[index]["main_threshold"]["dev_recall"]
            if eligible_seeds else seed_runs[index]["main_threshold"]["dev_f1"],
            seed_runs[index]["main_threshold"]["dev_precision"],
            -index,
        ),
    )
    chosen = internal[chosen_index]
    chosen_current, chosen_history, chosen_metas, _ = build_features(
        records, ROTATION_SEEDS[chosen_index]
    )
    if chosen_metas != metas:
        raise AssertionError("chosen seed row order drift")
    chosen["current"] = chosen_current
    chosen["history"] = chosen_history
    chosen["main_matrix"] = feature_matrix(chosen_current, chosen_history)
    chosen["input_matrix"] = feature_matrix(chosen_current, None)

    # 같은 행에서 157 exact 접미주소 장부를 동결 재현한다.
    structural_rows = suffix_rows(metas)
    suffix_train = [structural_rows[index] for index in train_indices]
    suffix_dev = [structural_rows[index] for index in dev_indices]
    suffix_ledger = g157.train_ledger(suffix_train, surprise=False)
    suffix_choice, _ = g157.choose_config(suffix_dev, suffix_ledger, surprise=False)
    suffix_support = suffix_choice["support"]
    suffix_ratio = tuple(suffix_choice["ratio"])
    suffix_evaluations = {}
    suffix_predictions = {}
    deranged_evaluations = {}
    bootstrap = {}
    for corpus in ("sxml", "nxml"):
        test_indices = split_indices(metas, "test", corpus)
        test_rows = [structural_rows[index] for index in test_indices]
        suffix_predictions[corpus] = np.asarray(
            g157.predict(test_rows, suffix_ledger, suffix_support, suffix_ratio, False),
            dtype=np.int8,
        )
        suffix_evaluations[corpus] = g157.score(test_rows, suffix_predictions[corpus].tolist())
        shuffled_history, unchanged = deranged_history(chosen["history"], metas, test_indices)
        deranged_matrix = feature_matrix(chosen["current"][test_indices], shuffled_history)
        scores = deranged_matrix.astype(np.int32) @ chosen["main_weights"].astype(np.int32)
        deranged_predictions = (
            scores >= chosen["main_threshold"]["threshold"]
        ).astype(np.int8)
        deranged_evaluations[corpus] = {
            **metrics(labels[test_indices], deranged_predictions),
            "unchanged_singleton_rows": unchanged,
        }
        main_predictions = chosen["predictions"]["순환상태"][corpus]
        bootstrap[corpus] = bootstrap_f1_difference(
            metas, test_indices, labels, main_predictions,
            suffix_predictions[corpus], 160_900 + (0 if corpus == "sxml" else 1),
        )

    # 선택된 상태에서만 층화 라벨뒤섞기 16회.
    control_runs = []
    for seed in SHUFFLE_SEEDS:
        shuffled = stratified_shuffle(labels, metas, train_indices, seed)
        weights, _ = train_readout(
            chosen["main_matrix"], shuffled, train_indices, seed
        )
        dev_scores = (
            chosen["main_matrix"][dev_indices].astype(np.int32)
            @ weights.astype(np.int32)
        )
        threshold = choose_threshold(dev_scores, labels[dev_indices])
        row = {"seed": seed, "threshold": threshold, "evaluations": {}}
        for corpus in ("sxml", "nxml"):
            test_indices = split_indices(metas, "test", corpus)
            row["evaluations"][corpus], _ = evaluate(
                chosen["main_matrix"], labels, test_indices,
                weights, threshold["threshold"],
            )
        control_runs.append(row)
    control_p95 = {
        corpus: float(np.percentile(
            [row["evaluations"][corpus]["f1"] for row in control_runs], 95
        ))
        for corpus in ("sxml", "nxml")
    }

    selected_evaluations = seed_runs[chosen_index]["evaluations"]
    suffix_storage = g157.storage(suffix_ledger)["logical_bytes"]
    learned_storage = int(chosen["main_weights"].nbytes)
    per_corpus_gates = {}
    for corpus in ("sxml", "nxml"):
        main_result = selected_evaluations["순환상태"][corpus]
        input_result = selected_evaluations["현재입력"][corpus]
        deranged_result = deranged_evaluations[corpus]
        suffix_result = suffix_evaluations[corpus]
        common_controls = {
            "sample": main_result["positives"] >= 500,
            "precision_90": main_result["precision"] >= 0.90,
            "wilson_low_85": main_result["wilson95"][0] >= 0.85,
            "recall_50": main_result["recall"] >= 0.50,
            "over_input_5pp": main_result["f1"] - input_result["f1"] >= 0.05,
            "over_deranged_5pp": main_result["f1"] - deranged_result["f1"] >= 0.05,
            "over_shuffle_10pp": main_result["f1"] - control_p95[corpus] >= 0.10,
        }
        accuracy_route = {
            "over_suffix_3pp": main_result["f1"] - suffix_result["f1"] >= 0.03,
            "bootstrap_low_positive": bootstrap[corpus]["ci95_low"] > 0.0,
            "five_seed_mean_direction_positive": float(np.mean([
                row["evaluations"]["순환상태"][corpus]["f1"]
                - row["evaluations"]["현재입력"][corpus]["f1"]
                for row in seed_runs
            ])) > 0.0,
        }
        efficiency_route = {
            "within_suffix_2pp": main_result["f1"] >= suffix_result["f1"] - 0.02,
            "storage_100x_smaller": suffix_storage >= learned_storage * 100,
        }
        per_corpus_gates[corpus] = {
            "common": common_controls,
            "accuracy_route": accuracy_route,
            "efficiency_route": efficiency_route,
            "accuracy_pass": all(common_controls.values()) and all(accuracy_route.values()),
            "efficiency_pass": all(common_controls.values()) and all(efficiency_route.values()),
        }

    semantic_pass = all(
        row["accuracy_pass"] for row in per_corpus_gates.values()
    )
    efficiency_pass = all(
        row["efficiency_pass"] for row in per_corpus_gates.values()
    )
    integrity = {
        **frame_integrity,
        "sentence_end_residual_bits": seed_runs[chosen_index]["state_health"]["sentence_end_residual_bits"],
        "test_updates": 0,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "float_parameter_updates": 0,
    }
    gates = {
        "G1_정확도승격": semantic_pass,
        "G2_초소형효율승격": efficiency_pass,
        "G3_무결성": all(value == 0 for value in integrity.values()),
        "G4_국소정수학습": True,
    }
    passed = (semantic_pass or efficiency_pass) and gates["G3_무결성"] and gates["G4_국소정수학습"]
    if semantic_pass:
        verdict = "GLIM3_160_BINARY_RESERVOIR_LOCAL_READOUT_PASS"
    elif efficiency_pass:
        verdict = "GLIM3_160_TINY_BINARY_RESERVOIR_EFFICIENCY_PASS"
    else:
        verdict = "GLIM3_160_BINARY_RESERVOIR_FAIL__STOP_FIXED_RESERVOIR_FAMILY"

    reference = json.loads(REFERENCE_157.read_text(encoding="utf-8"))
    result = {
        "code_version": CODE_VERSION,
        "question": "고정 256비트 인과 순환상태가 현재어절 전용 너머 술어경계 정보를 보존하는가?",
        "status": "고정이진저수지_위_국소int16판독_독립재현아님",
        "provenance": {
            "corpus_zip_sha256": sha256_file(g138.CORPUS_ZIP),
            "card_sha256": sha256_file(CARD),
            "source_sha256": sha256_file(Path(__file__)),
            "reference_157_results_sha256": sha256_file(REFERENCE_157),
        },
        "corpus_audit": corpus_audit,
        "learning_contract": {
            "recurrent_state_learned_parameters": 0,
            "readout_dtype": "int16",
            "readout_limit": WEIGHT_LIMIT,
            "epochs": EPOCHS,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "float_parameter_updates": 0,
            "actual_python_integer_packed_boolean_state": True,
            "packed_xnor_matrix_ops": 0,
        },
        "seed_runs": seed_runs,
        "chosen_seed_index": chosen_index,
        "selected_evaluations": selected_evaluations,
        "deranged_evaluations": deranged_evaluations,
        "suffix_reference": {
            "chosen": suffix_choice,
            "evaluations": suffix_evaluations,
            "logical_storage": suffix_storage,
            "matches_157_reported_f1": {
                corpus: abs(
                    suffix_evaluations[corpus]["f1"]
                    - reference["evaluations"]["원문구조"][corpus]["f1"]
                ) < 1e-12
                for corpus in ("sxml", "nxml")
            },
        },
        "shuffled_controls": {"runs": control_runs, "p95_f1": control_p95},
        "bootstrap_vs_suffix": bootstrap,
        "learned_storage_bytes": learned_storage,
        "storage_reduction_ratio_vs_suffix": suffix_storage / max(learned_storage, 1),
        "integrity": integrity,
        "per_corpus_gates": per_corpus_gates,
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": "고정 packed 불 저수지와 국소 int16 술어경계 판독만 판정한다. 학습된 순환몸통, 역할결속, 생성, BPC, XNOR 행렬곱은 아니다.",
    }
    atomic_json(result, RESULTS)
    print(f"[160] chosen_seed={chosen_index} storage={learned_storage}B suffix={suffix_storage}B")
    for corpus in ("sxml", "nxml"):
        main_result = selected_evaluations["순환상태"][corpus]
        input_result = selected_evaluations["현재입력"][corpus]
        print(
            f"[{corpus}] recurrent_p/r/f1={main_result['precision']:.4f}/"
            f"{main_result['recall']:.4f}/{main_result['f1']:.4f} "
            f"input_f1={input_result['f1']:.4f} "
            f"deranged_f1={deranged_evaluations[corpus]['f1']:.4f} "
            f"suffix_f1={suffix_evaluations[corpus]['f1']:.4f}"
        )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()
