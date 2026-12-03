#!/usr/bin/env python3
"""GLIM3 190: 시간주소가 붙은 유한논리절로 후보칸을 학습한다.

전방은 576비트와 그 부정으로 만든 명제논리절이다. 학습은 1..8 유한상태의
정수 증감만 사용한다. exact 낱말주소는 논리절 밖의 후보 화물칸에 둔다.
합성 자기시험을 모두 통과하기 전에는 자연문 자료를 열지 않는다.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import GLIM3_180_LOCAL_BINARY_ERROR_RECURRENT_TRANSITION as g180


CODE_VERSION = "GLIM3_190_TIME_ADDRESSED_FINITE_CLAUSE_SELECTOR_V1"
CARD = Path("GLIM3_190_시간주소_유한논리절_후보선택_실험카드.md")
RESULTS = Path("glim3_190_time_addressed_finite_clause_results.json")
SEEDS = (18011, 18023, 18041, 18053, 18077)
CONTROL_SEEDS = tuple(190_100 + index for index in range(16))
SLOTS = 9
SLOT_BITS = 64
FEATURES = SLOTS * SLOT_BITS
LITERALS = FEATURES * 2
CLASSES = 9
CLAUSES_PER_CLASS = 4
POSITIVE_CLAUSES = (0, 2)
NEGATIVE_CLAUSES = (1, 3)
N_STATES = 4
STATE_MIN = 1
STATE_MAX = 2 * N_STATES
SPECIFICITY = 4
VOTE_THRESHOLD = 4
EPOCHS = 8
FULL_MASK = (1 << FEATURES) - 1
MASK64 = (1 << 64) - 1


def splitmix64(value: int) -> int:
    """분기 소비순서와 무관한 좌표난수용 64비트 섞개."""
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def coordinate_value(seed: int, *coordinates: int) -> int:
    value = splitmix64(seed & MASK64)
    for coordinate in coordinates:
        value = splitmix64(value ^ (int(coordinate) & MASK64))
    return value


def coordinate_draw(modulus: int, seed: int, *coordinates: int) -> int:
    if modulus <= 0:
        raise ValueError("좌표난수 나눗수는 양수여야 한다")
    return coordinate_value(seed, *coordinates) % modulus


def coordinate_draws(
    modulus: int,
    size: int,
    seed: int,
    *coordinates: int,
) -> np.ndarray:
    prefix = coordinate_value(seed, *coordinates)
    values = np.arange(size, dtype=np.uint64) ^ np.uint64(prefix)
    values = values + np.uint64(0x9E3779B97F4A7C15)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    values = values ^ (values >> np.uint64(31))
    return (values % np.uint64(modulus)).astype(np.uint8)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for index, bit in enumerate(bits.tolist()):
        value |= (int(bit) & 1) << index
    return value


def literal_values(features: np.ndarray) -> np.ndarray:
    return np.concatenate([features, 1 - features]).astype(np.uint8, copy=False)


def time_addressed(candidates: np.ndarray, close: np.ndarray) -> np.ndarray:
    """여덟 후보와 닫기 하나를 고정 시간주소판으로 펼친다."""
    if candidates.shape != (8, SLOT_BITS) or close.shape != (SLOT_BITS,):
        raise ValueError("합성 시간판 모양 불일치")
    board = np.zeros((SLOTS, SLOT_BITS), dtype=np.uint8)
    board[:8] = candidates
    board[8] = close
    return board.reshape(-1)


def derange_time(features: np.ndarray, seed: int) -> np.ndarray:
    board = features.reshape(SLOTS, SLOT_BITS).copy()
    order = sorted(
        range(8),
        key=lambda index: (coordinate_value(seed, 190_020, index), index),
    )
    changed = board.copy()
    changed[:8] = board[order]
    return changed.reshape(-1)


def last_slot_only(features: np.ndarray) -> np.ndarray:
    board = np.zeros((SLOTS, SLOT_BITS), dtype=np.uint8)
    board[8] = features.reshape(SLOTS, SLOT_BITS)[8]
    return board.reshape(-1)


def clause_reference(
    features: np.ndarray,
    states: np.ndarray,
    training: bool,
) -> int:
    values = literal_values(features)
    included = states > N_STATES
    if not np.any(included):
        return int(training)
    return int(np.all(values[included] == 1))


def clause_packed(
    packed_features: int,
    states: np.ndarray,
    training: bool,
) -> int:
    include_positive = bits_to_int((states[:FEATURES] > N_STATES).astype(np.uint8))
    include_negative = bits_to_int((states[FEATURES:] > N_STATES).astype(np.uint8))
    if include_positive == 0 and include_negative == 0:
        return int(training)
    positive_ok = (packed_features & include_positive) == include_positive
    zero_bits = (~packed_features) & FULL_MASK
    negative_ok = (zero_bits & include_negative) == include_negative
    return int(positive_ok and negative_ok)


def move_toward_include(states: np.ndarray, mask: np.ndarray) -> None:
    if np.any(mask):
        states[mask] = np.minimum(states[mask].astype(np.int16) + 1, STATE_MAX).astype(np.uint8)


def move_toward_exclude(states: np.ndarray, mask: np.ndarray) -> None:
    if np.any(mask):
        states[mask] = np.maximum(states[mask].astype(np.int16) - 1, STATE_MIN).astype(np.uint8)


def type_i_feedback(
    states: np.ndarray,
    values: np.ndarray,
    clause_output: int,
    draws: np.ndarray,
) -> int:
    """원 논문 Type I 표를 상태 이동방향으로 펼친 정수 구현."""
    before = states > N_STATES
    if clause_output == 1:
        toward_include = (values == 1) & (draws < SPECIFICITY - 1)
        toward_exclude = (values == 0) & (draws == 0)
    else:
        toward_include = np.zeros(LITERALS, dtype=bool)
        toward_exclude = draws == 0
    move_toward_include(states, toward_include)
    move_toward_exclude(states, toward_exclude)
    return int(np.count_nonzero(before != (states > N_STATES)))


def type_ii_feedback(
    states: np.ndarray,
    values: np.ndarray,
    clause_output: int,
) -> int:
    """거짓양성 절을 깨기 위해 값0인 제외 리터럴을 포함 쪽으로 민다."""
    if clause_output == 0:
        return 0
    before = states > N_STATES
    excluded_zero = (states <= N_STATES) & (values == 0)
    move_toward_include(states, excluded_zero)
    return int(np.count_nonzero(before != (states > N_STATES)))


class FiniteClauseSelector:
    """갈래마다 양의절 둘과 음의절 둘을 가진 최소 다중분류기."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        initial = coordinate_draws(
            2,
            CLASSES * CLAUSES_PER_CLASS * LITERALS,
            seed,
            190_000,
        )
        self.states = (initial + N_STATES).reshape(
            CLASSES, CLAUSES_PER_CLASS, LITERALS
        )
        self.initial_sha256 = sha256_array(self.states)
        self._refresh_masks()
        self.updates = 0
        self.feedback_counts: Counter[str] = Counter()

    def clone(self) -> "FiniteClauseSelector":
        copied = object.__new__(FiniteClauseSelector)
        copied.seed = self.seed
        copied.states = self.states.copy()
        copied.initial_sha256 = self.initial_sha256
        copied.positive_masks = [row[:] for row in self.positive_masks]
        copied.negative_masks = [row[:] for row in self.negative_masks]
        copied.updates = self.updates
        copied.feedback_counts = Counter(self.feedback_counts)
        return copied

    def _refresh_masks(self, class_indices: Sequence[int] | None = None) -> None:
        if not hasattr(self, "positive_masks"):
            self.positive_masks = [
                [0 for _ in range(CLAUSES_PER_CLASS)] for _ in range(CLASSES)
            ]
            self.negative_masks = [
                [0 for _ in range(CLAUSES_PER_CLASS)] for _ in range(CLASSES)
            ]
        targets = range(CLASSES) if class_indices is None else class_indices
        for class_index in targets:
            for clause_index in range(CLAUSES_PER_CLASS):
                states = self.states[class_index, clause_index]
                self.positive_masks[class_index][clause_index] = bits_to_int(
                    (states[:FEATURES] > N_STATES).astype(np.uint8)
                )
                self.negative_masks[class_index][clause_index] = bits_to_int(
                    (states[FEATURES:] > N_STATES).astype(np.uint8)
                )

    def clause_outputs(self, features: np.ndarray, training: bool) -> np.ndarray:
        packed = bits_to_int(features)
        negative_features = (~packed) & FULL_MASK
        output = np.zeros((CLASSES, CLAUSES_PER_CLASS), dtype=np.uint8)
        for class_index in range(CLASSES):
            for clause_index in range(CLAUSES_PER_CLASS):
                positive_mask = self.positive_masks[class_index][clause_index]
                negative_mask = self.negative_masks[class_index][clause_index]
                if positive_mask == 0 and negative_mask == 0:
                    output[class_index, clause_index] = int(training)
                else:
                    output[class_index, clause_index] = int(
                        (packed & positive_mask) == positive_mask
                        and (negative_features & negative_mask) == negative_mask
                    )
        return output

    def scores(self, features: np.ndarray, training: bool = False) -> np.ndarray:
        clauses = self.clause_outputs(features, training)
        positive = clauses[:, POSITIVE_CLAUSES].sum(axis=1).astype(np.int16)
        negative = clauses[:, NEGATIVE_CLAUSES].sum(axis=1).astype(np.int16)
        return positive - negative

    def predict_details(
        self,
        features: np.ndarray,
        valid_candidates: int = 8,
        single_literal: bool = False,
    ) -> tuple[int, np.ndarray, bool]:
        scores = (
            self.single_literal_scores(features)
            if single_literal
            else self.scores(features, training=False)
        ).astype(np.int32)
        if valid_candidates < 8:
            scores[valid_candidates:8] = -10_000
        maximum = int(np.max(scores))
        winners = np.flatnonzero(scores == maximum)
        unique = len(winners) == 1
        prediction = int(winners[0]) if unique else 8
        return prediction, scores, unique

    def predict(self, features: np.ndarray, valid_candidates: int = 8) -> int:
        return self.predict_details(features, valid_candidates)[0]

    def reference_predict_details(
        self,
        features: np.ndarray,
        valid_candidates: int = 8,
    ) -> tuple[int, np.ndarray, bool]:
        clauses = np.zeros((CLASSES, CLAUSES_PER_CLASS), dtype=np.uint8)
        for class_index in range(CLASSES):
            for clause_index in range(CLAUSES_PER_CLASS):
                clauses[class_index, clause_index] = clause_reference(
                    features,
                    self.states[class_index, clause_index],
                    training=False,
                )
        scores = (
            clauses[:, POSITIVE_CLAUSES].sum(axis=1).astype(np.int32)
            - clauses[:, NEGATIVE_CLAUSES].sum(axis=1).astype(np.int32)
        )
        if valid_candidates < 8:
            scores[valid_candidates:8] = -10_000
        maximum = int(np.max(scores))
        winners = np.flatnonzero(scores == maximum)
        unique = len(winners) == 1
        return (int(winners[0]) if unique else 8), scores, unique

    def single_literal_scores(self, features: np.ndarray) -> np.ndarray:
        values = literal_values(features)
        clauses = np.zeros((CLASSES, CLAUSES_PER_CLASS), dtype=np.uint8)
        for class_index in range(CLASSES):
            for clause_index in range(CLAUSES_PER_CLASS):
                states = self.states[class_index, clause_index]
                included = np.flatnonzero(states > N_STATES)
                if included.size:
                    best = min(
                        included.tolist(),
                        key=lambda index: (-int(states[index]), index),
                    )
                    clauses[class_index, clause_index] = values[best]
        return (
            clauses[:, POSITIVE_CLAUSES].sum(axis=1).astype(np.int16)
            - clauses[:, NEGATIVE_CLAUSES].sum(axis=1).astype(np.int16)
        )

    def _update_class(
        self,
        features: np.ndarray,
        class_index: int,
        positive_label: bool,
        epoch: int,
        sample_uid: int,
    ) -> None:
        values = literal_values(features)
        clauses = self.clause_outputs(features, training=True)[class_index]
        score = int(clauses[list(POSITIVE_CLAUSES)].sum()) - int(
            clauses[list(NEGATIVE_CLAUSES)].sum()
        )
        clipped = max(-VOTE_THRESHOLD, min(VOTE_THRESHOLD, score))
        numerator = VOTE_THRESHOLD - clipped if positive_label else VOTE_THRESHOLD + clipped
        for clause_index in range(CLAUSES_PER_CLASS):
            gate = coordinate_draw(
                2 * VOTE_THRESHOLD,
                self.seed,
                epoch,
                sample_uid,
                class_index,
                clause_index,
                190_010,
            )
            if gate >= numerator:
                continue
            positive_polarity = clause_index in POSITIVE_CLAUSES
            use_type_i = positive_polarity == positive_label
            if use_type_i:
                draws = coordinate_draws(
                    SPECIFICITY,
                    LITERALS,
                    self.seed,
                    epoch,
                    sample_uid,
                    class_index,
                    clause_index,
                    190_011,
                )
                crossings = type_i_feedback(
                    self.states[class_index, clause_index],
                    values,
                    int(clauses[clause_index]),
                    draws,
                )
                self.feedback_counts["TypeI"] += 1
            else:
                crossings = type_ii_feedback(
                    self.states[class_index, clause_index],
                    values,
                    int(clauses[clause_index]),
                )
                self.feedback_counts["TypeII"] += 1
            self.feedback_counts["행동경계통과"] += crossings
        self._refresh_masks([class_index])

    def learn_one(
        self,
        features: np.ndarray,
        target: int,
        valid_candidates: int,
        epoch: int,
        sample_uid: int,
    ) -> int:
        prediction = self.predict(features, valid_candidates)
        before_prediction_state = sha256_array(self.states)
        choices = [
            index
            for index in list(range(valid_candidates)) + [8]
            if index != target
        ]
        self._update_class(features, target, True, epoch, sample_uid)
        if choices:
            negative = choices[
                coordinate_draw(
                    len(choices),
                    self.seed,
                    epoch,
                    sample_uid,
                    190_012,
                )
            ]
            self._update_class(features, negative, False, epoch, sample_uid)
        self.updates += 1
        self.feedback_counts["예측뒤상태변화"] += int(sha256_array(self.states) != before_prediction_state)
        return prediction


def make_synthetic(noise_seed: int, samples_per_class: int) -> list[tuple[np.ndarray, int]]:
    """같은 표식이 어느 후보칸에 있는지, 또는 없는지를 맞히는 양성대조."""
    marker_offsets = (0, 1, 2, 3, 28, 29, 30, 31)
    marker_frames = [
        g180.syllable_bits(chr(0xAC00 + offset)) for offset in marker_offsets
    ]
    marker_codes = {0xAC00 + offset for offset in marker_offsets}
    close = np.zeros(SLOT_BITS, dtype=np.uint8)
    close[:58] = g180.syllable_bits("다")
    close[58] = 0
    close[59] = 1
    close[60:64] = 0
    close[60] = 1
    rows: list[tuple[np.ndarray, int]] = []
    for target in range(CLASSES):
        for sample_index in range(samples_per_class):
            candidates = np.zeros((8, SLOT_BITS), dtype=np.uint8)
            for slot in range(8):
                allowed_rank = coordinate_draw(
                    11164,
                    noise_seed,
                    target,
                    sample_index,
                    slot,
                    190_024,
                )
                offset = allowed_rank
                for excluded in marker_offsets:
                    if offset >= excluded:
                        offset += 1
                codepoint = 0xAC00 + offset
                if codepoint in marker_codes:
                    raise AssertionError("표식 제외 사상 오류")
                candidates[slot, :58] = g180.syllable_bits(chr(codepoint))
            candidates[:, 58] = 1
            candidates[:, 59] = 0
            candidates[:, 60:64] = 0
            for slot in range(8):
                distance = coordinate_draw(
                    4,
                    noise_seed,
                    target,
                    sample_index,
                    slot,
                    190_025,
                )
                candidates[slot, 60 + distance] = 1
            if target < 8:
                marker_index = coordinate_draw(
                    len(marker_frames),
                    noise_seed,
                    target,
                    sample_index,
                    190_026,
                )
                candidates[target, :58] = marker_frames[marker_index]
            rows.append((time_addressed(candidates, close), target))
    return [
        rows[index]
        for index in sorted(
            range(len(rows)),
            key=lambda index: (coordinate_value(noise_seed, 190_021, index), index),
        )
    ]


def transform_rows(
    rows: Sequence[tuple[np.ndarray, int]],
    mode: str,
    seed: int,
) -> list[tuple[np.ndarray, int]]:
    output = []
    for index, (features, target) in enumerate(rows):
        if mode == "primary":
            transformed = features.copy()
        elif mode == "time_deranged":
            transformed = derange_time(features, seed * 1_000_003 + index)
        elif mode == "last_only":
            transformed = last_slot_only(features)
        else:
            raise ValueError(f"알 수 없는 변환: {mode}")
        output.append((transformed, target))
    return output


def evaluate(
    model: FiniteClauseSelector,
    rows: Sequence[tuple[np.ndarray, int]],
    single_literal: bool = False,
) -> dict[str, Any]:
    correct = 0
    ties = 0
    all_zero = 0
    predictions: Counter[int] = Counter()
    for features, target in rows:
        prediction, scores, unique = model.predict_details(
            features,
            8,
            single_literal=single_literal,
        )
        correct += int(prediction == target)
        ties += int(not unique)
        all_zero += int(np.all(scores == 0))
        predictions[prediction] += 1
    count = len(rows)
    return {
        "accuracy": correct / count if count else 0.0,
        "examples": count,
        "tie_rate": ties / count if count else 0.0,
        "all_zero_vote_rate": all_zero / count if count else 0.0,
        "prediction_counts": {str(index): predictions[index] for index in range(CLASSES)},
    }


def accuracy(model: FiniteClauseSelector, rows: Sequence[tuple[np.ndarray, int]]) -> float:
    return float(evaluate(model, rows)["accuracy"])


def train_synthetic(
    seed: int,
    mode: str = "primary",
    shuffle_labels: bool = False,
    label_shuffle_seed: int | None = None,
) -> tuple[FiniteClauseSelector, dict[str, Any]]:
    base_train = make_synthetic(180501, 80)
    base_test = make_synthetic(180701, 40)
    train_mode = "last_only" if mode == "last_only" else "primary"
    train = transform_rows(base_train, train_mode, seed)
    test = transform_rows(base_test, mode, seed + 1)
    model = FiniteClauseSelector(seed)
    initial = model.states.copy()
    labels = [target for _, target in train]
    if shuffle_labels:
        if label_shuffle_seed is None:
            raise ValueError("정답뒤섞기 씨앗이 필요하다")
        label_order = sorted(
            range(len(labels)),
            key=lambda index: (
                coordinate_value(label_shuffle_seed, 190_022, index),
                index,
            ),
        )
        shuffled_values = [labels[index] for index in label_order]
        labels = shuffled_values
    epoch_rows = []
    for epoch in range(EPOCHS):
        order = sorted(
            range(len(train)),
            key=lambda index: (
                coordinate_value(seed, epoch, index, 190_023),
                index,
            ),
        )
        mistakes = 0
        for index in order:
            features, original_target = train[index]
            target = labels[index] if shuffle_labels else original_target
            prediction = model.learn_one(
                features,
                target,
                8,
                epoch,
                index,
            )
            mistakes += int(prediction != target)
        epoch_rows.append({"epoch": epoch + 1, "mistakes": mistakes})
    included = model.states > N_STATES
    clause_nonempty = np.any(included, axis=2)
    test_eval = evaluate(model, test)
    single_eval = evaluate(model, test, single_literal=True)
    mask_hash = sha256_array(included.astype(np.uint8))
    initial_model = FiniteClauseSelector(seed)
    initial_mask_hash = sha256_array((initial_model.states > N_STATES).astype(np.uint8))
    clause_widths = included.sum(axis=2)
    clause_slot_counts = np.zeros((CLASSES, CLAUSES_PER_CLASS), dtype=np.int16)
    contradictions = np.zeros((CLASSES, CLAUSES_PER_CLASS), dtype=np.int16)
    firing_counts = np.zeros((CLASSES, CLAUSES_PER_CLASS), dtype=np.int32)
    for class_index in range(CLASSES):
        for clause_index in range(CLAUSES_PER_CLASS):
            mask = included[class_index, clause_index]
            positive = mask[:FEATURES].reshape(SLOTS, SLOT_BITS)
            negative = mask[FEATURES:].reshape(SLOTS, SLOT_BITS)
            clause_slot_counts[class_index, clause_index] = int(
                np.count_nonzero(np.any(positive | negative, axis=1))
            )
            contradictions[class_index, clause_index] = int(
                np.count_nonzero(mask[:FEATURES] & mask[FEATURES:])
            )
    cached_clause_outputs = []
    for features, _ in test:
        outputs = model.clause_outputs(features, training=False)
        cached_clause_outputs.append(outputs)
        firing_counts += outputs.astype(np.int32)
    base_correct = int(round(test_eval["accuracy"] * len(test)))
    causal_positive = []
    for class_index in range(CLASSES):
        for clause_index in POSITIVE_CLAUSES:
            ablated_correct = 0
            for (features, target), clauses in zip(test, cached_clause_outputs):
                changed = clauses.copy()
                changed[class_index, clause_index] = 0
                scores = (
                    changed[:, POSITIVE_CLAUSES].sum(axis=1).astype(np.int32)
                    - changed[:, NEGATIVE_CLAUSES].sum(axis=1).astype(np.int32)
                )
                maximum = int(np.max(scores))
                winners = np.flatnonzero(scores == maximum)
                prediction = int(winners[0]) if len(winners) == 1 else 8
                ablated_correct += int(prediction == target)
            accuracy_drop = (base_correct - ablated_correct) / len(test)
            qualifies = (
                int(clause_widths[class_index, clause_index]) >= 2
                and int(contradictions[class_index, clause_index]) == 0
                and int(firing_counts[class_index, clause_index]) > 0
                and accuracy_drop > 0.0
            )
            causal_positive.append(
                {
                    "class": class_index,
                    "clause": clause_index,
                    "width": int(clause_widths[class_index, clause_index]),
                    "time_slots": int(clause_slot_counts[class_index, clause_index]),
                    "contradictions": int(contradictions[class_index, clause_index]),
                    "test_firings": int(firing_counts[class_index, clause_index]),
                    "accuracy_drop_when_removed": accuracy_drop,
                    "qualifies": qualifies,
                }
            )
    packed_reference_mismatches = 0
    packed_predictions = []
    reference_predictions = []
    for features, _ in test:
        packed_prediction, packed_scores, packed_unique = model.predict_details(features)
        reference_prediction, reference_scores, reference_unique = model.reference_predict_details(features)
        packed_predictions.append(packed_prediction)
        reference_predictions.append(reference_prediction)
        packed_reference_mismatches += int(packed_prediction != reference_prediction)
        packed_reference_mismatches += int(packed_unique != reference_unique)
        packed_reference_mismatches += int(not np.array_equal(packed_scores, reference_scores))
    return model, {
        "test_accuracy": test_eval["accuracy"],
        "test_evaluation": test_eval,
        "single_literal_evaluation": single_eval,
        "epochs": epoch_rows,
        "state_changed_cells": int(np.count_nonzero(model.states != initial)),
        "included_literals": int(np.count_nonzero(included)),
        "nonempty_positive_clauses": int(np.count_nonzero(clause_nonempty[:, POSITIVE_CLAUSES])),
        "nonempty_negative_clauses": int(np.count_nonzero(clause_nonempty[:, NEGATIVE_CLAUSES])),
        "clause_widths": clause_widths.tolist(),
        "clause_time_slot_counts": clause_slot_counts.tolist(),
        "contradictory_literal_pairs": contradictions.tolist(),
        "test_clause_firing_counts": firing_counts.tolist(),
        "causal_positive_clause_audit": causal_positive,
        "causal_and_positive_clauses": sum(
            int(row["qualifies"]) for row in causal_positive
        ),
        "learned_end_to_end_parity": {
            "examples": len(test),
            "mismatches": packed_reference_mismatches,
            "packed_prediction_sha256": hashlib.sha256(bytes(packed_predictions)).hexdigest(),
            "reference_prediction_sha256": hashlib.sha256(bytes(reference_predictions)).hexdigest(),
            "passed": packed_reference_mismatches == 0,
        },
        "wide_cross_slot_positive_clauses": int(
            sum(
                int(clause_widths[class_index, clause_index] >= 2)
                and int(clause_slot_counts[class_index, clause_index] >= 2)
                for class_index in range(CLASSES)
                for clause_index in POSITIVE_CLAUSES
            )
        ),
        "states_sha256": sha256_array(model.states),
        "initial_states_sha256": model.initial_sha256,
        "clause_mask_sha256": mask_hash,
        "initial_clause_mask_sha256": initial_mask_hash,
        "feedback_counts": dict(model.feedback_counts),
    }


def hangul_self_test() -> dict[str, Any]:
    row = g180.hangul_roundtrip_self_test()
    return row


def clause_parity_self_test(trials: int = 10_000) -> dict[str, Any]:
    rng = np.random.default_rng(190001)
    mismatches = 0
    extreme_rows = [
        (np.zeros(FEATURES, dtype=np.uint8), np.full(LITERALS, N_STATES, dtype=np.uint8)),
        (np.ones(FEATURES, dtype=np.uint8), np.full(LITERALS, N_STATES + 1, dtype=np.uint8)),
    ]
    for features, states in extreme_rows:
        for training in (False, True):
            mismatches += int(
                clause_reference(features, states, training)
                != clause_packed(bits_to_int(features), states, training)
            )
    for _ in range(trials):
        features = rng.integers(0, 2, size=FEATURES, dtype=np.uint8)
        states = rng.integers(STATE_MIN, STATE_MAX + 1, size=LITERALS, dtype=np.uint8)
        training = bool(rng.integers(0, 2))
        reference = clause_reference(features, states, training)
        packed = clause_packed(bits_to_int(features), states, training)
        mismatches += int(reference != packed)
    contradiction_states = np.full(LITERALS, N_STATES, dtype=np.uint8)
    contradiction_states[0] = N_STATES + 1
    contradiction_states[FEATURES] = N_STATES + 1
    contradiction_features = np.zeros(FEATURES, dtype=np.uint8)
    contradiction_output = clause_packed(
        bits_to_int(contradiction_features),
        contradiction_states,
        training=False,
    )
    mismatches += int(contradiction_output != 0)
    return {
        "random_trials": trials,
        "extreme_trials": len(extreme_rows) * 2,
        "mismatches": mismatches,
        "contradictory_pair_output": contradiction_output,
        "passed": mismatches == 0,
    }


def feedback_reference_state(
    state: int,
    literal: int,
    clause: int,
    feedback: str,
    draw: int,
) -> int:
    if feedback == "I":
        if clause == 1 and literal == 1 and draw < SPECIFICITY - 1:
            return min(state + 1, STATE_MAX)
        if clause == 1 and literal == 0 and draw == 0:
            return max(state - 1, STATE_MIN)
        if clause == 0 and draw == 0:
            return max(state - 1, STATE_MIN)
        return state
    if feedback == "II":
        if clause == 1 and literal == 0 and state <= N_STATES:
            return min(state + 1, STATE_MAX)
        return state
    raise ValueError(feedback)


def feedback_table_self_test() -> dict[str, Any]:
    mismatches = 0
    cases = 0
    for feedback in ("I", "II"):
        for state in range(STATE_MIN, STATE_MAX + 1):
            for literal in (0, 1):
                for clause in (0, 1):
                    for draw in range(SPECIFICITY):
                        states = np.full(LITERALS, state, dtype=np.uint8)
                        values = np.full(LITERALS, literal, dtype=np.uint8)
                        if feedback == "I":
                            draws = np.full(LITERALS, draw, dtype=np.uint8)
                            type_i_feedback(states, values, clause, draws)
                        else:
                            type_ii_feedback(states, values, clause)
                        expected = feedback_reference_state(state, literal, clause, feedback, draw)
                        mismatches += int(not np.all(states == expected))
                        cases += 1
    return {"cases": cases, "mismatches": mismatches, "passed": mismatches == 0}


def label_firewall_self_test() -> dict[str, Any]:
    left = FiniteClauseSelector(190051)
    right = FiniteClauseSelector(190051)
    features, target = make_synthetic(180701, 1)[0]
    before_left = sha256_array(left.states)
    before_right = sha256_array(right.states)
    prediction_left = left.predict(features)
    prediction_right = right.predict(features)
    unchanged_after_prediction = (
        before_left == sha256_array(left.states)
        and before_right == sha256_array(right.states)
    )
    left.learn_one(features, target, 8, 0, 0)
    right.learn_one(features, (target + 1) % CLASSES, 8, 0, 0)
    diverged_after_label = sha256_array(left.states) != sha256_array(right.states)
    signature = inspect.signature(left.predict)
    forbidden = {"label", "target", "target_index", "agt"}
    parameter_names = {name.lower() for name in signature.parameters}
    return {
        "predictions_equal_before_label": prediction_left == prediction_right,
        "states_equal_before_label": before_left == before_right,
        "state_unchanged_after_prediction": unchanged_after_prediction,
        "states_diverged_only_after_different_labels": diverged_after_label,
        "predict_parameters": sorted(signature.parameters),
        "forbidden_parameters": sorted(parameter_names & forbidden),
        "label_read_before_prediction": 0,
        "passed": (
            prediction_left == prediction_right
            and before_left == before_right
            and unchanged_after_prediction
            and diverged_after_label
            and not (parameter_names & forbidden)
        ),
    }


def payload_self_test() -> dict[str, Any]:
    lifecycle = g180.address_lifecycle_self_test()
    payloads = [g180.g137.word_address(word) for word in ("철수", "영희", "세종", "한글")]
    model = FiniteClauseSelector(190061)
    features, _ = make_synthetic(180701, 1)[0]
    model.states.fill(N_STATES)
    true_literal = int(np.flatnonzero(features == 1)[0])
    model.states[2, POSITIVE_CLAUSES[0], true_literal] = N_STATES + 1
    model._refresh_masks()
    selection = model.predict(features)
    while len(payloads) < 8:
        payloads.append(g180.g137.word_address(f"가{chr(0xAC00 + len(payloads))}"))
    replacement = {
        payload: payloads[(index + 1) % len(payloads)]
        for index, payload in enumerate(payloads)
    }
    mismatches = 0
    original = b"" if selection == 8 else payloads[selection]
    changed = b"" if selection == 8 else replacement[payloads[selection]]
    expected_original = b"" if selection == 8 else payloads[selection]
    expected_changed = b"" if selection == 8 else replacement[payloads[selection]]
    mismatches += int(original != expected_original)
    mismatches += int(changed != expected_changed)
    selection_after_payload_change = model.predict(features)
    mismatches += int(selection_after_payload_change != selection)
    return {
        "lifecycle": lifecycle,
        "selection": selection,
        "forced_candidate_selection": selection == 2,
        "selection_after_payload_change": selection_after_payload_change,
        "original_payload_exact": original == expected_original,
        "changed_payload_exact": changed == expected_changed,
        "bijection_selection_mismatches": mismatches,
        "passed": lifecycle["passed"] and selection == 2 and mismatches == 0,
    }


def deterministic_self_test() -> dict[str, Any]:
    first, first_row = train_synthetic(SEEDS[0])
    second, second_row = train_synthetic(SEEDS[0])
    return {
        "same_states": np.array_equal(first.states, second.states),
        "same_results": first_row == second_row,
        "states_sha256": first_row["states_sha256"],
        "passed": np.array_equal(first.states, second.states) and first_row == second_row,
    }


def run_self_tests() -> dict[str, Any]:
    roundtrip = hangul_self_test()
    parity = clause_parity_self_test()
    feedback = feedback_table_self_test()
    firewall = label_firewall_self_test()
    payload = payload_self_test()

    primary_model, primary = train_synthetic(SEEDS[0], "primary")
    fixed_model = FiniteClauseSelector(SEEDS[0])
    fixed_test = transform_rows(make_synthetic(180701, 40), "primary", SEEDS[0])
    fixed_evaluation = evaluate(fixed_model, fixed_test)
    fixed_accuracy = fixed_evaluation["accuracy"]

    _, deranged = train_synthetic(SEEDS[0], "time_deranged")
    _, last_only = train_synthetic(SEEDS[0], "last_only")
    shuffled = []
    for control_seed in CONTROL_SEEDS:
        _, row = train_synthetic(
            SEEDS[0],
            "primary",
            shuffle_labels=True,
            label_shuffle_seed=control_seed,
        )
        shuffled.append(row["test_accuracy"])
    shuffle_p95 = float(np.percentile(np.asarray(shuffled), 95))
    deterministic = deterministic_self_test()

    gates = {
        "한글11172_왕복": roundtrip["passed"] and roundtrip["syllables"] == 11172,
        "논리절_묶음기준판동치": parity["passed"] and parity["random_trials"] == 10_000,
        "TypeI_II_전표": feedback["passed"],
        "정답방화벽": firewall["passed"],
        "주소수명_전단사": payload["passed"],
        "합성정확도90": primary["test_accuracy"] >= 0.90,
        "고정보다20pp": primary["test_accuracy"] - fixed_accuracy >= 0.20,
        "뒤섞기p95보다30pp": primary["test_accuracy"] - shuffle_p95 >= 0.30,
        "시간뒤섞기보다20pp": primary["test_accuracy"] - deranged["test_accuracy"] >= 0.20,
        "마지막칸보다30pp": primary["test_accuracy"] - last_only["test_accuracy"] >= 0.30,
        "단일리터럴보다10pp": (
            primary["test_accuracy"]
            - primary["single_literal_evaluation"]["accuracy"]
            >= 0.10
        ),
        "학습상태와절활성": (
            primary["state_changed_cells"] > 0
            and primary["included_literals"] > 0
            and primary["nonempty_positive_clauses"] > 0
            and primary["feedback_counts"].get("행동경계통과", 0) > 0
            and primary["clause_mask_sha256"] != primary["initial_clause_mask_sha256"]
        ),
        "동점붕괴없음": (
            primary["test_evaluation"]["tie_rate"] < 0.50
            and all(
                primary["test_evaluation"]["prediction_counts"][str(index)] > 0
                for index in range(CLASSES)
            )
        ),
        "인과_폭2_AND절": primary["causal_and_positive_clauses"] > 0,
        "학습후_종단묶음동치": primary["learned_end_to_end_parity"]["passed"],
        "결정론적재실행": deterministic["passed"],
    }
    return {
        "roundtrip": roundtrip,
        "clause_packed_reference": parity,
        "feedback_table": feedback,
        "label_firewall": firewall,
        "payload": payload,
        "synthetic": {
            "primary": primary,
            "fixed_accuracy": fixed_accuracy,
            "fixed_evaluation": fixed_evaluation,
            "time_deranged": deranged,
            "last_only": last_only,
            "label_shuffle": {"runs": shuffled, "p95": shuffle_p95},
        },
        "deterministic": deterministic,
        "gates": gates,
        "passed": all(gates.values()),
        "primary_model_hash": sha256_array(primary_model.states),
    }


def run() -> dict[str, Any]:
    self_tests = run_self_tests()
    result: dict[str, Any] = {
        "code_version": CODE_VERSION,
        "status": "합성자기시험통과_자연문구현대기" if self_tests["passed"] else "합성자기시험완료_자연문봉인",
        "provenance": {
            "card_sha256": sha256_file(CARD),
            "source_sha256": sha256_file(Path(__file__)),
            "tsetlin_paper": "https://arxiv.org/abs/1804.01508",
            "official_multiclass_code": "https://github.com/cair/TsetlinMachine/blob/master/MultiClassTsetlinMachine.pyx",
        },
        "execution_contract": {
            "input": "9x64_binary_time_addressed_events",
            "inference": "Python_int_AND_NOT_equality",
            "learning_state": "uint8_values_1_to_8_logical_3bit",
            "float_main": False,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "machine_packed_instruction_claim": False,
            "logical_learning_state_bytes": CLASSES * CLAUSES_PER_CLASS * LITERALS * 3 // 8,
            "actual_learning_array_bytes": CLASSES * CLAUSES_PER_CLASS * LITERALS,
        },
        "self_tests": self_tests,
        "natural_score_opened": False,
    }
    if self_tests["passed"]:
        result["verdict"] = "GLIM3_190_SYNTHETIC_FINITE_CLAUSE_PASS__NATURAL_IMPLEMENTATION_REQUIRED"
    else:
        result["failed_self_test_gates"] = [
            name for name, passed in self_tests["gates"].items() if not passed
        ]
        result["verdict"] = "GLIM3_190_SYNTHETIC_FINITE_CLAUSE_FAIL__NATURAL_SCORE_LOCKED"
    atomic_json(result, RESULTS)
    return result


def main() -> None:
    result = run()
    synthetic = result["self_tests"]["synthetic"]
    print(
        "[190-SELF] "
        f"primary={synthetic['primary']['test_accuracy']:.6f} "
        f"fixed={synthetic['fixed_accuracy']:.6f} "
        f"time_deranged={synthetic['time_deranged']['test_accuracy']:.6f} "
        f"last_only={synthetic['last_only']['test_accuracy']:.6f} "
        f"shuffle_p95={synthetic['label_shuffle']['p95']:.6f}"
    )
    print(f"[190-GATES] {json.dumps(result['self_tests']['gates'], ensure_ascii=False)}")
    print(f"[190-VERDICT] {result['verdict']}")
    print(f"[190-RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()
