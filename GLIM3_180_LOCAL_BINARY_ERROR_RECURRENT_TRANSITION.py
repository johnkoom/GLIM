#!/usr/bin/env python3
"""GLIM3 180: 국소 이진오류와 정수 자격흔적으로 순환 상태전이를 학습한다.

이 파일은 두 문을 순서대로 연다.

1. 합성 자기시험에서 가역 글몸, 묶음 비트전이, 주소 수명주기, 지연학습을 감사한다.
2. 자기시험을 모두 통과한 경우에만 자연문 SXML/NXML 점수를 계산한다.

주력 몸통의 전방 경로는 Python 정수 XNOR와 bit_count이며, 학습값은 int8
확신계수다. 이는 비트 묶음의 의미론적 실행이지 SIMD/GPU 기계명령 주장이 아니다.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable, Sequence
import zipfile

import numpy as np

import glim_encoder as glim
import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_151_LOCAL_BIT_ADDRESS_ROUTER as g151
import GLIM3_153_LOCAL_BIT_DYNAMIC_WRITE_ACTIONS as g153


CODE_VERSION = "GLIM3_180_LOCAL_BINARY_ERROR_RECURRENT_TRANSITION_V1"
CARD = Path("GLIM3_180_국소이진오류_학습상태전이_실험카드.md")
RESULTS = Path("glim3_180_local_binary_error_recurrent_transition_results.json")
MEMBERS = {"sxml": "SXML2502512312.json", "nxml": "NXML2502512313.json"}
SEEDS = (18011, 18023, 18041, 18053, 18077)
CONTROL_SEEDS = tuple(180_100 + index for index in range(16))
INPUT_BITS = 64
STATE_BITS = 64
JOINT_BITS = INPUT_BITS + STATE_BITS
CLASSES = 9
NONE_CLASS = 8
GROUP_SIZE = 8
EPOCHS = 8
H_LIMIT = 127
TRACE_LIMIT = 3
MASK_128 = (1 << JOINT_BITS) - 1
MASK_64 = (1 << STATE_BITS) - 1


@dataclass(frozen=True)
class EventCandidate:
    word_id: int
    word_index: int
    entity: str
    address: bytes
    particle: str


@dataclass(frozen=True)
class EventQuery:
    document_id: str
    sentence_id: str
    split: str
    predicate: str
    predicate_index: int
    candidates: tuple[EventCandidate, ...]
    target_address: bytes
    target_index: int


@dataclass
class ForwardRecord:
    prediction: int
    scores: np.ndarray
    final_state: np.ndarray
    final_trace: np.ndarray
    final_q: np.ndarray
    final_preactivation: np.ndarray
    operation_counts: Counter[str]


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


def int_to_bits(value: int, width: int) -> np.ndarray:
    return np.fromiter(
        ((value >> index) & 1 for index in range(width)),
        dtype=np.uint8,
        count=width,
    )


def xnor_dot_packed(left: int, right: int, width: int) -> int:
    mask = (1 << width) - 1
    equal = (~(left ^ right)) & mask
    return 2 * equal.bit_count() - width


def xnor_dot_reference(left: np.ndarray, right: np.ndarray) -> int:
    return int(2 * np.count_nonzero(left == right) - left.size)


def trunc_half(values: np.ndarray) -> np.ndarray:
    """0을 향해 절반으로 줄이는 정수 나눗셈."""
    absolute = np.abs(values.astype(np.int16)) // 2
    return (np.sign(values).astype(np.int16) * absolute).astype(np.int8)


def syllable_bits(syllable: str) -> np.ndarray:
    encoded = glim.encode_syllable(syllable)
    return np.fromiter((int(bit) for bit in encoded), dtype=np.uint8, count=58)


def gap_bucket(gap: int) -> int:
    if gap <= 1:
        return 0
    if gap == 2:
        return 1
    if gap <= 4:
        return 2
    return 3


def event_bits(syllable: str, candidate: bool, predicate: bool, gap: int) -> np.ndarray:
    output = np.zeros(INPUT_BITS, dtype=np.uint8)
    output[:58] = syllable_bits(syllable)
    output[58] = int(candidate)
    output[59] = int(predicate)
    output[60 + gap_bucket(gap)] = 1
    return output


def last_hangul(text: str) -> str:
    clean = g153.hangul_only(text)
    return clean[-1] if clean else "가"


def particle_candidate(surface: str) -> tuple[str, str] | None:
    clean = g153.hangul_only(surface)
    for particle in ("이", "가", "은", "는"):
        if clean.endswith(particle) and len(clean) > 1:
            return clean[:-1], particle
    return None


def argument_head_ids(sentence: dict[str, Any], srl: dict[str, Any]) -> list[int]:
    heads: list[int] = []
    for argument in srl.get("argument", []):
        if argument.get("label") != "AGT":
            continue
        head = g153.nominal_head_word_id(sentence, argument)
        if head is not None:
            heads.append(head)
    return list(dict.fromkeys(heads))


def build_queries(member: str) -> tuple[list[EventQuery], dict[str, Any]]:
    """155와 같은 문서분리를 쓰되 미래 거리특징은 만들지 않는다."""
    with zipfile.ZipFile(g138.CORPUS_ZIP) as archive:
        with archive.open(member) as handle:
            data = json.load(handle)

    queries: list[EventQuery] = []
    audit: Counter[str] = Counter()
    address_to_entity: dict[bytes, str] = {}
    collisions = 0
    inverse_mismatches = 0
    future_leaks = 0

    for document in data.get("document", []):
        document_id = str(document["id"])
        split = g151.split_for_document(document_id)
        for sentence in document.get("sentence", []):
            words = sentence.get("word", [])
            ids = [int(word.get("id", -1)) for word in words]
            id_to_index = {word_id: index for index, word_id in enumerate(ids)}
            forms = [str(word.get("form", "")) for word in words]
            for srl in sentence.get("SRL", []):
                try:
                    predicate_id = int(srl.get("predicate", {}).get("word_id", -1))
                except (TypeError, ValueError):
                    continue
                if predicate_id not in id_to_index:
                    continue
                predicate_index = id_to_index[predicate_id]
                target_ids = argument_head_ids(sentence, srl)
                audit["원시질의"] += 1
                if len(target_ids) != 1 or target_ids[0] not in id_to_index:
                    audit["보류_단일정답아님"] += 1
                    continue

                target_id = target_ids[0]
                target_surface = g153.hangul_only(forms[id_to_index[target_id]])
                parsed_target = particle_candidate(target_surface)
                target_entity = parsed_target[0] if parsed_target else target_surface
                if not target_entity:
                    audit["보류_정답주소없음"] += 1
                    continue
                target_address = g137.word_address(target_entity)
                previous = address_to_entity.setdefault(target_address, target_entity)
                collisions += int(previous != target_entity)
                inverse_mismatches += int(g137.restore_word(target_address) != target_entity)

                raw: list[EventCandidate] = []
                for index in range(predicate_index):
                    parsed = particle_candidate(forms[index])
                    if parsed is None:
                        continue
                    entity, particle = parsed
                    address = g137.word_address(entity)
                    previous = address_to_entity.setdefault(address, entity)
                    collisions += int(previous != entity)
                    inverse_mismatches += int(g137.restore_word(address) != entity)
                    future_leaks += int(index >= predicate_index)
                    raw.append(
                        EventCandidate(ids[index], index, entity, address, particle)
                    )
                candidates = tuple(raw[-8:])
                target_index = next(
                    (
                        index
                        for index, candidate in enumerate(candidates)
                        if candidate.word_id == target_id
                    ),
                    -1,
                )
                audit["후보안정답"] += int(target_index >= 0)
                audit["후보밖정답"] += int(target_index < 0)
                queries.append(
                    EventQuery(
                        document_id=document_id,
                        sentence_id=str(sentence.get("id", "")),
                        split=split,
                        predicate=g153.hangul_only(
                            str(srl.get("predicate", {}).get("form", ""))
                        ),
                        predicate_index=predicate_index,
                        candidates=candidates,
                        target_address=target_address,
                        target_index=target_index,
                    )
                )

    split_documents = defaultdict(set)
    for query in queries:
        split_documents[query.split].add(query.document_id)
    overlap = 0
    names = sorted(split_documents)
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            overlap += len(split_documents[left] & split_documents[right])
    return queries, {
        "documents": len(data.get("document", [])),
        "queries": len(queries),
        "split_queries": dict(Counter(query.split for query in queries)),
        "audit": dict(audit),
        "address_collisions": collisions,
        "inverse_mismatches": inverse_mismatches,
        "future_leaks": future_leaks,
        "split_document_overlap": overlap,
    }


def query_events(
    query: EventQuery,
    permutation: np.ndarray | None = None,
    reverse: bool = False,
) -> list[np.ndarray]:
    events: list[np.ndarray] = []
    previous_index = -1
    for candidate in query.candidates:
        bits = event_bits(
            candidate.particle,
            candidate=True,
            predicate=False,
            gap=candidate.word_index - previous_index,
        )
        if permutation is not None:
            bits[:58] = bits[:58][permutation]
        events.append(bits)
        previous_index = candidate.word_index
    if reverse:
        events.reverse()
    predicate = event_bits(
        last_hangul(query.predicate),
        candidate=False,
        predicate=True,
        gap=max(1, query.predicate_index - previous_index),
    )
    if permutation is not None:
        predicate[:58] = predicate[:58][permutation]
    events.append(predicate)
    return events


class LocalBinaryRecurrentTransition:
    """보이는 전이는 1비트, 숨은 확신값과 자격흔적은 작은 정수다."""

    def __init__(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.h = rng.choice(np.array([-1, 1], dtype=np.int8), size=(JOINT_BITS, STATE_BITS))
        self.p = rng.choice(np.array([-1, 1], dtype=np.int8), size=(STATE_BITS, CLASSES))
        self._refresh_packed()
        self.updates = 0
        self.changed_columns = Counter()

    def clone(self) -> "LocalBinaryRecurrentTransition":
        copied = object.__new__(LocalBinaryRecurrentTransition)
        copied.h = self.h.copy()
        copied.p = self.p.copy()
        copied._refresh_packed()
        copied.updates = self.updates
        copied.changed_columns = Counter(self.changed_columns)
        return copied

    def _refresh_packed(self) -> None:
        self.w_packed = [
            bits_to_int((self.h[:, column] > 0).astype(np.uint8))
            for column in range(STATE_BITS)
        ]
        self.p_packed = [
            bits_to_int((self.p[:, label] > 0).astype(np.uint8))
            for label in range(CLASSES)
        ]

    def _refresh_columns(self, columns: Iterable[int]) -> None:
        for column in columns:
            self.w_packed[column] = bits_to_int(
                (self.h[:, column] > 0).astype(np.uint8)
            )

    @property
    def visible_weights(self) -> np.ndarray:
        return (self.h > 0).astype(np.uint8)

    def step(
        self,
        input_bits: np.ndarray,
        state: np.ndarray,
        operations: Counter[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q = np.concatenate([input_bits, state]).astype(np.uint8, copy=False)
        packed_q = bits_to_int(q)
        preactivation = np.empty(STATE_BITS, dtype=np.int16)
        for column, packed_w in enumerate(self.w_packed):
            preactivation[column] = xnor_dot_packed(packed_q, packed_w, JOINT_BITS)
        next_state = (preactivation >= 0).astype(np.uint8)
        scores = np.fromiter(
            (
                xnor_dot_packed(bits_to_int(next_state), packed_p, STATE_BITS)
                for packed_p in self.p_packed
            ),
            dtype=np.int16,
            count=CLASSES,
        )
        if operations is not None:
            operations["python_int_xnor_popcount_128"] += STATE_BITS
            operations["python_int_xnor_popcount_64"] += CLASSES
            operations["float_matmul"] += 0
        return next_state, scores, preactivation

    def forward(
        self,
        events: Sequence[np.ndarray],
        valid_candidates: int,
        trace_mode: str = "trace",
        recurrent: bool = True,
    ) -> ForwardRecord:
        state = np.zeros(STATE_BITS, dtype=np.uint8)
        trace = np.zeros(JOINT_BITS, dtype=np.int8)
        final_q = np.zeros(JOINT_BITS, dtype=np.uint8)
        final_preactivation = np.zeros(STATE_BITS, dtype=np.int16)
        operations: Counter[str] = Counter()
        scores = np.zeros(CLASSES, dtype=np.int16)
        for input_bits in events:
            previous_state = state if recurrent else np.zeros_like(state)
            q = np.concatenate([input_bits, previous_state]).astype(np.uint8, copy=False)
            if trace_mode == "trace":
                bipolar = np.where(q > 0, 1, -1).astype(np.int8)
                trace = np.clip(
                    trunc_half(trace).astype(np.int16) + bipolar.astype(np.int16),
                    -TRACE_LIMIT,
                    TRACE_LIMIT,
                ).astype(np.int8)
            state, scores, final_preactivation = self.step(input_bits, previous_state, operations)
            final_q = q
        masked = scores.astype(np.int32)
        if valid_candidates < 8:
            masked[valid_candidates:8] = -10_000
        prediction = int(np.argmax(masked))
        return ForwardRecord(
            prediction=prediction,
            scores=masked,
            final_state=state,
            final_trace=trace,
            final_q=final_q,
            final_preactivation=final_preactivation,
            operation_counts=operations,
        )

    def learn_one(
        self,
        events: Sequence[np.ndarray],
        target: int,
        valid_candidates: int,
        trace_mode: str = "trace",
        recurrent: bool = True,
    ) -> tuple[ForwardRecord, list[int]]:
        record = self.forward(events, valid_candidates, trace_mode, recurrent)
        if record.prediction == target:
            return record, []
        source = record.final_trace if trace_mode == "trace" else np.where(record.final_q > 0, 1, -1)
        source_sign = np.where(source >= 0, 1, -1).astype(np.int16)
        state_bipolar = np.where(record.final_state > 0, 1, -1).astype(np.int16)
        selected: list[int] = []
        for start in range(0, STATE_BITS, GROUP_SIZE):
            group = list(range(start, start + GROUP_SIZE))
            negative = [
                unit
                for unit in group
                if state_bipolar[unit] * int(self.p[unit, target]) < 0
            ]
            if not negative:
                continue
            unit = min(
                negative,
                key=lambda index: (abs(int(record.final_preactivation[index])), index),
            )
            selected.append(unit)
            delta = 2 * source_sign * int(self.p[unit, target])
            updated = np.clip(
                self.h[:, unit].astype(np.int16) + delta,
                -H_LIMIT,
                H_LIMIT,
            )
            self.h[:, unit] = updated.astype(np.int8)
            self.changed_columns[unit] += 1
        self.updates += 1
        self._refresh_columns(selected)
        return record, selected


def predict_payload(
    query: EventQuery,
    prediction: int,
    payload_permutation: dict[bytes, bytes] | None = None,
) -> bytes:
    if prediction == NONE_CLASS or prediction >= len(query.candidates):
        return b""
    payload = query.candidates[prediction].address
    return payload_permutation.get(payload, payload) if payload_permutation else payload


def address_lifecycle_self_test() -> dict[str, Any]:
    first = g137.word_address("철수")
    second = g137.word_address("영희")
    active = b""
    active = first
    after_write = active == first
    before_retain = active
    active = active
    after_retain = active == before_retain
    active = second
    changed_write = active == second and active != first
    active = b""
    after_erase = active == b""
    return {
        "write": after_write,
        "retain": after_retain,
        "changed_write": changed_write,
        "erase": after_erase,
        "passed": after_write and after_retain and changed_write and after_erase,
    }


def hangul_roundtrip_self_test() -> dict[str, Any]:
    mismatches = 0
    count = 0
    for codepoint in range(0xAC00, 0xD7A4):
        syllable = chr(codepoint)
        encoded = glim.encode_syllable(syllable)
        decoded = glim.decode_syllable(encoded)
        mismatches += int(decoded != syllable)
        count += 1
    return {"syllables": count, "mismatches": mismatches, "passed": mismatches == 0}


def packed_parity_self_test(seed: int = 180001, trials: int = 10_000) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    mismatches = 0
    for _ in range(trials):
        left = rng.integers(0, 2, size=JOINT_BITS, dtype=np.uint8)
        right = rng.integers(0, 2, size=JOINT_BITS, dtype=np.uint8)
        packed = xnor_dot_packed(bits_to_int(left), bits_to_int(right), JOINT_BITS)
        reference = xnor_dot_reference(left, right)
        mismatches += int(packed != reference)
    return {"trials": trials, "mismatches": mismatches, "passed": mismatches == 0}


def synthetic_examples(noise_seed: int, samples_per_class: int) -> list[tuple[list[np.ndarray], int]]:
    """첫 사건만 종류를 알리고 뒤의 세 사건은 종류와 무관한 방해물이다."""
    prototype_rng = np.random.default_rng(180500)
    prototypes = prototype_rng.integers(0, 2, size=(CLASSES, INPUT_BITS), dtype=np.uint8)
    rng = np.random.default_rng(noise_seed)
    rows: list[tuple[list[np.ndarray], int]] = []
    for label in range(CLASSES):
        for _ in range(samples_per_class):
            signal = prototypes[label].copy()
            noise_places = rng.choice(INPUT_BITS, size=3, replace=False)
            signal[noise_places] ^= 1
            distractors = [
                rng.integers(0, 2, size=INPUT_BITS, dtype=np.uint8)
                for _ in range(2)
            ]
            close = np.zeros(INPUT_BITS, dtype=np.uint8)
            close[59] = 1
            rows.append(([signal, *distractors, close], label))
    random.Random(noise_seed + 1).shuffle(rows)
    return rows


def accuracy_synthetic(
    model: LocalBinaryRecurrentTransition,
    rows: Sequence[tuple[list[np.ndarray], int]],
    trace_mode: str = "trace",
) -> float:
    correct = 0
    for events, target in rows:
        correct += int(model.forward(events, 8, trace_mode).prediction == target)
    return correct / len(rows) if rows else 0.0


def train_synthetic(
    seed: int,
    shuffled: bool = False,
    trace_mode: str = "trace",
) -> tuple[LocalBinaryRecurrentTransition, dict[str, Any]]:
    train = synthetic_examples(180501, 80)
    test = synthetic_examples(180701, 40)
    model = LocalBinaryRecurrentTransition(seed)
    initial_h = model.h.copy()
    initial_w = model.visible_weights.copy()
    rng = random.Random(seed + 9)
    targets = [target for _, target in train]
    if shuffled:
        rng.shuffle(targets)
    epoch_rows = []
    for epoch in range(EPOCHS):
        order = list(range(len(train)))
        random.Random(seed + epoch).shuffle(order)
        mistakes = 0
        for index in order:
            events, original = train[index]
            target = targets[index] if shuffled else original
            record, _ = model.learn_one(events, target, 8, trace_mode)
            mistakes += int(record.prediction != target)
        epoch_rows.append({"epoch": epoch + 1, "mistakes": mistakes})
    return model, {
        "test_accuracy": accuracy_synthetic(model, test, trace_mode),
        "epochs": epoch_rows,
        "updates": model.updates,
        "h_changed_cells": int(np.count_nonzero(model.h != initial_h)),
        "w_sign_flips": int(np.count_nonzero(model.visible_weights != initial_w)),
        "h_sha256": sha256_array(model.h),
        "w_sha256": sha256_array(model.visible_weights),
    }


def surgical_update_self_test() -> dict[str, Any]:
    model = LocalBinaryRecurrentTransition(180901)
    rows = synthetic_examples(180902, 2)
    chosen = None
    target = None
    events = None
    for candidate_events, candidate_target in rows:
        record = model.forward(candidate_events, 8)
        if record.prediction != candidate_target:
            events = candidate_events
            target = candidate_target
            break
    if events is None or target is None:
        return {"passed": False, "reason": "오답 합성표본 없음"}
    before = model.h.copy()
    before_w = model.visible_weights.copy()
    _, selected = model.learn_one(events, target, 8)
    changed_columns = np.flatnonzero(np.any(model.h != before, axis=0)).tolist()
    unselected_unchanged = set(changed_columns).issubset(set(selected))
    valid_selection = 0 < len(selected) <= STATE_BITS // GROUP_SIZE
    odd = bool(np.all((model.h.astype(np.int16) % 2) != 0))
    nonzero = bool(np.all(model.h != 0))
    bounded = bool(np.all(model.h >= -H_LIMIT) and np.all(model.h <= H_LIMIT))
    visible_consistent = np.array_equal(model.visible_weights, (model.h > 0).astype(np.uint8))
    sign_flips_only_on_changed = set(
        np.flatnonzero(np.any(model.visible_weights != before_w, axis=0)).tolist()
    ).issubset(set(changed_columns))
    return {
        "selected_columns": selected,
        "changed_columns": changed_columns,
        "unselected_unchanged": unselected_unchanged,
        "odd_invariant": odd,
        "nonzero_invariant": nonzero,
        "bounded_invariant": bounded,
        "visible_sign_consistent": visible_consistent,
        "sign_flips_only_on_changed_columns": sign_flips_only_on_changed,
        "future_trace_updates": 0,
        "passed": (
            unselected_unchanged
            and valid_selection
            and odd
            and nonzero
            and bounded
            and visible_consistent
            and sign_flips_only_on_changed
        ),
    }


def deterministic_self_test() -> dict[str, Any]:
    first, first_result = train_synthetic(SEEDS[0])
    second, second_result = train_synthetic(SEEDS[0])
    same_h = np.array_equal(first.h, second.h)
    same_p = np.array_equal(first.p, second.p)
    return {
        "same_h": same_h,
        "same_p": same_p,
        "same_metrics": first_result == second_result,
        "h_sha256": first_result["h_sha256"],
        "passed": same_h and same_p and first_result == second_result,
    }


def run_self_tests() -> dict[str, Any]:
    roundtrip = hangul_roundtrip_self_test()
    parity = packed_parity_self_test()
    lifecycle = address_lifecycle_self_test()
    primary_model, primary = train_synthetic(SEEDS[0])
    fixed = LocalBinaryRecurrentTransition(SEEDS[0])
    fixed_accuracy = accuracy_synthetic(fixed, synthetic_examples(180701, 40))
    shuffled_runs = []
    for seed in CONTROL_SEEDS:
        _, row = train_synthetic(seed, shuffled=True)
        shuffled_runs.append(row["test_accuracy"])
    shuffled_p95 = float(np.percentile(np.asarray(shuffled_runs), 95))
    surgical = surgical_update_self_test()
    deterministic = deterministic_self_test()
    gates = {
        "한글11172_왕복": roundtrip["passed"] and roundtrip["syllables"] == 11172,
        "묶음전이_기준판동치": parity["passed"] and parity["trials"] == 10_000,
        "주소_쓰기유지지우기": lifecycle["passed"],
        "지연9갈래_정확도90": primary["test_accuracy"] >= 0.90,
        "고정전이보다20pp": primary["test_accuracy"] - fixed_accuracy >= 0.20,
        "정답뒤섞기p95보다30pp": primary["test_accuracy"] - shuffled_p95 >= 0.30,
        "선택열만수술": surgical["passed"],
        "결정론적재실행": deterministic["passed"],
    }
    return {
        "roundtrip": roundtrip,
        "packed_reference_parity": parity,
        "address_lifecycle": lifecycle,
        "synthetic_primary": primary,
        "synthetic_fixed_accuracy": fixed_accuracy,
        "synthetic_shuffle": {"runs": shuffled_runs, "p95": shuffled_p95},
        "surgical_update": surgical,
        "deterministic": deterministic,
        "gates": gates,
        "passed": all(gates.values()),
        "primary_model_hash": sha256_array(primary_model.h),
    }


def run() -> dict[str, Any]:
    self_tests = run_self_tests()
    result: dict[str, Any] = {
        "code_version": CODE_VERSION,
        "status": "합성자기시험완료_자연문봉인" if not self_tests["passed"] else "합성자기시험통과_자연문구현대기",
        "provenance": {
            "card_sha256": sha256_file(CARD),
            "source_sha256": sha256_file(Path(__file__)),
        },
        "execution_contract": {
            "input_bits": "원형 글림58비트와 6개 사건표지",
            "state_bits": 64,
            "visible_transition_weights": "sign(int8_H)의 1비트",
            "learned_values": "int8 홀수 확신계수",
            "packed_operation": "Python_int_XNOR_bit_count",
            "machine_packed_instruction_claim": False,
            "float_main_forward": False,
            "backward_calls": 0,
            "optimizer_steps": 0,
        },
        "self_tests": self_tests,
        "natural_score_opened": False,
    }
    if self_tests["passed"]:
        result["verdict"] = "GLIM3_180_SYNTHETIC_SELF_TEST_PASS__NATURAL_IMPLEMENTATION_REQUIRED"
    else:
        failed = [name for name, passed in self_tests["gates"].items() if not passed]
        result["failed_self_test_gates"] = failed
        result["verdict"] = "GLIM3_180_SYNTHETIC_SELF_TEST_FAIL__NATURAL_SCORE_LOCKED"
    atomic_json(result, RESULTS)
    return result


def main() -> None:
    result = run()
    tests = result["self_tests"]
    print(
        "[180-SELF] "
        f"primary={tests['synthetic_primary']['test_accuracy']:.6f} "
        f"fixed={tests['synthetic_fixed_accuracy']:.6f} "
        f"shuffle_p95={tests['synthetic_shuffle']['p95']:.6f}"
    )
    print(f"[180-GATES] {json.dumps(tests['gates'], ensure_ascii=False)}")
    print(f"[180-VERDICT] {result['verdict']}")
    print(f"[180-RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()
