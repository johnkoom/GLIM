#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 228A local binary two-phase natural connection learner.

Real five-word GLIM58 windows and frequency/length/source matched deranged windows
are passed forward.  A single binary layer updates only from local positive/negative
activity.  Answer fields and accuracy remain unopened in every mode.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import heapq
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Counter, Mapping, Sequence

import numpy as np

import GLIM3_221B_NATURAL_TWOHOP as v221
import GLIM3_225A_SHARED_FACTOR_NATURAL_SMOKE as v225
import GLIM3_226A_JOINT_FUTURE_GLIM_STATE_TREE as v226


실험명 = "GLIM3_228A_LOCAL_BINARY_TWO_PHASE"
카드이름 = "GLIM3_228A_두상대조잇셈_자연연결학습_개발카드.md"
스모크영수증 = "GLIM3_228A_TWO_PHASE_SMOKE.json"
정찰영수증 = "GLIM3_228A_TWO_PHASE_DIRECT_RECON.json"

낱말칸수 = 8
글몸폭 = 58
슬롯폭 = 낱말칸수 * (글몸폭 + 1)
창슬롯수 = 5
입력폭 = 슬롯폭 * 창슬롯수
국소선수 = 64
스모크창수 = 128
정찰창수 = 4096
포화최대 = 7
부호뒤집힘문턱 = 1000
갱신선문턱 = 32
좌표순열 = tuple(list(range(1, 글몸폭)) + [0])

주소 = v226.주소


class 개발오류(RuntimeError):
    pass


@dataclass(frozen=True)
class 창:
    context: tuple[주소, 주소, 주소, 주소]
    target: 주소
    source: str
    document: str
    position: int
    key_hex: str


def 빈도칸(count: int) -> int:
    return max(0, int(count).bit_length() - 1)


def 창해시(label: str, record: v221.계보, position: int) -> int:
    payload = (
        f"GLIM3_228A|{label}|{record.source}|{record.text_hash}|"
        f"{record.record_id}|{position}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest(), "big")


def topk넣기(
    heap: list[tuple[int, int, 창]], item_key: int, serial: int, item: 창, limit: int
) -> None:
    entry = (-int(item_key), int(serial), item)
    if len(heap) < limit:
        heapq.heappush(heap, entry)
        return
    if entry > heap[0]:
        heapq.heapreplace(heap, entry)


def 고정창모으기(
    rows: Sequence[v221.계보],
    groups: Mapping[str, set[int]],
    dictionary: v226.글몸사전,
    limit: int,
    guard: v226.자원지킴이,
) -> tuple[
    dict[str, list[창]], dict[str, Counter[주소]], Mapping[str, Any]
]:
    heaps: dict[str, list[tuple[int, int, 창]]] = {name: [] for name in groups}
    frequencies: dict[str, Counter[주소]] = {
        name: collections.Counter() for name in groups
    }
    cache: dict[str, 주소 | None] = {}
    records = 0
    serial = 0
    total_windows: Counter[str] = collections.Counter()
    invalid_breaks = 0
    for record, text in v221.선택본문(rows, "train"):
        records += 1
        destinations = [name for name, ordinals in groups.items() if record.ordinal in ordinals]
        if not destinations:
            raise 개발오류(f"창그룹 없음 ordinal={record.ordinal}")
        document_position = 0
        for _sentence, _sentence_hash, tokens in v221.문장들(text):
            segment: list[주소] = []

            def flush() -> None:
                nonlocal serial, document_position, segment
                if not segment:
                    return
                for name in destinations:
                    frequencies[name].update(segment)
                for offset in range(4, len(segment)):
                    context = tuple(segment[offset - 4 : offset])
                    target = segment[offset]
                    absolute_position = document_position + offset
                    for name in destinations:
                        key = 창해시(name, record, absolute_position)
                        item = 창(
                            context,  # type: ignore[arg-type]
                            target,
                            record.source,
                            record.text_hash,
                            absolute_position,
                            f"{key:064X}",
                        )
                        topk넣기(heaps[name], key, serial, item, limit)
                        serial += 1
                        total_windows[name] += 1
                document_position += len(segment) + 1
                segment = []

            for token in tokens:
                if token not in cache:
                    cache[token] = dictionary.encode(token)
                address = cache[token]
                if address is None:
                    invalid_breaks += 1
                    flush()
                else:
                    segment.append(address)
            flush()
        if records % 16 == 0:
            guard.check("COLLECT_FIXED_WINDOWS")
    selected: dict[str, list[창]] = {}
    for name, heap in heaps.items():
        ordered = sorted(
            ((-negative_key, item) for negative_key, _serial, item in heap),
            key=lambda pair: pair[0],
        )
        selected[name] = [item for _key, item in ordered]
        if len(selected[name]) < limit:
            raise 개발오류(
                f"NOT_TESTED_BASE_RATE {name} 창={len(selected[name])}<{limit}"
            )
    guard.check("FIXED_WINDOWS_COMPLETE")
    return selected, frequencies, {
        "records": records,
        "candidate_windows": dict(total_windows),
        "selected_windows": {name: len(value) for name, value in selected.items()},
        "unique_surface_words": len(cache),
        "invalid_token_breaks": invalid_breaks,
        "selection": "minimum SHA256 per split; answer independent",
    }


def matched음성(
    positives: Sequence[창], frequency: Mapping[주소, int]
) -> tuple[list[창], list[창], Mapping[str, Any]]:
    strata: dict[tuple[int, int, str], list[창]] = collections.defaultdict(list)
    for window in positives:
        key = (
            len(window.target),
            빈도칸(int(frequency.get(window.target, 0))),
            window.source,
        )
        strata[key].append(window)
    kept_positive: list[창] = []
    negatives: list[창] = []
    dropped_strata = 0
    dropped_windows = 0
    fixed_points = 0
    same_document = 0
    observed_pair = 0
    target_before: Counter[주소] = collections.Counter()
    target_after: Counter[주소] = collections.Counter()
    for key, members in sorted(strata.items(), key=lambda pair: repr(pair[0])):
        ordered = sorted(members, key=lambda window: window.key_hex)
        n = len(ordered)
        if n < 2:
            dropped_strata += 1
            dropped_windows += n
            continue
        observed = {(window.context, window.target) for window in ordered}
        chosen_shift: int | None = None
        for shift in range(1, n):
            valid = True
            for index, window in enumerate(ordered):
                donor = ordered[(index + shift) % n]
                if donor.target == window.target:
                    valid = False
                    break
                if donor.document == window.document:
                    valid = False
                    break
                if (window.context, donor.target) in observed:
                    valid = False
                    break
            if valid:
                chosen_shift = shift
                break
        if chosen_shift is None:
            dropped_strata += 1
            dropped_windows += n
            continue
        for index, window in enumerate(ordered):
            donor = ordered[(index + chosen_shift) % n]
            negative = 창(
                window.context,
                donor.target,
                window.source,
                window.document,
                window.position,
                window.key_hex,
            )
            fixed_points += int(negative.target == window.target)
            same_document += int(donor.document == window.document)
            observed_pair += int((window.context, donor.target) in observed)
            kept_positive.append(window)
            negatives.append(negative)
            target_before[window.target] += 1
            target_after[negative.target] += 1
    if fixed_points or same_document or observed_pair or target_before != target_after:
        raise 개발오류(
            "음성창 무결성 위반 "
            f"fixed={fixed_points} same_doc={same_document} observed={observed_pair} "
            f"multiset={target_before != target_after}"
        )
    return kept_positive, negatives, {
        "input_positive_windows": len(positives),
        "paired_windows": len(kept_positive),
        "strata_total": len(strata),
        "strata_dropped_whole": dropped_strata,
        "windows_dropped_with_strata": dropped_windows,
        "fixed_points": fixed_points,
        "same_document_targets": same_document,
        "observed_selected_context_target": observed_pair,
        "target_multiset_exact": target_before == target_after,
    }


class 창부호기:
    def __init__(self) -> None:
        self.word_cache: dict[주소, np.ndarray] = {}
        self.empty = np.full(슬롯폭, -1, dtype=np.int8)

    def word(self, address: 주소) -> np.ndarray:
        cached = self.word_cache.get(address)
        if cached is not None:
            return cached
        if not (1 <= len(address) <= 낱말칸수):
            raise 개발오류(f"낱말주소 길이위반={len(address)}")
        value = self.empty.copy()
        for position, frame in enumerate(address):
            base = position * (글몸폭 + 1)
            for bit in range(글몸폭):
                value[base + bit] = 1 if (int(frame) >> bit) & 1 else -1
            value[base + 글몸폭] = 1
        self.word_cache[address] = value
        return value

    def encode(self, words: Sequence[주소 | None]) -> np.ndarray:
        if len(words) != 창슬롯수:
            raise 개발오류(f"창슬롯수 위반={len(words)}")
        return np.concatenate(
            [self.empty if word is None else self.word(word) for word in words]
        ).astype(np.int8, copy=False)

    def window(self, value: 창) -> np.ndarray:
        return self.encode((*value.context, value.target))


def parity(value: int) -> int:
    return int(value).bit_count() & 1


def 초기확신() -> np.ndarray:
    result = np.empty((국소선수, 입력폭), dtype=np.int8)
    for row in range(국소선수):
        row_gray = (row + 1) ^ ((row + 1) >> 1)
        for column in range(입력폭):
            column_gray = (column + 1) ^ ((column + 1) >> 1)
            result[row, column] = 1 if parity(row_gray & column_gray) == 0 else -1
    if np.any(np.abs(result.sum(axis=1, dtype=np.int64)) == 입력폭):
        raise 개발오류("초기부호 상수행")
    return result


def goodness(confidence: np.ndarray, inputs: np.ndarray) -> np.ndarray:
    weights = np.where(confidence > 0, 1, -1).astype(np.int16)
    values = np.asarray(inputs, dtype=np.int16)
    if values.ndim == 1:
        values = values[None, :]
    z = values @ weights.T
    return np.abs(z.astype(np.int32)).sum(axis=1, dtype=np.int64)


def 학습(
    positives: Sequence[창],
    negatives: Sequence[창],
    encoder: 창부호기,
    phase_shuffle: bool,
    guard: v226.자원지킴이,
    label: str,
) -> tuple[np.ndarray, Mapping[str, Any]]:
    if len(positives) != len(negatives) or not positives:
        raise 개발오류(f"{label} 학습쌍 없음/불일치")
    positive_inputs = [encoder.window(window) for window in positives]
    negative_inputs = [encoder.window(window) for window in negatives]
    phase_audit: Mapping[str, Any] = {
        "applied": False,
        "permutation_fixed_points": 0,
        "label_agreement_fraction": 1.0,
        "document_groups": len({window.document for window in positives}),
    }
    if phase_shuffle:
        # 같은 문서 안에서 예시의 상(positive/negative) 꼬리표만 무고정
        # Sattolo 순열한다. 입력과 문서별 상 개수는 그대로이고, 어느 예시도
        # 자기 꼬리표를 직접 되받지 않는다.
        examples: list[tuple[np.ndarray, bool, str]] = []
        document_indices: dict[str, list[int]] = collections.defaultdict(list)
        for index, (positive, negative, window) in enumerate(
            zip(positive_inputs, negative_inputs, positives)
        ):
            for value, original_phase in ((positive, True), (negative, False)):
                global_index = len(examples)
                examples.append((value, original_phase, window.document))
                document_indices[window.document].append(global_index)

        assigned_phase = [item[1] for item in examples]
        fixed_points = 0
        for document, indices in sorted(document_indices.items()):
            if len(indices) < 2:
                raise 개발오류(f"{label} 상뒤섞기 문서표본 부족 document={document}")
            local = list(range(len(indices)))
            seed = int.from_bytes(
                hashlib.sha256(
                    f"GLIM3_228A_PHASE|{label}|{document}".encode("utf-8")
                ).digest()[:8],
                "little",
            )
            rng = random.Random(seed)
            # Sattolo: 하나의 순환이므로 길이>1에서 위치 고정점이 없다.
            for right in range(len(local) - 1, 0, -1):
                left = rng.randrange(right)
                local[right], local[left] = local[left], local[right]
            fixed_points += sum(
                donor_local == receiver_local
                for receiver_local, donor_local in enumerate(local)
            )
            for receiver_local, donor_local in enumerate(local):
                receiver = indices[receiver_local]
                donor = indices[donor_local]
                assigned_phase[receiver] = examples[donor][1]
        if fixed_points:
            raise 개발오류(f"{label} 상뒤섞기 고정점={fixed_points}")
        shuffled_positive = [
            value for (value, _phase, _document), assigned in zip(examples, assigned_phase)
            if assigned
        ]
        shuffled_negative = [
            value for (value, _phase, _document), assigned in zip(examples, assigned_phase)
            if not assigned
        ]
        if len(shuffled_positive) != len(positive_inputs) or len(shuffled_negative) != len(negative_inputs):
            raise 개발오류(f"{label} 상뒤섞기 상 개수 불변 위반")
        original_phase = np.asarray([item[1] for item in examples], dtype=np.bool_)
        assigned_array = np.asarray(assigned_phase, dtype=np.bool_)
        phase_audit = {
            "applied": True,
            "permutation_fixed_points": fixed_points,
            "label_agreement_fraction": float(np.mean(original_phase == assigned_array)),
            "document_groups": len(document_indices),
            "positive_count_exact": len(shuffled_positive) == len(positive_inputs),
            "negative_count_exact": len(shuffled_negative) == len(negative_inputs),
        }
        positive_inputs = shuffled_positive
        negative_inputs = shuffled_negative
    confidence = 초기확신()
    initial_sign = confidence > 0
    update_events = 0
    updated_lines: set[int] = set()
    saturation_events = 0
    for index, (positive, negative) in enumerate(
        zip(positive_inputs, negative_inputs), 1
    ):
        weights = np.where(confidence > 0, 1, -1).astype(np.int16)
        z_positive = weights @ positive.astype(np.int16)
        z_negative = weights @ negative.astype(np.int16)
        sign_positive = np.where(z_positive >= 0, 1, -1).astype(np.int16)
        sign_negative = np.where(z_negative >= 0, 1, -1).astype(np.int16)
        delta = (
            sign_positive[:, None] * positive[None, :].astype(np.int16)
            - sign_negative[:, None] * negative[None, :].astype(np.int16)
        )
        step = np.sign(delta).astype(np.int16)
        line_changed = np.any(step != 0, axis=1)
        updated_lines.update(np.flatnonzero(line_changed).tolist())
        update_events += int(np.count_nonzero(step))
        updated = confidence.astype(np.int16) + 2 * step
        updated = np.clip(updated, -포화최대, 포화최대)
        if np.any(updated == 0) or np.any((np.abs(updated) & 1) == 0):
            raise 개발오류("odd-int4 갱신계약 위반")
        saturation_events += int(np.count_nonzero(np.abs(updated) == 포화최대))
        confidence = updated.astype(np.int8)
        if index % 256 == 0:
            guard.check(f"{label}_LOCAL_UPDATE")
    final_sign = confidence > 0
    final_saturated = int(np.count_nonzero(np.abs(confidence) == 포화최대))
    identical_rows = len({row.tobytes() for row in final_sign}) != 국소선수
    all_same_outputs = bool(np.all(final_sign == final_sign[0]))
    return confidence, {
        "training_pairs": len(positives),
        "phase_shuffle": phase_shuffle,
        "phase_permutation": phase_audit,
        "weight_sign_flips_final": int(np.count_nonzero(final_sign != initial_sign)),
        "update_events": update_events,
        "updated_lines": len(updated_lines),
        "final_saturated_cells": final_saturated,
        "final_saturation_fraction": final_saturated / confidence.size,
        "saturation_events_cumulative": saturation_events,
        "duplicate_weight_rows": bool(identical_rows),
        "all_weight_rows_same": all_same_outputs,
        "confidence_min": int(confidence.min()),
        "confidence_max": int(confidence.max()),
    }


def phase분할학습(
    d_positive: Sequence[창],
    d_negative: Sequence[창],
    e_positive: Sequence[창],
    e_negative: Sequence[창],
    encoder: 창부호기,
    guard: v226.자원지킴이,
    label: str,
) -> tuple[np.ndarray, np.ndarray, Mapping[str, Any]]:
    main, main_audit = 학습(
        d_positive, d_negative, encoder, False, guard, f"{label}_MAIN"
    )
    shuffled, shuffled_audit = 학습(
        d_positive, d_negative, encoder, True, guard, f"{label}_PHASE_SHUFFLE"
    )
    e_pos = np.stack([encoder.window(window) for window in e_positive])
    e_neg = np.stack([encoder.window(window) for window in e_negative])
    main_pos = goodness(main, e_pos)
    main_neg = goodness(main, e_neg)
    shuffled_pos = goodness(shuffled, e_pos)
    shuffled_neg = goodness(shuffled, e_neg)
    main_wins = main_pos > main_neg
    shuffled_wins = shuffled_pos > shuffled_neg
    paired_delta = main_wins.astype(np.int8) - shuffled_wins.astype(np.int8)
    ci = 문서묶음CI(
        paired_delta,
        [window.document for window in e_positive],
        f"GLIM3_228A_CI_{label}",
    )
    evaluation = {
        "E_pairs": len(e_positive),
        "main_positive_goodness_mean": float(np.mean(main_pos)),
        "main_negative_goodness_mean": float(np.mean(main_neg)),
        "main_paired_win_rate": float(np.mean(main_wins)),
        "phase_shuffle_paired_win_rate": float(np.mean(shuffled_wins)),
        "win_rate_gain": float(np.mean(paired_delta)),
        "document_paired_bootstrap_95": ci,
        "main_goodness_difference_sha256": v226.바이트SHA(
            np.ascontiguousarray(main_pos - main_neg).tobytes()
        ),
        "phase_goodness_difference_sha256": v226.바이트SHA(
            np.ascontiguousarray(shuffled_pos - shuffled_neg).tobytes()
        ),
    }
    return main, shuffled, {
        "main_learning": main_audit,
        "phase_shuffle_learning": shuffled_audit,
        "heldout_connection_discrimination": evaluation,
    }


def 문서묶음CI(
    values: np.ndarray, documents: Sequence[str], label: str
) -> Mapping[str, float]:
    groups: dict[str, list[float]] = collections.defaultdict(list)
    for value, document in zip(values.tolist(), documents):
        groups[str(document)].append(float(value))
    keys = sorted(groups)
    group_means = np.asarray(
        [sum(groups[key]) / len(groups[key]) for key in keys], dtype=np.float64
    )
    if len(group_means) < 2:
        return {"lower": float("nan"), "upper": float("nan"), "groups": len(keys)}
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(label.encode("ascii")).digest()[:8], "little")
    )
    draws = np.empty(2000, dtype=np.float64)
    for index in range(len(draws)):
        sample = rng.integers(0, len(group_means), size=len(group_means))
        draws[index] = float(np.mean(group_means[sample]))
    lower, upper = np.quantile(draws, [0.025, 0.975]).tolist()
    return {"lower": float(lower), "upper": float(upper), "groups": len(keys)}


def 질문입력(
    questions: Sequence[Mapping[str, Any]], encoder: 창부호기, current_only: bool
) -> np.ndarray:
    rows: list[np.ndarray] = []
    for question in questions:
        recent = list(question["recent"])[-3:]
        recent = [None] * (3 - len(recent)) + recent
        if current_only:
            recent = [None, None, None]
        for candidate in question["candidates"]:
            rows.append(
                encoder.encode((*recent, question["cue"], candidate))
            )
    return np.stack(rows)


def 후보점수(confidence: np.ndarray, inputs: np.ndarray) -> np.ndarray:
    scores = goodness(confidence, inputs)
    if scores.size % 8:
        raise 개발오류("후보점수 8배수 위반")
    return scores.reshape(-1, 8).astype(np.int64)


def 좌표순열동치감사(
    confidence: np.ndarray, inputs: np.ndarray
) -> Mapping[str, Any]:
    permutation: list[int] = []
    for slot in range(창슬롯수):
        for character in range(낱말칸수):
            base = slot * 슬롯폭 + character * (글몸폭 + 1)
            permutation.extend(base + bit for bit in 좌표순열)
            permutation.append(base + 글몸폭)
    perm = np.asarray(permutation, dtype=np.int64)
    original = goodness(confidence, inputs)
    permuted = goodness(confidence[:, perm], inputs[:, perm])
    mismatches = int(np.count_nonzero(original != permuted))
    if mismatches:
        raise 개발오류(f"GLIM 좌표 전단사치환 동치불일치={mismatches}")
    return {
        "permutation_fixed_points": sum(
            1 for index, target in enumerate(좌표순열) if index == target
        ),
        "score_mismatches": mismatches,
        "claim": "coordinate-equivariant; no phonetic-coordinate semantic claim",
    }


def 직접발동(
    main: np.ndarray,
    controls: Mapping[str, np.ndarray],
    questions: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    main_signature = v226.행서명(main)
    fractions: dict[str, float] = {}
    cues: dict[str, int] = {}
    for name, control in controls.items():
        changed = np.any(main_signature != v226.행서명(control), axis=1)
        fractions[name] = float(np.mean(changed))
        cues[name] = len(
            {
                str(question["cue_text"])
                for question, flag in zip(questions, changed.tolist())
                if flag
            }
        )
    return {
        "row_difference_fraction": fractions,
        "changed_unique_cues": cues,
        "definition": "row-centered 28 candidate-pair order/tie structure",
        "performance_opened": False,
    }


def 방향합의(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(v226.행서명(left) == v226.행서명(right)))


def 흐름진단점수(
    streams: Sequence[Sequence[주소]],
    questions: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, np.ndarray], Mapping[str, Any]]:
    """선택한 자연 흐름에서 빈도·진입차수·정확 C2 진단선만 만든다."""
    edges = v226.첫다리세기(streams)
    frequency: Counter[주소] = collections.Counter()
    indegree: Counter[주소] = collections.Counter()
    for sentence in streams:
        frequency.update(sentence)
        for _left, right in zip(sentence, sentence[1:]):
            indegree[right] += 1
    scores = {
        "raw_C2": v226.raw_c2점수(edges, edges, questions),
        **v226.단순대조점수(questions, frequency, indegree),
    }
    direct_support = sum(
        int(edges.get(question["cue"], {}).get(candidate, 0))
        for question in questions
        for candidate in question["candidates"]
    )
    return scores, {
        "segments": len(streams),
        "unique_words": len(frequency),
        "direct_query_candidate_support": direct_support,
        "score_audits": {
            name: v226.점수감사(value) for name, value in scores.items()
        },
    }


def 판정(
    bodies: Mapping[str, Mapping[str, Any]],
    scores: Mapping[str, Mapping[str, np.ndarray]],
    smoke: bool,
) -> tuple[str, Mapping[str, Any]]:
    main_agreement = 방향합의(
        scores["R"]["main"], scores["W"]["main"]
    )
    phase_agreement = 방향합의(
        scores["R"]["phase_shuffle"], scores["W"]["phase_shuffle"]
    )
    fixed_agreement = 방향합의(
        scores["R"]["fixed"], scores["W"]["fixed"]
    )
    # 고정몸체는 R/W가 같은 초기부호를 공유하므로 합의율이 정의상 100%다.
    # 학습 방향 재현성의 대조군은 상표지만 깨뜨린 학습몸체뿐이다.
    learning_control = phase_agreement
    agreement_gain = main_agreement - learning_control
    agreement = {
        "main": main_agreement,
        "phase_shuffle": phase_agreement,
        "fixed": fixed_agreement,
        "gain_over_phase_shuffled_learning_control": agreement_gain,
        "fixed_is_diagnostic_not_learning_control": True,
    }
    if smoke:
        return "GLIM3_228A_SMOKE_PASS", {
            "performance_opened": False,
            "agreement": agreement,
        }
    rows: dict[str, Any] = {}
    all_pass = True
    base_rate = False
    for name, body in bodies.items():
        learning = body["learning"]
        heldout = learning["heldout_connection_discrimination"]
        activation = body["activation"]
        main_learning = learning["main_learning"]
        diff = activation["row_difference_fraction"]
        cues = activation["changed_unique_cues"]
        base_rate |= int(heldout["E_pairs"]) < 128
        checks = {
            "weight_sign_flips_ge_1000": int(
                main_learning["weight_sign_flips_final"]
            ) >= 부호뒤집힘문턱,
            "updated_lines_ge_32": int(main_learning["updated_lines"]) >= 갱신선문턱,
            "saturation_le_25pct": float(
                main_learning["final_saturation_fraction"]
            ) <= 0.25,
            "no_all_row_collapse": not bool(main_learning["all_weight_rows_same"]),
            "heldout_win_rate_ge_60pct": float(
                heldout["main_paired_win_rate"]
            ) >= 0.60,
            "heldout_gain_ge_5pct": float(heldout["win_rate_gain"]) >= 0.05,
            "heldout_ci_lower_gt_0": float(
                heldout["document_paired_bootstrap_95"]["lower"]
            ) > 0.0,
            "phase_row_diff_ge_30pct": float(diff["phase_shuffle"]) >= 0.30,
            "phase_changed_cues_ge_128": int(cues["phase_shuffle"]) >= 128,
            "fixed_row_diff_ge_30pct": float(diff["fixed"]) >= 0.30,
            "fixed_changed_cues_ge_128": int(cues["fixed"]) >= 128,
            "current_only_row_diff_ge_10pct": float(diff["current_only"]) >= 0.10,
            "current_only_changed_cues_ge_128": int(cues["current_only"]) >= 128,
            "direction_agreement_gain_ge_5pct": agreement_gain >= 0.05,
            "support0_exact": int(body["direct_query_candidate_support"]) == 0,
        }
        rows[name] = {"checks": checks, "pass": all(checks.values())}
        all_pass &= all(checks.values())
    if base_rate:
        verdict = "GLIM3_228A_NOT_TESTED_BASE_RATE"
    elif all_pass:
        verdict = "GLIM3_228A_DIRECT_ACTIVATION_PASS"
    else:
        verdict = "GLIM3_228A_CLOSE_LOCAL_BINARY_TWO_PHASE"
    return verdict, {
        "directions": rows,
        "agreement": agreement,
        "performance_opened": False,
        "answer_fields_used": 0,
        "retuning_allowed": False,
    }


def self_test() -> Mapping[str, Any]:
    confidence = 초기확신()
    if confidence.shape != (국소선수, 입력폭):
        raise 개발오류("SELFTEST confidence shape")
    if not np.all(np.isin(confidence, (-1, 1))):
        raise 개발오류("SELFTEST initial odd confidence")
    address = (1, 2)
    encoder = 창부호기()
    vector = encoder.encode((address, address, address, address, address))
    if vector.shape != (입력폭,) or not np.all(np.isin(vector, (-1, 1))):
        raise 개발오류("SELFTEST window encoder")
    values = goodness(confidence, vector)
    if values.shape != (1,):
        raise 개발오류("SELFTEST goodness")
    batch = np.stack([vector, -vector])
    equivariance = 좌표순열동치감사(confidence, batch)
    return {
        "status": "SELF_TEST_PASS",
        "input_width": 입력폭,
        "local_lines": 국소선수,
        "initial_positive_fraction": float(np.mean(confidence > 0)),
        "goodness": int(values[0]),
        "coordinate_equivariance": equivariance,
    }


def run(root: Path, smoke: bool) -> Mapping[str, Any]:
    guard = v226.자원지킴이()
    card = root / 카드이름
    if not card.is_file():
        raise 개발오류(f"카드 없음: {card}")
    source_questions, manifest_audit = v225.매니페스트열기(root)
    questions_text, question_audit = v226.가린문항들(source_questions, smoke)
    dictionary, codec_audit = v226.글몸사전열기(root, guard)
    questions, address_audit = v226.문항주소(questions_text, dictionary)
    lineage_guard = v221.자원지킴이()
    rows, provenance = v221.계보읽기(lineage_guard)
    chosen, sample_audit = v226.행고르기(
        rows, v226.스모크나눗수 if smoke else v226.정찰나눗수
    )
    left, right, rw_audit = v226.절반나누기(chosen, v226.분할표지)
    left_d, left_e, left_de = v226.절반나누기(left, v226.증거분할표지 + b"_R")
    right_d, right_e, right_de = v226.절반나누기(right, v226.증거분할표지 + b"_W")
    groups = {
        "R_D": {row.ordinal for row in left_d},
        "R_E": {row.ordinal for row in left_e},
        "W_D": {row.ordinal for row in right_d},
        "W_E": {row.ordinal for row in right_e},
    }
    limit = 스모크창수 if smoke else 정찰창수
    windows, frequencies, window_audit = 고정창모으기(
        chosen, groups, dictionary, limit, guard
    )
    streams, stream_audit = v226.자연글몸흐름읽기(
        chosen, groups, dictionary, guard
    )
    pairs: dict[str, tuple[list[창], list[창]]] = {}
    pair_audits: dict[str, Mapping[str, Any]] = {}
    for name in groups:
        positive, negative, audit = matched음성(windows[name], frequencies[name])
        minimum_pairs = 16 if smoke else 128
        if len(positive) < minimum_pairs:
            raise 개발오류(
                f"NOT_TESTED_BASE_RATE {name} paired={len(positive)}<{minimum_pairs}"
            )
        pairs[name] = (positive, negative)
        pair_audits[name] = audit
    encoder = 창부호기()
    bodies: dict[str, Mapping[str, Any]] = {}
    score_sets: dict[str, Mapping[str, np.ndarray]] = {}
    query_inputs = 질문입력(questions, encoder, current_only=False)
    current_inputs = 질문입력(questions, encoder, current_only=True)
    coordinate_audit: Mapping[str, Any] | None = None
    initial = 초기확신()
    fixed_scores = 후보점수(initial, query_inputs)
    for short, d_name, e_name in (
        ("R", "R_D", "R_E"),
        ("W", "W_D", "W_E"),
    ):
        main, shuffled, learning = phase분할학습(
            pairs[d_name][0], pairs[d_name][1],
            pairs[e_name][0], pairs[e_name][1],
            encoder, guard, short,
        )
        main_scores = 후보점수(main, query_inputs)
        phase_scores = 후보점수(shuffled, query_inputs)
        current_scores = 후보점수(main, current_inputs)
        controls = {
            "phase_shuffle": phase_scores,
            "fixed": fixed_scores,
            "current_only": current_scores,
        }
        activation = 직접발동(main_scores, controls, questions)
        direction_streams = [*streams[d_name], *streams[e_name]]
        diagnostic_scores, diagnostic_audit = 흐름진단점수(
            direction_streams, questions
        )
        if int(diagnostic_audit["direct_query_candidate_support"]):
            raise 개발오류(
                f"{short} 선택흐름 support-0 위반="
                f"{diagnostic_audit['direct_query_candidate_support']}"
            )
        diagnostic_activation = 직접발동(
            main_scores, diagnostic_scores, questions
        )
        if coordinate_audit is None:
            coordinate_audit = 좌표순열동치감사(
                main, query_inputs[: min(256, len(query_inputs))]
            )
        direct_support = int(
            manifest_audit["support0_contract"]["query_candidate_edge_leak"]
        )
        bodies[short] = {
            "learning": learning,
            "activation": activation,
            "score_audits": {
                "main": v226.점수감사(main_scores),
                "phase_shuffle": v226.점수감사(phase_scores),
                "fixed": v226.점수감사(fixed_scores),
                "current_only": v226.점수감사(current_scores),
            },
            "diagnostic_controls": diagnostic_audit,
            "diagnostic_row_difference": diagnostic_activation,
            "direct_query_candidate_support": direct_support,
            "answer_fields_used": 0,
        }
        score_sets[short] = {
            "main": main_scores,
            "phase_shuffle": phase_scores,
            "fixed": fixed_scores,
            "current_only": current_scores,
        }
        guard.check(f"{short}_ENDPOINT_COMPLETE")
    verdict, gate = 판정(bodies, score_sets, smoke)
    source = Path(__file__).resolve()
    receipt = {
        "experiment": 실험명,
        "mode": "smoke_1_over_1000" if smoke else "recon_1_percent",
        "verdict": verdict,
        "performance_opened": False,
        "answer_fields_used": 0,
        "files": {
            "source": source.name,
            "source_sha256": v226.파일SHA(source),
            "card": card.name,
            "card_sha256": v226.파일SHA(card),
            "dependency_226A_sha256": v226.파일SHA(
                root / "GLIM3_226A_JOINT_FUTURE_GLIM_STATE_TREE.py"
            ),
        },
        "manifest": manifest_audit,
        "questions": {**question_audit, **address_audit},
        "corpus": {
            "provenance": provenance,
            "sample": sample_audit,
            "rw_split": rw_audit,
            "R_de_split": left_de,
            "W_de_split": right_de,
            "windows": window_audit,
            "natural_streams": stream_audit,
            "matched_negative": pair_audits,
        },
        "codec": codec_audit,
        "algorithm": {
            "input_width": 입력폭,
            "local_lines": 국소선수,
            "confidence_values": [-7, -5, -3, -1, 1, 3, 5, 7],
            "windows_per_DE": limit,
            "one_pass": True,
            "minibatch": False,
            "backprop": False,
            "optimizer": False,
            "float_learning": False,
            "token_ids": False,
            "hamming_semantics": False,
        },
        "coordinate_permutation_equivariance": coordinate_audit,
        "bodies": bodies,
        "gate": gate,
        "resources": guard.snapshot(),
    }
    output = root / (스모크영수증 if smoke else 정찰영수증)
    v226.원자JSON(output, receipt)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--recon", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False, sort_keys=True))
        return 0
    result = run(args.root.resolve(), smoke=bool(args.smoke))
    print(json.dumps({
        "experiment": result["experiment"],
        "mode": result["mode"],
        "verdict": result["verdict"],
        "performance_opened": result["performance_opened"],
        "resources": result["resources"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
