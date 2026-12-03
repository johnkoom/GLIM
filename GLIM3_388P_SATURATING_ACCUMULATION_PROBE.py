#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 388P: saturating sequential accumulation vs 383P all-occurrence sum.

383P는 한 질의의 모든 발생을 순서 없이 한꺼번에 더했고, 값빈도가 문맥공명을
씻어 문맥키 소유권을 99.9965% 끊어도 출력차이가 0.2079%에 그쳤다.

388P는 재료를 전부 383P와 동일하게 두고 누적 방식만 바꾼다. 발생을 순서대로
흘리며, 현재 상태 부호와 들어온 값의 해밍거리 d를 반영량에 곱한다. 이미
상태에 실린 값과 닮을수록 덜 먹고 낯설수록 크게 먹는다.

    d = popcount(sign(S) != v)          # 0..58, XNOR/popcount만
    S <- S + (d * relevance) * v

감쇠상수·학습률·카운터임계·시간창·정규화 계수는 0개다. 반영량은 오직
해밍거리와 383P가 이미 쓰던 relevance에서만 나온다.

팔:
  aligned    : 문맥키 정렬, 코퍼스 순서
  control    : 문맥키를 roll로 밀어 소유권을 끊음 (383P와 동일 대조)
  shuffled   : 정렬은 같고 흘리는 순서만 무작위 (흐름 주장의 직접 대조)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from numba import njit

import GLIM3_380P_OCCURRENCE_CONTEXT_BIT_RESONANCE_DIRECT as g380
import GLIM3_383P_ALL_OCCURRENCE_CONTEXT_BIT_ACCUMULATION as g383

CODE_VERSION = "GLIM3_388P_SATURATING_ACCUMULATION_V1"
ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "_glim3_388p_local" / "glim3_388p_results.json"
OUTPUT_BITS = g383.OUTPUT_BITS
SHUFFLE_SEED = 388_701


def relevance_of(query_key: np.ndarray, memory_keys: np.ndarray) -> np.ndarray:
    """383P와 동일한 양의 공명. 이 함수는 절대 바꾸지 않는다."""
    xor = np.bitwise_xor(memory_keys, query_key.reshape(1, -1))
    hamming = np.bitwise_count(xor).sum(axis=1, dtype=np.uint16).astype(np.int16)
    return np.maximum(0, g380.SIGNATURE_BITS - 2 * hamming).astype(np.int64)


@njit(cache=True)
def _saturating_core(
    relevance: np.ndarray,
    memory_targets: np.ndarray,
    signs: np.ndarray,
    order: np.ndarray,
    width: int,
) -> np.ndarray:
    """포화 누적 핵심. 상수·학습률·임계 0개; 반영량은 해밍거리와 relevance뿐."""
    state = np.zeros(width, dtype=np.int64)
    for step in range(order.shape[0]):
        index = order[step]
        weight = relevance[index]
        if weight <= 0:
            continue
        target = memory_targets[index]
        distance = 0
        for bit in range(width):
            current = state[bit]
            sign_bit = 0
            if current > 0:
                sign_bit = 1
            elif current < 0:
                sign_bit = -1
            if sign_bit != signs[target, bit]:
                distance += 1
        if distance == 0:
            continue
        gain = np.int64(distance) * np.int64(weight)
        for bit in range(width):
            state[bit] += gain * np.int64(signs[target, bit])
    return state


def saturating_votes(
    relevance: np.ndarray,
    memory_targets: np.ndarray,
    signs: np.ndarray,
    order: np.ndarray,
) -> np.ndarray:
    """포화 누적. order 순서대로 흘린다."""
    return _saturating_core(
        np.ascontiguousarray(relevance, dtype=np.int64),
        np.ascontiguousarray(memory_targets, dtype=np.int64),
        np.ascontiguousarray(signs, dtype=np.int8),
        np.ascontiguousarray(order, dtype=np.int64),
        OUTPUT_BITS,
    )


def sum_votes(
    relevance: np.ndarray, memory_targets: np.ndarray, signs: np.ndarray
) -> np.ndarray:
    """383P 전수합 재현 (순서 무관)."""
    weights = np.bincount(
        memory_targets, weights=relevance, minlength=g380.HANGUL_COUNT
    )
    used = np.flatnonzero(weights)
    if used.size == 0:
        return np.zeros(OUTPUT_BITS, dtype=np.float64)
    return weights[used] @ signs[used].astype(np.float64)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    deadline = g380.Deadline()
    corpus = Path(args.corpus)
    output = Path(args.output)

    train_docs, test_docs, corpus_audit = g380.load_documents(corpus)
    frames, frame_audit = g380.build_frame_table()
    g383.log("INPUT", train_docs=len(train_docs), test_docs=len(test_docs))

    signatures, _, signature_audit = g380.build_context_signatures(
        train_docs, frames, deadline
    )
    memory_keys, _, memory_targets, offsets, memory_audit = (
        g383.build_occurrence_memory(train_docs, signatures, deadline)
    )
    test_doc_ids, test_positions = g380.sample_positions(
        test_docs, g383.TEST_QUERIES, g383.SEED
    )
    test_contexts = g380.context_tuples(test_docs, test_doc_ids, test_positions)
    unseen = g380.unseen_mask(train_docs, test_contexts, deadline)
    test_doc_ids = test_doc_ids[unseen]
    test_positions = test_positions[unseen]
    query_keys, query_previous, _ = g383.query_arrays(
        test_docs, test_doc_ids, test_positions, signatures
    )
    signs = g383.frame_sign_table(frames)
    rng = np.random.default_rng(SHUFFLE_SEED)

    rows = len(query_keys)
    arms = ("aligned", "control", "shuffled", "sum_aligned", "sum_control")
    frames_out = {name: np.zeros(rows, dtype=np.uint64) for name in arms}
    valid_out = {name: np.zeros(rows, dtype=bool) for name in arms}
    group_sizes = np.zeros(rows, dtype=np.int64)
    active_sizes = np.zeros(rows, dtype=np.int64)
    saturated_skips = 0
    total_steps = 0

    for row, (query_key, previous_id) in enumerate(zip(query_keys, query_previous)):
        left = int(offsets[int(previous_id)])
        right = int(offsets[int(previous_id) + 1])
        if left == right:
            continue
        group_keys = memory_keys[left:right]
        group_targets = memory_targets[left:right]
        group_sizes[row] = right - left

        controlled_keys = (
            np.roll(group_keys, 1, axis=0) if len(group_keys) >= 2 else group_keys
        )

        aligned_relevance = relevance_of(query_key, group_keys)
        control_relevance = relevance_of(query_key, controlled_keys)
        active = np.flatnonzero(aligned_relevance)
        active_sizes[row] = active.size
        total_steps += active.size

        corpus_order = np.arange(len(group_keys))
        shuffled_order = rng.permutation(corpus_order)

        for name, relevance, order in (
            ("aligned", aligned_relevance, corpus_order),
            ("control", control_relevance, corpus_order),
            ("shuffled", aligned_relevance, shuffled_order),
        ):
            state = saturating_votes(relevance, group_targets, signs, order)
            frame, _, valid = g383.output_from_votes(state)
            frames_out[name][row] = frame
            valid_out[name][row] = valid

        for name, relevance in (
            ("sum_aligned", aligned_relevance),
            ("sum_control", control_relevance),
        ):
            state = sum_votes(relevance, group_targets, signs)
            frame, _, valid = g383.output_from_votes(state)
            frames_out[name][row] = frame
            valid_out[name][row] = valid

        if row % 256 == 0:
            deadline.check("saturating accumulation")
            g383.log(
                "SATURATE",
                row=row,
                valid=int(valid_out["aligned"][: row + 1].sum()),
                seconds=round(time.perf_counter() - started, 1),
            )

    def change_rate(a: str, b: str) -> dict[str, Any]:
        common = valid_out[a] & valid_out[b]
        if not common.any():
            return {"common_rows": 0, "output_change_rate": 0.0}
        changed = common & (frames_out[a] != frames_out[b])
        return {
            "common_rows": int(common.sum()),
            "output_change_rate": float(changed[common].mean()),
        }

    activation = {
        "strict_unseen_rows": int(rows),
        "valid_output_rows": {n: int(valid_out[n].sum()) for n in arms},
        "valid_output_rate": {n: float(valid_out[n].mean()) for n in arms},
        "saturating_ownership": change_rate("aligned", "control"),
        "sum_ownership_reproduction": change_rate("sum_aligned", "sum_control"),
        "order_sensitivity": change_rate("aligned", "shuffled"),
        "saturating_vs_sum": change_rate("aligned", "sum_aligned"),
        "group_size_mean": float(group_sizes[group_sizes > 0].mean()),
        "active_fraction": float(
            active_sizes[group_sizes > 0].sum() / group_sizes[group_sizes > 0].sum()
        ),
        "accumulation_steps": int(total_steps),
    }

    baseline = {
        "383P_common_valid_output_rate": 0.35638429241788094,
        "383P_aligned_control_output_change_rate": 0.002079002079002079,
    }
    gates = {
        "sum_arm_reproduces_383P_ownership": abs(
            activation["sum_ownership_reproduction"]["output_change_rate"]
            - baseline["383P_aligned_control_output_change_rate"]
        )
        < 1e-9,
        "saturating_ownership_beats_383P": (
            activation["saturating_ownership"]["output_change_rate"]
            > baseline["383P_aligned_control_output_change_rate"]
        ),
        "order_actually_matters": activation["order_sensitivity"]["output_change_rate"] > 0.0,
        "valid_output_not_collapsed": activation["valid_output_rate"]["aligned"] > 0.0,
    }

    result = {
        "code_version": CODE_VERSION,
        "stage": "direct_activation",
        "performance_opened": False,
        "verdict": (
            "GLIM3_388P_SATURATION_REVIVES_CONTEXT"
            if gates["saturating_ownership_beats_383P"]
            else "GLIM3_388P_SATURATION_DOES_NOT_REVIVE_CONTEXT"
        ),
        "activation": activation,
        "activation_gates": gates,
        "baseline_383P": baseline,
        "configuration": {
            "backprop": 0,
            "trainable_parameters": 0,
            "top_k": 0,
            "decay_constants": 0,
            "learning_rate": 0,
            "counter_thresholds": 0,
            "saturation_source": "popcount(sign(state) != value)",
            "signature_bits": g380.SIGNATURE_BITS,
            "output_accumulators": OUTPUT_BITS,
            "shuffle_seed": SHUFFLE_SEED,
        },
        "corpus_audit": corpus_audit,
        "frame_audit": frame_audit,
        "memory_audit": memory_audit,
        "signature_audit": {
            k: signature_audit[k] for k in ("unique_signatures", "signature_one_fraction")
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    g383.atomic_json(output, result)
    g383.log("VERDICT", verdict=result["verdict"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(g383.DEFAULT_CORPUS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    result = run(args)
    print(json.dumps(result["activation"], ensure_ascii=False, indent=2))
    print(json.dumps(result["activation_gates"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
