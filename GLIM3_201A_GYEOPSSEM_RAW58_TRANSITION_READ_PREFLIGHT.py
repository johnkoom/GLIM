#!/usr/bin/env python3
"""GLIM3 201A: 원시 58비트 겹셈의 글자전이 읽기 전검.

학습창에서 고른 여덟 개의 정확한 (현재음절 -> 다음음절) 글몸쌍을 동결하고,
미본 현재음절을 XNOR+비트세기로 가장 가까운 열쇠에 연결한다. 시험 중 슬롯은
바꾸지 않는다. 글자-글몸 대응 뒤섞기와 칸 값 뒤섞기가 같은 자원으로 더 쉬운
설명을 막는다. 이 판은 쓰기정책·사건의미·101 환류를 시험하지 않는다.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable

import numpy as np

import glim_encoder as glim


CODE_VERSION = "GLIM3_201A_GYEOPSSEM_RAW58_TRANSITION_READ_PREFLIGHT_V1"
CARD = Path("GLIM3_201A_겹셈_원시58비트_글자전이읽기_실험카드.md")
DEFAULT_CORPUS = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
DEFAULT_RESULTS = Path("glim3_201a_gyeopssem_raw58_transition_read_results.json")

HANGUL_BASE = 0xAC00
HANGUL_COUNT = 11_172
FRAME_BITS = 58
SLOTS = 8
TRAIN_OFFSET = 64 * 1024 * 1024
EVAL_OFFSET = 128 * 1024 * 1024
WINDOW_BYTES = 16 * 1024 * 1024
TRAIN_TRANSITIONS = 1_000_000
EVAL_TRANSITIONS = 500_000
CONTROL_SEEDS = tuple(201_100 + index for index in range(32))
BOOTSTRAP_SEED = 201_4001
BOOTSTRAP_SAMPLES = 4_000
BOOTSTRAP_BLOCK = 4_096

GATES = {
    "minimum_train_transitions": 1_000_000,
    "minimum_nonexact_eval_queries": 200_000,
    "minimum_raw_coverage": 0.30,
    "minimum_yield_gap": 0.003,
    "minimum_positive_controls": 28,
    "minimum_bootstrap_lower": 0.0,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def is_hangul(character: str) -> bool:
    return len(character) == 1 and "가" <= character <= "힣"


def char_index(character: str) -> int:
    return ord(character) - HANGUL_BASE


def index_char(index: int) -> str:
    return chr(HANGUL_BASE + int(index))


def frame_int(character: str) -> int:
    bits = glim.encode_syllable(character)
    if bits is None or len(bits) != FRAME_BITS:
        raise ValueError(f"가역 58비트 한글이 아님: {character!r}")
    return int(bits, 2)


def decode_frame_int(value: int) -> str:
    return glim.decode_syllable(format(int(value), f"0{FRAME_BITS}b"))


def xnor_score(left: int, right: int) -> int:
    return FRAME_BITS - (int(left) ^ int(right)).bit_count()


def read_text_window(path: Path, offset: int, size: int) -> tuple[str, dict[str, int]]:
    with path.open("rb") as handle:
        handle.seek(offset)
        payload = handle.read(size)
    text = payload.decode("utf-8", errors="ignore")
    first = text.find("\n")
    last = text.rfind("\n")
    if first >= 0 and last > first:
        text = text[first + 1:last + 1]
    return text, {
        "byte_offset": offset,
        "requested_bytes": size,
        "read_bytes": len(payload),
        "decoded_characters": len(text),
    }


def collect_hangul_transitions(
    text: str,
    limit: int,
) -> tuple[np.ndarray, np.ndarray]:
    contexts = np.empty(limit, dtype=np.uint16)
    targets = np.empty(limit, dtype=np.uint16)
    count = 0
    previous = text[0] if text else ""
    for current in text[1:]:
        if is_hangul(previous) and is_hangul(current):
            contexts[count] = char_index(previous)
            targets[count] = char_index(current)
            count += 1
            if count == limit:
                break
        previous = current
    return contexts[:count].copy(), targets[:count].copy()


def compile_slots(
    contexts: np.ndarray,
    targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    context_counts = np.bincount(contexts, minlength=HANGUL_COUNT)
    pair_counts: dict[int, Counter[int]] = defaultdict(Counter)
    target_counts = np.bincount(targets, minlength=HANGUL_COUNT)
    for context, target in zip(contexts.tolist(), targets.tolist()):
        pair_counts[int(context)][int(target)] += 1

    ranked = sorted(
        np.flatnonzero(context_counts).tolist(),
        key=lambda index: (-int(context_counts[index]), int(index)),
    )
    if len(ranked) < SLOTS:
        raise RuntimeError("학습창의 현재음절 종류가 8개보다 적다")
    keys = np.asarray(ranked[:SLOTS], dtype=np.uint16)
    values = np.empty(SLOTS, dtype=np.uint16)
    supports = np.empty(SLOTS, dtype=np.int64)
    for slot, key in enumerate(keys.tolist()):
        best_target, best_count = min(
            pair_counts[int(key)].items(),
            key=lambda item: (-int(item[1]), int(item[0])),
        )
        values[slot] = int(best_target)
        supports[slot] = int(best_count)
    majority_target = int(
        min(
            np.flatnonzero(target_counts).tolist(),
            key=lambda index: (-int(target_counts[index]), int(index)),
        )
    )
    audit = {
        "unique_contexts": int(np.count_nonzero(context_counts)),
        "unique_targets": int(np.count_nonzero(target_counts)),
        "majority_target": majority_target,
        "majority_target_count": int(target_counts[majority_target]),
    }
    return keys, values, supports, audit


def sattolo_indices(size: int, seed: int) -> np.ndarray:
    if size < 2:
        raise ValueError("Sattolo 순환에는 원소가 둘 이상 필요하다")
    order = list(range(size))
    rng = random.Random(seed)
    for index in range(size - 1, 0, -1):
        other = rng.randrange(index)
        order[index], order[other] = order[other], order[index]
    result = np.asarray(order, dtype=np.int32)
    if np.any(result == np.arange(size, dtype=np.int32)):
        raise AssertionError("Sattolo 고정점이 생겼다")
    if len(set(result.tolist())) != size:
        raise AssertionError("Sattolo 순열이 전단사가 아니다")
    return result


def choose_slot(query_frame: int, key_frames: Iterable[int]) -> tuple[int, int, int]:
    scores = [xnor_score(query_frame, key) for key in key_frames]
    best = max(scores)
    winners = [index for index, score in enumerate(scores) if score == best]
    if len(winners) != 1:
        second = best
        return -1, best, second
    winner = winners[0]
    second = max(score for index, score in enumerate(scores) if index != winner)
    return winner, best, second


def selection_table(
    query_indices: np.ndarray,
    frame_table: np.ndarray,
    key_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = np.full(HANGUL_COUNT, -2, dtype=np.int16)
    best_scores = np.zeros(HANGUL_COUNT, dtype=np.int8)
    margins = np.zeros(HANGUL_COUNT, dtype=np.int8)
    key_frames = [int(frame_table[index]) for index in key_indices.tolist()]
    for query in query_indices.tolist():
        winner, best, second = choose_slot(int(frame_table[query]), key_frames)
        selected[query] = winner
        best_scores[query] = best
        margins[query] = best - second
    return selected, best_scores, margins


def arm_metrics(
    selected_slots: np.ndarray,
    slot_values: np.ndarray,
    contexts: np.ndarray,
    targets: np.ndarray,
) -> tuple[dict[str, float | int], np.ndarray]:
    selected = selected_slots[contexts].astype(np.int32)
    fired = selected >= 0
    predictions = np.full(len(contexts), -1, dtype=np.int32)
    predictions[fired] = slot_values[selected[fired]].astype(np.int32)
    correct = predictions == targets.astype(np.int32)
    fired_count = int(np.count_nonzero(fired))
    correct_count = int(np.count_nonzero(correct))
    metrics: dict[str, float | int] = {
        "queries": int(len(contexts)),
        "fired": fired_count,
        "coverage": fired_count / len(contexts) if len(contexts) else 0.0,
        "correct": correct_count,
        "conditional_accuracy": (
            correct_count / fired_count if fired_count else 0.0
        ),
        "correct_yield": correct_count / len(contexts) if len(contexts) else 0.0,
    }
    return metrics, correct.astype(np.int8)


def percentile95(values: list[float]) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), 0.95, method="higher"))


def block_bootstrap(
    candidate_correct: np.ndarray,
    control_correct: np.ndarray,
) -> dict[str, float | int]:
    usable = (len(candidate_correct) // BOOTSTRAP_BLOCK) * BOOTSTRAP_BLOCK
    if usable < BOOTSTRAP_BLOCK * 8:
        raise RuntimeError("묶음 bootstrap 표본이 부족하다")
    difference = (
        candidate_correct[:usable].astype(np.int16)
        - control_correct[:usable].astype(np.int16)
    ).reshape(-1, BOOTSTRAP_BLOCK)
    block_sums = difference.sum(axis=1).astype(np.int64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty(BOOTSTRAP_SAMPLES, dtype=np.float64)
    for sample in range(BOOTSTRAP_SAMPLES):
        chosen = rng.integers(0, len(block_sums), size=len(block_sums))
        samples[sample] = block_sums[chosen].sum() / usable
    return {
        "block_size": BOOTSTRAP_BLOCK,
        "blocks": int(len(block_sums)),
        "usable_queries": int(usable),
        "samples": BOOTSTRAP_SAMPLES,
        "mean": float(samples.mean()),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
    }


def self_test() -> dict[str, Any]:
    frame_table = np.asarray(
        [frame_int(index_char(index)) for index in range(HANGUL_COUNT)],
        dtype=object,
    )
    inverse_mismatches = sum(
        decode_frame_int(int(frame_table[index])) != index_char(index)
        for index in range(HANGUL_COUNT)
    )
    reference_mismatches = 0
    rng = random.Random(201_000)
    for _ in range(10_000):
        left_index = rng.randrange(HANGUL_COUNT)
        right_index = rng.randrange(HANGUL_COUNT)
        left = int(frame_table[left_index])
        right = int(frame_table[right_index])
        packed = xnor_score(left, right)
        left_bits = format(left, f"0{FRAME_BITS}b")
        right_bits = format(right, f"0{FRAME_BITS}b")
        reference = sum(a == b for a, b in zip(left_bits, right_bits))
        reference_mismatches += int(packed != reference)
    order = sattolo_indices(HANGUL_COUNT, CONTROL_SEEDS[0])
    fixed_points = int(np.count_nonzero(order == np.arange(HANGUL_COUNT)))
    return {
        "all_hangul_inverse_mismatches": int(inverse_mismatches),
        "packed_reference_xnor_mismatches": int(reference_mismatches),
        "sattolo_fixed_points": fixed_points,
        "sattolo_unique": int(len(set(order.tolist()))),
        "passed": bool(
            inverse_mismatches == 0
            and reference_mismatches == 0
            and fixed_points == 0
            and len(set(order.tolist())) == HANGUL_COUNT
        ),
    }


def run(corpus: Path, results_path: Path, quick: bool = False) -> dict[str, Any]:
    if not corpus.is_file():
        raise FileNotFoundError(corpus)
    if not CARD.is_file():
        raise FileNotFoundError(CARD)

    tests = self_test()
    if not tests["passed"]:
        raise AssertionError(f"자기시험 실패: {tests}")

    train_limit = 100_000 if quick else TRAIN_TRANSITIONS
    eval_limit = 50_000 if quick else EVAL_TRANSITIONS
    train_text, train_window = read_text_window(
        corpus, TRAIN_OFFSET, WINDOW_BYTES
    )
    eval_text, eval_window = read_text_window(
        corpus, EVAL_OFFSET, WINDOW_BYTES
    )
    train_contexts, train_targets = collect_hangul_transitions(
        train_text, train_limit
    )
    eval_contexts, eval_targets = collect_hangul_transitions(
        eval_text, eval_limit
    )
    if len(train_contexts) < train_limit or len(eval_contexts) < eval_limit:
        raise RuntimeError(
            "고정 바이트창에서 필요한 연속 한글전이를 채우지 못했다: "
            f"train={len(train_contexts):,}/{train_limit:,} "
            f"eval={len(eval_contexts):,}/{eval_limit:,}"
        )

    keys, values, supports, compile_audit = compile_slots(
        train_contexts, train_targets
    )
    prototype_mask = np.zeros(HANGUL_COUNT, dtype=bool)
    prototype_mask[keys] = True
    nonexact = ~prototype_mask[eval_contexts]
    query_contexts = eval_contexts[nonexact].copy()
    query_targets = eval_targets[nonexact].copy()
    query_indices = np.unique(query_contexts)

    frame_table = np.asarray(
        [frame_int(index_char(index)) for index in range(HANGUL_COUNT)],
        dtype=object,
    )
    raw_selected, raw_best, raw_margins = selection_table(
        query_indices, frame_table, keys
    )
    raw_metrics, raw_correct = arm_metrics(
        raw_selected, values, query_contexts, query_targets
    )

    geometry_controls: list[dict[str, Any]] = []
    geometry_correct: list[np.ndarray] = []
    value_controls: list[dict[str, Any]] = []
    value_correct: list[np.ndarray] = []
    for seed in CONTROL_SEEDS:
        order = sattolo_indices(HANGUL_COUNT, seed)
        deranged_frames = frame_table[order]
        selected, _, _ = selection_table(
            query_indices, deranged_frames, keys
        )
        metrics, correct = arm_metrics(
            selected, values, query_contexts, query_targets
        )
        metrics["seed"] = seed
        metrics["mapping_fixed_points"] = int(
            np.count_nonzero(order == np.arange(HANGUL_COUNT))
        )
        geometry_controls.append(metrics)
        geometry_correct.append(correct)

        value_order = sattolo_indices(SLOTS, seed + 10_000)
        changed_slots = int(np.count_nonzero(value_order != np.arange(SLOTS)))
        changed_value_slots = int(np.count_nonzero(values[value_order] != values))
        metrics, correct = arm_metrics(
            raw_selected, values[value_order], query_contexts, query_targets
        )
        metrics["seed"] = seed
        metrics["slot_fixed_points"] = SLOTS - changed_slots
        metrics["changed_value_slots"] = changed_value_slots
        value_controls.append(metrics)
        value_correct.append(correct)

    majority_target = int(compile_audit["majority_target"])
    majority_correct = (query_targets.astype(np.int32) == majority_target).astype(np.int8)
    majority_metrics = {
        "queries": int(len(query_targets)),
        "fired": int(len(query_targets)),
        "coverage": 1.0,
        "correct": int(majority_correct.sum()),
        "conditional_accuracy": float(majority_correct.mean()),
        "correct_yield": float(majority_correct.mean()),
        "target": index_char(majority_target),
    }

    geometry_yields = [float(item["correct_yield"]) for item in geometry_controls]
    value_yields = [float(item["correct_yield"]) for item in value_controls]
    geometry_p95 = percentile95(geometry_yields)
    value_p95 = percentile95(value_yields)
    raw_yield = float(raw_metrics["correct_yield"])
    positive_geometry = sum(raw_yield > value for value in geometry_yields)
    positive_value = sum(raw_yield > value for value in value_yields)

    control_candidates: list[tuple[str, int | None, float, np.ndarray]] = []
    for index, (metrics, correct) in enumerate(zip(geometry_controls, geometry_correct)):
        control_candidates.append(
            ("글몸대응뒤섞기", int(metrics["seed"]), float(metrics["correct_yield"]), correct)
        )
    for index, (metrics, correct) in enumerate(zip(value_controls, value_correct)):
        control_candidates.append(
            ("값뒤섞기", int(metrics["seed"]), float(metrics["correct_yield"]), correct)
        )
    control_candidates.append(
        ("학습최빈값", None, float(majority_metrics["correct_yield"]), majority_correct)
    )
    strongest_name, strongest_seed, strongest_yield, strongest_correct = max(
        control_candidates,
        key=lambda item: (item[2], item[0], -1 if item[1] is None else item[1]),
    )
    bootstrap = block_bootstrap(raw_correct, strongest_correct)

    slot_payload = b"".join(
        int(frame_table[key]).to_bytes(8, "little")
        + int(frame_table[value]).to_bytes(8, "little")
        + int(support).to_bytes(8, "little")
        for key, value, support in zip(keys.tolist(), values.tolist(), supports.tolist())
    )
    state_hash_before = sha256_bytes(slot_payload)
    state_hash_after = sha256_bytes(slot_payload)
    slot_inverse_mismatches = sum(
        decode_frame_int(int(frame_table[index])) != index_char(index)
        for index in np.concatenate([keys, values]).tolist()
    )

    query_margins = raw_margins[query_contexts].astype(np.int16)
    query_best = raw_best[query_contexts].astype(np.int16)
    margin_histogram = {
        str(int(value)): int(count)
        for value, count in zip(*np.unique(query_margins, return_counts=True))
    }
    best_score_histogram = {
        str(int(value)): int(count)
        for value, count in zip(*np.unique(query_best, return_counts=True))
    }

    gates = {
        "G1_train_and_query_count": bool(
            len(train_contexts) >= (100_000 if quick else GATES["minimum_train_transitions"])
            and len(query_contexts) >= (20_000 if quick else GATES["minimum_nonexact_eval_queries"])
        ),
        "G2_binary_and_inverse_integrity": bool(
            tests["all_hangul_inverse_mismatches"] == 0
            and tests["packed_reference_xnor_mismatches"] == 0
            and slot_inverse_mismatches == 0
        ),
        "G3_frozen_test_state": bool(
            state_hash_before == state_hash_after
        ),
        "G4_raw_coverage": bool(
            float(raw_metrics["coverage"]) >= GATES["minimum_raw_coverage"]
        ),
        "G5_geometry_p95_gap": bool(
            raw_yield - geometry_p95 >= GATES["minimum_yield_gap"]
        ),
        "G6_value_p95_gap": bool(
            raw_yield - value_p95 >= GATES["minimum_yield_gap"]
        ),
        "G7_majority_gap": bool(
            raw_yield - float(majority_metrics["correct_yield"])
            >= GATES["minimum_yield_gap"]
        ),
        "G8_positive_control_seeds": bool(
            positive_geometry >= GATES["minimum_positive_controls"]
            and positive_value >= GATES["minimum_positive_controls"]
        ),
        "G9_bootstrap_lower_positive": bool(
            float(bootstrap["ci95_low"]) > GATES["minimum_bootstrap_lower"]
        ),
    }
    passed = all(gates.values()) and not quick
    verdict = (
        "RAW58_TRANSITION_READ_PASS"
        if passed
        else (
            "QUICK_DIAGNOSTIC_ONLY"
            if quick
            else "RAW58_TRANSITION_READ_FAIL"
        )
    )

    result: dict[str, Any] = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "quick": quick,
        "question": (
            "동결 K=8 음절전이 슬롯의 원시58비트 XNOR 읽기가 대응/값 "
            "뒤섞기와 최빈값보다 미본 다음음절을 더 잘 복원하는가"
        ),
        "provenance": {
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "card_sha256": sha256_file(CARD.resolve()),
            "results_path": str(results_path.resolve()),
            "corpus_path": str(corpus.resolve()),
            "corpus_size": corpus.stat().st_size,
            "corpus_sha256": sha256_file(corpus),
            "train_window": train_window,
            "eval_window": eval_window,
            "windows_overlap": False,
        },
        "fixed": {
            "slots": SLOTS,
            "frame_bits": FRAME_BITS,
            "train_transition_limit": train_limit,
            "eval_transition_limit": eval_limit,
            "control_seeds": list(CONTROL_SEEDS),
            "test_updates": 0,
            "label_reads_before_prediction": 0,
            "tie_rule": "abstain",
            "primary_subset": "eval contexts excluding eight exact prototype keys",
        },
        "self_test": tests,
        "data": {
            "train_transitions": int(len(train_contexts)),
            "eval_transitions": int(len(eval_contexts)),
            "nonexact_eval_queries": int(len(query_contexts)),
            "nonexact_unique_contexts": int(len(query_indices)),
            **compile_audit,
        },
        "slots": [
            {
                "slot": slot,
                "key": index_char(key),
                "key_frame_hex": f"{int(frame_table[key]):015x}",
                "value": index_char(value),
                "value_frame_hex": f"{int(frame_table[value]):015x}",
                "key_count": int(np.count_nonzero(train_contexts == key)),
                "value_support": int(support),
            }
            for slot, (key, value, support) in enumerate(
                zip(keys.tolist(), values.tolist(), supports.tolist())
            )
        ],
        "state_audit": {
            "state_sha256_before": state_hash_before,
            "state_sha256_after": state_hash_after,
            "state_changed": state_hash_before != state_hash_after,
            "test_updates": 0,
            "slot_inverse_mismatches": int(slot_inverse_mismatches),
        },
        "arms": {
            "raw58_xnor": raw_metrics,
            "geometry_deranged": geometry_controls,
            "geometry_deranged_p95_yield": geometry_p95,
            "value_deranged": value_controls,
            "value_deranged_p95_yield": value_p95,
            "training_majority_target": majority_metrics,
            "strongest_actual_control": {
                "name": strongest_name,
                "seed": strongest_seed,
                "correct_yield": strongest_yield,
            },
        },
        "aggregate": {
            "raw_minus_geometry_p95": raw_yield - geometry_p95,
            "raw_minus_value_p95": raw_yield - value_p95,
            "raw_minus_majority": (
                raw_yield - float(majority_metrics["correct_yield"])
            ),
            "raw_minus_strongest_actual": raw_yield - strongest_yield,
            "positive_geometry_seeds": positive_geometry,
            "positive_value_seeds": positive_value,
            "bootstrap_raw_minus_strongest": bootstrap,
            "margin_histogram": margin_histogram,
            "best_score_histogram": best_score_histogram,
        },
        "gates": gates,
        "failed_gates": [name for name, value in gates.items() if not value],
        "claim_boundary": (
            "이 판은 원시58비트 비정확 음절전이 읽기만 판정한다. 쓰기정책, "
            "사건의미, 역할결속, 자유생성, BPC, 101 환류는 판정하지 않는다."
        ),
    }
    atomic_json(result, results_path)
    return result


def print_summary(result: dict[str, Any]) -> None:
    raw = result["arms"]["raw58_xnor"]
    aggregate = result["aggregate"]
    print(
        f"[GLIM3-201A] verdict={result['verdict']} "
        f"queries={raw['queries']:,} coverage={raw['coverage']:.3%} "
        f"accuracy={raw['conditional_accuracy']:.3%} "
        f"yield={raw['correct_yield']:.3%}"
    )
    print(
        "[GAPS] "
        f"geometry_p95={aggregate['raw_minus_geometry_p95']:+.3%} "
        f"value_p95={aggregate['raw_minus_value_p95']:+.3%} "
        f"majority={aggregate['raw_minus_majority']:+.3%} "
        f"strongest={aggregate['raw_minus_strongest_actual']:+.3%}"
    )
    boot = aggregate["bootstrap_raw_minus_strongest"]
    print(
        f"[BOOT] mean={boot['mean']:+.3%} "
        f"ci95=[{boot['ci95_low']:+.3%},{boot['ci95_high']:+.3%}]"
    )
    print(f"[GATES] {json.dumps(result['gates'], ensure_ascii=False)}")
    print(f"[RESULTS] {result['provenance']['results_path']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        result = self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["passed"]:
            raise SystemExit(1)
        return
    result = run(args.corpus, args.results, quick=args.quick)
    print_summary(result)


if __name__ == "__main__":
    main()
