#!/usr/bin/env python3
"""GLIM3 202: 흐름 헤비안 합성 연결기전 전검.

가역 58비트 한글 낱말열에서 별도 학습벡터 조회 없이 희소 운반비트를
결정적으로 계산한다. 최근 네 낱말은 거리별 회전으로 유한 문맥상태를 만들고,
공유 512x512 포화 정수 연결장은 문맥과 실제 다음 낱말의 동시 활성쌍만
국소적으로 +1한다. 읽기는 반드시 학습 연결장을 통과한다.

이 판은 합성 양성대조다. 자연 의미, 자연 사건쓰기, BPC, 자유생성을
측정하지 않는다.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable

import numpy as np

import glim_encoder as glim


CODE_VERSION = "GLIM3_202_FLOW_HEBBIAN_SYNTHETIC_PREFLIGHT_V1"
CARD_PATH = Path("GLIM3_202_흐름헤비안_합성연결기전_실험카드.md")
DEFAULT_RESULTS_PATH = Path("glim3_202_flow_hebbian_synthetic_results.json")

HANGUL_BASE = 0xAC00
HANGUL_COUNT = 11_172
FRAME_BITS = 58
FIELD_DIM = 512
CARRIER_ONES = 8
CONTEXT_WORDS = 4
DISTANCE_ROTATIONS = (17, 83, 191, 307)
COUNTER_MAX = 31
RELATIONS = 64
CHOICES = 8
TRAIN_REPEATS = 24
QUERIES_PER_RELATION = 4
SEEDS = tuple(202_100 + index for index in range(8))

GATES = {
    "minimum_aligned_accuracy": 0.80,
    "minimum_gap_over_strongest_control": 0.50,
    "required_seed_wins": len(SEEDS),
    "maximum_zero_field_accuracy": 1.0 / CHOICES,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def synthetic_word(index: int) -> str:
    """두 음절의 서로 다른 가역 한글 낱말을 결정적으로 만든다."""
    first = (index * 97 + 17) % HANGUL_COUNT
    second = (index * 193 + 71) % HANGUL_COUNT
    return chr(HANGUL_BASE + first) + chr(HANGUL_BASE + second)


def word_glim_payload(word: str) -> bytes:
    """전체 글몸열을 길이 머리와 함께 산란 입력 바이트로 만든다."""
    payload = bytearray(len(word).to_bytes(2, "big"))
    for character in word:
        bits = glim.encode_syllable(character)
        if bits is None or len(bits) != FRAME_BITS:
            raise ValueError(f"가역 58비트 한글이 아님: {character!r}")
        payload.extend(int(bits, 2).to_bytes(8, "big"))
    return bytes(payload)


def carrier_positions(word: str, seed: int) -> tuple[int, ...]:
    """낱말표 없이 전체 글몸열에서 정확히 여덟 희소 위치를 계산한다."""
    payload = word_glim_payload(word)
    positions: set[int] = set()
    block = 0
    while len(positions) < CARRIER_ONES:
        digest = hashlib.blake2b(
            payload
            + int(seed).to_bytes(8, "little", signed=False)
            + block.to_bytes(4, "little"),
            digest_size=64,
            person=b"GLIM3-202-SCAT",
        ).digest()
        for offset in range(0, len(digest), 2):
            value = int.from_bytes(digest[offset : offset + 2], "little")
            positions.add(value % FIELD_DIM)
            if len(positions) == CARRIER_ONES:
                break
        block += 1
    return tuple(sorted(positions))


def flow_state(words: Iterable[str], seed: int) -> tuple[int, ...]:
    """최근 네 낱말을 거리별 회전한 유한 합집합으로 만든다."""
    recent = list(words)[-CONTEXT_WORDS:]
    active: set[int] = set()
    for distance, word in enumerate(reversed(recent)):
        rotation = DISTANCE_ROTATIONS[distance]
        active.update(
            (position + rotation) % FIELD_DIM
            for position in carrier_positions(word, seed)
        )
    return tuple(sorted(active))


def update_field(
    field: np.ndarray,
    context_positions: tuple[int, ...],
    target_positions: tuple[int, ...],
) -> None:
    rows = np.fromiter(context_positions, dtype=np.int64)
    cols = np.fromiter(target_positions, dtype=np.int64)
    block = field[np.ix_(rows, cols)].astype(np.int16) + 1
    field[np.ix_(rows, cols)] = np.minimum(block, COUNTER_MAX).astype(np.int8)


def relation_score(
    field: np.ndarray,
    context_positions: tuple[int, ...],
    candidate_positions: tuple[int, ...],
) -> int:
    rows = np.fromiter(context_positions, dtype=np.int64)
    cols = np.fromiter(candidate_positions, dtype=np.int64)
    return int(field[np.ix_(rows, cols)].sum(dtype=np.int64))


def unique_top_index(scores: list[int]) -> int | None:
    maximum = max(scores)
    winners = [index for index, score in enumerate(scores) if score == maximum]
    return winners[0] if len(winners) == 1 else None


def sattolo_permutation(size: int, rng: random.Random) -> list[int]:
    values = list(range(size))
    for index in range(size - 1, 0, -1):
        swap = rng.randrange(index)
        values[index], values[swap] = values[swap], values[index]
    if any(index == value for index, value in enumerate(values)):
        raise AssertionError("Sattolo 순열에 고정점이 생김")
    return values


def build_vocabulary(seed: int) -> tuple[list[str], list[str], list[str]]:
    """관계 원천, 목표, 잡음 낱말을 겹치지 않게 만든다."""
    offset = (seed - SEEDS[0]) * 1024
    sources = [synthetic_word(offset + index) for index in range(RELATIONS)]
    targets = [
        synthetic_word(offset + RELATIONS + index) for index in range(RELATIONS)
    ]
    noise = [
        synthetic_word(offset + 2 * RELATIONS + index)
        for index in range(4 * RELATIONS)
    ]
    all_words = sources + targets + noise
    if len(set(all_words)) != len(all_words):
        raise AssertionError("합성 낱말 충돌")
    return sources, targets, noise


def roundtrip_audit(words: Iterable[str]) -> int:
    mismatches = 0
    for word in words:
        restored = []
        for character in word:
            bits = glim.encode_syllable(character)
            if bits is None:
                mismatches += 1
                continue
            restored.append(glim.decode_syllable(bits))
        mismatches += int("".join(restored) != word)
    return mismatches


def evaluate_seed(seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    sources, targets, noise_words = build_vocabulary(seed)
    all_words = sources + targets + noise_words
    derangement = sattolo_permutation(RELATIONS, random.Random(seed + 91_003))

    aligned_field = np.zeros((FIELD_DIM, FIELD_DIM), dtype=np.int8)
    deranged_field = np.zeros_like(aligned_field)
    zero_field = np.zeros_like(aligned_field)
    target_order: list[int] = []
    target_frequency: Counter[int] = Counter()
    context_densities: list[int] = []

    for repeat in range(TRAIN_REPEATS):
        order = list(range(RELATIONS))
        random.Random(seed + 10_007 * (repeat + 1)).shuffle(order)
        for relation_index in order:
            local_rng = random.Random(seed * 1_000_003 + repeat * 4099 + relation_index)
            local_noise = local_rng.sample(noise_words, CONTEXT_WORDS - 1)
            context = local_noise + [sources[relation_index]]
            state = flow_state(context, seed)
            context_densities.append(len(state))
            aligned_target = carrier_positions(targets[relation_index], seed)
            deranged_target = carrier_positions(
                targets[derangement[relation_index]], seed
            )
            update_field(aligned_field, state, aligned_target)
            update_field(deranged_field, state, deranged_target)
            target_order.append(relation_index)
            target_frequency[relation_index] += 1

    last_seen = {target: index for index, target in enumerate(target_order)}
    correct = Counter()
    ties = Counter()
    total_queries = 0
    field_read_checksum = 0

    for relation_index in range(RELATIONS):
        for query_index in range(QUERIES_PER_RELATION):
            query_rng = random.Random(
                seed * 2_000_003 + relation_index * 101 + query_index
            )
            query_noise = query_rng.sample(noise_words, CONTEXT_WORDS - 1)
            context = query_noise + [sources[relation_index]]
            state = flow_state(context, seed)
            context_densities.append(len(state))

            distractors = query_rng.sample(
                [index for index in range(RELATIONS) if index != relation_index],
                CHOICES - 1,
            )
            candidates = distractors + [relation_index]
            query_rng.shuffle(candidates)
            gold_position = candidates.index(relation_index)

            aligned_scores = [
                relation_score(
                    aligned_field,
                    state,
                    carrier_positions(targets[candidate], seed),
                )
                for candidate in candidates
            ]
            deranged_scores = [
                relation_score(
                    deranged_field,
                    state,
                    carrier_positions(targets[candidate], seed),
                )
                for candidate in candidates
            ]
            zero_scores = [
                relation_score(
                    zero_field,
                    state,
                    carrier_positions(targets[candidate], seed),
                )
                for candidate in candidates
            ]
            fifo_scores = [last_seen[candidate] for candidate in candidates]
            frequency_scores = [target_frequency[candidate] for candidate in candidates]

            arms = {
                "aligned": aligned_scores,
                "deranged": deranged_scores,
                "fifo": fifo_scores,
                "frequency": frequency_scores,
                "zero": zero_scores,
            }
            for arm, scores in arms.items():
                prediction = unique_top_index(scores)
                ties[arm] += int(prediction is None)
                correct[arm] += int(prediction == gold_position)
            field_read_checksum += sum(aligned_scores)
            total_queries += 1

    accuracies = {
        arm: correct[arm] / total_queries
        for arm in ("aligned", "deranged", "fifo", "frequency", "zero")
    }
    controls = [
        accuracies["deranged"],
        accuracies["fifo"],
        accuracies["frequency"],
        accuracies["zero"],
    ]
    strongest_control = max(controls)
    return {
        "seed": seed,
        "relations": RELATIONS,
        "queries": total_queries,
        "accuracies": accuracies,
        "ties": dict(ties),
        "aligned_minus_strongest_control": accuracies["aligned"]
        - strongest_control,
        "aligned_beats_deranged": accuracies["aligned"]
        > accuracies["deranged"],
        "aligned_beats_fifo": accuracies["aligned"] > accuracies["fifo"],
        "derangement_fixed_points": sum(
            index == value for index, value in enumerate(derangement)
        ),
        "roundtrip_mismatches": roundtrip_audit(all_words),
        "carrier_nondeterminism": sum(
            carrier_positions(word, seed) != carrier_positions(word, seed)
            for word in all_words
        ),
        "carrier_active_count_errors": sum(
            len(carrier_positions(word, seed)) != CARRIER_ONES for word in all_words
        ),
        "context_density_min": min(context_densities),
        "context_density_max": max(context_densities),
        "aligned_counter_max": int(aligned_field.max()),
        "aligned_counter_saturated_fraction": float(
            np.mean(aligned_field == COUNTER_MAX)
        ),
        "aligned_nonzero_fraction": float(np.mean(aligned_field != 0)),
        "field_read_checksum": int(field_read_checksum),
    }


def aggregate_results(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    arms = ("aligned", "deranged", "fifo", "frequency", "zero")
    means = {
        arm: float(np.mean([row["accuracies"][arm] for row in seed_results]))
        for arm in arms
    }
    strongest_control = max(means[arm] for arm in arms if arm != "aligned")
    seed_wins = sum(
        row["aligned_beats_deranged"] and row["aligned_beats_fifo"]
        for row in seed_results
    )
    return {
        "accuracy_mean": means,
        "strongest_control_mean": strongest_control,
        "aligned_minus_strongest_control": means["aligned"] - strongest_control,
        "seed_wins_over_deranged_and_fifo": seed_wins,
        "total_queries": sum(row["queries"] for row in seed_results),
        "roundtrip_mismatches": sum(
            row["roundtrip_mismatches"] for row in seed_results
        ),
        "carrier_nondeterminism": sum(
            row["carrier_nondeterminism"] for row in seed_results
        ),
        "carrier_active_count_errors": sum(
            row["carrier_active_count_errors"] for row in seed_results
        ),
        "derangement_fixed_points": sum(
            row["derangement_fixed_points"] for row in seed_results
        ),
        "context_density_min": min(row["context_density_min"] for row in seed_results),
        "context_density_max": max(row["context_density_max"] for row in seed_results),
        "counter_max": max(row["aligned_counter_max"] for row in seed_results),
        "maximum_saturated_fraction": max(
            row["aligned_counter_saturated_fraction"] for row in seed_results
        ),
        "field_read_checksum": sum(row["field_read_checksum"] for row in seed_results),
    }


def gate_results(aggregate: dict[str, Any]) -> dict[str, bool]:
    means = aggregate["accuracy_mean"]
    return {
        "integrity": (
            aggregate["roundtrip_mismatches"] == 0
            and aggregate["carrier_nondeterminism"] == 0
            and aggregate["carrier_active_count_errors"] == 0
            and aggregate["derangement_fixed_points"] == 0
        ),
        "bounded_flow_and_counter": (
            1 <= aggregate["context_density_min"]
            and aggregate["context_density_max"] <= CONTEXT_WORDS * CARRIER_ONES
            and aggregate["counter_max"] <= COUNTER_MAX
        ),
        "aligned_accuracy": means["aligned"]
        >= GATES["minimum_aligned_accuracy"],
        "control_gap": aggregate["aligned_minus_strongest_control"]
        >= GATES["minimum_gap_over_strongest_control"],
        "all_seed_wins": aggregate["seed_wins_over_deranged_and_fifo"]
        == GATES["required_seed_wins"],
        "zero_field_at_or_below_chance": means["zero"]
        <= GATES["maximum_zero_field_accuracy"],
        "read_uses_field": aggregate["field_read_checksum"] > 0,
    }


def run(results_path: Path) -> dict[str, Any]:
    seed_results = [evaluate_seed(seed) for seed in SEEDS]
    aggregate = aggregate_results(seed_results)
    gates = gate_results(aggregate)
    failed = [name for name, passed in gates.items() if not passed]
    verdict = (
        "GLIM3_202_FLOW_HEBBIAN_SYNTHETIC_PASS__OPEN_203"
        if not failed
        else "GLIM3_202_FLOW_HEBBIAN_SYNTHETIC_FAIL__DO_NOT_OPEN_203"
    )
    result = {
        "code_version": CODE_VERSION,
        "question": (
            "유한 글몸 흐름과 양성 헤비안 공유 연결장이 합성 대응을 "
            "연결짝 뒤섞기와 FIFO보다 회수하는가"
        ),
        "config": {
            "field_dim": FIELD_DIM,
            "carrier_ones": CARRIER_ONES,
            "context_words": CONTEXT_WORDS,
            "distance_rotations": DISTANCE_ROTATIONS,
            "counter_max": COUNTER_MAX,
            "relations_per_seed": RELATIONS,
            "choices": CHOICES,
            "train_repeats": TRAIN_REPEATS,
            "queries_per_relation": QUERIES_PER_RELATION,
            "seeds": SEEDS,
            "learned_word_table_entries": 0,
            "learned_pair_table_entries": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "float_learned_parameters": 0,
        },
        "seed_results": seed_results,
        "aggregate": aggregate,
        "gates": gates,
        "failed_gates": failed,
        "verdict": verdict,
        "claim_boundary": (
            "합성 연결 배선 전검일 뿐 자연 의미·글림 구조 기여·자연 쓰기·"
            "BPC·자유생성을 증명하지 않는다"
        ),
        "provenance": {
            "source_sha256": sha256_file(Path(__file__)),
            "card_sha256": sha256_file(CARD_PATH),
        },
    }
    atomic_json(result, results_path)
    return result


def print_summary(result: dict[str, Any]) -> None:
    aggregate = result["aggregate"]
    print("[GLIM3-202]", json.dumps(result["config"], ensure_ascii=False))
    print("[ACCURACY]", json.dumps(aggregate["accuracy_mean"], ensure_ascii=False))
    print(
        "[GAP]",
        json.dumps(
            {
                "aligned_minus_strongest_control": aggregate[
                    "aligned_minus_strongest_control"
                ],
                "seed_wins": aggregate["seed_wins_over_deranged_and_fifo"],
                "queries": aggregate["total_queries"],
            },
            ensure_ascii=False,
        ),
    )
    print(
        "[HEALTH]",
        json.dumps(
            {
                "context_density": [
                    aggregate["context_density_min"],
                    aggregate["context_density_max"],
                ],
                "counter_max": aggregate["counter_max"],
                "max_saturated_fraction": aggregate[
                    "maximum_saturated_fraction"
                ],
                "field_read_checksum": aggregate["field_read_checksum"],
            },
            ensure_ascii=False,
        ),
    )
    print("[GATES]", json.dumps(result["gates"], ensure_ascii=False))
    print("[VERDICT]", result["verdict"], "failed=", result["failed_gates"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run(args.results)
    print_summary(result)


if __name__ == "__main__":
    main()
