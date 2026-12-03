#!/usr/bin/env python3
"""GLIM3 203: 글몸직접·글림유도산란·무작위해시 운반대조.

202의 흐름 헤비안 연결장 쓰기/읽기는 고정하고 운반부호만 바꾼다. 실제
58비트 글몸이 가까운 후보군에서 구조겹침 보존 MinHash, 전체 글몸열
avalanche 산란, 맞춘 외부 무작위 단어해시를 같은 자원으로 비교한다.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Callable, Iterable

import numpy as np

import glim_encoder as glim
from GLIM3_202_FLOW_HEBBIAN_SYNTHETIC_PREFLIGHT import (
    COUNTER_MAX,
    DISTANCE_ROTATIONS,
    FIELD_DIM,
    atomic_json,
    relation_score,
    sattolo_permutation,
    sha256_file,
    synthetic_word,
    unique_top_index,
    update_field,
    word_glim_payload,
)


CODE_VERSION = "GLIM3_203_CARRIER_ABLATION_PREFLIGHT_V1"
CARD_PATH = Path("GLIM3_203_글몸직접_산란_무작위해시_운반대조_실험카드.md")
BASE_SOURCE_PATH = Path("GLIM3_202_FLOW_HEBBIAN_SYNTHETIC_PREFLIGHT.py")
DEFAULT_RESULTS_PATH = Path("glim3_203_carrier_ablation_results.json")

HANGUL_BASE = 0xAC00
HANGUL_COUNT = 11_172
FRAME_BITS = 58
LANES = 8
LANE_WIDTH = FIELD_DIM // LANES
CARRIER_ONES = LANES
CONTEXT_WORDS = 4
RELATIONS = 32
CHOICES = 8
TRAIN_REPEATS = 8
QUERIES_PER_RELATION = 4
SEEDS = tuple(203_100 + index for index in range(8))
ARMS = ("direct", "scatter", "random_hash")

GATES = {
    "minimum_scatter_accuracy": 0.80,
    "minimum_scatter_control_gap": 0.50,
    "required_scatter_seed_wins": len(SEEDS),
    "scatter_minus_direct_for_contamination": 0.10,
    "scatter_minus_random_for_extra_contribution": 0.05,
    "minimum_positive_scatter_minus_random_seeds": 7,
    "matched_tie_band": 0.05,
}


def frame_bits(character: str) -> str:
    bits = glim.encode_syllable(character)
    if bits is None or len(bits) != FRAME_BITS:
        raise ValueError(f"가역 58비트 한글이 아님: {character!r}")
    return bits


def word_bits(word: str) -> str:
    return "".join(frame_bits(character) for character in word)


def raw_features(word: str) -> tuple[int, ...]:
    bits = word_bits(word)
    features = [index for index, bit in enumerate(bits) if bit == "1"]
    features.append(len(bits) + len(word))
    return tuple(features)


def hash64(payload: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def direct_carrier(word: str, seed: int) -> tuple[int, ...]:
    """MinHash로 원시 활성특징의 집합겹침을 8개 lane에 보존한다."""
    features = raw_features(word)
    positions = []
    for lane in range(LANES):
        lane_seed = (
            int(seed).to_bytes(8, "little")
            + lane.to_bytes(2, "little")
            + b"DIRECT"
        )
        winner = min(
            (hash64(lane_seed + feature.to_bytes(4, "little")), feature)
            for feature in features
        )[0]
        positions.append(lane * LANE_WIDTH + winner % LANE_WIDTH)
    return tuple(positions)


def scatter_carrier(word: str, seed: int) -> tuple[int, ...]:
    payload = word_glim_payload(word)
    positions = []
    for lane in range(LANES):
        digest = hashlib.blake2b(
            payload
            + int(seed).to_bytes(8, "little")
            + lane.to_bytes(2, "little"),
            digest_size=8,
            person=b"GLIM203SCATTER",
        ).digest()
        positions.append(
            lane * LANE_WIDTH + int.from_bytes(digest, "little") % LANE_WIDTH
        )
    return tuple(positions)


def make_random_hash_carriers(
    words: Iterable[str], seed: int
) -> dict[str, tuple[int, ...]]:
    result = {}
    for word_index, word in enumerate(sorted(set(words))):
        rng = random.Random(seed * 1_000_003 + word_index * 65_537 + 203)
        result[word] = tuple(
            lane * LANE_WIDTH + rng.randrange(LANE_WIDTH) for lane in range(LANES)
        )
    return result


def flow_state(
    words: Iterable[str], carrier: Callable[[str], tuple[int, ...]]
) -> tuple[int, ...]:
    recent = list(words)[-CONTEXT_WORDS:]
    active: set[int] = set()
    for distance, word in enumerate(reversed(recent)):
        rotation = DISTANCE_ROTATIONS[distance]
        active.update(
            (position + rotation) % FIELD_DIM for position in carrier(word)
        )
    return tuple(sorted(active))


def nearest_syllables(character: str, count: int) -> list[str]:
    target = int(frame_bits(character), 2)
    scored = []
    for index in range(HANGUL_COUNT):
        candidate = chr(HANGUL_BASE + index)
        value = int(frame_bits(candidate), 2)
        scored.append(((target ^ value).bit_count(), index, candidate))
    scored.sort()
    result = [candidate for _, _, candidate in scored[:count]]
    if result[0] != character:
        raise AssertionError("최근접 후보 첫 칸이 자기 자신이 아님")
    return result


def build_vocabulary(seed: int) -> dict[str, Any]:
    offset = (seed - SEEDS[0]) * 1400
    sources = [synthetic_word(offset + index) for index in range(RELATIONS)]
    background_sources = [
        synthetic_word(offset + RELATIONS + index)
        for index in range(RELATIONS * (CHOICES - 1))
    ]
    noise = [
        synthetic_word(offset + RELATIONS * CHOICES + index)
        for index in range(RELATIONS * 4)
    ]
    groups = []
    for relation_index in range(RELATIONS):
        first = chr(HANGUL_BASE + ((offset * 7 + relation_index * 131 + 401) % HANGUL_COUNT))
        base_second = chr(
            HANGUL_BASE + ((offset * 11 + relation_index * 197 + 907) % HANGUL_COUNT)
        )
        seconds = nearest_syllables(base_second, CHOICES)
        groups.append([first + second for second in seconds])
    all_targets = [word for group in groups for word in group]
    all_words = sources + background_sources + noise + all_targets
    if len(set(all_words)) != len(all_words):
        raise AssertionError("203 합성 낱말 충돌")
    return {
        "sources": sources,
        "background_sources": background_sources,
        "noise": noise,
        "groups": groups,
        "all_words": all_words,
    }


def roundtrip_mismatches(words: Iterable[str]) -> int:
    mismatches = 0
    for word in words:
        restored = "".join(glim.decode_syllable(frame_bits(character)) for character in word)
        mismatches += int(restored != word)
    return mismatches


def carrier_audit(
    words: list[str], carrier: Callable[[str], tuple[int, ...]]
) -> dict[str, Any]:
    codes = [carrier(word) for word in words]
    nondeterminism = sum(carrier(word) != carrier(word) for word in words)
    active_errors = sum(len(code) != CARRIER_ONES for code in codes)
    lane_errors = sum(
        any(position // LANE_WIDTH != lane for lane, position in enumerate(code))
        for code in codes
    )
    collisions = len(codes) - len(set(codes))
    occupancy = [0] * FIELD_DIM
    for code in codes:
        for position in code:
            occupancy[position] += 1
    nonzero = [value for value in occupancy if value]
    return {
        "nondeterminism": nondeterminism,
        "active_count_errors": active_errors,
        "lane_errors": lane_errors,
        "complete_collisions": collisions,
        "occupancy_min_nonzero": min(nonzero),
        "occupancy_max": max(nonzero),
    }


def build_training_samples(vocab: dict[str, Any], seed: int) -> list[tuple[list[str], str]]:
    samples: list[tuple[list[str], str]] = []
    background_index = 0
    for repeat in range(TRAIN_REPEATS):
        for relation_index in range(RELATIONS):
            local = random.Random(seed * 9_999_991 + repeat * 4099 + relation_index)
            relation_context = local.sample(vocab["noise"], CONTEXT_WORDS - 1) + [
                vocab["sources"][relation_index]
            ]
            samples.append((relation_context, vocab["groups"][relation_index][0]))
            for candidate_index in range(1, CHOICES):
                background_source = vocab["background_sources"][background_index]
                background_index += 1
                if background_index == len(vocab["background_sources"]):
                    background_index = 0
                background_context = local.sample(
                    vocab["noise"], CONTEXT_WORDS - 1
                ) + [background_source]
                samples.append(
                    (background_context, vocab["groups"][relation_index][candidate_index])
                )
    random.Random(seed + 77_777).shuffle(samples)
    return samples


def evaluate_arm(
    arm: str,
    vocab: dict[str, Any],
    samples: list[tuple[list[str], str]],
    seed: int,
    random_codes: dict[str, tuple[int, ...]],
) -> dict[str, Any]:
    if arm == "direct":
        carrier = lambda word: direct_carrier(word, seed)
    elif arm == "scatter":
        carrier = lambda word: scatter_carrier(word, seed)
    elif arm == "random_hash":
        carrier = lambda word: random_codes[word]
    else:
        raise ValueError(arm)

    all_targets = [word for group in vocab["groups"] for word in group]
    target_shift = {
        word: all_targets[(index + 1) % len(all_targets)]
        for index, word in enumerate(all_targets)
    }
    if any(word == target_shift[word] for word in all_targets):
        raise AssertionError("연결짝 뒤섞기 고정점")

    aligned = np.zeros((FIELD_DIM, FIELD_DIM), dtype=np.int8)
    deranged = np.zeros_like(aligned)
    zero = np.zeros_like(aligned)
    context_densities: list[int] = []
    word_order: list[str] = []
    frequency: Counter[str] = Counter()

    for context, target in samples:
        state = flow_state(context, carrier)
        context_densities.append(len(state))
        update_field(aligned, state, carrier(target))
        update_field(deranged, state, carrier(target_shift[target]))
        for word in context + [target]:
            word_order.append(word)
            frequency[word] += 1

    last_seen = {word: index for index, word in enumerate(word_order)}
    correct = Counter()
    ties = Counter()
    total = 0
    for relation_index in range(RELATIONS):
        for query_index in range(QUERIES_PER_RELATION):
            local = random.Random(
                seed * 3_000_017 + relation_index * 1009 + query_index
            )
            context = local.sample(vocab["noise"], CONTEXT_WORDS - 1) + [
                vocab["sources"][relation_index]
            ]
            state = flow_state(context, carrier)
            context_densities.append(len(state))
            candidates = vocab["groups"][relation_index]
            scores = {
                "aligned": [relation_score(aligned, state, carrier(word)) for word in candidates],
                "deranged": [relation_score(deranged, state, carrier(word)) for word in candidates],
                "fifo": [last_seen[word] for word in candidates],
                "frequency": [frequency[word] for word in candidates],
                "zero": [relation_score(zero, state, carrier(word)) for word in candidates],
            }
            for name, values in scores.items():
                prediction = unique_top_index(values)
                ties[name] += int(prediction is None)
                correct[name] += int(prediction == 0)
            total += 1

    accuracies = {name: correct[name] / total for name in correct}
    strongest_control = max(
        accuracies[name] for name in ("deranged", "fifo", "frequency", "zero")
    )
    return {
        "accuracy": accuracies,
        "ties": dict(ties),
        "queries": total,
        "aligned_minus_strongest_control": accuracies["aligned"] - strongest_control,
        "aligned_beats_deranged_and_fifo": (
            accuracies["aligned"] > accuracies["deranged"]
            and accuracies["aligned"] > accuracies["fifo"]
        ),
        "context_density_min": min(context_densities),
        "context_density_max": max(context_densities),
        "counter_max": int(aligned.max()),
        "counter_saturated_fraction": float(np.mean(aligned == COUNTER_MAX)),
        "carrier_audit": carrier_audit(vocab["all_words"], carrier),
    }


def overlap_audit(vocab: dict[str, Any], seed: int, random_codes: dict[str, tuple[int, ...]]) -> dict[str, float]:
    raw_scores = []
    direct_scores = []
    scatter_scores = []
    random_scores = []
    for group in vocab["groups"]:
        truth = group[0]
        truth_bits = word_bits(truth)
        for candidate in group[1:]:
            candidate_bits = word_bits(candidate)
            raw_scores.append(
                sum(a == b for a, b in zip(truth_bits, candidate_bits)) / len(truth_bits)
            )
            direct_scores.append(
                len(set(direct_carrier(truth, seed)) & set(direct_carrier(candidate, seed))) / LANES
            )
            scatter_scores.append(
                len(set(scatter_carrier(truth, seed)) & set(scatter_carrier(candidate, seed))) / LANES
            )
            random_scores.append(
                len(set(random_codes[truth]) & set(random_codes[candidate])) / LANES
            )
    return {
        "raw_glim_equal_bit_ratio_mean": float(np.mean(raw_scores)),
        "direct_carrier_overlap_mean": float(np.mean(direct_scores)),
        "scatter_carrier_overlap_mean": float(np.mean(scatter_scores)),
        "random_hash_overlap_mean": float(np.mean(random_scores)),
    }


def evaluate_seed(seed: int) -> dict[str, Any]:
    vocab = build_vocabulary(seed)
    samples = build_training_samples(vocab, seed)
    random_codes = make_random_hash_carriers(vocab["all_words"], seed)
    arm_results = {
        arm: evaluate_arm(arm, vocab, samples, seed, random_codes) for arm in ARMS
    }
    return {
        "seed": seed,
        "roundtrip_mismatches": roundtrip_mismatches(vocab["all_words"]),
        "training_samples": len(samples),
        "arm_results": arm_results,
        "overlap": overlap_audit(vocab, seed, random_codes),
    }


def aggregate(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    aligned_means = {
        arm: float(np.mean([row["arm_results"][arm]["accuracy"]["aligned"] for row in seed_results]))
        for arm in ARMS
    }
    control_means = {
        arm: {
            control: float(np.mean([row["arm_results"][arm]["accuracy"][control] for row in seed_results]))
            for control in ("deranged", "fifo", "frequency", "zero")
        }
        for arm in ARMS
    }
    scatter_seed_wins = sum(
        row["arm_results"]["scatter"]["aligned_beats_deranged_and_fifo"]
        for row in seed_results
    )
    scatter_minus_random_by_seed = [
        row["arm_results"]["scatter"]["accuracy"]["aligned"]
        - row["arm_results"]["random_hash"]["accuracy"]["aligned"]
        for row in seed_results
    ]
    integrity = {
        "roundtrip_mismatches": sum(row["roundtrip_mismatches"] for row in seed_results),
        "carrier_nondeterminism": sum(
            row["arm_results"][arm]["carrier_audit"]["nondeterminism"]
            for row in seed_results
            for arm in ARMS
        ),
        "carrier_active_count_errors": sum(
            row["arm_results"][arm]["carrier_audit"]["active_count_errors"]
            for row in seed_results
            for arm in ARMS
        ),
        "carrier_lane_errors": sum(
            row["arm_results"][arm]["carrier_audit"]["lane_errors"]
            for row in seed_results
            for arm in ARMS
        ),
        "complete_carrier_collisions": {
            arm: sum(
                row["arm_results"][arm]["carrier_audit"]["complete_collisions"]
                for row in seed_results
            )
            for arm in ARMS
        },
        "context_density_min": min(
            row["arm_results"][arm]["context_density_min"]
            for row in seed_results
            for arm in ARMS
        ),
        "context_density_max": max(
            row["arm_results"][arm]["context_density_max"]
            for row in seed_results
            for arm in ARMS
        ),
        "counter_max": max(
            row["arm_results"][arm]["counter_max"]
            for row in seed_results
            for arm in ARMS
        ),
    }
    overlap_mean = {
        key: float(np.mean([row["overlap"][key] for row in seed_results]))
        for key in seed_results[0]["overlap"]
    }
    scatter_strongest_control = max(control_means["scatter"].values())
    return {
        "aligned_accuracy_mean": aligned_means,
        "control_accuracy_mean": control_means,
        "scatter_minus_strongest_control": aligned_means["scatter"] - scatter_strongest_control,
        "scatter_minus_direct": aligned_means["scatter"] - aligned_means["direct"],
        "scatter_minus_random_hash": aligned_means["scatter"] - aligned_means["random_hash"],
        "positive_scatter_minus_random_seeds": sum(value > 0 for value in scatter_minus_random_by_seed),
        "scatter_seed_wins_over_deranged_and_fifo": scatter_seed_wins,
        "overlap_mean": overlap_mean,
        "integrity": integrity,
        "total_queries_per_arm": sum(
            row["arm_results"]["scatter"]["queries"] for row in seed_results
        ),
    }


def gate_results(result: dict[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    integrity = result["integrity"]
    common = {
        "integrity": (
            integrity["roundtrip_mismatches"] == 0
            and integrity["carrier_nondeterminism"] == 0
            and integrity["carrier_active_count_errors"] == 0
            and integrity["carrier_lane_errors"] == 0
        ),
        "bounded_flow_and_counter": (
            1 <= integrity["context_density_min"]
            and integrity["context_density_max"] <= CONTEXT_WORDS * CARRIER_ONES
            and integrity["counter_max"] <= COUNTER_MAX
        ),
        "scatter_accuracy": result["aligned_accuracy_mean"]["scatter"]
        >= GATES["minimum_scatter_accuracy"],
        "scatter_control_gap": result["scatter_minus_strongest_control"]
        >= GATES["minimum_scatter_control_gap"],
        "scatter_all_seed_wins": result["scatter_seed_wins_over_deranged_and_fifo"]
        == GATES["required_scatter_seed_wins"],
    }
    separated = {
        "sound_structure_contamination_removed": result["scatter_minus_direct"]
        >= GATES["scatter_minus_direct_for_contamination"],
        "glim_derived_carrier_extra_contribution": (
            result["scatter_minus_random_hash"]
            >= GATES["scatter_minus_random_for_extra_contribution"]
            and result["positive_scatter_minus_random_seeds"]
            >= GATES["minimum_positive_scatter_minus_random_seeds"]
        ),
        "scatter_random_matched": abs(result["scatter_minus_random_hash"])
        <= GATES["matched_tie_band"],
    }
    return common, separated


def run(results_path: Path) -> dict[str, Any]:
    seed_results = [evaluate_seed(seed) for seed in SEEDS]
    summary = aggregate(seed_results)
    common_gates, separated = gate_results(summary)
    failed = [name for name, passed in common_gates.items() if not passed]
    verdict = (
        "GLIM3_203_SCATTER_CARRIER_PASS__OPEN_204"
        if not failed
        else "GLIM3_203_SCATTER_CARRIER_FAIL__DO_NOT_OPEN_204"
    )
    payload = {
        "code_version": CODE_VERSION,
        "question": "글몸 근접후보에서 필수 산란이 직접운반보다 낫고 맞춘 무작위해시와 어떤 관계인가",
        "config": {
            "field_dim": FIELD_DIM,
            "lanes": LANES,
            "lane_width": LANE_WIDTH,
            "carrier_ones": CARRIER_ONES,
            "context_words": CONTEXT_WORDS,
            "relations": RELATIONS,
            "choices": CHOICES,
            "train_repeats": TRAIN_REPEATS,
            "queries_per_relation": QUERIES_PER_RELATION,
            "seeds": SEEDS,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "float_learned_parameters": 0,
        },
        "seed_results": seed_results,
        "aggregate": summary,
        "common_gates": common_gates,
        "separated_findings": separated,
        "failed_common_gates": failed,
        "verdict": verdict,
        "claim_boundary": "합성 운반대조이며 자연 의미나 글림 음운구조의 의미 기여를 증명하지 않는다",
        "provenance": {
            "source_sha256": sha256_file(Path(__file__)),
            "card_sha256": sha256_file(CARD_PATH),
            "base_202_source_sha256": sha256_file(BASE_SOURCE_PATH),
        },
    }
    atomic_json(payload, results_path)
    return payload


def print_summary(result: dict[str, Any]) -> None:
    aggregate_result = result["aggregate"]
    print("[GLIM3-203]", json.dumps(result["config"], ensure_ascii=False))
    print("[ALIGNED]", json.dumps(aggregate_result["aligned_accuracy_mean"], ensure_ascii=False))
    print("[CONTROLS]", json.dumps(aggregate_result["control_accuracy_mean"], ensure_ascii=False))
    print("[OVERLAP]", json.dumps(aggregate_result["overlap_mean"], ensure_ascii=False))
    print(
        "[DIFFERENCES]",
        json.dumps(
            {
                "scatter_minus_direct": aggregate_result["scatter_minus_direct"],
                "scatter_minus_random_hash": aggregate_result["scatter_minus_random_hash"],
                "scatter_minus_strongest_control": aggregate_result["scatter_minus_strongest_control"],
                "positive_scatter_minus_random_seeds": aggregate_result["positive_scatter_minus_random_seeds"],
            },
            ensure_ascii=False,
        ),
    )
    print("[COMMON-GATES]", json.dumps(result["common_gates"], ensure_ascii=False))
    print("[SEPARATED]", json.dumps(result["separated_findings"], ensure_ascii=False))
    print("[VERDICT]", result["verdict"], "failed=", result["failed_common_gates"])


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
