#!/usr/bin/env python3
"""GLIM3 208: shared distribution x signed expectation 2x2 preflight."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np


CODE_VERSION = "GLIM3_208_SHARED_DISTRIBUTION_SIGNED_EXPECTATION_SYNTHETIC_V2"
CARD_PATH = Path(__file__).with_name("GLIM3_208_공유분포표현_양음기대차_2x2_실험카드.md")
DEFAULT_RESULTS = Path("glim3_208_shared_distribution_signed_expectation_results.json")

SEEDS = (20801, 20802, 20803, 20804, 20805, 20806)
TOPICS = 32
WORDS_PER_TOPIC = 8
VOCABULARY = TOPICS * WORDS_PER_TOPIC
ANCHORS_PER_ROLE = 8
GLOBAL_ANCHORS = 32
ANCHOR_VOCABULARY = WORDS_PER_TOPIC * ANCHORS_PER_ROLE + GLOBAL_ANCHORS

LANES = 8
LANE_WIDTH = 64
FIELD_DIM = LANES * LANE_WIDTH
CARRIER_ONES = LANES
CONTEXT_WORDS = 4
DISTANCE_ROTATIONS = (3, 13, 29, 47)
TRAIN_EVENTS_PER_TARGET = 48
EVAL_QUERIES_PER_TARGET = 2
CHOICES = 8
SIGNED_CAP = 7
DERANGED_ROLE_SHIFTS = (1, 3, 5, 7)

MIN_SHARED_ACCURACY = 0.60
MIN_REPRESENTATION_GAP = 0.10
MIN_SIGNED_GAIN = 0.05
MIN_CONTROL_GAP = 0.10
MIN_INTERACTION_GAIN = 0.05


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def digest_u64(*values: int, person: bytes) -> int:
    payload = b"".join(int(value).to_bytes(8, "little", signed=False) for value in values)
    return int.from_bytes(
        hashlib.blake2b(payload, digest_size=8, person=person).digest(),
        "little",
    )


def topic_of(word: int) -> int:
    return word // WORDS_PER_TOPIC


def words_in_topic(topic: int) -> list[int]:
    start = topic * WORDS_PER_TOPIC
    return list(range(start, start + WORDS_PER_TOPIC))


def role_of(word: int) -> int:
    return word % WORDS_PER_TOPIC


def words_with_role(role: int) -> list[int]:
    return [topic * WORDS_PER_TOPIC + role for topic in range(TOPICS)]


def random_sparse_carrier(identity: int, seed: int, person: bytes) -> tuple[int, ...]:
    return tuple(
        lane * LANE_WIDTH
        + digest_u64(identity, seed, lane, person=person) % LANE_WIDTH
        for lane in range(LANES)
    )


def bipolar_anchor_code(anchor: int, seed: int) -> np.ndarray:
    raw = hashlib.blake2b(
        anchor.to_bytes(8, "little") + seed.to_bytes(8, "little"),
        digest_size=64,
        person=b"GLIM208ANCHOR",
    ).digest()
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
    return np.where(bits != 0, 1, -1).astype(np.int16)


def distribution_observations(seed: int) -> list[dict[int, int]]:
    """명시적으로 생성한 word-anchor 공기 사건을 count 장부로 누산한다."""
    observations: list[dict[int, int]] = []
    global_start = WORDS_PER_TOPIC * ANCHORS_PER_ROLE
    for word in range(VOCABULARY):
        role = role_of(word)
        anchor_events: list[int] = []
        for local in range(ANCHORS_PER_ROLE):
            anchor = role * ANCHORS_PER_ROLE + local
            base = 8 + digest_u64(role, local, seed, person=b"GLIM208BASE") % 8
            wobble = digest_u64(word, local, seed, person=b"GLIM208WOBBLE") % 3
            anchor_events.extend([anchor] * int(max(2, min(15, base + wobble - 1))))
        for noise_index in range(4):
            anchor = global_start + digest_u64(
                word, noise_index, seed, person=b"GLIM208NOISE"
            ) % GLOBAL_ANCHORS
            anchor_events.extend([anchor, anchor])
        observations.append(dict(Counter(anchor_events)))
    return observations


def shared_distribution_carriers(
    observations: list[dict[int, int]], seed: int
) -> dict[int, tuple[int, ...]]:
    anchor_codes = [bipolar_anchor_code(anchor, seed) for anchor in range(ANCHOR_VOCABULARY)]
    carriers: dict[int, tuple[int, ...]] = {}
    for word, counts in enumerate(observations):
        accumulator = np.zeros(FIELD_DIM, dtype=np.int32)
        for anchor, count in counts.items():
            weight = min(15, count) if count >= 2 else 0
            if weight:
                accumulator += weight * anchor_codes[anchor]
        positions: list[int] = []
        for lane in range(LANES):
            start = lane * LANE_WIDTH
            values = accumulator[start : start + LANE_WIDTH]
            maximum = int(values.max())
            winners = np.flatnonzero(values == maximum)
            tie = digest_u64(word, lane, seed, person=b"GLIM208TIE") % len(winners)
            positions.append(start + int(winners[tie]))
        carriers[word] = tuple(positions)
    return carriers


def make_random_carriers(seed: int) -> dict[int, tuple[int, ...]]:
    return {
        word: random_sparse_carrier(word, seed, b"GLIM208RANDOM")
        for word in range(VOCABULARY)
    }


def make_output_carriers(seed: int) -> dict[int, tuple[int, ...]]:
    return {
        word: random_sparse_carrier(word, seed, b"GLIM208OUTPUT")
        for word in range(VOCABULARY)
    }


def flow_state(
    context: Iterable[int], carriers: dict[int, tuple[int, ...]]
) -> tuple[int, ...]:
    recent = list(context)[-CONTEXT_WORDS:]
    active: set[int] = set()
    for distance, word in enumerate(reversed(recent)):
        rotation = DISTANCE_ROTATIONS[distance]
        for position in carriers[word]:
            lane = position // LANE_WIDTH
            offset = position % LANE_WIDTH
            active.add(lane * LANE_WIDTH + (offset + rotation) % LANE_WIDTH)
    return tuple(sorted(active))


def heldout_contexts(target: int, seed: int) -> tuple[int, ...]:
    pool = [
        word
        for word in words_with_role(role_of(target))
        if topic_of(word) != topic_of(target)
    ]
    rng = random.Random(seed * 1_000_003 + target * 65_537)
    rng.shuffle(pool)
    return tuple(pool[: CONTEXT_WORDS * EVAL_QUERIES_PER_TARGET])


def make_train_events(seed: int) -> list[tuple[tuple[int, ...], int]]:
    events: list[tuple[tuple[int, ...], int]] = []
    rng = random.Random(seed * 9_999_991)
    for target in range(VOCABULARY):
        withheld = set(heldout_contexts(target, seed))
        pool = [
            word
            for word in words_with_role(role_of(target))
            if topic_of(word) != topic_of(target) and word not in withheld
        ]
        if len(pool) < CONTEXT_WORDS:
            raise AssertionError("학습 문맥풀이 부족함")
        for _ in range(TRAIN_EVENTS_PER_TARGET):
            context = tuple(rng.sample(pool, CONTEXT_WORDS))
            events.append((context, target))
    rng.shuffle(events)
    return events


def make_eval_queries(seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed * 17_000_003)
    queries: list[dict[str, Any]] = []
    candidate_context_overlap = 0
    candidate_exposure = Counter()
    answer_positions = Counter()
    for target in range(VOCABULARY):
        base = list(heldout_contexts(target, seed))
        for query_index in range(EVAL_QUERIES_PER_TARGET):
            start = query_index * CONTEXT_WORDS
            context = tuple(base[start : start + CONTEXT_WORDS])
            candidates = words_in_topic(topic_of(target))
            rng.shuffle(candidates)
            answer = candidates.index(target)
            answer_positions[answer] += 1
            candidate_exposure.update(candidates)
            candidate_context_overlap += sum(
                candidate in context for candidate in candidates
            )
            queries.append(
                {
                    "context": context,
                    "target": target,
                    "candidates": tuple(candidates),
                    "answer": answer,
                }
            )
    return queries, {
        "candidate_context_overlap": candidate_context_overlap,
        "candidate_exposure_range": max(candidate_exposure.values())
        - min(candidate_exposure.values()),
        "answer_position_counts": dict(answer_positions),
        "topic_only_unique_accuracy": 0.0,
        "role_oracle_accuracy": 1.0,
    }


def remap_target_role(target: int, role_shift: int) -> int:
    return topic_of(target) * WORDS_PER_TOPIC + (
        (role_of(target) + role_shift) % WORDS_PER_TOPIC
    )


def remap_events(
    events: list[tuple[tuple[int, ...], int]], role_shift: int
) -> list[tuple[tuple[int, ...], int]]:
    if role_shift == 0:
        return list(events)
    return [
        (context, remap_target_role(target, role_shift))
        for context, target in events
    ]


def event_support(
    events: list[tuple[tuple[int, ...], int]]
) -> tuple[set[tuple[int, int, int]], set[tuple[int, int]]]:
    distance_specific: set[tuple[int, int, int]] = set()
    distance_agnostic: set[tuple[int, int]] = set()
    for context, target in events:
        for distance, word in enumerate(reversed(context)):
            distance_specific.add((distance, word, target))
            distance_agnostic.add((word, target))
    return distance_specific, distance_agnostic


def audit_query_support(
    queries: list[dict[str, Any]],
    support: tuple[set[tuple[int, int, int]], set[tuple[int, int]]],
) -> dict[str, int]:
    distance_specific, distance_agnostic = support
    specific_violations = 0
    agnostic_violations = 0
    gold_specific = 0
    negative_specific = 0
    for query in queries:
        for candidate_index, candidate in enumerate(query["candidates"]):
            is_gold = candidate_index == query["answer"]
            for distance, word in enumerate(reversed(query["context"])):
                hit = int((distance, word, candidate) in distance_specific)
                specific_violations += hit
                gold_specific += hit * int(is_gold)
                negative_specific += hit * int(not is_gold)
                agnostic_violations += int((word, candidate) in distance_agnostic)
    return {
        "distance_specific_violations": specific_violations,
        "distance_agnostic_violations": agnostic_violations,
        "gold_specific_violations": gold_specific,
        "negative_specific_violations": negative_specific,
    }


def build_counts(
    events: list[tuple[tuple[int, ...], int]],
    input_carriers: dict[int, tuple[int, ...]],
    output_carriers: dict[int, tuple[int, ...]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, dict[str, int]]:
    joint = np.zeros((FIELD_DIM, FIELD_DIM), dtype=np.uint16)
    row = np.zeros(FIELD_DIM, dtype=np.uint32)
    column = np.zeros(FIELD_DIM, dtype=np.uint32)
    target_multiset = Counter()
    density_min = FIELD_DIM
    density_max = 0

    for context, target in events:
        target_multiset[target] += 1

        state = flow_state(context, input_carriers)
        payload = output_carriers[target]
        density_min = min(density_min, len(state))
        density_max = max(density_max, len(state))
        rows = np.fromiter(state, dtype=np.intp)
        cols = np.fromiter(payload, dtype=np.intp)
        np.add.at(joint, (rows[:, None], cols[None, :]), 1)
        row[rows] += 1
        column[cols] += 1

    return joint, row, column, len(events), {
        "state_density_min": density_min,
        "state_density_max": density_max,
        "state_density_mean_upper_bound": density_max,
        "joint_max": int(joint.max()),
        "joint_nonzero": int(np.count_nonzero(joint)),
    }


def signed_ratio_weight(joint: int, row: int, column: int, events: int) -> int:
    numerator = joint * events
    denominator = row * column
    if denominator <= 0:
        return 0
    if numerator == denominator:
        return 0
    if numerator == 0:
        return -SIGNED_CAP
    if numerator > denominator:
        weight = 1
        for shift in range(1, SIGNED_CAP):
            weight += int(numerator >= denominator << shift)
        return weight
    weight = -1
    for shift in range(1, SIGNED_CAP):
        weight -= int(denominator >= numerator << shift)
    return weight


def compile_weights(
    joint: np.ndarray, row: np.ndarray, column: np.ndarray, events: int
) -> np.ndarray:
    weights = np.empty_like(joint, dtype=np.int8)
    for left in range(FIELD_DIM):
        left_total = int(row[left])
        for right in range(FIELD_DIM):
            weights[left, right] = signed_ratio_weight(
                int(joint[left, right]),
                left_total,
                int(column[right]),
                events,
            )
    return weights


def score_matrix(
    matrix: np.ndarray, state: tuple[int, ...], candidate: tuple[int, ...]
) -> int:
    rows = np.fromiter(state, dtype=np.intp)
    cols = np.fromiter(candidate, dtype=np.intp)
    return int(matrix[np.ix_(rows, cols)].sum(dtype=np.int64))


def unique_top(scores: list[int]) -> int | None:
    maximum = max(scores)
    winners = [index for index, score in enumerate(scores) if score == maximum]
    return winners[0] if len(winners) == 1 else None


def evaluate_arm(
    queries: list[dict[str, Any]],
    carriers: dict[int, tuple[int, ...]],
    output_carriers: dict[int, tuple[int, ...]],
    matrix: np.ndarray,
) -> tuple[float, float, list[int], dict[str, float]]:
    correct: list[int] = []
    answered = 0
    densities: list[int] = []
    for query in queries:
        state = flow_state(query["context"], carriers)
        densities.append(len(state))
        scores = [
            score_matrix(matrix, state, output_carriers[candidate])
            for candidate in query["candidates"]
        ]
        chosen = unique_top(scores)
        answered += int(chosen is not None)
        correct.append(int(chosen == query["answer"]))
    return (
        float(np.mean(correct)),
        answered / len(queries),
        correct,
        {
            "minimum": min(densities),
            "maximum": max(densities),
            "mean": float(np.mean(densities)),
        },
    )


def evaluate_baselines(
    queries: list[dict[str, Any]], target_frequency: Counter[int]
) -> dict[str, tuple[float, float]]:
    fifo_correct = 0
    fifo_answered = 0
    frequency_correct = 0
    frequency_answered = 0
    for query in queries:
        fifo_scores = [int(candidate in query["context"]) for candidate in query["candidates"]]
        fifo_choice = unique_top(fifo_scores) if max(fifo_scores) > 0 else None
        fifo_answered += int(fifo_choice is not None)
        fifo_correct += int(fifo_choice == query["answer"])

        frequency_scores = [target_frequency[candidate] for candidate in query["candidates"]]
        frequency_choice = unique_top(frequency_scores)
        frequency_answered += int(frequency_choice is not None)
        frequency_correct += int(frequency_choice == query["answer"])
    count = len(queries)
    return {
        "fifo": (fifo_correct / count, fifo_answered / count),
        "frequency": (frequency_correct / count, frequency_answered / count),
    }


def carrier_audit(carriers: dict[int, tuple[int, ...]]) -> dict[str, int]:
    active_errors = 0
    lane_errors = 0
    for word in range(VOCABULARY):
        code = carriers[word]
        active_errors += int(len(code) != CARRIER_ONES or len(set(code)) != CARRIER_ONES)
        lane_errors += int(
            any(position // LANE_WIDTH != lane for lane, position in enumerate(code))
        )
    return {
        "active_errors": active_errors,
        "lane_errors": lane_errors,
        "global_duplicate_codes": len(carriers) - len(set(carriers.values())),
    }


def run_seed(seed: int) -> dict[str, Any]:
    observations = distribution_observations(seed)
    shared = shared_distribution_carriers(observations, seed)
    random_codes = make_random_carriers(seed)
    outputs = make_output_carriers(seed)
    events = make_train_events(seed)
    queries, query_audit = make_eval_queries(seed)
    aligned_support_audit = audit_query_support(queries, event_support(events))

    shared_joint, shared_row, shared_col, n_events, shared_health = build_counts(
        events, shared, outputs
    )
    random_joint, random_row, random_col, random_events, random_health = build_counts(
        events, random_codes, outputs
    )
    if random_events != n_events:
        raise AssertionError("2x2 사건 수 불일치")

    shared_signed = compile_weights(shared_joint, shared_row, shared_col, n_events)
    random_signed = compile_weights(random_joint, random_row, random_col, n_events)
    shared_positive_ratio = np.maximum(shared_signed, 0).astype(np.int8)
    random_positive_ratio = np.maximum(random_signed, 0).astype(np.int8)
    zero_joint_mask = (
        (shared_joint == 0)
        & (shared_row[:, None] > 0)
        & (shared_col[None, :] > 0)
    )
    shared_zero_joint_only = np.where(
        zero_joint_mask, -SIGNED_CAP, 0
    ).astype(np.int8)
    expected_zero_joint_only = np.where(
        (shared_signed == -SIGNED_CAP) & (shared_joint == 0),
        -SIGNED_CAP,
        0,
    ).astype(np.int8)

    matrices: dict[str, tuple[dict[int, tuple[int, ...]], np.ndarray]] = {
        "shared_raw": (shared, shared_joint),
        "shared_positive_ratio": (shared, shared_positive_ratio),
        "shared_signed": (shared, shared_signed),
        "shared_zero_joint_only": (shared, shared_zero_joint_only),
        "random_raw": (random_codes, random_joint),
        "random_positive_ratio": (random_codes, random_positive_ratio),
        "random_signed": (random_codes, random_signed),
    }
    deranged_health: list[dict[str, int]] = []
    deranged_support_audits: list[dict[str, int]] = []
    original_target_multiset = Counter(target for _, target in events)
    deranged_fixed_points: list[int] = []
    deranged_multiset_mismatches: list[int] = []
    for shift in DERANGED_ROLE_SHIFTS:
        shifted_events = remap_events(events, shift)
        shifted_multiset = Counter(target for _, target in shifted_events)
        deranged_fixed_points.append(
            sum(left[1] == right[1] for left, right in zip(events, shifted_events))
        )
        deranged_multiset_mismatches.append(
            int(shifted_multiset != original_target_multiset)
        )
        deranged_support_audits.append(
            audit_query_support(queries, event_support(shifted_events))
        )
        joint, row, column, count, health = build_counts(
            shifted_events, shared, outputs
        )
        matrices[f"deranged_raw_{shift}"] = (shared, joint)
        matrices[f"deranged_signed_{shift}"] = (
            shared,
            compile_weights(joint, row, column, count),
        )
        deranged_health.append(health)

    accuracy: dict[str, float] = {}
    answered: dict[str, float] = {}
    correctness: dict[str, list[int]] = {}
    evaluation_density: dict[str, dict[str, float]] = {}
    for name, (carriers, matrix) in matrices.items():
        acc, answer_rate, rows, density = evaluate_arm(
            queries, carriers, outputs, matrix
        )
        accuracy[name] = acc
        answered[name] = answer_rate
        correctness[name] = rows
        evaluation_density[name] = density

    target_counts = Counter(target for _, target in events)
    for name, (acc, answer_rate) in evaluate_baselines(queries, target_counts).items():
        accuracy[name] = acc
        answered[name] = answer_rate

    raw_controls = [accuracy[f"deranged_raw_{shift}"] for shift in DERANGED_ROLE_SHIFTS]
    signed_controls = [accuracy[f"deranged_signed_{shift}"] for shift in DERANGED_ROLE_SHIFTS]
    strongest_raw = max(raw_controls)
    strongest_signed = max(signed_controls)
    effects = {
        "representation_effect_raw": accuracy["shared_raw"] - accuracy["random_raw"],
        "representation_effect_signed": accuracy["shared_signed"] - accuracy["random_signed"],
        "signed_effect_shared": accuracy["shared_signed"] - accuracy["shared_raw"],
        "signed_effect_random": accuracy["random_signed"] - accuracy["random_raw"],
        "negative_evidence_effect_shared": accuracy["shared_signed"]
        - accuracy["shared_positive_ratio"],
        "signed_minus_zero_joint_only": accuracy["shared_signed"]
        - accuracy["shared_zero_joint_only"],
        "factorial_interaction": (
            accuracy["shared_signed"] - accuracy["shared_raw"]
        ) - (accuracy["random_signed"] - accuracy["random_raw"]),
        "shared_raw_minus_strongest_deranged": accuracy["shared_raw"] - strongest_raw,
        "shared_signed_minus_strongest_deranged": accuracy["shared_signed"] - strongest_signed,
    }
    learner_api_parameters = list(inspect.signature(build_counts).parameters)
    forbidden_api_names = {
        name
        for name in learner_api_parameters
        if "topic" in name or "role" in name or "label" in name
    }
    integrity = {
        **query_audit,
        "aligned_support": aligned_support_audit,
        "deranged_support": deranged_support_audits,
        "target_frequency_range": max(target_counts.values()) - min(target_counts.values()),
        "shared_carrier": carrier_audit(shared),
        "random_carrier": carrier_audit(random_codes),
        "output_carrier": carrier_audit(outputs),
        "deranged_fixed_points": deranged_fixed_points,
        "deranged_multiset_mismatches": deranged_multiset_mismatches,
        "learner_api_parameters": learner_api_parameters,
        "learner_forbidden_label_parameters": sorted(forbidden_api_names),
        "zero_joint_ablation_mismatches": int(
            np.count_nonzero(shared_zero_joint_only != expected_zero_joint_only)
        ),
        "float_learned_parameters": 0,
        "backward_calls": 0,
        "optimizer_steps": 0,
    }
    return {
        "seed": seed,
        "events": n_events,
        "queries": len(queries),
        "accuracy": accuracy,
        "answered_rate": answered,
        "effects": effects,
        "integrity": integrity,
        "health": {
            "shared": shared_health,
            "random": random_health,
            "deranged": deranged_health,
            "evaluation_state_density": evaluation_density,
            "shared_signed_weight_min": int(shared_signed.min()),
            "shared_signed_weight_max": int(shared_signed.max()),
            "shared_signed_negative_fraction": float(np.mean(shared_signed < 0)),
            "shared_signed_positive_fraction": float(np.mean(shared_signed > 0)),
        },
    }


def mean(rows: list[dict[str, Any]], path: tuple[str, ...]) -> float:
    values = []
    for row in rows:
        value: Any = row
        for key in path:
            value = value[key]
        values.append(float(value))
    return sum(values) / len(values)


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run(results_path: Path) -> dict[str, Any]:
    rows = [run_seed(seed) for seed in SEEDS]
    determinism_rerun = run_seed(SEEDS[0])
    determinism_first_sha = canonical_sha256(rows[0])
    determinism_rerun_sha = canonical_sha256(determinism_rerun)
    determinism_match = determinism_first_sha == determinism_rerun_sha
    arm_names = list(rows[0]["accuracy"])
    accuracy_mean = {
        name: mean(rows, ("accuracy", name)) for name in arm_names
    }
    effect_names = list(rows[0]["effects"])
    effect_mean = {
        name: mean(rows, ("effects", name)) for name in effect_names
    }

    representation_seed_wins = sum(
        row["effects"]["representation_effect_raw"] > 0
        and row["effects"]["shared_raw_minus_strongest_deranged"] > 0
        for row in rows
    )
    combination_seed_wins = sum(
        row["effects"]["negative_evidence_effect_shared"] > 0
        and row["effects"]["representation_effect_signed"] > 0
        and row["effects"]["shared_signed_minus_strongest_deranged"] > 0
        and row["effects"]["signed_minus_zero_joint_only"] > 0
        and row["effects"]["factorial_interaction"] > 0
        for row in rows
    )

    def support_clean(audit: dict[str, int]) -> bool:
        return all(value == 0 for value in audit.values())

    integrity_pass = all(
        row["integrity"]["candidate_context_overlap"] == 0
        and row["integrity"]["candidate_exposure_range"] == 0
        and row["integrity"]["topic_only_unique_accuracy"] == 0.0
        and support_clean(row["integrity"]["aligned_support"])
        and all(support_clean(audit) for audit in row["integrity"]["deranged_support"])
        and row["integrity"]["target_frequency_range"] == 0
        and row["integrity"]["shared_carrier"]["active_errors"] == 0
        and row["integrity"]["shared_carrier"]["lane_errors"] == 0
        and all(value == 0 for value in row["integrity"]["random_carrier"].values())
        and all(value == 0 for value in row["integrity"]["output_carrier"].values())
        and all(value == 0 for value in row["integrity"]["deranged_fixed_points"])
        and all(value == 0 for value in row["integrity"]["deranged_multiset_mismatches"])
        and not row["integrity"]["learner_forbidden_label_parameters"]
        and row["integrity"]["zero_joint_ablation_mismatches"] == 0
        and row["integrity"]["float_learned_parameters"] == 0
        and row["integrity"]["backward_calls"] == 0
        and row["integrity"]["optimizer_steps"] == 0
        for row in rows
    ) and determinism_match

    representation_gates = {
        "shared_raw_accuracy_ge_060": accuracy_mean["shared_raw"] >= MIN_SHARED_ACCURACY,
        "shared_raw_minus_random_raw_ge_010": effect_mean["representation_effect_raw"] >= MIN_REPRESENTATION_GAP,
        "shared_raw_minus_deranged_ge_010": effect_mean["shared_raw_minus_strongest_deranged"] >= MIN_CONTROL_GAP,
        "representation_seed_wins_6_of_6": representation_seed_wins == len(SEEDS),
    }
    combination_gates = {
        "shared_signed_accuracy_ge_060": accuracy_mean["shared_signed"] >= MIN_SHARED_ACCURACY,
        "shared_signed_minus_positive_ratio_ge_005": effect_mean["negative_evidence_effect_shared"] >= MIN_SIGNED_GAIN,
        "shared_signed_minus_zero_joint_only_ge_005": effect_mean["signed_minus_zero_joint_only"] >= MIN_SIGNED_GAIN,
        "shared_signed_minus_random_signed_ge_010": effect_mean["representation_effect_signed"] >= MIN_REPRESENTATION_GAP,
        "shared_signed_minus_deranged_ge_010": effect_mean["shared_signed_minus_strongest_deranged"] >= MIN_CONTROL_GAP,
        "factorial_interaction_ge_005": effect_mean["factorial_interaction"] >= MIN_INTERACTION_GAIN,
        "combination_seed_wins_6_of_6": combination_seed_wins == len(SEEDS),
    }
    representation_pass = integrity_pass and all(representation_gates.values())
    combination_pass = integrity_pass and all(combination_gates.values())
    if representation_pass and combination_pass:
        verdict = "GLIM3_208_SHARED_AND_SIGNED_SYNTHETIC_PASS__OPEN_NATURAL_FACTORIAL"
    elif representation_pass:
        verdict = "GLIM3_208_SHARED_REPRESENTATION_ONLY_PASS__DROP_SIGNED__OPEN_NATURAL_RAW"
    elif combination_pass:
        verdict = "GLIM3_208_COMBINATION_ONLY_PASS__KEEP_BOTH__OPEN_NATURAL_FACTORIAL"
    else:
        verdict = "GLIM3_208_FACTORIAL_SYNTHETIC_FAIL__STOP_FAMILY"

    result = {
        "code_version": CODE_VERSION,
        "question": "엄격 미본 연결의 병변은 공유 분포표현 부재인가 양음 기대차 부재인가",
        "config": {
            "seeds": list(SEEDS),
            "topics": TOPICS,
            "latent_roles": WORDS_PER_TOPIC,
            "vocabulary": VOCABULARY,
            "field_dim": FIELD_DIM,
            "lanes": LANES,
            "context_words": CONTEXT_WORDS,
            "train_events_per_target": TRAIN_EVENTS_PER_TARGET,
            "eval_queries_per_target": EVAL_QUERIES_PER_TARGET,
            "choices": CHOICES,
            "signed_cap": SIGNED_CAP,
        },
        "seed_results": rows,
        "accuracy_mean": accuracy_mean,
        "effect_mean": effect_mean,
        "representation_gates": representation_gates,
        "combination_gates": combination_gates,
        "integrity_pass": integrity_pass,
        "determinism": {
            "first_sha256": determinism_first_sha,
            "rerun_sha256": determinism_rerun_sha,
            "exact_match": determinism_match,
        },
        "representation_pass": representation_pass,
        "combination_pass": combination_pass,
        "verdict": verdict,
        "claim_boundary": "합성 잠복관계의 기전 분해일 뿐 자연 의미학습/BPC/생성 증거가 아님",
        "provenance": {
            "source_sha256": sha256_file(Path(__file__)),
            "card_sha256": sha256_file(CARD_PATH),
        },
    }
    atomic_json(result, results_path)
    return result


def print_summary(result: dict[str, Any]) -> None:
    print("[GLIM3-208]", json.dumps(result["config"], ensure_ascii=False))
    print("[ACCURACY]", json.dumps(result["accuracy_mean"], ensure_ascii=False))
    print("[EFFECT]", json.dumps(result["effect_mean"], ensure_ascii=False))
    print("[REP-GATES]", json.dumps(result["representation_gates"], ensure_ascii=False))
    print("[COMBINATION-GATES]", json.dumps(result["combination_gates"], ensure_ascii=False))
    print("[INTEGRITY]", result["integrity_pass"])
    print("[VERDICT]", result["verdict"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    result = run(args.results)
    print_summary(result)


if __name__ == "__main__":
    main()
