#!/usr/bin/env python3
"""GLIM3 116E: evaluate K=8 ordered binary relation modes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

import GLIM3_116D_PREDICATE_XOR_RELATION_OPERATOR_LOCAL as d116


CODE_VERSION = "GLIM3_116E_K8_ORDERED_RELATION_BINDING_V1"
RELATION_K = 8
COUNTER_LIMIT = 2047
EPISODE_WIDTH = 8
PACKED_BITS = 256
PHYSICAL_BITS = d116.PHYSICAL_BITS

DEFAULT_CARD = Path("GLIM3_116E_K8_순서관계글몸_실험카드.md")
DEFAULT_PREFLIGHT = Path(
    "glim3_116e_multimode_relation_score_blind_preflight_v2.json"
)
DEFAULT_EVENTS = Path(
    "glim3_116e_multimode_relation_training_events.npz"
)
DEFAULT_EPISODES = Path(
    "glim3_116d_binary_relation_operator_score_blind_preflight_v2.json"
)
DEFAULT_COMPILED = Path(
    "glim3_116a_score_blind_surprise_compile_manifest.json"
)
DEFAULT_PACKED = Path("glim3_116a_score_blind_surprise_fields.npz")
DEFAULT_BASELINE_C = Path(
    "glim3_116c_predicate_valency_binary_prototype_results.json"
)
DEFAULT_BASELINE_D = Path(
    "glim3_116d_predicate_xor_relation_operator_results.json"
)
DEFAULT_RESULTS = Path(
    "glim3_116e_k8_ordered_relation_binding_results.json"
)

EXPECTED_SHA256 = {
    "card": (
        "a6b82e72195515e1b67e78ff68a3c4bd987039c987a5a03b7a666b67a87af931"
    ),
    "preflight": (
        "d3da7397e00dd90357872a25e4aa86d7e370c94ba9503b60d809c586e5543432"
    ),
    "events": (
        "2e55703777fb04243dcda205e69e8cb782d38f204f127922504041cdfb05b094"
    ),
    "episodes": (
        "e89943839aa2229bffe8bb03e2c95f2c6751426bf1dcb9985d3a49d7c2181e09"
    ),
    "compiled": (
        "c19d4e0ffa23443675d5f2d962ccfead580ed3a4a83b86e61508091791219a32"
    ),
    "packed": (
        "7c94b60be062de009a3e34ff5504403616fb1e9fd540058e93b8c02001f53820"
    ),
    "baseline_c": (
        "e9a84ef1e095f3f0e032b6fe3a83bf335b70ca9c439c70b5b8f475b088bfe07e"
    ),
    "baseline_d": (
        "7e03c93ef928e02b0a8cd4f9da01604cd8fc476911c217ef54f8728de3537900"
    ),
    "dependency_116d": (
        "9f6949e3cb716a584a095d9f7b27164c23c9dd8289f70fe30f2078783ef4d380"
    ),
}


def sha256_file(path: Path) -> str:
    return d116.sha256_file(path)


def rotl1(value: int, width: int) -> int:
    mask = (1 << width) - 1
    return ((value << 1) & mask) | ((value >> (width - 1)) & 1)


def rotr1(value: int, width: int) -> int:
    mask = (1 << width) - 1
    return ((value >> 1) | ((value & 1) << (width - 1))) & mask


def relation_word(subject: int, object_: int, width: int) -> int:
    return rotl1(subject, width) ^ object_


def farthest_first(
    pool: list[int],
    width: int,
) -> list[int]:
    if len(pool) < RELATION_K:
        raise ValueError("seed pool is smaller than K")
    chosen = [0]
    remaining = set(range(1, len(pool)))
    while len(chosen) < RELATION_K:
        best_index = -1
        best_distance = -1
        for index in sorted(remaining):
            distance = min(
                (pool[index] ^ pool[prior]).bit_count()
                for prior in chosen
            )
            if distance > best_distance:
                best_distance = distance
                best_index = index
        if best_index < 0 or best_distance > width:
            raise AssertionError("farthest-first selection failed")
        chosen.append(best_index)
        remaining.remove(best_index)
    return chosen


def compile_mode_banks(
    field_ints: list[int],
    width: int,
    event_predicate: np.ndarray,
    event_subject: np.ndarray,
    event_object: np.ndarray,
    seed_subject: np.ndarray,
    seed_object: np.ndarray,
) -> tuple[list[list[int]], dict[str, Any]]:
    predicate_count = seed_subject.shape[0]
    event_indices: list[list[int]] = [
        [] for _ in range(predicate_count)
    ]
    for index, predicate_id in enumerate(event_predicate):
        event_indices[int(predicate_id)].append(index)

    banks: list[list[int]] = []
    minimum_cluster_count = 1 << 60
    maximum_cluster_count = 0
    empty_modes = 0
    saturation_lane_events = 0
    rotation_inverse_mismatches = 0
    maximum_absolute_counter = 0
    selected_seed_distance_min = width
    selected_seed_distance_max = 0

    byte_width = width // 8
    for predicate_id in range(predicate_count):
        pool: list[int] = []
        for subject_id, object_id in zip(
            seed_subject[predicate_id],
            seed_object[predicate_id],
        ):
            if int(subject_id) < 0 or int(object_id) < 0:
                continue
            pool.append(
                relation_word(
                    field_ints[int(subject_id)],
                    field_ints[int(object_id)],
                    width,
                )
            )
        chosen_indices = farthest_first(pool, width)
        seeds = [pool[index] for index in chosen_indices]
        for left in range(RELATION_K):
            for right in range(left):
                distance = (seeds[left] ^ seeds[right]).bit_count()
                selected_seed_distance_min = min(
                    selected_seed_distance_min, distance
                )
                selected_seed_distance_max = max(
                    selected_seed_distance_max, distance
                )

        accumulator = np.zeros(
            (RELATION_K, width), dtype=np.int16
        )
        cluster_counts = np.zeros(RELATION_K, dtype=np.int32)
        for event_index in event_indices[predicate_id]:
            subject = field_ints[int(event_subject[event_index])]
            object_ = field_ints[int(event_object[event_index])]
            relation = relation_word(subject, object_, width)
            rotation_inverse_mismatches += int(
                rotr1(relation ^ object_, width) != subject
            )
            rotation_inverse_mismatches += int(
                (rotl1(subject, width) ^ relation) != object_
            )
            scores = [
                width - (relation ^ seed).bit_count()
                for seed in seeds
            ]
            cluster = int(np.argmax(np.asarray(scores)))
            relation_bits = np.unpackbits(
                np.frombuffer(
                    relation.to_bytes(byte_width, "little"),
                    dtype=np.uint8,
                ),
                bitorder="little",
            ).astype(np.int16)
            update = relation_bits * 2 - 1
            candidate = (
                accumulator[cluster].astype(np.int32) + update
            )
            saturation_lane_events += int(
                np.count_nonzero(
                    (candidate < -COUNTER_LIMIT)
                    | (candidate > COUNTER_LIMIT)
                )
            )
            accumulator[cluster] = np.clip(
                candidate, -COUNTER_LIMIT, COUNTER_LIMIT
            ).astype(np.int16)
            cluster_counts[cluster] += 1

        predicate_bank: list[int] = []
        for cluster in range(RELATION_K):
            seed_bits = np.unpackbits(
                np.frombuffer(
                    seeds[cluster].to_bytes(byte_width, "little"),
                    dtype=np.uint8,
                ),
                bitorder="little",
            ).astype(np.bool_)
            signature = (accumulator[cluster] > 0) | (
                (accumulator[cluster] == 0) & seed_bits
            )
            prototype = int.from_bytes(
                np.packbits(
                    signature, bitorder="little"
                ).tobytes(),
                "little",
            )
            predicate_bank.append(prototype)
        banks.append(predicate_bank)
        empty_modes += int(np.count_nonzero(cluster_counts == 0))
        minimum_cluster_count = min(
            minimum_cluster_count, int(cluster_counts.min())
        )
        maximum_cluster_count = max(
            maximum_cluster_count, int(cluster_counts.max())
        )
        maximum_absolute_counter = max(
            maximum_absolute_counter,
            int(np.max(np.abs(accumulator), initial=0)),
        )

    return banks, {
        "predicates": predicate_count,
        "modes_per_predicate": RELATION_K,
        "empty_modes": empty_modes,
        "minimum_cluster_count": minimum_cluster_count,
        "maximum_cluster_count": maximum_cluster_count,
        "saturation_lane_events": saturation_lane_events,
        "maximum_absolute_counter": maximum_absolute_counter,
        "rotation_inverse_mismatches": rotation_inverse_mismatches,
        "selected_seed_distance_min": selected_seed_distance_min,
        "selected_seed_distance_max": selected_seed_distance_max,
    }


def evaluate_direction(
    episodes: list[dict[str, Any]],
    controls: list[list[list[int]]],
    predicate_to_id: dict[str, int],
    word_to_id: dict[str, int],
    field_ints: list[int],
    banks: list[list[int]],
    width: int,
    scalar_audit: bool,
) -> tuple[
    np.ndarray,
    dict[str, Any],
    list[tuple[str, str]],
    dict[str, Any],
]:
    query_count = len(episodes) * EPISODE_WIDTH
    correct = np.zeros(
        (1 + len(controls), query_count), dtype=np.uint8
    )
    pair_keys: list[tuple[str, str]] = []
    aligned_ties = 0
    scalar_mismatches = 0
    rotation_inverse_mismatches = 0
    aligned_margins: list[int] = []
    aligned_correct_margins: list[int] = []
    aligned_wrong_margins: list[int] = []
    control_margins: list[int] = []
    query_offset = 0

    for episode_index, episode in enumerate(episodes):
        rows = episode["rows"]
        predicate_banks = [
            banks[predicate_to_id[str(row["predicate"])]]
            for row in rows
        ]
        predictions = np.full(
            (EPISODE_WIDTH, EPISODE_WIDTH),
            -1,
            dtype=np.int16,
        )
        score_margins = np.zeros(
            (EPISODE_WIDTH, EPISODE_WIDTH),
            dtype=np.int16,
        )
        for query in range(EPISODE_WIDTH):
            direction = str(rows[query]["direction"])
            observed = field_ints[
                word_to_id[str(rows[query]["other_surface"])]
            ]
            candidate_relations: list[int] = []
            for candidate in range(EPISODE_WIDTH):
                target = field_ints[
                    word_to_id[
                        str(rows[candidate]["target_surface"])
                    ]
                ]
                if direction == "S2O":
                    subject, object_ = observed, target
                elif direction == "O2S":
                    subject, object_ = target, observed
                else:
                    raise ValueError(direction)
                relation = relation_word(subject, object_, width)
                candidate_relations.append(relation)
                rotation_inverse_mismatches += int(
                    rotr1(relation ^ object_, width) != subject
                )
                rotation_inverse_mismatches += int(
                    (rotl1(subject, width) ^ relation) != object_
                )

            for representation in range(EPISODE_WIDTH):
                scores = np.empty(EPISODE_WIDTH, dtype=np.int16)
                for candidate, relation in enumerate(
                    candidate_relations
                ):
                    mode_scores = [
                        width - (relation ^ mode).bit_count()
                        for mode in predicate_banks[representation]
                    ]
                    score = max(mode_scores)
                    scores[candidate] = score
                    if scalar_audit:
                        relation_bits = np.unpackbits(
                            np.frombuffer(
                                relation.to_bytes(
                                    width // 8, "little"
                                ),
                                dtype=np.uint8,
                            ),
                            bitorder="little",
                        )
                        scalar_scores = []
                        for mode in predicate_banks[representation]:
                            mode_bits = np.unpackbits(
                                np.frombuffer(
                                    mode.to_bytes(
                                        width // 8, "little"
                                    ),
                                    dtype=np.uint8,
                                ),
                                bitorder="little",
                            )
                            scalar_scores.append(
                                int(
                                    np.count_nonzero(
                                        relation_bits == mode_bits
                                    )
                                )
                            )
                        scalar_mismatches += int(
                            max(scalar_scores) != score
                        )
                ordered = np.sort(scores)
                score_margins[query, representation] = int(
                    ordered[-1] - ordered[-2]
                )
                winners = np.flatnonzero(scores == int(scores.max()))
                if len(winners) == 1:
                    predictions[query, representation] = int(
                        winners[0]
                    )
                elif representation == query:
                    aligned_ties += 1

        for query in range(EPISODE_WIDTH):
            index = query_offset + query
            correct[0, index] = int(
                int(predictions[query, query]) == query
            )
            aligned_margin = int(score_margins[query, query])
            aligned_margins.append(aligned_margin)
            if correct[0, index]:
                aligned_correct_margins.append(aligned_margin)
            else:
                aligned_wrong_margins.append(aligned_margin)
            for control_index, control in enumerate(
                controls, start=1
            ):
                representation = int(
                    control[episode_index][query]
                )
                correct[control_index, index] = int(
                    int(predictions[query, representation]) == query
                )
                control_margins.append(
                    int(score_margins[query, representation])
                )
            pair_keys.append(
                (
                    str(rows[query]["predicate"]),
                    str(rows[query]["target_surface"]),
                )
            )
        query_offset += EPISODE_WIDTH

    summary = d116.summarize(correct, aligned_ties)
    summary["score_margin"] = {
        "definition": "integer top1 score minus top2 score",
        "aligned_all": d116.margin_summary(aligned_margins),
        "aligned_correct": d116.margin_summary(
            aligned_correct_margins
        ),
        "aligned_wrong_or_abstain": d116.margin_summary(
            aligned_wrong_margins
        ),
        "deranged_controls": d116.margin_summary(control_margins),
        "threshold_selected_in_this_experiment": False,
    }
    return correct, summary, pair_keys, {
        "scalar_xnor_mismatches": scalar_mismatches,
        "rotation_inverse_mismatches": rotation_inverse_mismatches,
    }


def physical_field_ints(vocabulary: list[str]) -> list[int]:
    cache: dict[str, np.ndarray] = {}
    result: list[int] = []
    for surface in vocabulary:
        packed = d116.physical_vector(surface, cache)
        result.append(int.from_bytes(packed.tobytes(), "little"))
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    paths = {
        "card": Path(args.card).resolve(),
        "preflight": Path(args.preflight).resolve(),
        "events": Path(args.events).resolve(),
        "episodes": Path(args.episodes).resolve(),
        "compiled": Path(args.compiled).resolve(),
        "packed": Path(args.packed).resolve(),
        "baseline_c": Path(args.baseline_c).resolve(),
        "baseline_d": Path(args.baseline_d).resolve(),
        "dependency_116d": Path(d116.__file__).resolve(),
    }
    hashes: dict[str, str] = {}
    for name, expected in EXPECTED_SHA256.items():
        path = paths[name]
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise AssertionError(
                f"{name} SHA-256 drifted: {actual} != {expected}"
            )
        hashes[name] = actual

    preflight = json.loads(
        paths["preflight"].read_text(encoding="utf-8")
    )
    episodes_source = json.loads(
        paths["episodes"].read_text(encoding="utf-8")
    )
    compiled = json.loads(
        paths["compiled"].read_text(encoding="utf-8")
    )
    baseline_c = json.loads(
        paths["baseline_c"].read_text(encoding="utf-8")
    )
    baseline_d = json.loads(
        paths["baseline_d"].read_text(encoding="utf-8")
    )
    if not preflight["gates"]["passed"]:
        raise AssertionError("116E score-blind preflight failed")
    if preflight["score_blind"]["packed_field_values_loaded"] != 0:
        raise AssertionError("116E preflight was not score blind")
    if not episodes_source["gates"]["passed"]:
        raise AssertionError("116D episode preflight failed")
    if compiled["verdict"] != "SCORE_BLIND_COMPILE_PASS":
        raise AssertionError("packed field source is not sealed")
    if baseline_c["verdict"] != "PREDICATE_VALENCY_BINARY_BINDING_FAIL":
        raise AssertionError("116C baseline drifted")
    if baseline_d["verdict"] != "PREDICATE_XOR_RELATION_OPERATOR_FAIL":
        raise AssertionError("116D baseline drifted")

    vocabulary = list(compiled["vocabulary"]["words"])
    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    predicates = list(preflight["predicates"])
    predicate_to_id = {
        predicate: index for index, predicate in enumerate(predicates)
    }
    episodes = episodes_source["episodes"]
    controls = episodes_source["controls"]
    with np.load(paths["events"], allow_pickle=False) as artifact:
        event_predicate = artifact["event_predicate"]
        event_subject = artifact["event_subject"]
        event_object = artifact["event_object"]
        seed_subject = artifact["seed_subject"]
        seed_object = artifact["seed_object"]
    if not (
        len(event_predicate)
        == len(event_subject)
        == len(event_object)
        == preflight["scan"]["event_count"]
    ):
        raise AssertionError("event array shape drifted")
    if list(seed_subject.shape) != [528, 32]:
        raise AssertionError("seed shape drifted")
    if not np.array_equal(seed_subject >= 0, seed_object >= 0):
        raise AssertionError("seed padding mismatch")

    with np.load(paths["packed"], allow_pickle=False) as artifact:
        packed_fields = artifact["packed_fields"]
    if list(packed_fields.shape) != [5, 20_000, 32]:
        raise AssertionError("packed field shape drifted")

    seed_rows: list[dict[str, Any]] = []
    total_scalar_mismatches = 0
    total_rotation_mismatches = 0
    total_empty_modes = 0
    total_saturation = 0
    primary_matrix: np.ndarray | None = None
    for seed in range(5):
        field_ints = [
            int.from_bytes(row.tobytes(), "little")
            for row in packed_fields[seed]
        ]
        banks, compile_audit = compile_mode_banks(
            field_ints,
            PACKED_BITS,
            event_predicate,
            event_subject,
            event_object,
            seed_subject,
            seed_object,
        )
        (
            s2o_matrix,
            s2o_result,
            s2o_pairs,
            s2o_audit,
        ) = evaluate_direction(
            episodes["S2O"],
            controls["S2O"],
            predicate_to_id,
            word_to_id,
            field_ints,
            banks,
            PACKED_BITS,
            scalar_audit=(seed == 0),
        )
        (
            o2s_matrix,
            o2s_result,
            o2s_pairs,
            o2s_audit,
        ) = evaluate_direction(
            episodes["O2S"],
            controls["O2S"],
            predicate_to_id,
            word_to_id,
            field_ints,
            banks,
            PACKED_BITS,
            scalar_audit=(seed == 0),
        )
        combined_matrix, combined = (
            d116.c116.summarize_combined(
                s2o_matrix,
                o2s_matrix,
                s2o_pairs + o2s_pairs,
            )
        )
        total_scalar_mismatches += int(
            s2o_audit["scalar_xnor_mismatches"]
            + o2s_audit["scalar_xnor_mismatches"]
        )
        total_rotation_mismatches += int(
            compile_audit["rotation_inverse_mismatches"]
            + s2o_audit["rotation_inverse_mismatches"]
            + o2s_audit["rotation_inverse_mismatches"]
        )
        total_empty_modes += int(compile_audit["empty_modes"])
        total_saturation += int(
            compile_audit["saturation_lane_events"]
        )
        seed_rows.append(
            {
                "seed": seed,
                "k8_relation_modes": {
                    "S2O": s2o_result,
                    "O2S": o2s_result,
                    "combined": combined,
                },
                "compile_audit": compile_audit,
                "read_audit": {
                    "S2O": s2o_audit,
                    "O2S": o2s_audit,
                },
            }
        )
        if seed == 0:
            primary_matrix = combined_matrix

    physical_ints = physical_field_ints(vocabulary)
    physical_banks, physical_compile_audit = compile_mode_banks(
        physical_ints,
        PHYSICAL_BITS,
        event_predicate,
        event_subject,
        event_object,
        seed_subject,
        seed_object,
    )
    (
        physical_s2o_matrix,
        physical_s2o,
        physical_s2o_pairs,
        physical_s2o_audit,
    ) = evaluate_direction(
        episodes["S2O"],
        controls["S2O"],
        predicate_to_id,
        word_to_id,
        physical_ints,
        physical_banks,
        PHYSICAL_BITS,
        scalar_audit=True,
    )
    (
        physical_o2s_matrix,
        physical_o2s,
        physical_o2s_pairs,
        physical_o2s_audit,
    ) = evaluate_direction(
        episodes["O2S"],
        controls["O2S"],
        predicate_to_id,
        word_to_id,
        physical_ints,
        physical_banks,
        PHYSICAL_BITS,
        scalar_audit=True,
    )
    _, physical_combined = d116.c116.summarize_combined(
        physical_s2o_matrix,
        physical_o2s_matrix,
        physical_s2o_pairs + physical_o2s_pairs,
    )
    physical_scalar_mismatches = int(
        physical_s2o_audit["scalar_xnor_mismatches"]
        + physical_o2s_audit["scalar_xnor_mismatches"]
    )
    physical_rotation_mismatches = int(
        physical_compile_audit["rotation_inverse_mismatches"]
        + physical_s2o_audit["rotation_inverse_mismatches"]
        + physical_o2s_audit["rotation_inverse_mismatches"]
    )

    assert primary_matrix is not None
    primary = seed_rows[0]["k8_relation_modes"]
    combined = primary["combined"]
    unique_rate = (
        float(primary["S2O"]["unique_top1_rate"])
        * int(primary["S2O"]["queries"])
        + float(primary["O2S"]["unique_top1_rate"])
        * int(primary["O2S"]["queries"])
    ) / int(combined["queries"])
    alternate_gaps = [
        float(
            row["k8_relation_modes"]["combined"][
                "aligned_minus_control_p95"
            ]
        )
        for row in seed_rows[1:]
    ]
    alternate_positive = sum(gap > 0 for gap in alternate_gaps)
    alternate_median = float(np.median(alternate_gaps))

    baseline_c_combined = baseline_c["binding"]["primary"][
        "role_prototype"
    ]["combined"]
    baseline_d_combined = baseline_d["binding"]["primary"][
        "relation_operator"
    ]["combined"]

    def gains(reference: dict[str, Any]) -> tuple[float, float]:
        return (
            float(combined["aligned_accuracy"])
            - float(reference["aligned_accuracy"]),
            float(combined["aligned_minus_control_p95"])
            - float(reference["aligned_minus_control_p95"]),
        )

    gain_c_accuracy, gain_c_gap = gains(baseline_c_combined)
    gain_d_accuracy, gain_d_gap = gains(baseline_d_combined)
    gain_physical_accuracy, gain_physical_gap = gains(
        physical_combined
    )
    addresses = d116.c116.address_audit(episodes)
    replay_correct = int(primary_matrix[0].sum())
    replay_accuracy = replay_correct / int(combined["queries"])
    primary_compile = seed_rows[0]["compile_audit"]

    gates = {
        "s2o_accuracy_ge_0160": (
            float(primary["S2O"]["aligned_accuracy"]) >= 0.160
        ),
        "o2s_accuracy_ge_0160": (
            float(primary["O2S"]["aligned_accuracy"]) >= 0.160
        ),
        "combined_accuracy_ge_0180": (
            float(combined["aligned_accuracy"]) >= 0.180
        ),
        "s2o_gap_ge_0030": (
            float(primary["S2O"]["aligned_minus_control_p95"])
            >= 0.030
        ),
        "o2s_gap_ge_0030": (
            float(primary["O2S"]["aligned_minus_control_p95"])
            >= 0.030
        ),
        "combined_gap_ge_0050": (
            float(combined["aligned_minus_control_p95"]) >= 0.050
        ),
        "component_bootstrap_ci95_low_gt_zero": (
            float(
                combined["dependency_component_bootstrap"][
                    "ci95_low"
                ]
            )
            > 0
        ),
        "unique_top1_rate_ge_080": unique_rate >= 0.80,
        "accuracy_gain_vs_116c_ge_0030": (
            gain_c_accuracy >= 0.030
        ),
        "gap_gain_vs_116c_ge_0030": gain_c_gap >= 0.030,
        "accuracy_gain_vs_116d_ge_0030": (
            gain_d_accuracy >= 0.030
        ),
        "gap_gain_vs_116d_ge_0030": gain_d_gap >= 0.030,
        "accuracy_gain_vs_physical_ge_0030": (
            gain_physical_accuracy >= 0.030
        ),
        "gap_gain_vs_physical_ge_0030": (
            gain_physical_gap >= 0.030
        ),
        "alternate_positive_ge_3_of_4": (
            alternate_positive >= 3
        ),
        "alternate_median_gap_ge_0030": (
            alternate_median >= 0.030
        ),
        "primary_all_modes_nonempty": (
            primary_compile["empty_modes"] == 0
        ),
        "counter_saturation_zero_all_seeds": total_saturation == 0,
        "packed_scalar_xnor_mismatch_zero": (
            total_scalar_mismatches == 0
        ),
        "physical_scalar_xnor_mismatch_zero": (
            physical_scalar_mismatches == 0
        ),
        "rotation_inverse_mismatch_zero": (
            total_rotation_mismatches == 0
            and physical_rotation_mismatches == 0
        ),
        "query_pair_and_target_role_leaks_zero": (
            preflight["scan"]["exact_query_pair_leaks"] == 0
            and preflight["scan"]["exact_target_role_leaks"] == 0
        ),
        "control_fixed_points_zero": (
            episodes_source["audit"]["control_fixed_points"] == 0
        ),
        "entity_address_collision_zero": (
            addresses["address_collisions"] == 0
        ),
        "inverse_replay_mismatch_zero": (
            addresses["inverse_replay_mismatches"] == 0
        ),
        "selection_equals_replay": (
            replay_correct == int(combined["aligned_correct"])
        ),
        "v2_float_bp_optimizer_persistent_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "K8_ORDERED_RELATION_BINDING_PASS"
        if gates["passed"]
        else "K8_ORDERED_RELATION_BINDING_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Natural exact-unseen predicate S-O binding with K=8 "
            "ordered binary relation modes and exact entity replay. "
            "A pass is not frozen-101 BPC or generation improvement."
        ),
        "source": {
            **hashes,
            "code": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
        },
        "configuration": {
            "relation_word": "ROTL1(subject) XOR object",
            "relation_k": RELATION_K,
            "seed_pool": 32,
            "seed_selection": (
                "bottom-hash pool then deterministic farthest-first"
            ),
            "assignment": (
                "nearest frozen seed by XNOR, lower-index tie"
            ),
            "counter": "signed 12-bit saturating [-2047,+2047]",
            "prototype": "counter sign, seed bit on zero tie",
            "candidate_score": "maximum XNOR across K modes",
            "candidate_width": EPISODE_WIDTH,
            "controls": 32,
            "primary_seed": 0,
            "alternate_seeds": [1, 2, 3, 4],
            "read_tie_policy": "abstain",
        },
        "preflight": {
            "predicates": len(predicates),
            "training_events": int(len(event_predicate)),
            "s2o_episodes": episodes_source["audit"][
                "s2o_episodes"
            ],
            "o2s_episodes": episodes_source["audit"][
                "o2s_episodes"
            ],
            "queries": episodes_source["audit"]["queries"],
            "event_artifact_sha256": hashes["events"],
            "episode_manifest_sha256": episodes_source["audit"][
                "episode_manifest_sha256"
            ],
            "control_mappings_sha256": episodes_source["audit"][
                "control_mappings_sha256"
            ],
        },
        "binding": {
            "primary": seed_rows[0],
            "alternate_seeds": seed_rows[1:],
            "combined_unique_top1_rate": unique_rate,
            "alternate_positive_combined_gaps": alternate_positive,
            "alternate_combined_gap_median": alternate_median,
            "gains_vs_116c_role_prototype": {
                "accuracy": gain_c_accuracy,
                "gap": gain_c_gap,
            },
            "gains_vs_116d_single_xor": {
                "accuracy": gain_d_accuracy,
                "gap": gain_d_gap,
            },
            "physical_464_k8_relation_modes": {
                "S2O": physical_s2o,
                "O2S": physical_o2s,
                "combined": physical_combined,
                "compile_audit": physical_compile_audit,
                "read_audit": {
                    "S2O": physical_s2o_audit,
                    "O2S": physical_o2s_audit,
                },
            },
            "gains_vs_physical": {
                "accuracy": gain_physical_accuracy,
                "gap": gain_physical_gap,
            },
        },
        "replay": {
            "queries": int(combined["queries"]),
            "selection_accuracy": float(
                combined["aligned_accuracy"]
            ),
            "exact_entity_replay_accuracy": replay_accuracy,
            **addresses,
        },
        "integrity": {
            "packed_scalar_xnor_mismatches": (
                total_scalar_mismatches
            ),
            "physical_scalar_xnor_mismatches": (
                physical_scalar_mismatches
            ),
            "packed_rotation_inverse_mismatches": (
                total_rotation_mismatches
            ),
            "physical_rotation_inverse_mismatches": (
                physical_rotation_mismatches
            ),
            "empty_modes_all_packed_seeds": total_empty_modes,
            "counter_saturation_lane_events_all_packed_seeds": (
                total_saturation
            ),
            "exact_query_pair_leaks": preflight["scan"][
                "exact_query_pair_leaks"
            ],
            "exact_target_role_leaks": preflight["scan"][
                "exact_target_role_leaks"
            ],
            "control_fixed_points": episodes_source["audit"][
                "control_fixed_points"
            ],
        },
        "efficiency": {
            "training_state": (
                "O(P*K*256 signed counters), counters discarded"
            ),
            "compiled_state": "O(P*K*256 bits)",
            "compiled_state_bytes": len(predicates)
            * RELATION_K
            * (PACKED_BITS // 8),
            "candidate_relation_xor_bits_per_query": (
                EPISODE_WIDTH * PACKED_BITS
            ),
            "logical_xnor_bits_per_query": (
                EPISODE_WIDTH * RELATION_K * PACKED_BITS
            ),
            "logical_64bit_popcounts_per_query": (
                EPISODE_WIDTH * RELATION_K * 4
            ),
            "candidate_read_bound": EPISODE_WIDTH,
            "mode_read_bound": RELATION_K,
            "vocabulary_pair_table_entries": 0,
            "learned_float_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "persistent_hidden_or_logit_addition": False,
            "offline_float_evaluator": (
                "dependency-component bootstrap only"
            ),
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    Path(args.results).resolve().write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[116E-VERDICT] {verdict} "
        f"S2O={primary['S2O']['aligned_accuracy']:.3%}/"
        f"gap={primary['S2O']['aligned_minus_control_p95']:+.3%}p "
        f"O2S={primary['O2S']['aligned_accuracy']:.3%}/"
        f"gap={primary['O2S']['aligned_minus_control_p95']:+.3%}p "
        f"combined={combined['aligned_accuracy']:.3%}/"
        f"gap={combined['aligned_minus_control_p95']:+.3%}p "
        f"boot_low={combined['dependency_component_bootstrap']['ci95_low']:+.3%}p "
        f"vs116C={gain_c_accuracy:+.3%}p/{gain_c_gap:+.3%}p "
        f"vsPhysical={gain_physical_accuracy:+.3%}p/"
        f"{gain_physical_gap:+.3%}p "
        f"alt={alternate_positive}/4 "
        f"alt_median={alternate_median:+.3%}p"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--preflight", default=str(DEFAULT_PREFLIGHT))
    parser.add_argument("--events", default=str(DEFAULT_EVENTS))
    parser.add_argument("--episodes", default=str(DEFAULT_EPISODES))
    parser.add_argument("--compiled", default=str(DEFAULT_COMPILED))
    parser.add_argument("--packed", default=str(DEFAULT_PACKED))
    parser.add_argument("--baseline-c", default=str(DEFAULT_BASELINE_C))
    parser.add_argument("--baseline-d", default=str(DEFAULT_BASELINE_D))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
