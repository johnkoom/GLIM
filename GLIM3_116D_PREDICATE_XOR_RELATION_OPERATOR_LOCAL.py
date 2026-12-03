#!/usr/bin/env python3
"""GLIM3 116D: test a bounded self-inverse predicate XOR relation operator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np

import GLIM3_116C_PREDICATE_VALENCY_BINARY_PROTOTYPE_LOCAL as c116


CODE_VERSION = "GLIM3_116D_PREDICATE_XOR_RELATION_OPERATOR_V1"
DEFAULT_CARD = Path(
    "GLIM3_116D_술어_XOR_이진관계연산자_실험카드.md"
)
DEFAULT_PREFLIGHT = Path(
    "glim3_116d_binary_relation_operator_score_blind_preflight_v2.json"
)
DEFAULT_COMPILED = Path(
    "glim3_116a_score_blind_surprise_compile_manifest.json"
)
DEFAULT_PACKED = Path("glim3_116a_score_blind_surprise_fields.npz")
DEFAULT_BASELINE = Path(
    "glim3_116c_predicate_valency_binary_prototype_results.json"
)
DEFAULT_RESULTS = Path(
    "glim3_116d_predicate_xor_relation_operator_results.json"
)

EXPECTED_SHA256 = {
    "card": (
        "45697a831aaf6d502a4e73a06a62c8e03a0d71795ab7df6a57d28839c3d4ed56"
    ),
    "preflight": (
        "e89943839aa2229bffe8bb03e2c95f2c6751426bf1dcb9985d3a49d7c2181e09"
    ),
    "compiled": (
        "c19d4e0ffa23443675d5f2d962ccfead580ed3a4a83b86e61508091791219a32"
    ),
    "packed": (
        "7c94b60be062de009a3e34ff5504403616fb1e9fd540058e93b8c02001f53820"
    ),
    "baseline": (
        "e9a84ef1e095f3f0e032b6fe3a83bf335b70ca9c439c70b5b8f475b088bfe07e"
    ),
}
EPISODE_WIDTH = 8
PACKED_BITS = 256
PHYSICAL_SYLLABLES = 8
PHYSICAL_BITS = PHYSICAL_SYLLABLES * c116.a104.glim.TOTAL_BITS


def sha256_file(path: Path) -> str:
    return c116.sha256_file(path)


def summarize(
    matrix: np.ndarray,
    aligned_ties: int,
) -> dict[str, Any]:
    accuracies = matrix.mean(axis=1)
    controls = [float(value) for value in accuracies[1:]]
    p95 = c116.e114.percentile_higher(controls, 0.95)
    return {
        "queries": int(matrix.shape[1]),
        "aligned_correct": int(matrix[0].sum()),
        "aligned_accuracy": float(accuracies[0]),
        "control_accuracies": controls,
        "control_p95_accuracy": p95,
        "control_max_accuracy": max(controls),
        "aligned_minus_control_p95": float(accuracies[0]) - p95,
        "unique_top1_rate": (
            (matrix.shape[1] - aligned_ties)
            / max(matrix.shape[1], 1)
        ),
        "ties_or_abstentions": int(aligned_ties),
    }


def margin_summary(values: list[int]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.int16)
    if len(array) == 0:
        return {
            "count": 0,
            "histogram": {},
            "p50": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    unique, counts = np.unique(array, return_counts=True)
    return {
        "count": int(len(array)),
        "histogram": {
            str(int(value)): int(count)
            for value, count in zip(unique, counts)
        },
        "p50": float(np.quantile(array, 0.50)),
        "p75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
        "max": int(array.max()),
    }


def role_row(
    row: dict[str, Any],
    slot_key: str,
) -> dict[str, Any]:
    return {
        "predicate": str(row["predicate"]),
        "ledger_slots": row[slot_key],
    }


def compile_packed_operator(
    row: dict[str, Any],
    packed_seed: np.ndarray,
    word_to_id: dict[str, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    actor, actor_audit = c116.compile_role_prototype(
        role_row(row, "actor_ledger_slots"),
        packed_seed,
        word_to_id,
    )
    patient, patient_audit = c116.compile_role_prototype(
        role_row(row, "patient_ledger_slots"),
        packed_seed,
        word_to_id,
    )
    return np.bitwise_xor(actor, patient), {
        "slots": int(actor_audit["slots"])
        + int(patient_audit["slots"]),
        "zero_lanes": int(actor_audit["zero_lanes"])
        + int(patient_audit["zero_lanes"]),
        "maximum_absolute_accumulator": max(
            int(actor_audit["maximum_absolute_accumulator"]),
            int(patient_audit["maximum_absolute_accumulator"]),
        ),
        "int16_safe": bool(
            actor_audit["int16_safe"] and patient_audit["int16_safe"]
        ),
    }


def physical_vector(
    surface: str,
    cache: dict[str, np.ndarray],
) -> np.ndarray:
    cached = cache.get(surface)
    if cached is not None:
        return cached
    if not (1 <= len(surface) <= PHYSICAL_SYLLABLES):
        raise ValueError(f"physical surface length out of range: {surface}")
    bits: list[int] = []
    for character in surface:
        frame = c116.a104.glim.encode_syllable(character)
        bits.extend(1 if bit == "1" else 0 for bit in frame)
    bits.extend([0] * (PHYSICAL_BITS - len(bits)))
    packed = np.packbits(
        np.asarray(bits, dtype=np.uint8), bitorder="little"
    )
    if len(packed) != PHYSICAL_BITS // 8:
        raise AssertionError("physical packed width drifted")
    cache[surface] = packed
    return packed


def compile_physical_role(
    row: dict[str, Any],
    slot_key: str,
    cache: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, Any]]:
    accumulator = np.zeros(PHYSICAL_BITS, dtype=np.int16)
    weight_sum = 0
    slots = row[slot_key]
    for slot in slots:
        weight = min(int(slot["count"]).bit_length(), 7)
        bits = np.unpackbits(
            physical_vector(str(slot["surface"]), cache),
            bitorder="little",
        ).astype(np.int16)
        accumulator += (bits * 2 - 1) * weight
        weight_sum += weight
    predicate_bits = np.unpackbits(
        physical_vector(str(row["predicate"]), cache),
        bitorder="little",
    ).astype(np.bool_)
    signature = (accumulator > 0) | (
        (accumulator == 0) & predicate_bits
    )
    return np.packbits(signature, bitorder="little"), {
        "slots": len(slots),
        "weight_sum": weight_sum,
        "zero_lanes": int(np.count_nonzero(accumulator == 0)),
        "maximum_absolute_accumulator": int(
            np.max(np.abs(accumulator), initial=0)
        ),
        "int16_safe": bool(
            np.max(np.abs(accumulator), initial=0)
            <= len(slots) * 7
            <= np.iinfo(np.int16).max
        ),
    }


def compile_physical_operator(
    row: dict[str, Any],
    cache: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, Any]]:
    actor, actor_audit = compile_physical_role(
        row, "actor_ledger_slots", cache
    )
    patient, patient_audit = compile_physical_role(
        row, "patient_ledger_slots", cache
    )
    return np.bitwise_xor(actor, patient), {
        "slots": int(actor_audit["slots"])
        + int(patient_audit["slots"]),
        "zero_lanes": int(actor_audit["zero_lanes"])
        + int(patient_audit["zero_lanes"]),
        "maximum_absolute_accumulator": max(
            int(actor_audit["maximum_absolute_accumulator"]),
            int(patient_audit["maximum_absolute_accumulator"]),
        ),
        "int16_safe": bool(
            actor_audit["int16_safe"] and patient_audit["int16_safe"]
        ),
    }


def evaluate_direction(
    episodes: list[dict[str, Any]],
    controls: list[list[list[int]]],
    width_bits: int,
    compiler: Callable[
        [dict[str, Any]], tuple[np.ndarray, dict[str, Any]]
    ],
    vector: Callable[[str], np.ndarray],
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
    inverse_mismatches = 0
    aligned_margins: list[int] = []
    aligned_correct_margins: list[int] = []
    aligned_wrong_margins: list[int] = []
    control_margins: list[int] = []
    compile_rows = 0
    compile_slots = 0
    compile_zero_lanes = 0
    compile_maximum = 0
    int16_unsafe = 0
    query_offset = 0

    for episode_index, episode in enumerate(episodes):
        rows = episode["rows"]
        operators: list[np.ndarray] = []
        for row in rows:
            operator, audit = compiler(row)
            operators.append(operator)
            compile_rows += 1
            compile_slots += int(audit["slots"])
            compile_zero_lanes += int(audit["zero_lanes"])
            compile_maximum = max(
                compile_maximum,
                int(audit["maximum_absolute_accumulator"]),
            )
            int16_unsafe += int(not audit["int16_safe"])

        targets = [
            vector(str(row["target_surface"])) for row in rows
        ]
        target_ints = [
            int.from_bytes(target.tobytes(), "little")
            for target in targets
        ]
        operator_ints = [
            int.from_bytes(operator.tobytes(), "little")
            for operator in operators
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
            observed = vector(str(rows[query]["other_surface"]))
            observed_int = int.from_bytes(
                observed.tobytes(), "little"
            )
            for representation in range(EPISODE_WIDTH):
                predicted_int = (
                    observed_int ^ operator_ints[representation]
                )
                inverse_mismatches += int(
                    (predicted_int ^ operator_ints[representation])
                    != observed_int
                )
                scores = np.empty(EPISODE_WIDTH, dtype=np.int16)
                predicted_bytes = predicted_int.to_bytes(
                    width_bits // 8, "little"
                )
                predicted_bits = np.unpackbits(
                    np.frombuffer(predicted_bytes, dtype=np.uint8),
                    bitorder="little",
                )
                for candidate in range(EPISODE_WIDTH):
                    score = width_bits - (
                        predicted_int ^ target_ints[candidate]
                    ).bit_count()
                    scores[candidate] = score
                    target_bits = np.unpackbits(
                        targets[candidate], bitorder="little"
                    )
                    scalar_mismatches += int(
                        int(
                            np.count_nonzero(
                                predicted_bits == target_bits
                            )
                        )
                        != int(score)
                    )
                winners = np.flatnonzero(scores == int(scores.max()))
                ordered = np.sort(scores)
                score_margins[query, representation] = int(
                    ordered[-1] - ordered[-2]
                )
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

    result_summary = summarize(correct, aligned_ties)
    result_summary["score_margin"] = {
        "definition": "integer top1 score minus top2 score",
        "aligned_all": margin_summary(aligned_margins),
        "aligned_correct": margin_summary(
            aligned_correct_margins
        ),
        "aligned_wrong_or_abstain": margin_summary(
            aligned_wrong_margins
        ),
        "deranged_controls": margin_summary(control_margins),
        "threshold_selected_in_this_experiment": False,
    }
    return (
        correct,
        result_summary,
        pair_keys,
        {
            "compiled_rows": compile_rows,
            "compiled_role_slots": compile_slots,
            "zero_lanes": compile_zero_lanes,
            "maximum_absolute_accumulator": compile_maximum,
            "int16_unsafe_rows": int16_unsafe,
            "scalar_xnor_mismatches": scalar_mismatches,
            "xor_self_inverse_mismatches": inverse_mismatches,
        },
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    paths = {
        "card": Path(args.card).resolve(),
        "preflight": Path(args.preflight).resolve(),
        "compiled": Path(args.compiled).resolve(),
        "packed": Path(args.packed).resolve(),
        "baseline": Path(args.baseline).resolve(),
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
    compiled = json.loads(
        paths["compiled"].read_text(encoding="utf-8")
    )
    baseline = json.loads(
        paths["baseline"].read_text(encoding="utf-8")
    )
    if not preflight["gates"]["passed"]:
        raise AssertionError("116D score-blind preflight failed")
    if preflight["score_blind"]["packed_field_values_loaded"] != 0:
        raise AssertionError("116D preflight opened packed values")
    if (
        preflight["audit"]["episode_manifest_sha256"]
        != "cdf24e44c0737d9e2a55cc42cc61a93fa20a1e6e7b945661105f933d58e097e4"
    ):
        raise AssertionError("116D episode manifest drifted")
    if (
        preflight["audit"]["control_mappings_sha256"]
        != "1e477624786e3a168d790e35a7180fb688df43c306f7e6887e773a3bb54b7dff"
    ):
        raise AssertionError("116D controls drifted")
    if compiled["verdict"] != "SCORE_BLIND_COMPILE_PASS":
        raise AssertionError("packed field source is not sealed")
    if baseline["verdict"] != "PREDICATE_VALENCY_BINARY_BINDING_FAIL":
        raise AssertionError("116C baseline verdict drifted")

    vocabulary = list(compiled["vocabulary"]["words"])
    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    with np.load(paths["packed"], allow_pickle=False) as artifact:
        packed_fields = artifact["packed_fields"]
    if list(packed_fields.shape) != [5, 20_000, 32]:
        raise AssertionError("packed field shape drifted")

    episodes = preflight["episodes"]
    controls = preflight["controls"]
    seed_rows: list[dict[str, Any]] = []
    total_scalar_mismatches = 0
    total_int16_unsafe = 0
    total_inverse_mismatches = 0
    primary_matrix: np.ndarray | None = None
    pair_keys_primary: list[tuple[str, str]] | None = None

    for seed in range(5):
        packed_seed = packed_fields[seed]

        def packed_compile(
            row: dict[str, Any],
        ) -> tuple[np.ndarray, dict[str, Any]]:
            return compile_packed_operator(
                row, packed_seed, word_to_id
            )

        def packed_vector(surface: str) -> np.ndarray:
            return packed_seed[word_to_id[surface]]

        (
            s2o_matrix,
            s2o_result,
            s2o_pairs,
            s2o_audit,
        ) = evaluate_direction(
            episodes["S2O"],
            controls["S2O"],
            PACKED_BITS,
            packed_compile,
            packed_vector,
        )
        (
            o2s_matrix,
            o2s_result,
            o2s_pairs,
            o2s_audit,
        ) = evaluate_direction(
            episodes["O2S"],
            controls["O2S"],
            PACKED_BITS,
            packed_compile,
            packed_vector,
        )
        combined_matrix, combined = c116.summarize_combined(
            s2o_matrix,
            o2s_matrix,
            s2o_pairs + o2s_pairs,
        )
        total_scalar_mismatches += int(
            s2o_audit["scalar_xnor_mismatches"]
            + o2s_audit["scalar_xnor_mismatches"]
        )
        total_int16_unsafe += int(
            s2o_audit["int16_unsafe_rows"]
            + o2s_audit["int16_unsafe_rows"]
        )
        total_inverse_mismatches += int(
            s2o_audit["xor_self_inverse_mismatches"]
            + o2s_audit["xor_self_inverse_mismatches"]
        )
        seed_rows.append(
            {
                "seed": seed,
                "relation_operator": {
                    "S2O": s2o_result,
                    "O2S": o2s_result,
                    "combined": combined,
                },
                "compile_audit": {
                    "S2O": s2o_audit,
                    "O2S": o2s_audit,
                },
            }
        )
        if seed == 0:
            primary_matrix = combined_matrix
            pair_keys_primary = s2o_pairs + o2s_pairs

    physical_cache: dict[str, np.ndarray] = {}

    def physical_compile(
        row: dict[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        return compile_physical_operator(row, physical_cache)

    def physical_lookup(surface: str) -> np.ndarray:
        return physical_vector(surface, physical_cache)

    (
        physical_s2o_matrix,
        physical_s2o,
        physical_s2o_pairs,
        physical_s2o_audit,
    ) = evaluate_direction(
        episodes["S2O"],
        controls["S2O"],
        PHYSICAL_BITS,
        physical_compile,
        physical_lookup,
    )
    (
        physical_o2s_matrix,
        physical_o2s,
        physical_o2s_pairs,
        physical_o2s_audit,
    ) = evaluate_direction(
        episodes["O2S"],
        controls["O2S"],
        PHYSICAL_BITS,
        physical_compile,
        physical_lookup,
    )
    _, physical_combined = c116.summarize_combined(
        physical_s2o_matrix,
        physical_o2s_matrix,
        physical_s2o_pairs + physical_o2s_pairs,
    )
    physical_scalar_mismatches = int(
        physical_s2o_audit["scalar_xnor_mismatches"]
        + physical_o2s_audit["scalar_xnor_mismatches"]
    )
    physical_int16_unsafe = int(
        physical_s2o_audit["int16_unsafe_rows"]
        + physical_o2s_audit["int16_unsafe_rows"]
    )
    physical_inverse_mismatches = int(
        physical_s2o_audit["xor_self_inverse_mismatches"]
        + physical_o2s_audit["xor_self_inverse_mismatches"]
    )

    assert primary_matrix is not None
    assert pair_keys_primary is not None
    primary = seed_rows[0]["relation_operator"]
    combined = primary["combined"]
    unique_rate = (
        float(primary["S2O"]["unique_top1_rate"])
        * int(primary["S2O"]["queries"])
        + float(primary["O2S"]["unique_top1_rate"])
        * int(primary["O2S"]["queries"])
    ) / int(combined["queries"])
    alternate_gaps = [
        float(
            row["relation_operator"]["combined"][
                "aligned_minus_control_p95"
            ]
        )
        for row in seed_rows[1:]
    ]
    alternate_positive = sum(gap > 0 for gap in alternate_gaps)
    alternate_median = float(np.median(alternate_gaps))

    baseline_combined = baseline["binding"]["primary"][
        "role_prototype"
    ]["combined"]
    accuracy_gain_vs_116c = (
        float(combined["aligned_accuracy"])
        - float(baseline_combined["aligned_accuracy"])
    )
    gap_gain_vs_116c = (
        float(combined["aligned_minus_control_p95"])
        - float(baseline_combined["aligned_minus_control_p95"])
    )
    accuracy_gain_vs_physical = (
        float(combined["aligned_accuracy"])
        - float(physical_combined["aligned_accuracy"])
    )
    gap_gain_vs_physical = (
        float(combined["aligned_minus_control_p95"])
        - float(
            physical_combined["aligned_minus_control_p95"]
        )
    )
    addresses = c116.address_audit(episodes)
    replay_correct = int(primary_matrix[0].sum())
    replay_accuracy = replay_correct / int(combined["queries"])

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
            accuracy_gain_vs_116c >= 0.030
        ),
        "gap_gain_vs_116c_ge_0030": (
            gap_gain_vs_116c >= 0.030
        ),
        "accuracy_gain_vs_physical_ge_0030": (
            accuracy_gain_vs_physical >= 0.030
        ),
        "gap_gain_vs_physical_ge_0030": (
            gap_gain_vs_physical >= 0.030
        ),
        "alternate_positive_ge_3_of_4": (
            alternate_positive >= 3
        ),
        "alternate_median_gap_ge_0030": (
            alternate_median >= 0.030
        ),
        "preflight_and_hash_gates_passed": True,
        "bounded_state_exact_surface_leak_zero": (
            preflight["audit"]["exact_surface_leaks"] == 0
        ),
        "control_fixed_points_zero": (
            preflight["audit"]["control_fixed_points"] == 0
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
        "packed_scalar_xnor_mismatch_zero": (
            total_scalar_mismatches == 0
        ),
        "physical_scalar_xnor_mismatch_zero": (
            physical_scalar_mismatches == 0
        ),
        "int16_unsafe_rows_zero": (
            total_int16_unsafe == 0
            and physical_int16_unsafe == 0
        ),
        "xor_self_inverse_mismatch_zero": (
            total_inverse_mismatches == 0
            and physical_inverse_mismatches == 0
        ),
        "v2_float_bp_optimizer_persistent_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "PREDICATE_XOR_RELATION_OPERATOR_PASS"
        if gates["passed"]
        else "PREDICATE_XOR_RELATION_OPERATOR_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Natural heldout binary predicate relation operator binding "
            "with exact candidate replay. A pass is not frozen-101 BPC "
            "or ordinary-generation improvement."
        ),
        "source": {
            **hashes,
            "code": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
        },
        "configuration": {
            "ledger_k_per_role": 16,
            "slot_weight": (
                "min(bit_length(Misra-Gries count),7)"
            ),
            "role_compiler": (
                "weighted bipolar majority, predicate tie"
            ),
            "operator": (
                "actor_prototype XOR patient_prototype"
            ),
            "read": (
                "observed_participant XOR relation_operator, "
                "candidate XNOR+popcount"
            ),
            "candidate_width": EPISODE_WIDTH,
            "controls": 32,
            "primary_seed": 0,
            "alternate_seeds": [1, 2, 3, 4],
            "tie_policy": "abstain",
            "physical_baseline_bits": PHYSICAL_BITS,
        },
        "preflight": {
            "s2o_episodes": preflight["audit"]["s2o_episodes"],
            "o2s_episodes": preflight["audit"]["o2s_episodes"],
            "queries": preflight["audit"]["queries"],
            "selected_predicates": preflight["audit"][
                "selected_predicates"
            ],
            "episode_manifest_sha256": preflight["audit"][
                "episode_manifest_sha256"
            ],
            "control_mappings_sha256": preflight["audit"][
                "control_mappings_sha256"
            ],
        },
        "binding": {
            "primary": seed_rows[0],
            "alternate_seeds": seed_rows[1:],
            "combined_unique_top1_rate": unique_rate,
            "alternate_positive_combined_gaps": alternate_positive,
            "alternate_combined_gap_median": alternate_median,
            "accuracy_gain_vs_116c_role_prototype": (
                accuracy_gain_vs_116c
            ),
            "gap_gain_vs_116c_role_prototype": gap_gain_vs_116c,
            "physical_464_relation_operator": {
                "S2O": physical_s2o,
                "O2S": physical_o2s,
                "combined": physical_combined,
                "compile_audit": {
                    "S2O": physical_s2o_audit,
                    "O2S": physical_o2s_audit,
                },
            },
            "accuracy_gain_vs_physical": (
                accuracy_gain_vs_physical
            ),
            "gap_gain_vs_physical": gap_gain_vs_physical,
        },
        "replay": {
            "queries": int(combined["queries"]),
            "exact_entity_replay_accuracy": replay_accuracy,
            "selection_accuracy": float(
                combined["aligned_accuracy"]
            ),
            **addresses,
        },
        "integrity": {
            "packed_scalar_xnor_mismatches": (
                total_scalar_mismatches
            ),
            "physical_scalar_xnor_mismatches": (
                physical_scalar_mismatches
            ),
            "int16_unsafe_rows": (
                total_int16_unsafe + physical_int16_unsafe
            ),
            "xor_self_inverse_mismatches": (
                total_inverse_mismatches
                + physical_inverse_mismatches
            ),
            "bounded_state_exact_surface_leaks": preflight[
                "audit"
            ]["exact_surface_leaks"],
            "opposite_role_root_overlap_diagnostic": preflight[
                "audit"
            ]["root_overlap_leaks"],
            "outside_bounded_state_role_support_diagnostic": (
                preflight["audit"]["exact_role_support_leaks"]
            ),
            "control_fixed_points": preflight["audit"][
                "control_fixed_points"
            ],
        },
        "efficiency": {
            "training_ledger_storage": "O(P*2*K), K=16",
            "compiled_operator_state": "O(P*256 bits)",
            "compiled_operator_bytes": (
                int(preflight["audit"]["selected_predicates"]) * 32
            ),
            "logical_xor_bits_per_query": 256,
            "logical_xnor_bits_per_query": 8 * 256,
            "logical_64bit_xors_per_query": 4,
            "logical_64bit_popcounts_per_query": 8 * 4,
            "candidate_read_bound": 8,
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
        f"[116D-VERDICT] {verdict} "
        f"S2O={primary['S2O']['aligned_accuracy']:.3%}/"
        f"gap={primary['S2O']['aligned_minus_control_p95']:+.3%}p "
        f"O2S={primary['O2S']['aligned_accuracy']:.3%}/"
        f"gap={primary['O2S']['aligned_minus_control_p95']:+.3%}p "
        f"combined={combined['aligned_accuracy']:.3%}/"
        f"gap={combined['aligned_minus_control_p95']:+.3%}p "
        f"boot_low={combined['dependency_component_bootstrap']['ci95_low']:+.3%}p "
        f"vs116C={accuracy_gain_vs_116c:+.3%}p/"
        f"{gap_gain_vs_116c:+.3%}p "
        f"vsPhysical={accuracy_gain_vs_physical:+.3%}p/"
        f"{gap_gain_vs_physical:+.3%}p "
        f"alt={alternate_positive}/4 "
        f"alt_median={alternate_median:+.3%}p"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--preflight", default=str(DEFAULT_PREFLIGHT))
    parser.add_argument("--compiled", default=str(DEFAULT_COMPILED))
    parser.add_argument("--packed", default=str(DEFAULT_PACKED))
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
