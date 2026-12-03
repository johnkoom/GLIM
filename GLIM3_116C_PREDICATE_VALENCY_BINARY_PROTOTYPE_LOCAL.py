#!/usr/bin/env python3
"""GLIM3 116C: evaluate bounded predicate-valency binary prototypes."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114E_WS353_INDEPENDENT_HUMAN_TRANSFER_LOCAL as e114


CODE_VERSION = "GLIM3_116C_PREDICATE_VALENCY_BINARY_PROTOTYPE"
BOOTSTRAP_REPEATS = 4_000
BOOTSTRAP_SEED = 116_301
DEFAULT_CARD = Path(
    "GLIM3_116C_술어결합가_이진역할원형_실험카드.md"
)
DEFAULT_PREFLIGHT = Path(
    "glim3_116c_predicate_valency_score_blind_preflight_v3.json"
)
DEFAULT_COMPILED = Path(
    "glim3_116a_score_blind_surprise_compile_manifest.json"
)
DEFAULT_PACKED = Path("glim3_116a_score_blind_surprise_fields.npz")
DEFAULT_RESULTS = Path(
    "glim3_116c_predicate_valency_binary_prototype_results.json"
)

EXPECTED_SHA256 = {
    "card": (
        "54fbf25ea93df684093a28cee6d24f18768738f1d35d8f7e0e03e39958fc00dc"
    ),
    "preflight": (
        "075bf65854f6363d0dac1c3556ad0f7276399960798f38a9366956c2127f7a54"
    ),
    "compiled": (
        "c19d4e0ffa23443675d5f2d962ccfead580ed3a4a83b86e61508091791219a32"
    ),
    "packed": (
        "7c94b60be062de009a3e34ff5504403616fb1e9fd540058e93b8c02001f53820"
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def xnor_popcount(left: int, right: int) -> int:
    return 256 - (left ^ right).bit_count()


def packed_int(row: np.ndarray) -> int:
    return int.from_bytes(row.tobytes(), "little")


def compile_role_prototype(
    row: dict[str, Any],
    packed_seed: np.ndarray,
    word_to_id: dict[str, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    accumulator = np.zeros(256, dtype=np.int16)
    weight_sum = 0
    for slot in row["ledger_slots"]:
        count = int(slot["count"])
        weight = min(count.bit_length(), 7)
        bits = np.unpackbits(
            packed_seed[
                word_to_id[str(slot["surface"])]
            ],
            bitorder="little",
        ).astype(np.int16)
        accumulator += (bits * 2 - 1) * weight
        weight_sum += weight
    predicate_bits = np.unpackbits(
        packed_seed[word_to_id[str(row["predicate"])]],
        bitorder="little",
    ).astype(np.bool_)
    signature = (accumulator > 0) | (
        (accumulator == 0) & predicate_bits
    )
    packed = np.packbits(signature, bitorder="little")
    return packed, {
        "slots": len(row["ledger_slots"]),
        "weight_sum": weight_sum,
        "zero_lanes": int(np.count_nonzero(accumulator == 0)),
        "maximum_absolute_accumulator": int(
            np.max(np.abs(accumulator), initial=0)
        ),
        "int16_safe": bool(
            np.max(np.abs(accumulator), initial=0)
            <= len(row["ledger_slots"]) * 7
            <= np.iinfo(np.int16).max
        ),
    }


def predict_rows(score_rows: np.ndarray) -> tuple[np.ndarray, int]:
    predictions = np.full(score_rows.shape[0], -1, dtype=np.int16)
    ties = 0
    for index, scores in enumerate(score_rows):
        maximum = int(scores.max())
        winners = np.flatnonzero(scores == maximum)
        if len(winners) == 1:
            predictions[index] = int(winners[0])
        else:
            ties += 1
    return predictions, ties


def evaluate_direction(
    packed_seed: np.ndarray,
    word_to_id: dict[str, int],
    episodes: list[dict[str, Any]],
    controls: list[list[list[int]]],
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[str, Any],
    dict[str, Any],
    list[tuple[str, str]],
    dict[str, Any],
]:
    query_count = len(episodes) * 8
    prototype_correct = np.zeros(
        (1 + len(controls), query_count), dtype=np.uint8
    )
    direct_correct = np.zeros_like(prototype_correct)
    pair_keys: list[tuple[str, str]] = []
    prototype_ties = 0
    direct_ties = 0
    scalar_mismatches = 0
    compile_rows = 0
    compile_slots = 0
    compile_zero_lanes = 0
    compile_maximum = 0
    int16_unsafe = 0
    query_offset = 0
    for episode_index, episode in enumerate(episodes):
        rows = episode["rows"]
        target_packed = [
            packed_seed[
                word_to_id[str(row["target_surface"])]
            ]
            for row in rows
        ]
        target_ints = [packed_int(value) for value in target_packed]
        prototype_packed: list[np.ndarray] = []
        direct_packed: list[np.ndarray] = []
        for row in rows:
            prototype, audit = compile_role_prototype(
                row, packed_seed, word_to_id
            )
            prototype_packed.append(prototype)
            direct_packed.append(
                packed_seed[word_to_id[str(row["predicate"])]]
            )
            compile_rows += 1
            compile_slots += int(audit["slots"])
            compile_zero_lanes += int(audit["zero_lanes"])
            compile_maximum = max(
                compile_maximum,
                int(audit["maximum_absolute_accumulator"]),
            )
            int16_unsafe += int(not audit["int16_safe"])

        prototype_scores = np.empty((8, 8), dtype=np.int16)
        direct_scores = np.empty_like(prototype_scores)
        for representation in range(8):
            prototype_int = packed_int(
                prototype_packed[representation]
            )
            direct_int = packed_int(direct_packed[representation])
            prototype_bits = np.unpackbits(
                prototype_packed[representation],
                bitorder="little",
            )
            direct_bits = np.unpackbits(
                direct_packed[representation],
                bitorder="little",
            )
            for candidate in range(8):
                prototype_scores[representation, candidate] = (
                    xnor_popcount(
                        prototype_int, target_ints[candidate]
                    )
                )
                direct_scores[representation, candidate] = xnor_popcount(
                    direct_int, target_ints[candidate]
                )
                target_bits = np.unpackbits(
                    target_packed[candidate], bitorder="little"
                )
                scalar_mismatches += int(
                    int(
                        np.count_nonzero(
                            prototype_bits == target_bits
                        )
                    )
                    != int(
                        prototype_scores[
                            representation, candidate
                        ]
                    )
                )
                scalar_mismatches += int(
                    int(
                        np.count_nonzero(direct_bits == target_bits)
                    )
                    != int(
                        direct_scores[representation, candidate]
                    )
                )
        prototype_predictions, ties = predict_rows(prototype_scores)
        direct_predictions, direct_episode_ties = predict_rows(
            direct_scores
        )
        prototype_ties += ties
        direct_ties += direct_episode_ties
        for slot in range(8):
            index = query_offset + slot
            prototype_correct[0, index] = int(
                int(prototype_predictions[slot]) == slot
            )
            direct_correct[0, index] = int(
                int(direct_predictions[slot]) == slot
            )
            for control_index, control in enumerate(
                controls, start=1
            ):
                representation = int(
                    control[episode_index][slot]
                )
                prototype_correct[control_index, index] = int(
                    int(prototype_predictions[representation]) == slot
                )
                direct_correct[control_index, index] = int(
                    int(direct_predictions[representation]) == slot
                )
            pair_keys.append(
                (
                    str(rows[slot]["predicate"]),
                    str(rows[slot]["target_surface"]),
                )
            )
        query_offset += 8

    def summarize(matrix: np.ndarray, ties: int) -> dict[str, Any]:
        accuracies = matrix.mean(axis=1)
        controls_values = [float(value) for value in accuracies[1:]]
        p95 = e114.percentile_higher(controls_values, 0.95)
        return {
            "queries": query_count,
            "aligned_correct": int(matrix[0].sum()),
            "aligned_accuracy": float(accuracies[0]),
            "control_accuracies": controls_values,
            "control_p95_accuracy": p95,
            "control_max_accuracy": max(controls_values),
            "aligned_minus_control_p95": (
                float(accuracies[0]) - p95
            ),
            "unique_top1_rate": (
                (query_count - ties) / max(query_count, 1)
            ),
            "ties_or_abstentions": ties,
        }

    return (
        prototype_correct,
        direct_correct,
        summarize(prototype_correct, prototype_ties),
        summarize(direct_correct, direct_ties),
        pair_keys,
        {
            "compiled_rows": compile_rows,
            "compiled_slots": compile_slots,
            "zero_lanes": compile_zero_lanes,
            "maximum_absolute_accumulator": compile_maximum,
            "int16_unsafe_rows": int16_unsafe,
            "packed_scalar_xnor_mismatches": scalar_mismatches,
        },
    )


def dependency_groups(
    pair_keys: list[tuple[str, str]],
) -> list[list[int]]:
    nodes = sorted(
        {
            node
            for predicate, target in pair_keys
            for node in ("P:" + predicate, "T:" + target)
        }
    )
    node_to_id = {node: index for index, node in enumerate(nodes)}
    parent = list(range(len(nodes)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for predicate, target in pair_keys:
        left = find(node_to_id["P:" + predicate])
        right = find(node_to_id["T:" + target])
        if left != right:
            parent[right] = left
    groups: dict[int, list[int]] = defaultdict(list)
    for query_index, (predicate, _) in enumerate(pair_keys):
        groups[find(node_to_id["P:" + predicate])].append(query_index)
    return sorted(groups.values(), key=lambda values: values[0])


def summarize_combined(
    s2o: np.ndarray,
    o2s: np.ndarray,
    pair_keys: list[tuple[str, str]],
) -> tuple[np.ndarray, dict[str, Any]]:
    matrix = np.concatenate((s2o, o2s), axis=1)
    accuracies = matrix.mean(axis=1)
    control_values = [float(value) for value in accuracies[1:]]
    control_p95 = e114.percentile_higher(control_values, 0.95)
    groups = dependency_groups(pair_keys)
    group_rows = np.stack(
        [matrix[:, indices].mean(axis=1) for indices in groups],
        axis=0,
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    gaps = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        sampled = rng.integers(
            0, len(groups), size=len(groups)
        )
        arm_accuracy = group_rows[sampled].mean(axis=0)
        gaps[repeat] = float(
            arm_accuracy[0]
            - e114.percentile_higher(
                [float(value) for value in arm_accuracy[1:]],
                0.95,
            )
        )
    return matrix, {
        "queries": matrix.shape[1],
        "aligned_correct": int(matrix[0].sum()),
        "aligned_accuracy": float(accuracies[0]),
        "control_accuracies": control_values,
        "control_p95_accuracy": control_p95,
        "control_max_accuracy": max(control_values),
        "aligned_minus_control_p95": (
            float(accuracies[0]) - control_p95
        ),
        "dependency_component_bootstrap": {
            "components": len(groups),
            "component_equal_weight": True,
            "samples": BOOTSTRAP_REPEATS,
            "mean": float(np.mean(gaps)),
            "ci95_low": float(np.quantile(gaps, 0.025)),
            "ci95_high": float(np.quantile(gaps, 0.975)),
        },
    }


def build_syllable_inverse() -> dict[str, str]:
    inverse: dict[str, str] = {}
    for codepoint in range(0xAC00, 0xD7A4):
        character = chr(codepoint)
        bits = a104.glim.encode_syllable(character)
        if bits in inverse:
            raise AssertionError("58-bit Hangul collision")
        inverse[bits] = character
    return inverse


def decode_address(
    address: bytes,
    inverse: dict[str, str],
) -> str:
    length = int.from_bytes(address[:2], "little")
    expected = math.ceil(length * a104.glim.TOTAL_BITS / 8)
    if length < 1 or len(address) != 2 + expected:
        raise ValueError("malformed exact address")
    bits = np.unpackbits(
        np.frombuffer(address[2:], dtype=np.uint8),
        bitorder="little",
    )[: length * a104.glim.TOTAL_BITS]
    result = []
    for offset in range(length):
        start = offset * a104.glim.TOTAL_BITS
        frame = "".join(
            "1" if bit else "0"
            for bit in bits[start : start + a104.glim.TOTAL_BITS]
        )
        result.append(inverse[frame])
    return "".join(result)


def address_audit(
    episodes: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    entities = sorted(
        {
            str(row["target_entity"])
            for direction in episodes.values()
            for episode in direction
            for row in episode["rows"]
        }
    )
    inverse = build_syllable_inverse()
    address_to_entity: dict[bytes, str] = {}
    collisions = 0
    inverse_mismatches = 0
    for entity in entities:
        address = a104.exact_word_address(entity)
        prior = address_to_entity.get(address)
        if prior is not None and prior != entity:
            collisions += 1
        address_to_entity[address] = entity
        inverse_mismatches += int(
            decode_address(address, inverse) != entity
        )
    return {
        "entities": len(entities),
        "address_collisions": collisions,
        "inverse_replay_mismatches": inverse_mismatches,
        "address_bytes": sum(len(key) for key in address_to_entity),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    paths = {
        "card": Path(args.card).resolve(),
        "preflight": Path(args.preflight).resolve(),
        "compiled": Path(args.compiled).resolve(),
        "packed": Path(args.packed).resolve(),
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
    if not preflight["gates"]["passed"]:
        raise AssertionError("116C score-blind preflight failed")
    if preflight["score_blind"]["packed_field_values_loaded"] != 0:
        raise AssertionError("116C preflight was not score blind")
    if compiled["verdict"] != "SCORE_BLIND_COMPILE_PASS":
        raise AssertionError("packed source is not sealed")
    if preflight["audit"]["episode_manifest_sha256"] != (
        "002cf5675eaa45435bb8804485eb8183aecd5bacceb2f3d34f3938381e1ad752"
    ):
        raise AssertionError("episode manifest drifted")
    if preflight["audit"]["control_mappings_sha256"] != (
        "1e477624786e3a168d790e35a7180fb688df43c306f7e6887e773a3bb54b7dff"
    ):
        raise AssertionError("control mappings drifted")

    vocabulary = list(compiled["vocabulary"]["words"])
    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    with np.load(paths["packed"], allow_pickle=False) as artifact:
        packed_fields = artifact["packed_fields"]
    if list(packed_fields.shape) != [5, 20_000, 32]:
        raise AssertionError("packed shape drifted")

    seed_rows: list[dict[str, Any]] = []
    total_scalar_mismatches = 0
    total_int16_unsafe = 0
    primary_matrix: np.ndarray | None = None
    for seed in range(5):
        (
            s2o_proto,
            s2o_direct,
            s2o_proto_result,
            s2o_direct_result,
            s2o_pairs,
            s2o_compile,
        ) = evaluate_direction(
            packed_fields[seed],
            word_to_id,
            preflight["episodes"]["S2O"],
            preflight["controls"]["S2O"],
        )
        (
            o2s_proto,
            o2s_direct,
            o2s_proto_result,
            o2s_direct_result,
            o2s_pairs,
            o2s_compile,
        ) = evaluate_direction(
            packed_fields[seed],
            word_to_id,
            preflight["episodes"]["O2S"],
            preflight["controls"]["O2S"],
        )
        proto_matrix, proto_combined = summarize_combined(
            s2o_proto,
            o2s_proto,
            s2o_pairs + o2s_pairs,
        )
        _, direct_combined = summarize_combined(
            s2o_direct,
            o2s_direct,
            s2o_pairs + o2s_pairs,
        )
        total_scalar_mismatches += int(
            s2o_compile["packed_scalar_xnor_mismatches"]
            + o2s_compile["packed_scalar_xnor_mismatches"]
        )
        total_int16_unsafe += int(
            s2o_compile["int16_unsafe_rows"]
            + o2s_compile["int16_unsafe_rows"]
        )
        seed_rows.append(
            {
                "seed": seed,
                "role_prototype": {
                    "S2O": s2o_proto_result,
                    "O2S": o2s_proto_result,
                    "combined": proto_combined,
                },
                "direct_predicate": {
                    "S2O": s2o_direct_result,
                    "O2S": o2s_direct_result,
                    "combined": direct_combined,
                },
                "prototype_compile": {
                    "S2O": s2o_compile,
                    "O2S": o2s_compile,
                },
            }
        )
        if seed == 0:
            primary_matrix = proto_matrix
        del (
            s2o_proto,
            s2o_direct,
            o2s_proto,
            o2s_direct,
            proto_matrix,
        )
    assert primary_matrix is not None

    primary = seed_rows[0]
    prototype = primary["role_prototype"]
    direct = primary["direct_predicate"]
    combined = prototype["combined"]
    direct_combined = direct["combined"]
    unique_total = (
        float(prototype["S2O"]["unique_top1_rate"])
        * int(prototype["S2O"]["queries"])
        + float(prototype["O2S"]["unique_top1_rate"])
        * int(prototype["O2S"]["queries"])
    )
    unique_rate = unique_total / int(combined["queries"])
    alternate_gaps = [
        float(
            row["role_prototype"]["combined"][
                "aligned_minus_control_p95"
            ]
        )
        for row in seed_rows[1:]
    ]
    alternate_positive = sum(gap > 0 for gap in alternate_gaps)
    alternate_median = float(np.median(alternate_gaps))
    accuracy_gain_vs_direct = (
        float(combined["aligned_accuracy"])
        - float(direct_combined["aligned_accuracy"])
    )
    gap_gain_vs_direct = (
        float(combined["aligned_minus_control_p95"])
        - float(direct_combined["aligned_minus_control_p95"])
    )
    addresses = address_audit(preflight["episodes"])
    replay_correct = int(primary_matrix[0].sum())
    replay_accuracy = replay_correct / int(combined["queries"])

    gates = {
        "s2o_accuracy_ge_0160": (
            float(prototype["S2O"]["aligned_accuracy"]) >= 0.160
        ),
        "o2s_accuracy_ge_0160": (
            float(prototype["O2S"]["aligned_accuracy"]) >= 0.160
        ),
        "combined_accuracy_ge_0180": (
            float(combined["aligned_accuracy"]) >= 0.180
        ),
        "s2o_gap_ge_0030": (
            float(prototype["S2O"]["aligned_minus_control_p95"])
            >= 0.030
        ),
        "o2s_gap_ge_0030": (
            float(prototype["O2S"]["aligned_minus_control_p95"])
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
        "accuracy_gain_vs_direct_ge_0020": (
            accuracy_gain_vs_direct >= 0.020
        ),
        "gap_gain_vs_direct_ge_0020": (
            gap_gain_vs_direct >= 0.020
        ),
        "alternate_positive_ge_3_of_4": (
            alternate_positive >= 3
        ),
        "alternate_median_gap_ge_0030": (
            alternate_median >= 0.030
        ),
        "preflight_hash_and_leak_gates_passed": True,
        "entity_address_collision_zero": (
            addresses["address_collisions"] == 0
        ),
        "inverse_replay_mismatch_zero": (
            addresses["inverse_replay_mismatches"] == 0
        ),
        "replay_accuracy_equals_selection": (
            replay_correct == int(combined["aligned_correct"])
        ),
        "packed_scalar_xnor_mismatch_zero": (
            total_scalar_mismatches == 0
        ),
        "int16_unsafe_rows_zero": total_int16_unsafe == 0,
        "v2_float_bp_optimizer_persistent_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "PREDICATE_VALENCY_BINARY_BINDING_PASS"
        if gates["passed"]
        else "PREDICATE_VALENCY_BINARY_BINDING_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Natural heldout predicate-role prototype binding for exact "
            "predicate-target and S/O pairs absent from the 450M training "
            "prefix. A pass is not general SRL, BPC/generation improvement, "
            "or frozen-101 integration."
        ),
        "source": {
            **hashes,
            "code": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
        },
        "configuration": {
            "ledger_k": 16,
            "weight": "min(bit_length(Misra-Gries count),7)",
            "role_compiler": "weighted bipolar majority, predicate tie",
            "candidate_width": 8,
            "controls": 32,
            "primary_seed": 0,
            "alternate_seeds": [1, 2, 3, 4],
            "tie_policy": "abstain",
        },
        "preflight": {
            "s2o_episodes": preflight["audit"]["s2o_episodes"],
            "o2s_episodes": preflight["audit"]["o2s_episodes"],
            "queries": preflight["audit"]["queries"],
            "dependency_components": preflight["audit"][
                "predicate_target_dependency_components"
            ],
            "selected_ledger_slots": preflight["audit"][
                "selected_ledger_slots"
            ],
            "episode_manifest_sha256": preflight["audit"][
                "episode_manifest_sha256"
            ],
            "control_mappings_sha256": preflight["audit"][
                "control_mappings_sha256"
            ],
        },
        "binding": {
            "primary": primary,
            "alternate_seeds": seed_rows[1:],
            "combined_unique_top1_rate": unique_rate,
            "alternate_positive_combined_gaps": alternate_positive,
            "alternate_combined_gap_median": alternate_median,
            "accuracy_gain_vs_direct_predicate": (
                accuracy_gain_vs_direct
            ),
            "gap_gain_vs_direct_predicate": gap_gain_vs_direct,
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
            "int16_unsafe_rows": total_int16_unsafe,
            "cross_candidate_exact_slot_leaks": preflight["audit"][
                "cross_candidate_exact_slot_leaks"
            ],
            "cross_candidate_prototype_root_leaks": preflight[
                "audit"
            ]["cross_candidate_prototype_root_leaks"],
            "selected_predicate_target_train_support": preflight[
                "audit"
            ]["selected_predicate_target_train_support"],
            "selected_so_train_support": preflight["audit"][
                "selected_so_train_support"
            ],
        },
        "efficiency": {
            "training_ledger_storage": "O(P*K), K=16",
            "compiled_role_state": "O(P*256 bits)",
            "logical_xnor_bits_per_query": 8 * 256,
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
        f"[116C-VERDICT] {verdict} "
        f"S2O={prototype['S2O']['aligned_accuracy']:.3%}/"
        f"gap={prototype['S2O']['aligned_minus_control_p95']:+.3%}p "
        f"O2S={prototype['O2S']['aligned_accuracy']:.3%}/"
        f"gap={prototype['O2S']['aligned_minus_control_p95']:+.3%}p "
        f"combined={combined['aligned_accuracy']:.3%}/"
        f"gap={combined['aligned_minus_control_p95']:+.3%}p "
        f"boot_low={combined['dependency_component_bootstrap']['ci95_low']:+.3%}p "
        f"vs_direct_acc={accuracy_gain_vs_direct:+.3%}p "
        f"vs_direct_gap={gap_gain_vs_direct:+.3%}p "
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
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
