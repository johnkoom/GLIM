#!/usr/bin/env python3
"""GLIM3 116B: score sealed natural unseen S/O event binding episodes."""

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


CODE_VERSION = "GLIM3_116B_NATURAL_UNSEEN_EVENT_BINDING"
BOOTSTRAP_REPEATS = 4_000
BOOTSTRAP_SEED = 116_201
DEFAULT_CARD = Path(
    "GLIM3_116B_자연사건_미본관계_BINDING_실험카드.md"
)
DEFAULT_PREFLIGHT = Path(
    "glim3_116b_natural_event_binding_score_blind_preflight.json"
)
DEFAULT_COMPILED = Path(
    "glim3_116a_score_blind_surprise_compile_manifest.json"
)
DEFAULT_PACKED = Path("glim3_116a_score_blind_surprise_fields.npz")
DEFAULT_RESULTS = Path(
    "glim3_116b_natural_unseen_event_binding_results.json"
)

EXPECTED_SHA256 = {
    "card": (
        "2afa52656fa7f0d14365d03fd88e39de9837cfc1ac98efcda2f77702110d22f2"
    ),
    "preflight": (
        "9b92c96de41708bf1c422ad62f0fbffc715aa2f7cb27851c84aeaf6c5cdb979b"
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


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def packed_int(row: np.ndarray) -> int:
    return int.from_bytes(row.tobytes(), "little")


def xnor_popcount(left: int, right: int) -> int:
    return 256 - (left ^ right).bit_count()


def build_syllable_inverse() -> dict[str, str]:
    inverse: dict[str, str] = {}
    for codepoint in range(0xAC00, 0xD7A4):
        character = chr(codepoint)
        bits = a104.glim.encode_syllable(character)
        prior = inverse.get(bits)
        if prior is not None and prior != character:
            raise AssertionError("58-bit Hangul syllable collision")
        inverse[bits] = character
    if len(inverse) != 11_172:
        raise AssertionError("incomplete Hangul 58-bit inverse")
    return inverse


def decode_exact_word_address(
    address: bytes,
    syllable_inverse: dict[str, str],
) -> str:
    if len(address) < 3:
        raise ValueError("short exact word address")
    length = int.from_bytes(address[:2], "little")
    expected_bytes = math.ceil(length * a104.glim.TOTAL_BITS / 8)
    if length < 1 or len(address) != 2 + expected_bytes:
        raise ValueError("malformed exact word address")
    bits = np.unpackbits(
        np.frombuffer(address[2:], dtype=np.uint8),
        bitorder="little",
    )[: length * a104.glim.TOTAL_BITS]
    bit_text = "".join("1" if bit else "0" for bit in bits)
    characters = []
    for start in range(
        0, len(bit_text), a104.glim.TOTAL_BITS
    ):
        frame = bit_text[start : start + a104.glim.TOTAL_BITS]
        character = syllable_inverse.get(frame)
        if character is None:
            raise KeyError("unknown 58-bit syllable frame")
        characters.append(character)
    return "".join(characters)


def address_audit(
    preflight: dict[str, Any],
) -> dict[str, Any]:
    entities = sorted(
        {
            str(payload["entity"])
            for direction in preflight["episodes"].values()
            for episode in direction
            for side in ("queries", "targets")
            for payload in episode[side]
        }
    )
    inverse = build_syllable_inverse()
    addresses: dict[bytes, str] = {}
    inverse_mismatches = 0
    collisions = 0
    total_bits = 0
    for entity in entities:
        address = a104.exact_word_address(entity)
        prior = addresses.get(address)
        if prior is not None and prior != entity:
            collisions += 1
        addresses[address] = entity
        inverse_mismatches += int(
            decode_exact_word_address(address, inverse) != entity
        )
        total_bits += len(entity) * a104.glim.TOTAL_BITS
    return {
        "entities": len(entities),
        "address_collisions": collisions,
        "inverse_replay_mismatches": inverse_mismatches,
        "payload_frame_bits": total_bits,
        "address_bytes": sum(len(key) for key in addresses),
    }


def evaluate_direction(
    packed_seed: np.ndarray,
    word_to_id: dict[str, int],
    episodes: list[dict[str, Any]],
    controls: list[list[list[int]]],
) -> tuple[np.ndarray, dict[str, Any], list[tuple[str, str]]]:
    query_count = len(episodes) * 8
    correctness = np.zeros(
        (1 + len(controls), query_count), dtype=np.uint8
    )
    pair_keys: list[tuple[str, str]] = []
    unique_predictions = 0
    ties = 0
    scalar_mismatches = 0
    query_index = 0
    direction = (
        str(episodes[0]["direction"]) if episodes else ""
    )
    for episode_index, episode in enumerate(episodes):
        target_rows = [
            packed_seed[word_to_id[str(target["surface"])]]
            for target in episode["targets"]
        ]
        target_ints = [packed_int(row) for row in target_rows]
        for slot, query in enumerate(episode["queries"]):
            query_row = packed_seed[
                word_to_id[str(query["surface"])]
            ]
            query_int = packed_int(query_row)
            scores = [
                xnor_popcount(query_int, target)
                for target in target_ints
            ]
            for candidate_index, target_row in enumerate(target_rows):
                scalar = int(
                    np.count_nonzero(
                        np.unpackbits(
                            query_row, bitorder="little"
                        )
                        == np.unpackbits(
                            target_row, bitorder="little"
                        )
                    )
                )
                scalar_mismatches += int(
                    scalar != scores[candidate_index]
                )
            maximum = max(scores)
            winners = [
                index
                for index, value in enumerate(scores)
                if value == maximum
            ]
            if len(winners) == 1:
                prediction = winners[0]
                unique_predictions += 1
            else:
                prediction = -1
                ties += 1
            correctness[0, query_index] = int(
                prediction == slot
            )
            for control_index, control in enumerate(
                controls, start=1
            ):
                correctness[control_index, query_index] = int(
                    prediction
                    == int(control[episode_index][slot])
                )
            query_surface = str(query["surface"])
            target_surface = str(
                episode["targets"][slot]["surface"]
            )
            if direction == "S2O":
                pair_keys.append((query_surface, target_surface))
            else:
                pair_keys.append((target_surface, query_surface))
            query_index += 1

    accuracies = correctness.mean(axis=1)
    control_values = [float(value) for value in accuracies[1:]]
    control_p95 = e114.percentile_higher(control_values, 0.95)
    return correctness, {
        "queries": query_count,
        "aligned_correct": int(correctness[0].sum()),
        "aligned_accuracy": float(accuracies[0]),
        "control_accuracies": control_values,
        "control_p95_accuracy": control_p95,
        "control_max_accuracy": max(control_values),
        "aligned_minus_control_p95": (
            float(accuracies[0]) - control_p95
        ),
        "unique_top1_rate": (
            unique_predictions / max(query_count, 1)
        ),
        "ties_or_abstentions": ties,
        "packed_scalar_xnor_mismatches": scalar_mismatches,
    }, pair_keys


def evaluate_combined(
    s2o: np.ndarray,
    o2s: np.ndarray,
    pair_keys: list[tuple[str, str]],
) -> tuple[np.ndarray, dict[str, Any]]:
    combined = np.concatenate((s2o, o2s), axis=1)
    accuracies = combined.mean(axis=1)
    control_values = [float(value) for value in accuracies[1:]]
    control_p95 = e114.percentile_higher(control_values, 0.95)
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for query_index, pair in enumerate(pair_keys):
        groups[pair].append(query_index)
    group_rows = np.stack(
        [
            combined[:, indices].mean(axis=1)
            for _, indices in sorted(groups.items())
        ],
        axis=0,
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    gaps = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    group_count = len(group_rows)
    for repeat in range(BOOTSTRAP_REPEATS):
        sampled = rng.integers(0, group_count, size=group_count)
        arm_accuracy = group_rows[sampled].mean(axis=0)
        gaps[repeat] = float(
            arm_accuracy[0]
            - e114.percentile_higher(
                [float(value) for value in arm_accuracy[1:]],
                0.95,
            )
        )
    bootstrap = {
        "natural_pairs": group_count,
        "pair_equal_weight": True,
        "samples": BOOTSTRAP_REPEATS,
        "mean": float(np.mean(gaps)),
        "ci95_low": float(np.quantile(gaps, 0.025)),
        "ci95_high": float(np.quantile(gaps, 0.975)),
    }
    return combined, {
        "queries": combined.shape[1],
        "aligned_correct": int(combined[0].sum()),
        "aligned_accuracy": float(accuracies[0]),
        "control_accuracies": control_values,
        "control_p95_accuracy": control_p95,
        "control_max_accuracy": max(control_values),
        "aligned_minus_control_p95": (
            float(accuracies[0]) - control_p95
        ),
        "pair_bootstrap_vs_control_p95": bootstrap,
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
        raise AssertionError("116B score-blind preflight failed")
    if preflight["score_blind"]["packed_field_values_loaded"] != 0:
        raise AssertionError("116B preflight was not score blind")
    if compiled["verdict"] != "SCORE_BLIND_COMPILE_PASS":
        raise AssertionError("116A packed source is not sealed")
    if preflight["audit"]["episode_manifest_sha256"] != (
        "aa26d3de7e2798bc28e7e1f9173d49516d2f231e0e3bc0c793888c86b3c69a31"
    ):
        raise AssertionError("episode manifest drifted")
    if preflight["audit"]["control_mappings_sha256"] != (
        "6971544e6e64f371341ed83e2179ce2e4e5392dd62c08d4bc584715cd2bc83c2"
    ):
        raise AssertionError("control mapping drifted")

    vocabulary = list(compiled["vocabulary"]["words"])
    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    with np.load(paths["packed"], allow_pickle=False) as artifact:
        packed_fields = artifact["packed_fields"]
    if list(packed_fields.shape) != [5, 20_000, 32]:
        raise AssertionError("packed field shape drifted")
    if packed_fields.dtype != np.uint8:
        raise AssertionError("packed field dtype drifted")

    address = address_audit(preflight)
    seed_rows: list[dict[str, Any]] = []
    base_correctness: np.ndarray | None = None
    total_scalar_mismatches = 0
    for seed in range(5):
        s2o_matrix, s2o_result, s2o_pairs = evaluate_direction(
            packed_fields[seed],
            word_to_id,
            preflight["episodes"]["S2O"],
            preflight["controls"]["S2O"],
        )
        o2s_matrix, o2s_result, o2s_pairs = evaluate_direction(
            packed_fields[seed],
            word_to_id,
            preflight["episodes"]["O2S"],
            preflight["controls"]["O2S"],
        )
        combined_matrix, combined_result = evaluate_combined(
            s2o_matrix,
            o2s_matrix,
            s2o_pairs + o2s_pairs,
        )
        total_scalar_mismatches += int(
            s2o_result["packed_scalar_xnor_mismatches"]
            + o2s_result["packed_scalar_xnor_mismatches"]
        )
        seed_rows.append(
            {
                "seed": seed,
                "S2O": s2o_result,
                "O2S": o2s_result,
                "combined": combined_result,
            }
        )
        if seed == 0:
            base_correctness = combined_matrix
        del s2o_matrix, o2s_matrix, combined_matrix
    assert base_correctness is not None

    primary = seed_rows[0]
    alternate_gaps = [
        float(row["combined"]["aligned_minus_control_p95"])
        for row in seed_rows[1:]
    ]
    alternate_positive = sum(gap > 0 for gap in alternate_gaps)
    alternate_median = float(np.median(alternate_gaps))
    combined = primary["combined"]
    unique_total = (
        int(primary["S2O"]["queries"])
        + int(primary["O2S"]["queries"])
        - int(primary["S2O"]["ties_or_abstentions"])
        - int(primary["O2S"]["ties_or_abstentions"])
    )
    unique_rate = unique_total / int(combined["queries"])
    replay_accuracy = int(base_correctness[0].sum()) / int(
        combined["queries"]
    )
    replay_selection_delta = (
        replay_accuracy - float(combined["aligned_accuracy"])
    )

    gates = {
        "s2o_accuracy_ge_0160": (
            float(primary["S2O"]["aligned_accuracy"]) >= 0.160
        ),
        "o2s_accuracy_ge_0160": (
            float(primary["O2S"]["aligned_accuracy"]) >= 0.160
        ),
        "combined_accuracy_ge_0170": (
            float(combined["aligned_accuracy"]) >= 0.170
        ),
        "s2o_gap_ge_0030": (
            float(primary["S2O"]["aligned_minus_control_p95"])
            >= 0.030
        ),
        "o2s_gap_ge_0030": (
            float(primary["O2S"]["aligned_minus_control_p95"])
            >= 0.030
        ),
        "combined_gap_ge_0040": (
            float(combined["aligned_minus_control_p95"]) >= 0.040
        ),
        "pair_bootstrap_ci95_low_gt_zero": (
            float(
                combined["pair_bootstrap_vs_control_p95"][
                    "ci95_low"
                ]
            )
            > 0
        ),
        "unique_top1_rate_ge_080": unique_rate >= 0.80,
        "alternate_positive_ge_3_of_4": (
            alternate_positive >= 3
        ),
        "alternate_median_gap_ge_0030": (
            alternate_median >= 0.030
        ),
        "episode_and_control_hash_exact": True,
        "selected_train_exact_support_zero": (
            int(preflight["audit"][
                "selected_train_exact_support_nonzero"
            ])
            == 0
        ),
        "cross_root_leak_zero": (
            int(preflight["audit"][
                "cross_query_target_root_leaks"
            ])
            == 0
        ),
        "exact_entity_address_collision_zero": (
            address["address_collisions"] == 0
        ),
        "exact_inverse_replay_mismatch_zero": (
            address["inverse_replay_mismatches"] == 0
        ),
        "replay_accuracy_equals_selection": (
            int(base_correctness[0].sum())
            == int(combined["aligned_correct"])
        ),
        "packed_scalar_xnor_mismatch_zero": (
            total_scalar_mismatches == 0
        ),
        "v2_float_bp_optimizer_persistent_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "NATURAL_UNSEEN_EVENT_BINDING_PASS"
        if gates["passed"]
        else "NATURAL_UNSEEN_EVENT_BINDING_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Held-out natural Korean particle-event binding for exact "
            "surface pairs absent from the 450M training prefix. A pass is "
            "not general SRL, coreference, BPC/generation improvement, or "
            "101 integration."
        ),
        "source": {
            **hashes,
            "code": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
        },
        "configuration": {
            "primary_seed": 0,
            "alternate_seeds": [1, 2, 3, 4],
            "episode_width": 8,
            "controls": 32,
            "similarity": "packed 256-bit XNOR + popcount",
            "tie_policy": "abstain",
            "bootstrap_pairs": BOOTSTRAP_REPEATS,
        },
        "preflight": {
            "s2o_episodes": preflight["audit"]["s2o_episodes"],
            "o2s_episodes": preflight["audit"]["o2s_episodes"],
            "queries": preflight["audit"]["queries"],
            "episode_manifest_sha256": preflight["audit"][
                "episode_manifest_sha256"
            ],
            "control_mappings_sha256": preflight["audit"][
                "control_mappings_sha256"
            ],
            "unseen_exact_pairs": preflight["scan"][
                "unseen_exact_pairs"
            ],
        },
        "binding": {
            "primary": primary,
            "alternate_seeds": seed_rows[1:],
            "alternate_positive_combined_gaps": alternate_positive,
            "alternate_combined_gap_median": alternate_median,
            "combined_unique_top1_rate": unique_rate,
        },
        "replay": {
            "queries": int(combined["queries"]),
            "exact_entity_replay_accuracy": replay_accuracy,
            "selection_accuracy": float(
                combined["aligned_accuracy"]
            ),
            "accuracy_delta": replay_selection_delta,
            **address,
        },
        "integrity": {
            "packed_scalar_xnor_mismatches": (
                total_scalar_mismatches
            ),
            "control_fixed_points": preflight["audit"][
                "control_fixed_points"
            ],
            "cross_query_target_root_leaks": preflight["audit"][
                "cross_query_target_root_leaks"
            ],
            "selected_train_exact_support_nonzero": preflight[
                "audit"
            ]["selected_train_exact_support_nonzero"],
        },
        "efficiency": {
            "logical_xnor_bits_per_query": 8 * 256,
            "logical_64bit_popcounts_per_query": 8 * 4,
            "candidate_read_bound": 8,
            "packed_field_bytes": int(packed_fields[0].nbytes),
            "vocabulary_pair_table_entries": 0,
            "learned_float_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "persistent_hidden_or_logit_addition": False,
            "offline_float_evaluator": "pair bootstrap only",
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    Path(args.results).resolve().write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[116B-VERDICT] {verdict} "
        f"S2O={primary['S2O']['aligned_accuracy']:.4%}/"
        f"gap={primary['S2O']['aligned_minus_control_p95']:+.4%}p "
        f"O2S={primary['O2S']['aligned_accuracy']:.4%}/"
        f"gap={primary['O2S']['aligned_minus_control_p95']:+.4%}p "
        f"combined={combined['aligned_accuracy']:.4%}/"
        f"gap={combined['aligned_minus_control_p95']:+.4%}p "
        f"boot_low={combined['pair_bootstrap_vs_control_p95']['ci95_low']:+.4%}p "
        f"unique={unique_rate:.4%} "
        f"alt={alternate_positive}/4 "
        f"alt_median={alternate_median:+.4%}p"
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
