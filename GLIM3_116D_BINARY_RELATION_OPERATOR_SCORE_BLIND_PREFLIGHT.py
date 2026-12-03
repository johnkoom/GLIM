#!/usr/bin/env python3
"""GLIM3 116D: freeze two-role predicate ledgers score-blind."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import GLIM3_116C_PREDICATE_VALENCY_SCORE_BLIND_PREFLIGHT as c116


CODE_VERSION = "GLIM3_116D_BINARY_RELATION_OPERATOR_SCORE_BLIND_PREFLIGHT_V2"
MIN_EPISODES_PER_DIRECTION = 48
EPISODE_WIDTH = 8

DEFAULT_CORPUS = c116.DEFAULT_CORPUS
DEFAULT_COMPILED = c116.DEFAULT_COMPILED
DEFAULT_FROZEN = Path(
    "glim3_116c_predicate_valency_score_blind_preflight_v3.json"
)
DEFAULT_RESULTS = Path(
    "glim3_116d_binary_relation_operator_score_blind_preflight_v2.json"
)

EXPECTED_SHA256 = {
    "compiled": (
        "c19d4e0ffa23443675d5f2d962ccfead580ed3a4a83b86e61508091791219a32"
    ),
    "frozen": (
        "075bf65854f6363d0dac1c3556ad0f7276399960798f38a9366956c2127f7a54"
    ),
    "dependency_116c_preflight": (
        "7ef56e0221724a22e68ce68f87a5470fcab4b450683d4716907379e8644a81f5"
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
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def role_slots(
    ledgers: dict[str, dict[str, c116.MisraGries]],
    predicate: str,
    role: str,
) -> list[dict[str, Any]]:
    return ledgers[predicate][role].slots()


def candidate_role_keys(
    episodes: dict[str, list[dict[str, Any]]],
) -> set[tuple[str, str, str]]:
    keys: set[tuple[str, str, str]] = set()
    for direction_episodes in episodes.values():
        for episode in direction_episodes:
            rows = episode["rows"]
            predicates = [str(row["predicate"]) for row in rows]
            targets = [str(row["target_surface"]) for row in rows]
            for predicate in predicates:
                for target in targets:
                    keys.add((predicate, "S", target))
                    keys.add((predicate, "O", target))
    return keys


def augment_row(
    row: dict[str, Any],
    ledgers: dict[str, dict[str, c116.MisraGries]],
    support: dict[str, dict[str, int]],
) -> dict[str, Any]:
    result = copy.deepcopy(row)
    predicate = str(row["predicate"])
    actor = role_slots(ledgers, predicate, "S")
    patient = role_slots(ledgers, predicate, "O")
    target_role = "O" if row["direction"] == "S2O" else "S"
    frozen_target = row["ledger_slots"]
    current_target = patient if target_role == "O" else actor
    if current_target != frozen_target:
        raise AssertionError("116C target-role ledger drifted")
    result["actor_ledger_slots"] = actor
    result["patient_ledger_slots"] = patient
    result["actor_support"] = int(support[predicate]["S"])
    result["patient_support"] = int(support[predicate]["O"])
    return result


def row_slots(row: dict[str, Any]) -> list[dict[str, Any]]:
    return list(row["actor_ledger_slots"]) + list(
        row["patient_ledger_slots"]
    )


def episode_is_safe(
    episode: dict[str, Any],
    role_counts: dict[tuple[str, str, str], int],
) -> tuple[bool, dict[str, int]]:
    rows = episode["rows"]
    audit = {
        "exact_surface_leaks": 0,
        "root_overlap_leaks": 0,
        "exact_role_support_leaks": 0,
    }
    for representation in rows:
        predicate = str(representation["predicate"])
        slots = row_slots(representation)
        for query in rows:
            target_surface = str(query["target_surface"])
            target_entity = str(query["target_entity"])
            if (
                role_counts.get((predicate, "S", target_surface), 0) != 0
                or role_counts.get((predicate, "O", target_surface), 0) != 0
            ):
                audit["exact_role_support_leaks"] += 1
            for slot in slots:
                if str(slot["surface"]) == target_surface:
                    audit["exact_surface_leaks"] += 1
                if not c116.disjoint(str(slot["entity"]), target_entity):
                    audit["root_overlap_leaks"] += 1
    # Only values actually retained in the bounded K=16 state can be a
    # direct address leak. Opposite-role Hangul overlap and corpus support
    # outside the retained state are recorded as diagnostics and separated
    # later by a physical-58 matched baseline.
    return audit["exact_surface_leaks"] == 0, audit


def select_safe_episodes(
    frozen: dict[str, Any],
    ledgers: dict[str, dict[str, c116.MisraGries]],
    support: dict[str, dict[str, int]],
    role_counts: dict[tuple[str, str, str], int],
) -> tuple[
    dict[str, list[dict[str, Any]]],
    dict[str, list[list[list[int]]]],
    dict[str, Any],
]:
    selected: dict[str, list[dict[str, Any]]] = {"S2O": [], "O2S": []}
    selected_indices: dict[str, list[int]] = {"S2O": [], "O2S": []}
    rejected_audit = {
        "exact_surface_leaks": 0,
        "root_overlap_leaks": 0,
        "exact_role_support_leaks": 0,
    }
    for direction in ("S2O", "O2S"):
        for source_index, episode in enumerate(frozen["episodes"][direction]):
            augmented = copy.deepcopy(episode)
            augmented["source_episode_id"] = int(episode["episode_id"])
            augmented["rows"] = [
                augment_row(row, ledgers, support)
                for row in episode["rows"]
            ]
            safe, audit = episode_is_safe(augmented, role_counts)
            if not safe:
                for key, value in audit.items():
                    rejected_audit[key] += int(value)
                continue
            augmented["episode_id"] = len(selected[direction])
            selected[direction].append(augmented)
            selected_indices[direction].append(source_index)

    controls: dict[str, list[list[list[int]]]] = {}
    for direction in ("S2O", "O2S"):
        controls[direction] = [
            [
                frozen["controls"][direction][control_index][source_index]
                for source_index in selected_indices[direction]
            ]
            for control_index in range(
                len(frozen["controls"][direction])
            )
        ]
    return selected, controls, {
        "selected_source_indices": selected_indices,
        "rejected_leaks": rejected_audit,
    }


def audit_selected(
    episodes: dict[str, list[dict[str, Any]]],
    controls: dict[str, list[list[list[int]]]],
    role_counts: dict[tuple[str, str, str], int],
) -> dict[str, Any]:
    exact_surface_leaks = 0
    root_overlap_leaks = 0
    exact_role_support_leaks = 0
    fixed_points = 0
    maximum_slots = 0
    maximum_counter = 0
    predicates: set[str] = set()
    for direction, direction_episodes in episodes.items():
        for episode_index, episode in enumerate(direction_episodes):
            rows = episode["rows"]
            if len(rows) != EPISODE_WIDTH:
                raise AssertionError("episode width drifted")
            for row in rows:
                predicates.add(str(row["predicate"]))
                all_slots = row_slots(row)
                maximum_slots = max(
                    maximum_slots,
                    len(row["actor_ledger_slots"]),
                    len(row["patient_ledger_slots"]),
                )
                maximum_counter = max(
                    maximum_counter,
                    max(
                        (int(slot["count"]) for slot in all_slots),
                        default=0,
                    ),
                )
            safe, leak_audit = episode_is_safe(
                episode, role_counts
            )
            if not safe:
                raise AssertionError("selected unsafe episode")
            exact_surface_leaks += leak_audit["exact_surface_leaks"]
            root_overlap_leaks += leak_audit["root_overlap_leaks"]
            exact_role_support_leaks += leak_audit[
                "exact_role_support_leaks"
            ]
            for control in controls[direction]:
                mapping = control[episode_index]
                if sorted(mapping) != list(range(EPISODE_WIDTH)):
                    raise AssertionError("control is not a permutation")
                fixed_points += sum(
                    int(index == mapped)
                    for index, mapped in enumerate(mapping)
                )
    return {
        "selected_predicates": len(predicates),
        "s2o_episodes": len(episodes["S2O"]),
        "o2s_episodes": len(episodes["O2S"]),
        "queries": EPISODE_WIDTH
        * (len(episodes["S2O"]) + len(episodes["O2S"])),
        "exact_surface_leaks": exact_surface_leaks,
        "root_overlap_leaks": root_overlap_leaks,
        "exact_role_support_leaks": exact_role_support_leaks,
        "control_fixed_points": fixed_points,
        "maximum_role_slots": maximum_slots,
        "maximum_counter": maximum_counter,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--compiled", type=Path, default=DEFAULT_COMPILED)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    started = time.time()

    paths = {
        "corpus": args.corpus.resolve(),
        "compiled": args.compiled.resolve(),
        "frozen": args.frozen.resolve(),
        "dependency_116c_preflight": Path(c116.__file__).resolve(),
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    hashes = {
        name: sha256_file(path)
        for name, path in paths.items()
        if name != "corpus"
    }
    for name, expected in EXPECTED_SHA256.items():
        if hashes[name] != expected:
            raise AssertionError(
                f"{name} SHA-256 drifted: {hashes[name]} != {expected}"
            )

    frozen = json.loads(paths["frozen"].read_text(encoding="utf-8"))
    if not frozen["gates"]["passed"]:
        raise AssertionError("116C score-blind preflight did not pass")
    if frozen["score_blind"]["packed_field_values_loaded"] != 0:
        raise AssertionError("116C preflight was not score blind")
    compiled = json.loads(
        paths["compiled"].read_text(encoding="utf-8")
    )
    vocabulary = set(compiled["vocabulary"]["words"])
    frozen_episodes = frozen["episodes"]
    predicates = {
        str(row["predicate"])
        for direction_episodes in frozen_episodes.values()
        for episode in direction_episodes
        for row in episode["rows"]
    }
    cross_role_keys = candidate_role_keys(frozen_episodes)
    ledgers, _, role_counts, support, training_audit = (
        c116.scan_training(
            paths["corpus"],
            vocabulary,
            predicates,
            set(),
            cross_role_keys,
        )
    )
    episodes, controls, selection_audit = select_safe_episodes(
        frozen, ledgers, support, role_counts
    )
    audit = audit_selected(episodes, controls, role_counts)
    episode_manifest_sha256 = canonical_json_sha256(episodes)
    control_mappings_sha256 = canonical_json_sha256(controls)

    gates = {
        "s2o_episodes_ge_48": (
            audit["s2o_episodes"] >= MIN_EPISODES_PER_DIRECTION
        ),
        "o2s_episodes_ge_48": (
            audit["o2s_episodes"] >= MIN_EPISODES_PER_DIRECTION
        ),
        "query_count_ge_768": audit["queries"] >= 768,
        "exact_surface_leaks_zero": (
            audit["exact_surface_leaks"] == 0
        ),
        "root_overlap_diagnostic_recorded": True,
        "outside_state_role_support_diagnostic_recorded": True,
        "control_fixed_points_zero": (
            audit["control_fixed_points"] == 0
        ),
        "role_slots_le_16": audit["maximum_role_slots"] <= 16,
        "counter_uint16_safe": audit["maximum_counter"] <= 65_535,
    }
    gates["passed"] = all(gates.values())
    result = {
        "code_version": CODE_VERSION,
        "verdict": (
            "BINARY_RELATION_OPERATOR_SCORE_BLIND_PREFLIGHT_PASS"
            if gates["passed"]
            else "BINARY_RELATION_OPERATOR_SCORE_BLIND_PREFLIGHT_FAIL"
        ),
        "purpose": (
            "Freeze both predicate-role ledgers and matched controls "
            "before opening packed collision fields."
        ),
        "source": {
            "paths": {name: str(path) for name, path in paths.items()},
            "sha256": hashes,
            "corpus_bytes": paths["corpus"].stat().st_size,
        },
        "configuration": {
            "train_region": [0, c116.TRAIN_END],
            "heldout_region": [
                c116.HOLDOUT_START,
                c116.HOLDOUT_END,
            ],
            "ledger_algorithm": (
                "Misra-Gries decrement-all competition"
            ),
            "ledger_k_per_role": c116.LEDGER_K,
            "episode_width": EPISODE_WIDTH,
            "controls": len(controls["S2O"]),
            "minimum_episodes_per_direction": (
                MIN_EPISODES_PER_DIRECTION
            ),
            "source_episode_policy": (
                "Frozen 116C episodes; retain only episodes where every "
                "candidate target surface is absent from both retained "
                "S/O K=16 ledgers of every predicate. Opposite-role "
                "Hangul overlap is audited and separated by a registered "
                "physical-58 relation-operator baseline."
            ),
        },
        "scan": {
            "selected_source_predicates": len(predicates),
            "cross_role_keys": len(cross_role_keys),
            "training": training_audit,
            "selection": selection_audit,
        },
        "episodes": episodes,
        "controls": controls,
        "audit": {
            **audit,
            "episode_manifest_sha256": episode_manifest_sha256,
            "control_mappings_sha256": control_mappings_sha256,
        },
        "score_blind": {
            "packed_field_values_loaded": 0,
            "similarity_scores_loaded": 0,
            "evaluation_outcomes_loaded": 0,
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    args.results.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[116D-PREFLIGHT] {result['verdict']} "
        f"S2O={audit['s2o_episodes']} "
        f"O2S={audit['o2s_episodes']} "
        f"queries={audit['queries']} "
        f"predicates={audit['selected_predicates']} "
        f"leaks={audit['exact_surface_leaks']}/"
        f"{audit['root_overlap_leaks']}/"
        f"{audit['exact_role_support_leaks']} "
        f"elapsed={result['elapsed_seconds']:.1f}s"
    )


if __name__ == "__main__":
    main()
