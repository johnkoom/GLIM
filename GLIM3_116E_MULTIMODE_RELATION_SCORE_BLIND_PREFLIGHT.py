#!/usr/bin/env python3
"""GLIM3 116E: freeze natural training events for K-mode relation binding."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

import GLIM3_116C_PREDICATE_VALENCY_SCORE_BLIND_PREFLIGHT as c116


CODE_VERSION = "GLIM3_116E_MULTIMODE_RELATION_SCORE_BLIND_PREFLIGHT_V2"
RELATION_K = 8
SEED_POOL = 32
MIN_EVENTS_PER_PREDICATE = 32
MIN_TOTAL_EVENTS = 100_000

DEFAULT_CORPUS = c116.DEFAULT_CORPUS
DEFAULT_COMPILED = c116.DEFAULT_COMPILED
DEFAULT_EPISODES = Path(
    "glim3_116d_binary_relation_operator_score_blind_preflight_v2.json"
)
DEFAULT_EVENTS = Path(
    "glim3_116e_multimode_relation_training_events.npz"
)
DEFAULT_RESULTS = Path(
    "glim3_116e_multimode_relation_score_blind_preflight_v2.json"
)

EXPECTED_SHA256 = {
    "compiled": (
        "c19d4e0ffa23443675d5f2d962ccfead580ed3a4a83b86e61508091791219a32"
    ),
    "episodes": (
        "e89943839aa2229bffe8bb03e2c95f2c6751426bf1dcb9985d3a49d7c2181e09"
    ),
    "dependency_116c_preflight": (
        "7ef56e0221724a22e68ce68f87a5470fcab4b450683d4716907379e8644a81f5"
    ),
}
MASK64 = (1 << 64) - 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def mix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def pair_hash(predicate_id: int, subject_id: int, object_id: int) -> int:
    value = 0x116E_0000_0000_0001
    value ^= (predicate_id + 1) * 0xD6E8FEB86659FD93
    value ^= (subject_id + 1) * 0xA5A3564E27F8862B
    value ^= (object_id + 1) * 0x9E3779B185EBCA87
    return mix64(value & MASK64)


def reservoir_update(
    reservoir: dict[tuple[int, int], int],
    predicate_id: int,
    subject_id: int,
    object_id: int,
) -> None:
    pair = (subject_id, object_id)
    if pair in reservoir:
        return
    score = pair_hash(predicate_id, subject_id, object_id)
    if len(reservoir) < SEED_POOL:
        reservoir[pair] = score
        return
    worst_pair, worst_score = max(
        reservoir.items(),
        key=lambda item: (item[1], item[0]),
    )
    if (score, pair) < (worst_score, worst_pair):
        del reservoir[worst_pair]
        reservoir[pair] = score


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--compiled", type=Path, default=DEFAULT_COMPILED)
    parser.add_argument("--episodes", type=Path, default=DEFAULT_EPISODES)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    started = time.time()

    paths = {
        "corpus": args.corpus.resolve(),
        "compiled": args.compiled.resolve(),
        "episodes": args.episodes.resolve(),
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

    compiled = json.loads(
        paths["compiled"].read_text(encoding="utf-8")
    )
    frozen = json.loads(
        paths["episodes"].read_text(encoding="utf-8")
    )
    if compiled["verdict"] != "SCORE_BLIND_COMPILE_PASS":
        raise AssertionError("compiled vocabulary is not sealed")
    if not frozen["gates"]["passed"]:
        raise AssertionError("116D episode preflight did not pass")
    if frozen["score_blind"]["packed_field_values_loaded"] != 0:
        raise AssertionError("source episode preflight was not score blind")

    vocabulary = list(compiled["vocabulary"]["words"])
    vocabulary_set = set(vocabulary)
    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    predicates = sorted(
        {
            str(row["predicate"])
            for direction_episodes in frozen["episodes"].values()
            for episode in direction_episodes
            for row in episode["rows"]
        }
    )
    predicate_to_id = {
        predicate: index for index, predicate in enumerate(predicates)
    }
    query_pairs = {
        (
            str(row["predicate"]),
            str(row["subject_surface"]),
            str(row["object_surface"]),
        )
        for direction_episodes in frozen["episodes"].values()
        for episode in direction_episodes
        for row in episode["rows"]
    }
    query_target_roles = {
        (
            str(row["predicate"]),
            "O" if row["direction"] == "S2O" else "S",
            str(row["target_surface"]),
        )
        for direction_episodes in frozen["episodes"].values()
        for episode in direction_episodes
        for row in episode["rows"]
    }

    event_predicate: list[int] = []
    event_subject: list[int] = []
    event_object: list[int] = []
    event_counts = np.zeros(len(predicates), dtype=np.int64)
    reservoirs: list[dict[tuple[int, int], int]] = [
        {} for _ in predicates
    ]
    exact_query_pair_leaks = 0
    exact_target_role_leaks = 0
    segments = 0
    raw_triples = 0
    vocabulary_triples = 0
    for segment in c116.b116.region_segments(
        paths["corpus"], 0, c116.TRAIN_END
    ):
        segments += 1
        for subject, object_, _, _, predicate in c116.sentence_triples(
            segment
        ):
            raw_triples += 1
            predicate_id = predicate_to_id.get(predicate)
            if predicate_id is None:
                continue
            if (
                subject not in vocabulary_set
                or object_ not in vocabulary_set
            ):
                continue
            vocabulary_triples += 1
            subject_id = word_to_id[subject]
            object_id = word_to_id[object_]
            event_predicate.append(predicate_id)
            event_subject.append(subject_id)
            event_object.append(object_id)
            event_counts[predicate_id] += 1
            reservoir_update(
                reservoirs[predicate_id],
                predicate_id,
                subject_id,
                object_id,
            )
            exact_query_pair_leaks += int(
                (predicate, subject, object_) in query_pairs
            )
            exact_target_role_leaks += int(
                (predicate, "S", subject) in query_target_roles
            )
            exact_target_role_leaks += int(
                (predicate, "O", object_) in query_target_roles
            )

    seed_subject = np.full(
        (len(predicates), SEED_POOL), -1, dtype=np.int32
    )
    seed_object = np.full_like(seed_subject, -1)
    seed_hashes: list[list[int]] = []
    for predicate_id, reservoir in enumerate(reservoirs):
        ordered = sorted(
            (
                (score, pair[0], pair[1])
                for pair, score in reservoir.items()
            ),
            key=lambda row: (row[0], row[1], row[2]),
        )
        seed_hashes.append([int(row[0]) for row in ordered])
        for slot, (_, subject_id, object_id) in enumerate(ordered):
            seed_subject[predicate_id, slot] = subject_id
            seed_object[predicate_id, slot] = object_id

    events_path = args.events.resolve()
    np.savez_compressed(
        events_path,
        event_predicate=np.asarray(event_predicate, dtype=np.uint16),
        event_subject=np.asarray(event_subject, dtype=np.uint16),
        event_object=np.asarray(event_object, dtype=np.uint16),
        seed_subject=seed_subject,
        seed_object=seed_object,
    )
    events_sha256 = sha256_file(events_path)
    seed_manifest = {
        predicate: {
            "subject_ids": [
                int(value) for value in seed_subject[index]
            ],
            "object_ids": [
                int(value) for value in seed_object[index]
            ],
            "hashes": seed_hashes[index],
        }
        for index, predicate in enumerate(predicates)
    }
    minimum_events = int(event_counts.min())
    maximum_events = int(event_counts.max())
    minimum_seed_pairs = min(len(value) for value in reservoirs)
    gates = {
        "selected_predicates_exact_528": len(predicates) == 528,
        "total_events_ge_100000": (
            len(event_predicate) >= MIN_TOTAL_EVENTS
        ),
        "minimum_events_per_predicate_ge_32": (
            minimum_events >= MIN_EVENTS_PER_PREDICATE
        ),
        "seed_pool_ge_16_each": (
            minimum_seed_pairs >= 16
        ),
        "exact_query_pair_leaks_zero": exact_query_pair_leaks == 0,
        "exact_target_role_leaks_zero": (
            exact_target_role_leaks == 0
        ),
        "field_similarity_outcome_values_loaded_zero": True,
        "event_array_lengths_equal": (
            len(event_predicate)
            == len(event_subject)
            == len(event_object)
        ),
        "event_ids_uint16_safe": (
            len(predicates) <= np.iinfo(np.uint16).max
            and len(vocabulary) <= np.iinfo(np.uint16).max
        ),
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "MULTIMODE_RELATION_SCORE_BLIND_PREFLIGHT_PASS"
        if gates["passed"]
        else "MULTIMODE_RELATION_SCORE_BLIND_PREFLIGHT_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "purpose": (
            "Freeze the full selected-predicate S-O-P event stream and "
            "deterministic bottom-32 seed pools before opening relation "
            "field values."
        ),
        "source": {
            "paths": {name: str(path) for name, path in paths.items()},
            "sha256": hashes,
            "corpus_bytes": paths["corpus"].stat().st_size,
        },
        "configuration": {
            "train_region": [0, c116.TRAIN_END],
            "relation_k": RELATION_K,
            "seed_pool": SEED_POOL,
            "seed_selection": (
                "deterministic bottom-32 splitmix64 over unique "
                "(predicate, subject, object) ids"
            ),
            "ordered_relation_word": (
                "rotate_left_1(subject_field) XOR object_field"
            ),
            "no_field_values_opened": True,
        },
        "predicates": predicates,
        "scan": {
            "segments": segments,
            "raw_triples": raw_triples,
            "selected_vocabulary_triples": vocabulary_triples,
            "event_count": len(event_predicate),
            "minimum_events_per_predicate": minimum_events,
            "maximum_events_per_predicate": maximum_events,
            "minimum_seed_pairs": minimum_seed_pairs,
            "exact_query_pair_leaks": exact_query_pair_leaks,
            "exact_target_role_leaks": exact_target_role_leaks,
        },
        "artifact": {
            "path": str(events_path),
            "sha256": events_sha256,
            "event_shape": [len(event_predicate)],
            "event_dtype": "uint16 triplet",
            "seed_shape": [len(predicates), SEED_POOL, 2],
            "seed_dtype": "int32",
        },
        "seed_manifest_sha256": canonical_json_sha256(seed_manifest),
        "score_blind": {
            "packed_field_values_loaded": 0,
            "similarity_scores_loaded": 0,
            "binding_outcomes_loaded": 0,
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    args.results.resolve().write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[116E-PREFLIGHT] {verdict} "
        f"predicates={len(predicates)} "
        f"events={len(event_predicate):,} "
        f"min/max={minimum_events}/{maximum_events} "
        f"seed_min={minimum_seed_pairs} "
        f"leaks={exact_query_pair_leaks}/"
        f"{exact_target_role_leaks} "
        f"elapsed={result['elapsed_seconds']:.1f}s"
    )


if __name__ == "__main__":
    main()
