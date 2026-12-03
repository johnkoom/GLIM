#!/usr/bin/env python3
"""GLIM3 116B: freeze natural S/O event episodes before field scoring."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import time
from typing import Any, Iterable

import numpy as np


CODE_VERSION = "GLIM3_116B_NATURAL_EVENT_BINDING_SCORE_BLIND_PREFLIGHT"
TRAIN_END = 450_000_000
HOLDOUT_START = 450_000_000
HOLDOUT_END = 500_000_000
MIN_ENTITY_CHARS = 2
MAX_ENTITY_CHARS = 6
MIN_TRAIN_SURFACE_FREQUENCY = 32
EPISODE_WIDTH = 8
CONTROL_COUNT = 32
MAX_EPISODES_PER_DIRECTION = 256
MIN_EPISODES_PER_DIRECTION = 64
SEED = 116_200
EXCLUDED_ENTITIES = frozenset(
    (
        "그",
        "그녀",
        "자신",
        "우리",
        "너희",
        "이것",
        "그것",
        "저것",
        "누구",
        "무엇",
    )
)
MENTION_RE = re.compile(
    rf"(?<![가-힣])([가-힣]{{{MIN_ENTITY_CHARS},{MAX_ENTITY_CHARS}}})"
    r"([이가을를])(?=$|[ \t\r\n.,!?;:\"'()\[\]{}<>`·…。，！？“”‘’〈〉《》「」『』])"
)
CLOSE_RE = re.compile(r"[.!?。！？…\n]+")

DEFAULT_CORPUS = (
    Path("..")
    / "AI경진대회(챔피언)"
    / "한글AI말평대회"
    / "korean_corpus.txt"
)
DEFAULT_COMPILED = Path(
    "glim3_116a_score_blind_surprise_compile_manifest.json"
)
DEFAULT_TOKEN_IDS = Path("glim3_116a_token_ids.int32.bin")
DEFAULT_TOKEN_MANIFEST = Path("glim3_116a_token_ids_manifest.json")
DEFAULT_RESULTS = Path(
    "glim3_116b_natural_event_binding_score_blind_preflight.json"
)

EXPECTED_SHA256 = {
    "compiled": (
        "c19d4e0ffa23443675d5f2d962ccfead580ed3a4a83b86e61508091791219a32"
    ),
    "token_ids": (
        "4f3cd0aed17ee754458316ed964ac8598c3200052147084732999d3de4389d7e"
    ),
    "token_manifest": (
        "626e63ab89d47830b74affe5e306042c26384ce5ea5adea5cc4eb9cac37e3278"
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


def region_segments(
    path: Path,
    start: int,
    end: int,
) -> Iterable[str]:
    position = 0
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            line_end = position + len(line)
            if line_end <= start:
                position = line_end
                continue
            if position >= end:
                break
            left = max(0, start - position)
            right = min(len(line), end - position)
            segment = line[left:right]
            if segment:
                yield segment
            position = line_end
            if position >= end:
                break


def sentence_events(
    text: str,
) -> Iterable[tuple[str, str, str, str]]:
    for sentence in CLOSE_RE.split(text):
        subject: tuple[str, str] | None = None
        object_: tuple[str, str] | None = None
        emitted: tuple[str, str] | None = None
        for match in MENTION_RE.finditer(sentence):
            entity = match.group(1)
            particle = match.group(2)
            if entity in EXCLUDED_ENTITIES:
                continue
            surface = entity + particle
            if particle in ("이", "가"):
                subject = (surface, entity)
            else:
                object_ = (surface, entity)
            if subject is None or object_ is None:
                continue
            pair = (subject[0], object_[0])
            if pair == emitted:
                continue
            yield subject[0], object_[0], subject[1], object_[1]
            emitted = pair


def scan_region(
    corpus_path: Path,
    start: int,
    end: int,
    vocabulary: set[str],
    allowed_pairs: set[tuple[str, str]] | None = None,
) -> tuple[
    Counter[tuple[str, str]],
    dict[tuple[str, str], tuple[str, str]],
    dict[str, int],
]:
    counts: Counter[tuple[str, str]] = Counter()
    entities: dict[tuple[str, str], tuple[str, str]] = {}
    segments = 0
    raw_events = 0
    vocabulary_events = 0
    for segment in region_segments(corpus_path, start, end):
        segments += 1
        for subject, object_, subject_entity, object_entity in sentence_events(
            segment
        ):
            raw_events += 1
            if subject not in vocabulary or object_ not in vocabulary:
                continue
            vocabulary_events += 1
            pair = (subject, object_)
            if allowed_pairs is not None and pair not in allowed_pairs:
                continue
            counts[pair] += 1
            entities.setdefault(
                pair, (subject_entity, object_entity)
            )
    return counts, entities, {
        "segments": segments,
        "raw_events": raw_events,
        "vocabulary_events": vocabulary_events,
        "retained_events": sum(counts.values()),
        "retained_unique_pairs": len(counts),
    }


def token_frequencies(
    token_path: Path,
    vocabulary_size: int,
) -> np.ndarray:
    ids = np.memmap(token_path, dtype="<i4", mode="r")
    frequencies = np.zeros(vocabulary_size, dtype=np.int64)
    for start in range(0, len(ids), 5_000_000):
        chunk = np.asarray(ids[start : start + 5_000_000])
        valid = chunk[chunk >= 0]
        frequencies += np.bincount(
            valid, minlength=vocabulary_size
        )
    return frequencies


def shared_entity_syllable(
    left: str,
    right: str,
) -> bool:
    return not set(left).isdisjoint(right)


def target_cell(
    target_entity: str,
    target_frequency: int,
) -> tuple[int, int]:
    return (
        min(len(target_entity), 4),
        int(target_frequency).bit_length() // 3,
    )


def stable_shuffle_key(
    row: dict[str, Any],
    direction: str,
) -> bytes:
    return hashlib.blake2b(
        (
            f"{SEED}|{direction}|{row['subject_surface']}|"
            f"{row['object_surface']}"
        ).encode("utf-8"),
        digest_size=16,
        person=b"G116B-PREFLIGHT",
    ).digest()


def compatible(
    group: list[dict[str, Any]],
    candidate: dict[str, Any],
    direction: str,
) -> bool:
    if direction == "S2O":
        query_key, target_key = "subject_entity", "object_entity"
        query_surface, target_surface = (
            "subject_surface",
            "object_surface",
        )
    else:
        query_key, target_key = "object_entity", "subject_entity"
        query_surface, target_surface = (
            "object_surface",
            "subject_surface",
        )
    candidate_query = str(candidate[query_key])
    candidate_target = str(candidate[target_key])
    if str(candidate[query_surface]) in {
        str(row[query_surface]) for row in group
    }:
        return False
    if str(candidate[target_surface]) in {
        str(row[target_surface]) for row in group
    }:
        return False
    for row in group:
        if shared_entity_syllable(
            candidate_query, str(row[target_key])
        ):
            return False
        if shared_entity_syllable(
            str(row[query_key]), candidate_target
        ):
            return False
    return True


def build_episodes(
    rows: list[dict[str, Any]],
    direction: str,
) -> list[dict[str, Any]]:
    if direction == "S2O":
        target_entity, target_frequency = (
            "object_entity",
            "object_frequency",
        )
        query_surface, query_entity = (
            "subject_surface",
            "subject_entity",
        )
        target_surface, target_entity_name = (
            "object_surface",
            "object_entity",
        )
    elif direction == "O2S":
        target_entity, target_frequency = (
            "subject_entity",
            "subject_frequency",
        )
        query_surface, query_entity = (
            "object_surface",
            "object_entity",
        )
        target_surface, target_entity_name = (
            "subject_surface",
            "subject_entity",
        )
    else:
        raise ValueError(direction)

    cells: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[
            target_cell(
                str(row[target_entity]),
                int(row[target_frequency]),
            )
        ].append(row)

    episodes: list[dict[str, Any]] = []
    used_queries: set[str] = set()
    used_targets: set[str] = set()
    for cell in sorted(cells):
        pool = sorted(
            cells[cell],
            key=lambda row: stable_shuffle_key(row, direction),
        )
        while pool and len(episodes) < MAX_EPISODES_PER_DIRECTION:
            first = pool.pop(0)
            if (
                str(first[query_surface]) in used_queries
                or str(first[target_surface]) in used_targets
            ):
                continue
            group = [first]
            chosen_indices: list[int] = []
            for index, candidate in enumerate(pool):
                if (
                    str(candidate[query_surface]) in used_queries
                    or str(candidate[target_surface]) in used_targets
                ):
                    continue
                if compatible(group, candidate, direction):
                    group.append(candidate)
                    chosen_indices.append(index)
                    if len(group) == EPISODE_WIDTH:
                        break
            if len(group) != EPISODE_WIDTH:
                continue
            for index in reversed(chosen_indices):
                pool.pop(index)
            for row in group:
                used_queries.add(str(row[query_surface]))
                used_targets.add(str(row[target_surface]))
            episodes.append(
                {
                    "episode_id": len(episodes),
                    "direction": direction,
                    "cell": list(cell),
                    "queries": [
                        {
                            "surface": str(row[query_surface]),
                            "entity": str(row[query_entity]),
                        }
                        for row in group
                    ],
                    "targets": [
                        {
                            "surface": str(row[target_surface]),
                            "entity": str(row[target_entity_name]),
                        }
                        for row in group
                    ],
                    "aligned_mapping": list(range(EPISODE_WIDTH)),
                    "heldout_support": [
                        int(row["heldout_support"]) for row in group
                    ],
                    "train_exact_support": [
                        int(row["train_exact_support"]) for row in group
                    ],
                }
            )
        if len(episodes) >= MAX_EPISODES_PER_DIRECTION:
            break
    return episodes


def random_derangement(
    rng: random.Random,
    width: int,
) -> list[int]:
    while True:
        mapping = list(range(width))
        rng.shuffle(mapping)
        if all(index != value for index, value in enumerate(mapping)):
            return mapping


def build_controls(
    episodes: list[dict[str, Any]],
    direction: str,
) -> list[list[list[int]]]:
    controls: list[list[list[int]]] = []
    for control_index in range(CONTROL_COUNT):
        rng = random.Random(
            SEED
            + control_index * 10_007
            + (0 if direction == "S2O" else 1_000_003)
        )
        controls.append(
            [
                random_derangement(rng, EPISODE_WIDTH)
                for _ in episodes
            ]
        )
    return controls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--compiled", type=Path, default=DEFAULT_COMPILED)
    parser.add_argument("--token-ids", type=Path, default=DEFAULT_TOKEN_IDS)
    parser.add_argument(
        "--token-manifest",
        type=Path,
        default=DEFAULT_TOKEN_MANIFEST,
    )
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    started = time.time()

    paths = {
        "corpus": args.corpus.resolve(),
        "compiled": args.compiled.resolve(),
        "token_ids": args.token_ids.resolve(),
        "token_manifest": args.token_manifest.resolve(),
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    hashes = {
        name: sha256_file(paths[name])
        for name in ("compiled", "token_ids", "token_manifest")
    }
    for name, expected in EXPECTED_SHA256.items():
        if hashes[name] != expected:
            raise AssertionError(
                f"{name} SHA-256 drifted: {hashes[name]} != {expected}"
            )

    compiled = json.loads(
        paths["compiled"].read_text(encoding="utf-8")
    )
    if compiled["verdict"] != "SCORE_BLIND_COMPILE_PASS":
        raise AssertionError("116A score-blind compile is not sealed")
    vocabulary = list(compiled["vocabulary"]["words"])
    vocabulary_set = set(vocabulary)
    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    frequencies = token_frequencies(
        paths["token_ids"], len(vocabulary)
    )

    heldout_counts, heldout_entities, heldout_audit = scan_region(
        paths["corpus"],
        HOLDOUT_START,
        HOLDOUT_END,
        vocabulary_set,
    )
    candidate_pairs = {
        pair
        for pair, entities in heldout_entities.items()
        if not shared_entity_syllable(entities[0], entities[1])
        and int(frequencies[word_to_id[pair[0]]])
        >= MIN_TRAIN_SURFACE_FREQUENCY
        and int(frequencies[word_to_id[pair[1]]])
        >= MIN_TRAIN_SURFACE_FREQUENCY
    }
    train_counts, _, train_audit = scan_region(
        paths["corpus"],
        0,
        TRAIN_END,
        vocabulary_set,
        allowed_pairs=candidate_pairs,
    )
    rows: list[dict[str, Any]] = []
    for subject_surface, object_surface in sorted(candidate_pairs):
        subject_entity, object_entity = heldout_entities[
            (subject_surface, object_surface)
        ]
        train_support = int(
            train_counts[(subject_surface, object_surface)]
        )
        if train_support != 0:
            continue
        rows.append(
            {
                "subject_surface": subject_surface,
                "object_surface": object_surface,
                "subject_entity": subject_entity,
                "object_entity": object_entity,
                "subject_frequency": int(
                    frequencies[word_to_id[subject_surface]]
                ),
                "object_frequency": int(
                    frequencies[word_to_id[object_surface]]
                ),
                "heldout_support": int(
                    heldout_counts[
                        (subject_surface, object_surface)
                    ]
                ),
                "train_exact_support": train_support,
            }
        )

    s2o = build_episodes(rows, "S2O")
    o2s = build_episodes(rows, "O2S")
    controls = {
        "S2O": build_controls(s2o, "S2O"),
        "O2S": build_controls(o2s, "O2S"),
    }
    all_episodes = {"S2O": s2o, "O2S": o2s}
    fixed_points = sum(
        int(slot == mapped)
        for direction in controls.values()
        for control in direction
        for episode_mapping in control
        for slot, mapped in enumerate(episode_mapping)
    )
    cross_root_leaks = 0
    train_seen_selected = 0
    for episodes in all_episodes.values():
        for episode in episodes:
            for query in episode["queries"]:
                for target in episode["targets"]:
                    cross_root_leaks += int(
                        shared_entity_syllable(
                            str(query["entity"]),
                            str(target["entity"]),
                        )
                    )
            train_seen_selected += sum(
                int(value) > 0
                for value in episode["train_exact_support"]
            )

    gates = {
        "heldout_region_exact_50m": (
            HOLDOUT_END - HOLDOUT_START == 50_000_000
        ),
        "unseen_candidate_pairs_ge_1024": len(rows) >= 1_024,
        "s2o_episodes_ge_64": len(s2o) >= MIN_EPISODES_PER_DIRECTION,
        "o2s_episodes_ge_64": len(o2s) >= MIN_EPISODES_PER_DIRECTION,
        "episode_width_exact_8": all(
            len(episode["queries"]) == EPISODE_WIDTH
            and len(episode["targets"]) == EPISODE_WIDTH
            for episodes in all_episodes.values()
            for episode in episodes
        ),
        "control_count_exact_32": all(
            len(controls[direction]) == CONTROL_COUNT
            for direction in controls
        ),
        "control_fixed_points_zero": fixed_points == 0,
        "cross_query_target_root_leaks_zero": cross_root_leaks == 0,
        "selected_train_exact_support_zero": train_seen_selected == 0,
        "field_scores_read_zero": True,
        "human_external_labels_used_zero": True,
    }
    gates["passed"] = all(gates.values())
    result = {
        "code_version": CODE_VERSION,
        "purpose": (
            "Freeze held-out natural Korean S/O event episodes and "
            "derangement controls before reading any packed field score."
        ),
        "claim_boundary": (
            "The particle scanner is a deterministic high-precision surface "
            "heuristic. A pass here proves only that a fair natural binding "
            "evaluation can be formed."
        ),
        "source": {
            "paths": {name: str(path) for name, path in paths.items()},
            "sha256": hashes,
            "corpus_bytes": paths["corpus"].stat().st_size,
            "compiled_field_scores_read": 0,
        },
        "configuration": {
            "train_region": [0, TRAIN_END],
            "holdout_region": [HOLDOUT_START, HOLDOUT_END],
            "minimum_entity_chars": MIN_ENTITY_CHARS,
            "maximum_entity_chars": MAX_ENTITY_CHARS,
            "minimum_train_surface_frequency": (
                MIN_TRAIN_SURFACE_FREQUENCY
            ),
            "episode_width": EPISODE_WIDTH,
            "controls": CONTROL_COUNT,
            "maximum_episodes_per_direction": (
                MAX_EPISODES_PER_DIRECTION
            ),
            "seed": SEED,
            "subject_particles": ["이", "가"],
            "object_particles": ["을", "를"],
            "event_close": ".!?。！？… newline",
        },
        "scan": {
            "heldout": heldout_audit,
            "training_candidate_rescan": train_audit,
            "heldout_candidate_pairs_after_frequency_root": (
                len(candidate_pairs)
            ),
            "unseen_exact_pairs": len(rows),
        },
        "episodes": all_episodes,
        "controls": controls,
        "audit": {
            "s2o_episodes": len(s2o),
            "o2s_episodes": len(o2s),
            "queries": (
                (len(s2o) + len(o2s)) * EPISODE_WIDTH
            ),
            "control_fixed_points": fixed_points,
            "cross_query_target_root_leaks": cross_root_leaks,
            "selected_train_exact_support_nonzero": train_seen_selected,
            "episode_manifest_sha256": canonical_json_sha256(
                all_episodes
            ),
            "control_mappings_sha256": canonical_json_sha256(
                controls
            ),
        },
        "score_blind": {
            "packed_field_values_loaded": 0,
            "xnor_scores_computed": 0,
            "human_external_labels_used": 0,
            "threshold_tuning": False,
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    args.results.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[116B-PREFLIGHT] heldout_pairs={len(heldout_counts):,} "
        f"candidates={len(candidate_pairs):,} "
        f"unseen={len(rows):,} "
        f"episodes=S2O:{len(s2o)}/O2S:{len(o2s)} "
        f"queries={result['audit']['queries']:,} "
        f"passed={gates['passed']}"
    )


if __name__ == "__main__":
    main()
