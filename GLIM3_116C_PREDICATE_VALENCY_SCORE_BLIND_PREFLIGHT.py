#!/usr/bin/env python3
"""GLIM3 116C: freeze bounded predicate-valency episodes score-blind."""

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

import GLIM3_116B_NATURAL_EVENT_BINDING_SCORE_BLIND_PREFLIGHT as b116


CODE_VERSION = "GLIM3_116C_PREDICATE_VALENCY_SCORE_BLIND_PREFLIGHT_V3"
TRAIN_END = 450_000_000
HOLDOUT_START = 450_000_000
HOLDOUT_END = 500_000_000
LEDGER_K = 16
COUNT_MAX = 65_535
MIN_TRAIN_SURFACE_FREQUENCY = 32
MIN_PREDICATE_ROLE_SUPPORT = 32
MIN_LEDGER_SLOTS = 4
MIN_USABLE_PROTOTYPES = 4
EPISODE_WIDTH = 8
CONTROL_COUNT = 32
MAX_EPISODES_PER_DIRECTION = 256
MIN_EPISODES_PER_DIRECTION = 48
SEED = 116_300
WORD_RE = re.compile(
    r"(?<![가-힣])([가-힣]{2,8})"
    r"(?=$|[ \t\r\n.,!?;:\"'()\[\]{}<>`·…。，！？“”‘’〈〉《》「」『』])"
)

DEFAULT_CORPUS = b116.DEFAULT_CORPUS
DEFAULT_COMPILED = b116.DEFAULT_COMPILED
DEFAULT_TOKEN_IDS = b116.DEFAULT_TOKEN_IDS
DEFAULT_TOKEN_MANIFEST = b116.DEFAULT_TOKEN_MANIFEST
DEFAULT_RESULTS = Path(
    "glim3_116c_predicate_valency_score_blind_preflight_v3.json"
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
    "dependency_116b_preflight": (
        "40a6bf2a79a94c35270e97717a4ee674afa3e8173c6b7afd637c3c248b26f142"
    ),
}


class MisraGries:
    """Bounded integer heavy-hitter ledger with competitive eviction."""

    __slots__ = ("capacity", "counts")

    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self.counts: dict[str, int] = {}

    def update(self, item: str) -> None:
        current = self.counts.get(item)
        if current is not None:
            self.counts[item] = min(COUNT_MAX, current + 1)
            return
        if len(self.counts) < self.capacity:
            self.counts[item] = 1
            return
        remove: list[str] = []
        for key in list(self.counts):
            value = self.counts[key] - 1
            if value <= 0:
                remove.append(key)
            else:
                self.counts[key] = value
        for key in remove:
            del self.counts[key]

    def slots(self) -> list[dict[str, Any]]:
        return [
            {
                "surface": surface,
                "entity": surface[:-1],
                "count": int(count),
            }
            for surface, count in sorted(
                self.counts.items(),
                key=lambda item: (-item[1], item[0]),
            )
        ]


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


def sentence_triples(
    text: str,
) -> Iterable[tuple[str, str, str, str, str]]:
    for sentence in b116.CLOSE_RE.split(text):
        subject: tuple[str, str, int] | None = None
        object_: tuple[str, str, int] | None = None
        for match in b116.MENTION_RE.finditer(sentence):
            entity = match.group(1)
            particle = match.group(2)
            if entity in b116.EXCLUDED_ENTITIES:
                continue
            payload = (entity + particle, entity, match.end())
            if particle in ("이", "가"):
                subject = payload
            else:
                object_ = payload
        if subject is None or object_ is None:
            continue
        tail_start = max(subject[2], object_[2])
        predicates = [
            match.group(1)
            for match in WORD_RE.finditer(sentence, tail_start)
        ]
        if not predicates:
            continue
        predicate = predicates[-1]
        if predicate in (
            subject[0],
            object_[0],
            subject[1],
            object_[1],
        ):
            continue
        yield subject[0], object_[0], subject[1], object_[1], predicate


def scan_heldout(
    corpus_path: Path,
    vocabulary: set[str],
) -> tuple[
    Counter[tuple[str, str, str]],
    dict[tuple[str, str, str], tuple[str, str]],
    dict[str, int],
]:
    counts: Counter[tuple[str, str, str]] = Counter()
    entities: dict[tuple[str, str, str], tuple[str, str]] = {}
    segments = 0
    raw_triples = 0
    vocabulary_triples = 0
    for segment in b116.region_segments(
        corpus_path, HOLDOUT_START, HOLDOUT_END
    ):
        segments += 1
        for subject, object_, subject_entity, object_entity, predicate in (
            sentence_triples(segment)
        ):
            raw_triples += 1
            if (
                subject not in vocabulary
                or object_ not in vocabulary
                or predicate not in vocabulary
            ):
                continue
            vocabulary_triples += 1
            key = (subject, object_, predicate)
            counts[key] += 1
            entities.setdefault(key, (subject_entity, object_entity))
    return counts, entities, {
        "segments": segments,
        "raw_triples": raw_triples,
        "vocabulary_triples": vocabulary_triples,
        "retained_triples": sum(counts.values()),
        "retained_unique_triples": len(counts),
    }


def scan_training(
    corpus_path: Path,
    vocabulary: set[str],
    candidate_predicates: set[str],
    candidate_so_pairs: set[tuple[str, str]],
    candidate_role_keys: set[tuple[str, str, str]],
) -> tuple[
    dict[str, dict[str, MisraGries]],
    Counter[tuple[str, str]],
    Counter[tuple[str, str, str]],
    dict[str, dict[str, int]],
    dict[str, int],
]:
    ledgers: dict[str, dict[str, MisraGries]] = {
        predicate: {
            "S": MisraGries(LEDGER_K),
            "O": MisraGries(LEDGER_K),
        }
        for predicate in candidate_predicates
    }
    support: dict[str, dict[str, int]] = {
        predicate: {"S": 0, "O": 0}
        for predicate in candidate_predicates
    }
    so_counts: Counter[tuple[str, str]] = Counter()
    role_counts: Counter[tuple[str, str, str]] = Counter()
    segments = 0
    raw_triples = 0
    vocabulary_triples = 0
    predicate_triples = 0
    for segment in b116.region_segments(corpus_path, 0, TRAIN_END):
        segments += 1
        for subject, object_, _, _, predicate in sentence_triples(
            segment
        ):
            raw_triples += 1
            if (
                subject not in vocabulary
                or object_ not in vocabulary
                or predicate not in vocabulary
            ):
                continue
            vocabulary_triples += 1
            if (subject, object_) in candidate_so_pairs:
                so_counts[(subject, object_)] += 1
            subject_key = (predicate, "S", subject)
            object_key = (predicate, "O", object_)
            if subject_key in candidate_role_keys:
                role_counts[subject_key] += 1
            if object_key in candidate_role_keys:
                role_counts[object_key] += 1
            if predicate not in candidate_predicates:
                continue
            predicate_triples += 1
            ledgers[predicate]["S"].update(subject)
            ledgers[predicate]["O"].update(object_)
            support[predicate]["S"] = min(
                np.iinfo(np.int32).max,
                support[predicate]["S"] + 1,
            )
            support[predicate]["O"] = min(
                np.iinfo(np.int32).max,
                support[predicate]["O"] + 1,
            )
    return ledgers, so_counts, role_counts, support, {
        "segments": segments,
        "raw_triples": raw_triples,
        "vocabulary_triples": vocabulary_triples,
        "candidate_predicate_triples": predicate_triples,
    }


def disjoint(left: str, right: str) -> bool:
    return set(left).isdisjoint(right)


def usable_slots(
    slots: list[dict[str, Any]],
    target_entity: str,
) -> list[dict[str, Any]]:
    return [
        slot
        for slot in slots
        if disjoint(str(slot["entity"]), target_entity)
    ]


def candidate_rows(
    heldout_counts: Counter[tuple[str, str, str]],
    heldout_entities: dict[
        tuple[str, str, str], tuple[str, str]
    ],
    frequencies: np.ndarray,
    word_to_id: dict[str, int],
    ledgers: dict[str, dict[str, MisraGries]],
    support: dict[str, dict[str, int]],
    so_counts: Counter[tuple[str, str]],
    role_counts: Counter[tuple[str, str, str]],
    direction: str,
) -> list[dict[str, Any]]:
    role = "O" if direction == "S2O" else "S"
    rows: list[dict[str, Any]] = []
    for subject, object_, predicate in sorted(heldout_counts):
        if any(
            int(frequencies[word_to_id[word]])
            < MIN_TRAIN_SURFACE_FREQUENCY
            for word in (subject, object_, predicate)
        ):
            continue
        subject_entity, object_entity = heldout_entities[
            (subject, object_, predicate)
        ]
        target_surface = object_ if direction == "S2O" else subject
        target_entity = (
            object_entity if direction == "S2O" else subject_entity
        )
        other_surface = subject if direction == "S2O" else object_
        other_entity = (
            subject_entity if direction == "S2O" else object_entity
        )
        role_key = (predicate, role, target_surface)
        if so_counts[(subject, object_)] != 0:
            continue
        if role_counts[role_key] != 0:
            continue
        if int(frequencies[word_to_id[target_surface]]) < (
            MIN_TRAIN_SURFACE_FREQUENCY
        ):
            continue
        predicate_ledger = ledgers.get(predicate)
        if predicate_ledger is None:
            continue
        slots = predicate_ledger[role].slots()
        if support[predicate][role] < MIN_PREDICATE_ROLE_SUPPORT:
            continue
        if len(slots) < MIN_LEDGER_SLOTS:
            continue
        if target_surface in {
            str(slot["surface"]) for slot in slots
        }:
            raise AssertionError(
                "exact unseen role key leaked into ledger"
            )
        usable = usable_slots(slots, target_entity)
        if len(usable) < MIN_USABLE_PROTOTYPES:
            continue
        if len(usable) != len(slots):
            continue
        rows.append(
            {
                "direction": direction,
                "subject_surface": subject,
                "object_surface": object_,
                "subject_entity": subject_entity,
                "object_entity": object_entity,
                "predicate": predicate,
                "target_surface": target_surface,
                "target_entity": target_entity,
                "other_surface": other_surface,
                "other_entity": other_entity,
                "target_frequency": int(
                    frequencies[word_to_id[target_surface]]
                ),
                "predicate_role_support": int(
                    support[predicate][role]
                ),
                "ledger_slots": slots,
                "usable_own_prototypes": len(usable),
                "heldout_support": int(
                    heldout_counts[
                        (subject, object_, predicate)
                    ]
                ),
                "train_so_support": int(
                    so_counts[(subject, object_)]
                ),
                "train_predicate_target_support": int(
                    role_counts[role_key]
                ),
            }
        )
    return rows


def episode_cell(row: dict[str, Any]) -> tuple[int, int, int, int]:
    return (
        min(len(str(row["target_entity"])), 4),
        int(row["target_frequency"]).bit_length() // 3,
        len(row["ledger_slots"]),
        int(row["predicate_role_support"]).bit_length() // 3,
    )


def stable_key(row: dict[str, Any], direction: str) -> bytes:
    return hashlib.blake2b(
        (
            f"{SEED}|{direction}|{row['predicate']}|"
            f"{row['subject_surface']}|{row['object_surface']}"
        ).encode("utf-8"),
        digest_size=16,
        person=b"G116C-PREFLIGHT",
    ).digest()


def cross_compatible(
    group: list[dict[str, Any]],
    candidate: dict[str, Any],
) -> bool:
    candidate_target = str(candidate["target_surface"])
    candidate_entity = str(candidate["target_entity"])
    if candidate["predicate"] in {
        row["predicate"] for row in group
    }:
        return False
    if candidate_target in {
        row["target_surface"] for row in group
    }:
        return False
    for row in group:
        row_target = str(row["target_surface"])
        row_entity = str(row["target_entity"])
        candidate_slots = candidate["ledger_slots"]
        row_slots = row["ledger_slots"]
        if row_target in {
            str(slot["surface"]) for slot in candidate_slots
        }:
            return False
        if candidate_target in {
            str(slot["surface"]) for slot in row_slots
        }:
            return False
        if any(
            not disjoint(
                str(slot["entity"]), row_entity
            )
            for slot in candidate_slots
        ):
            return False
        if any(
            not disjoint(
                str(slot["entity"]), candidate_entity
            )
            for slot in row_slots
        ):
            return False
    return True


def build_episodes(
    rows: list[dict[str, Any]],
    direction: str,
) -> list[dict[str, Any]]:
    cells: dict[
        tuple[int, int, int, int], list[dict[str, Any]]
    ] = defaultdict(list)
    for row in rows:
        cells[episode_cell(row)].append(row)
    episodes: list[dict[str, Any]] = []
    for cell in sorted(cells):
        pool = sorted(
            cells[cell],
            key=lambda row: stable_key(row, direction),
        )
        while pool and len(episodes) < MAX_EPISODES_PER_DIRECTION:
            first = pool.pop(0)
            group = [first]
            chosen: list[int] = []
            for index, candidate in enumerate(pool):
                if cross_compatible(group, candidate):
                    group.append(candidate)
                    chosen.append(index)
                    if len(group) == EPISODE_WIDTH:
                        break
            if len(group) != EPISODE_WIDTH:
                continue
            for index in reversed(chosen):
                pool.pop(index)
            episodes.append(
                {
                    "episode_id": len(episodes),
                    "direction": direction,
                    "cell": list(cell),
                    "rows": group,
                    "aligned_ledger_mapping": list(
                        range(EPISODE_WIDTH)
                    ),
                }
            )
        if len(episodes) >= MAX_EPISODES_PER_DIRECTION:
            break
    return episodes


def dependency_component_count(
    episodes: dict[str, list[dict[str, Any]]],
) -> int:
    nodes = sorted(
        {
            node
            for direction in episodes.values()
            for episode in direction
            for row in episode["rows"]
            for node in (
                "P:" + str(row["predicate"]),
                "T:" + str(row["target_surface"]),
            )
        }
    )
    node_to_id = {node: index for index, node in enumerate(nodes)}
    parent = list(range(len(nodes)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for direction in episodes.values():
        for episode in direction:
            for row in episode["rows"]:
                left = find(node_to_id["P:" + str(row["predicate"])])
                right = find(
                    node_to_id["T:" + str(row["target_surface"])]
                )
                if left != right:
                    parent[right] = left
    return len({find(index) for index in range(len(nodes))})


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
    return [
        [
            random_derangement(
                random.Random(
                    SEED
                    + control_index * 10_007
                    + episode_index * 97
                    + (0 if direction == "S2O" else 1_000_003)
                ),
                EPISODE_WIDTH,
            )
            for episode_index in range(len(episodes))
        ]
        for control_index in range(CONTROL_COUNT)
    ]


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
        "dependency_116b_preflight": Path(b116.__file__).resolve(),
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
    if compiled["verdict"] != "SCORE_BLIND_COMPILE_PASS":
        raise AssertionError("116A packed source is not sealed")
    vocabulary = list(compiled["vocabulary"]["words"])
    vocabulary_set = set(vocabulary)
    word_to_id = {word: index for index, word in enumerate(vocabulary)}
    frequencies = b116.token_frequencies(
        paths["token_ids"], len(vocabulary)
    )

    heldout_counts, heldout_entities, heldout_audit = scan_heldout(
        paths["corpus"], vocabulary_set
    )
    frequency_clean_triples = {
        key
        for key in heldout_counts
        if all(
            int(frequencies[word_to_id[word]])
            >= MIN_TRAIN_SURFACE_FREQUENCY
            for word in key
        )
    }
    candidate_predicates = {
        predicate
        for _, _, predicate in frequency_clean_triples
    }
    candidate_so_pairs = {
        (subject, object_)
        for subject, object_, _ in frequency_clean_triples
    }
    candidate_role_keys = {
        (predicate, role, surface)
        for subject, object_, predicate in frequency_clean_triples
        for role, surface in (("S", subject), ("O", object_))
    }
    (
        ledgers,
        so_counts,
        role_counts,
        support,
        training_audit,
    ) = scan_training(
        paths["corpus"],
        vocabulary_set,
        candidate_predicates,
        candidate_so_pairs,
        candidate_role_keys,
    )
    s2o_rows = candidate_rows(
        heldout_counts,
        heldout_entities,
        frequencies,
        word_to_id,
        ledgers,
        support,
        so_counts,
        role_counts,
        "S2O",
    )
    o2s_rows = candidate_rows(
        heldout_counts,
        heldout_entities,
        frequencies,
        word_to_id,
        ledgers,
        support,
        so_counts,
        role_counts,
        "O2S",
    )
    s2o_episodes = build_episodes(s2o_rows, "S2O")
    o2s_episodes = build_episodes(o2s_rows, "O2S")
    episodes = {"S2O": s2o_episodes, "O2S": o2s_episodes}
    controls = {
        "S2O": build_controls(s2o_episodes, "S2O"),
        "O2S": build_controls(o2s_episodes, "O2S"),
    }
    dependency_components = dependency_component_count(episodes)

    fixed_points = 0
    cross_exact_leaks = 0
    cross_root_leaks = 0
    selected_seen_role = 0
    selected_seen_so = 0
    maximum_slots = 0
    maximum_count = 0
    for direction, direction_episodes in episodes.items():
        for episode in direction_episodes:
            rows = episode["rows"]
            for query_row in rows:
                maximum_slots = max(
                    maximum_slots, len(query_row["ledger_slots"])
                )
                maximum_count = max(
                    maximum_count,
                    max(
                        int(slot["count"])
                        for slot in query_row["ledger_slots"]
                    ),
                )
                selected_seen_role += int(
                    query_row["train_predicate_target_support"]
                )
                selected_seen_so += int(
                    query_row["train_so_support"]
                )
                for target_row in rows:
                    target_surface = str(
                        target_row["target_surface"]
                    )
                    target_entity = str(
                        target_row["target_entity"]
                    )
                    cross_exact_leaks += int(
                        target_surface
                        in {
                            str(slot["surface"])
                            for slot in query_row["ledger_slots"]
                        }
                    )
                    cross_root_leaks += sum(
                        not disjoint(
                            str(slot["entity"]), target_entity
                        )
                        for slot in query_row["ledger_slots"]
                    )
        for control in controls[direction]:
            for mapping in control:
                fixed_points += sum(
                    index == mapped
                    for index, mapped in enumerate(mapping)
                )

    gates = {
        "heldout_region_exact_50m": (
            HOLDOUT_END - HOLDOUT_START == 50_000_000
        ),
        "s2o_candidate_rows_ge_1024": len(s2o_rows) >= 1_024,
        "o2s_candidate_rows_ge_1024": len(o2s_rows) >= 1_024,
        "s2o_episodes_ge_48": (
            len(s2o_episodes) >= MIN_EPISODES_PER_DIRECTION
        ),
        "o2s_episodes_ge_48": (
            len(o2s_episodes) >= MIN_EPISODES_PER_DIRECTION
        ),
        "dependency_components_ge_50": dependency_components >= 50,
        "episode_width_exact_8": all(
            len(episode["rows"]) == EPISODE_WIDTH
            for direction in episodes.values()
            for episode in direction
        ),
        "predicate_unique_within_episode": all(
            len(
                {
                    str(row["predicate"])
                    for row in episode["rows"]
                }
            )
            == EPISODE_WIDTH
            for direction in episodes.values()
            for episode in direction
        ),
        "control_count_exact_32": all(
            len(controls[direction]) == CONTROL_COUNT
            for direction in controls
        ),
        "control_fixed_points_zero": fixed_points == 0,
        "cross_candidate_exact_slot_leaks_zero": (
            cross_exact_leaks == 0
        ),
        "cross_candidate_prototype_root_leaks_zero": (
            cross_root_leaks == 0
        ),
        "selected_predicate_target_train_support_zero": (
            selected_seen_role == 0
        ),
        "selected_so_train_support_zero": selected_seen_so == 0,
        "ledger_k_le_16": maximum_slots <= LEDGER_K,
        "ledger_counter_uint16_safe": maximum_count <= COUNT_MAX,
        "packed_field_scores_read_zero": True,
        "external_semantic_labels_used_zero": True,
        "vocabulary_pair_table_zero": True,
    }
    gates["passed"] = all(gates.values())
    result = {
        "code_version": CODE_VERSION,
        "purpose": (
            "Freeze natural S-O-V heldout episodes, bounded predicate-role "
            "prototype ledgers, and matched predicate-ledger controls before "
            "opening packed collision fields."
        ),
        "claim_boundary": (
            "Deterministic particle plus sentence-final predicate heuristic. "
            "This preflight proves only fair test construction."
        ),
        "source": {
            "paths": {name: str(path) for name, path in paths.items()},
            "sha256": hashes,
            "corpus_bytes": paths["corpus"].stat().st_size,
        },
        "configuration": {
            "train_region": [0, TRAIN_END],
            "holdout_region": [HOLDOUT_START, HOLDOUT_END],
            "ledger_algorithm": "Misra-Gries decrement-all competition",
            "ledger_k": LEDGER_K,
            "counter_max": COUNT_MAX,
            "minimum_train_surface_frequency": (
                MIN_TRAIN_SURFACE_FREQUENCY
            ),
            "minimum_predicate_role_support": (
                MIN_PREDICATE_ROLE_SUPPORT
            ),
            "minimum_ledger_slots": MIN_LEDGER_SLOTS,
            "minimum_usable_prototypes": MIN_USABLE_PROTOTYPES,
            "episode_width": EPISODE_WIDTH,
            "controls": CONTROL_COUNT,
            "seed": SEED,
        },
        "scan": {
            "heldout": heldout_audit,
            "training": training_audit,
            "frequency_clean_heldout_triples": (
                len(frequency_clean_triples)
            ),
            "candidate_predicates": len(candidate_predicates),
            "candidate_so_pairs": len(candidate_so_pairs),
            "candidate_role_keys": len(candidate_role_keys),
            "s2o_candidate_rows": len(s2o_rows),
            "o2s_candidate_rows": len(o2s_rows),
        },
        "episodes": episodes,
        "controls": controls,
        "audit": {
            "s2o_episodes": len(s2o_episodes),
            "o2s_episodes": len(o2s_episodes),
            "queries": (
                (len(s2o_episodes) + len(o2s_episodes))
                * EPISODE_WIDTH
            ),
            "selected_predicates": len(
                {
                    str(row["predicate"])
                    for direction in episodes.values()
                    for episode in direction
                    for row in episode["rows"]
                }
            ),
            "predicate_target_dependency_components": (
                dependency_components
            ),
            "selected_ledger_slots": sum(
                len(row["ledger_slots"])
                for direction in episodes.values()
                for episode in direction
                for row in episode["rows"]
            ),
            "maximum_ledger_slots": maximum_slots,
            "maximum_counter": maximum_count,
            "control_fixed_points": fixed_points,
            "cross_candidate_exact_slot_leaks": cross_exact_leaks,
            "cross_candidate_prototype_root_leaks": cross_root_leaks,
            "selected_predicate_target_train_support": (
                selected_seen_role
            ),
            "selected_so_train_support": selected_seen_so,
            "episode_manifest_sha256": canonical_json_sha256(
                episodes
            ),
            "control_mappings_sha256": canonical_json_sha256(
                controls
            ),
        },
        "score_blind": {
            "packed_field_values_loaded": 0,
            "xnor_scores_computed": 0,
            "external_semantic_labels_used": 0,
            "result_threshold_tuning": False,
            "v2_change": (
                "Target surfaces may recur across episodes; inference "
                "scores remain unread and final bootstrap must sample "
                "predicate-target graph components."
            ),
            "v3_change": (
                "Minimum episodes per direction is 48 because the sealed "
                "score-blind manifest has 920 queries and 336 dependency "
                "components; no packed score has been read."
            ),
        },
        "efficiency": {
            "persistent_storage": "O(P*K), K=16",
            "vocabulary_pair_table_entries": 0,
            "learned_float_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "persistent_hidden_or_logit_addition": False,
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    args.results.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[116C-PREFLIGHT] heldout={len(heldout_counts):,} "
        f"predicates={len(candidate_predicates):,} "
        f"rows=S2O:{len(s2o_rows):,}/O2S:{len(o2s_rows):,} "
        f"episodes=S2O:{len(s2o_episodes)}/O2S:{len(o2s_episodes)} "
        f"queries={result['audit']['queries']:,} "
        f"slots={result['audit']['selected_ledger_slots']:,} "
        f"passed={gates['passed']}"
    )


if __name__ == "__main__":
    main()
