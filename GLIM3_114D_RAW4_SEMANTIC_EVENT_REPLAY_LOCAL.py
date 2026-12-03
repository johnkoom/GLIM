#!/usr/bin/env python3
"""GLIM3 114D: use frozen raw4 relation signatures for bounded event replay."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104
import GLIM3_114A_FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_LOCAL as a114
import GLIM3_114B_RAW4_GLEOM_RELATION_SEALED_LOCAL as b114
import GLIM3_114C_RAW4_GLEOM_RELATION_SCALE_LOCAL as c114


CODE_VERSION = "GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL"
DEFAULT_CARD = Path("GLIM3_114D_실험카드.md")
DEFAULT_RESULTS = Path("glim3_114d_raw4_semantic_event_replay_results.json")
DEFAULT_114C_RESULTS = Path(
    "glim3_114c_raw4_gleom_relation_scale_results.json"
)

SEED = 114_040_101
EPISODE_WIDTH = 8
CONTROL_REPEATS = 32
EXPECTED_UNDIRECTED_PAIRS = 72
EXPECTED_DIRECTED_PAIRS = 144
EXPECTED_ENDPOINTS = 87
EXPECTED_COMPONENTS = 26
EXPECTED_VOCABULARY_SHA256 = (
    "9defab999d53abb45122901a1419d97ec349ed8e319b8257fdceda77137477d9"
)
EXPECTED_PAIR_LIST_SHA256 = (
    "30ca2496fc098a776e455ecf158eb8a037b253edcc10679717bd6a30c275d3e7"
)

MIN_RELATION_ACCURACY = 0.20
MIN_RELATION_GAP = 0.05

ROLE_PATIENT = 0
ROLE_ACTOR = 1
ENTITY_WORDS = (
    "민준",
    "서준",
    "예준",
    "시윤",
    "주원",
    "하준",
    "지호",
    "준서",
    "지우",
    "민서",
    "서현",
    "지민",
    "하윤",
    "지안",
    "수아",
    "하린",
    "예린",
    "다인",
    "연우",
    "재현",
    "도윤",
    "현우",
    "건우",
    "우진",
    "서윤",
    "채원",
    "유진",
    "은서",
    "가은",
    "나윤",
    "소윤",
    "예은",
)


@dataclass(frozen=True)
class DirectedRelation:
    directed_id: int
    query: str
    target: str
    component: int


@dataclass(frozen=True)
class Episode:
    episode_id: int
    anchor_id: int
    rows: tuple[DirectedRelation, ...]
    controls: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class EventStore:
    relation_word: str
    relation_address: bytes
    actor_address: bytes
    patient_address: bytes


def canonical_pair_hash(pairs: list[tuple[str, str]]) -> str:
    payload = json.dumps(
        pairs, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def decode_exact_word_address(address: bytes) -> str:
    if len(address) < 3:
        raise ValueError("exact word address is too short")
    length = int.from_bytes(address[:2], "little")
    expected_bits = length * a104.glim.TOTAL_BITS
    bits = np.unpackbits(
        np.frombuffer(address[2:], dtype=np.uint8), bitorder="little"
    )[:expected_bits]
    if bits.size != expected_bits:
        raise ValueError("exact word address payload is truncated")
    characters: list[str] = []
    for offset in range(0, expected_bits, a104.glim.TOTAL_BITS):
        frame = "".join(
            "1" if bit else "0"
            for bit in bits[offset : offset + a104.glim.TOTAL_BITS]
        )
        characters.append(a104.glim.decode_syllable(frame))
    return "".join(characters)


def packed_xnor_popcount(left: int, right: int) -> int:
    mask = (1 << c104.SIGNATURE_BITS) - 1
    return c104.SIGNATURE_BITS - ((left ^ right) & mask).bit_count()


def load_114c_result(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("verdict") != "RAW4_GLEOM_RELATION_SCALE_PASS":
        raise RuntimeError("114C source result is not an authorized PASS")
    return result


def source_integrity(
    result_114c: dict[str, Any],
    result_path: Path,
    relation_path: Path,
    inventory_path: Path,
) -> dict[str, Any]:
    checks = {
        "result_file_exists": result_path.is_file(),
        "114c_code_hash_match": result_114c["source"]["code_sha256"]
        == a114.sha256_file(Path(c114.__file__).resolve()),
        "114c_card_hash_match": result_114c["source"]["card_sha256"]
        == a114.sha256_file(Path(c114.DEFAULT_CARD).resolve()),
        "relation_hash_match": result_114c["source"][
            "relation_labels_sha256"
        ]
        == a114.sha256_file(relation_path),
        "inventory_hash_match": result_114c["source"][
            "sense_inventory_sha256"
        ]
        == a114.sha256_file(inventory_path),
        "vocabulary_hash_registered": result_114c[
            "frozen_200m_selection"
        ]["ordered_vocabulary_sha256"]
        == EXPECTED_VOCABULARY_SHA256,
        "selection_registered": result_114c[
            "frozen_200m_selection"
        ]["selection_matches_114b_registered_counts"],
    }
    checks["passed"] = all(checks.values())
    return checks


def frozen_pairs_from_result(
    result_114c: dict[str, Any],
) -> list[tuple[str, str]]:
    pairs = [
        (row["left"], row["right"])
        for row in result_114c["selection"]["raw_valid_pairs"]
    ]
    if len(pairs) != EXPECTED_UNDIRECTED_PAIRS:
        raise AssertionError(f"114C pair count drifted: {len(pairs)}")
    if canonical_pair_hash(pairs) != EXPECTED_PAIR_LIST_SHA256:
        raise AssertionError("114C canonical pair list hash drifted")
    return pairs


def directed_relations(
    pairs: list[tuple[str, str]],
) -> tuple[list[DirectedRelation], dict[str, Any]]:
    words = sorted({word for pair in pairs for word in pair})
    labeled, component_audit = a114.assign_components(words, pairs)
    directed: list[DirectedRelation] = []
    for pair_index, (left, right) in enumerate(pairs):
        component = labeled[2 * pair_index].group
        directed.append(
            DirectedRelation(2 * pair_index, left, right, component)
        )
        directed.append(
            DirectedRelation(2 * pair_index + 1, right, left, component)
        )
    if len(words) != EXPECTED_ENDPOINTS:
        raise AssertionError(f"114C endpoint count drifted: {len(words)}")
    if component_audit["components"] != EXPECTED_COMPONENTS:
        raise AssertionError(
            f"114C component count drifted: {component_audit['components']}"
        )
    return directed, {
        "undirected_pairs": len(pairs),
        "directed_pairs": len(directed),
        "endpoints": len(words),
        **component_audit,
    }


def far_relation(
    query: str,
    target: str,
    known_near: set[frozenset[str]],
) -> bool:
    return (
        query != target
        and a114.root_disjoint(query, target)
        and frozenset((query, target)) not in known_near
    )


def compatible_episode_row(
    selected: list[DirectedRelation],
    candidate: DirectedRelation,
    known_near: set[frozenset[str]],
) -> bool:
    if candidate.component in {row.component for row in selected}:
        return False
    if candidate.query in {row.query for row in selected}:
        return False
    if candidate.target in {row.target for row in selected}:
        return False
    for row in selected:
        if not far_relation(row.query, candidate.target, known_near):
            return False
        if not far_relation(candidate.query, row.target, known_near):
            return False
    return True


def build_derangements(
    width: int, repeats: int, seed: int
) -> tuple[tuple[int, ...], ...]:
    rng = random.Random(seed)
    identity = tuple(range(width))
    mappings: set[tuple[int, ...]] = set()
    attempts = 0
    while len(mappings) < repeats and attempts < repeats * 10_000:
        target = list(identity)
        rng.shuffle(target)
        mapping = tuple(target)
        attempts += 1
        if any(left == right for left, right in zip(identity, mapping)):
            continue
        mappings.add(mapping)
    if len(mappings) != repeats:
        raise RuntimeError(
            f"only built {len(mappings)}/{repeats} episode derangements"
        )
    return tuple(sorted(mappings))


def build_episodes(
    directed: list[DirectedRelation],
    known_near: set[frozenset[str]],
) -> tuple[list[Episode], dict[str, Any]]:
    if len(directed) != EXPECTED_DIRECTED_PAIRS:
        raise AssertionError("directed anchor count drifted")
    episodes: list[Episode] = []
    anchor_counts = [0] * len(directed)
    off_diagonal_near_leaks = 0
    off_diagonal_root_leaks = 0
    query_duplicates = 0
    target_duplicates = 0
    control_fixed_points = 0
    control_multiset_mismatches = 0
    unique_episode_keys: set[tuple[int, ...]] = set()

    for anchor in directed:
        built: list[DirectedRelation] | None = None
        for attempt in range(20_000):
            rng = random.Random(
                SEED + anchor.directed_id * 1_000_003 + attempt * 9_973
            )
            pool = [
                row
                for row in directed
                if row.directed_id != anchor.directed_id
            ]
            rng.shuffle(pool)
            selected = [anchor]
            for candidate in pool:
                if compatible_episode_row(selected, candidate, known_near):
                    selected.append(candidate)
                    if len(selected) == EPISODE_WIDTH:
                        break
            if len(selected) != EPISODE_WIDTH:
                continue
            rng.shuffle(selected)
            key = tuple(row.directed_id for row in selected)
            if key in unique_episode_keys:
                continue
            built = selected
            unique_episode_keys.add(key)
            break
        if built is None:
            raise RuntimeError(
                f"could not build a clean width-{EPISODE_WIDTH} episode "
                f"for anchor {anchor.directed_id}"
            )
        anchor_counts[anchor.directed_id] += 1
        controls = build_derangements(
            EPISODE_WIDTH,
            CONTROL_REPEATS,
            SEED + 70_000 + anchor.directed_id * 131,
        )
        query_words = [row.query for row in built]
        target_words = [row.target for row in built]
        query_duplicates += len(query_words) - len(set(query_words))
        target_duplicates += len(target_words) - len(set(target_words))
        for left_index, row in enumerate(built):
            for right_index, target in enumerate(target_words):
                if left_index == right_index:
                    continue
                off_diagonal_near_leaks += int(
                    frozenset((row.query, target)) in known_near
                )
                off_diagonal_root_leaks += int(
                    not a114.root_disjoint(row.query, target)
                )
        reference = sorted(target_words)
        for mapping in controls:
            control_fixed_points += sum(
                index == mapped for index, mapped in enumerate(mapping)
            )
            control_multiset_mismatches += int(
                sorted(target_words[index] for index in mapping) != reference
            )
        episodes.append(
            Episode(
                episode_id=len(episodes),
                anchor_id=anchor.directed_id,
                rows=tuple(built),
                controls=controls,
            )
        )

    episode_payload = [
        {
            "anchor": episode.anchor_id,
            "rows": [
                (
                    row.directed_id,
                    row.query,
                    row.target,
                    row.component,
                )
                for row in episode.rows
            ],
            "controls": episode.controls,
        }
        for episode in episodes
    ]
    episode_sha256 = hashlib.sha256(
        json.dumps(
            episode_payload, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    audit = {
        "episodes": len(episodes),
        "width": EPISODE_WIDTH,
        "relation_queries": len(episodes) * EPISODE_WIDTH,
        "entity_replay_queries": len(episodes) * EPISODE_WIDTH * 4,
        "directed_anchor_coverage": sum(count > 0 for count in anchor_counts),
        "directed_anchor_count_min": min(anchor_counts),
        "directed_anchor_count_max": max(anchor_counts),
        "unique_episode_keys": len(unique_episode_keys),
        "query_duplicates_within_episode": query_duplicates,
        "target_duplicates_within_episode": target_duplicates,
        "off_diagonal_known_near_leaks": off_diagonal_near_leaks,
        "off_diagonal_root_overlap_leaks": off_diagonal_root_leaks,
        "control_mappings": len(episodes) * CONTROL_REPEATS,
        "control_fixed_points": control_fixed_points,
        "control_endpoint_multiset_mismatches": control_multiset_mismatches,
        "episode_manifest_sha256": episode_sha256,
    }
    return episodes, audit


def rebuild_frozen_raw4(
    corpus_path: Path,
    relation_path: Path,
    inventory_path: Path,
    expected_pairs: list[tuple[str, str]],
) -> tuple[
    a104.ExactWordInterner,
    c104.ExactCandidateSnapshot,
    a114.CompiledContext,
    dict[str, Any],
]:
    frozen = c114.freeze_200m_selection(
        corpus_path, relation_path, inventory_path
    )
    if frozen["vocabulary_sha256"] != EXPECTED_VOCABULARY_SHA256:
        raise AssertionError("pre-graph frozen vocabulary hash drifted")
    print(f"[114D-DATA] reading {c114.COLLISION_CHARS:,} collision chars")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(c114.COLLISION_CHARS)
    if len(text) != c114.COLLISION_CHARS:
        raise RuntimeError("114D collision corpus region is truncated")
    interner, snapshot, graph_audit = c114.build_frozen_snapshot(
        text,
        frozen["sealed_endpoints"],
        frozen["frequencies"],
        frozen["prefix_words"],
        frozen["prefix_boundaries"],
        frozen,
    )
    del text, frozen
    gc.collect()

    print("[114D-COMPILE] rebuilding frozen 114C raw4 signatures")
    out_codes, in_codes, tie_codes = a114.code_triplet(interner, None)
    raw_context = a114.build_compiled_context(
        snapshot, out_codes, in_codes, tie_codes, "raw"
    )
    del out_codes, in_codes, tie_codes
    gc.collect()

    rebuilt_valid_pairs = [
        pair
        for pair in expected_pairs
        if raw_context.valid[interner.word_to_id[pair[0]]]
        and raw_context.valid[interner.word_to_id[pair[1]]]
    ]
    if rebuilt_valid_pairs != expected_pairs:
        missing = [
            pair for pair in expected_pairs if pair not in rebuilt_valid_pairs
        ]
        raise AssertionError(f"114C raw-valid pair set drifted: {missing}")
    if canonical_pair_hash(rebuilt_valid_pairs) != EXPECTED_PAIR_LIST_SHA256:
        raise AssertionError("rebuilt raw-valid pair hash drifted")
    return interner, snapshot, raw_context, graph_audit


def select_unique_top1(
    query_packed: int, target_packed: list[int]
) -> tuple[int | None, list[int]]:
    scores = [
        packed_xnor_popcount(query_packed, target)
        for target in target_packed
    ]
    maximum = max(scores)
    winners = [index for index, score in enumerate(scores) if score == maximum]
    return (winners[0] if len(winners) == 1 else None), scores


def component_bootstrap_binary_gap(
    directed: list[DirectedRelation],
    aligned_by_pair: list[list[int]],
    control_by_pair: list[list[int]],
) -> dict[str, Any]:
    component_gaps: list[float] = []
    for component in sorted({row.component for row in directed}):
        member_ids = [
            row.directed_id for row in directed if row.component == component
        ]
        pair_gaps = []
        for directed_id in member_ids:
            if not aligned_by_pair[directed_id]:
                raise AssertionError("a directed pair received no episode query")
            pair_gaps.append(
                float(np.mean(aligned_by_pair[directed_id]))
                - float(np.mean(control_by_pair[directed_id]))
            )
        component_gaps.append(float(np.mean(pair_gaps)))
    rng = np.random.default_rng(SEED + 90_000)
    boot = np.empty(a114.BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(a114.BOOTSTRAP_REPEATS):
        sample = rng.integers(
            0, len(component_gaps), size=len(component_gaps)
        )
        boot[repeat] = float(np.mean(np.asarray(component_gaps)[sample]))
    return {
        "components": len(component_gaps),
        "directed_pair_first_then_component_equal_weight": True,
        "samples": a114.BOOTSTRAP_REPEATS,
        "mean": float(np.mean(component_gaps)),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "per_component_gap": component_gaps,
    }


def evaluate_event_replay(
    episodes: list[Episode],
    directed: list[DirectedRelation],
    interner: a104.ExactWordInterner,
    raw_context: a114.CompiledContext,
) -> dict[str, Any]:
    aligned_relation: list[int] = []
    control_relation: list[list[int]] = [
        [] for _ in range(CONTROL_REPEATS)
    ]
    predictions: list[int | None] = []
    aligned_by_pair: list[list[int]] = [
        [] for _ in range(len(directed))
    ]
    control_by_pair_all: list[list[list[int]]] = [
        [[] for _ in range(len(directed))]
        for _ in range(CONTROL_REPEATS)
    ]
    packed_xnor_mismatches = 0
    unique_top1 = 0
    score_samples: list[dict[str, Any]] = []

    episode_predictions: list[list[int | None]] = []
    for episode in episodes:
        target_packed = [
            raw_context.packed[interner.word_to_id[row.target]]
            for row in episode.rows
        ]
        predictions_for_episode: list[int | None] = []
        for row_index, row in enumerate(episode.rows):
            query_id = interner.word_to_id[row.query]
            query_packed = raw_context.packed[query_id]
            prediction, scores = select_unique_top1(
                query_packed, target_packed
            )
            predictions_for_episode.append(prediction)
            predictions.append(prediction)
            unique_top1 += int(prediction is not None)
            aligned_ok = int(prediction == row_index)
            aligned_relation.append(aligned_ok)
            aligned_by_pair[row.directed_id].append(aligned_ok)
            for control_index, mapping in enumerate(episode.controls):
                control_ok = int(prediction == mapping[row_index])
                control_relation[control_index].append(control_ok)
                control_by_pair_all[control_index][row.directed_id].append(
                    control_ok
                )
            query_signature = raw_context.signatures[query_id]
            for target_index, target_row in enumerate(episode.rows):
                target_id = interner.word_to_id[target_row.target]
                numpy_score = int(
                    (
                        query_signature
                        == raw_context.signatures[target_id]
                    ).sum()
                )
                packed_xnor_mismatches += int(
                    numpy_score != scores[target_index]
                )
            if len(score_samples) < 24:
                score_samples.append(
                    {
                        "episode": episode.episode_id,
                        "query": row.query,
                        "expected_relation": row.target,
                        "predicted_relation": None
                        if prediction is None
                        else episode.rows[prediction].target,
                        "scores": scores,
                        "correct": bool(aligned_ok),
                    }
                )
        episode_predictions.append(predictions_for_episode)

    total = len(aligned_relation)
    aligned_sum = sum(aligned_relation)
    control_sums = [sum(row) for row in control_relation]
    control_p95_sum = a114.percentile_higher(control_sums, 0.95)
    strongest_control_index = int(np.argmax(control_sums))
    aligned_accuracy = aligned_sum / total
    control_p95 = control_p95_sum / total
    control_max = max(control_sums) / total
    control_by_pair = control_by_pair_all[strongest_control_index]
    bootstrap = component_bootstrap_binary_gap(
        directed, aligned_by_pair, control_by_pair
    )

    replay_total = 0
    replay_correct = 0
    actor_correct = 0
    patient_correct = 0
    actor_total = 0
    patient_total = 0
    inverse_mismatches = 0
    correctly_selected_swap_pairs = 0
    correctly_selected_swap_flips = 0
    event_address_bytes_max = 0
    entity_words_used: set[str] = set()

    for episode, episode_prediction in zip(
        episodes, episode_predictions
    ):
        start = (episode.episode_id * 7) % len(ENTITY_WORDS)
        entities = [
            ENTITY_WORDS[(start + index) % len(ENTITY_WORDS)]
            for index in range(EPISODE_WIDTH * 2)
        ]
        if len(set(entities)) != EPISODE_WIDTH * 2:
            raise AssertionError("episode entity identities are not unique")
        entity_words_used.update(entities)
        outputs_by_swap: dict[tuple[int, int], dict[int, str | None]] = {}
        correct_by_swap: dict[tuple[int, int], dict[int, bool]] = {}
        for swap in (0, 1):
            stores: list[EventStore] = []
            for slot, row in enumerate(episode.rows):
                actor = entities[2 * slot]
                patient = entities[2 * slot + 1]
                if swap:
                    actor, patient = patient, actor
                store = EventStore(
                    relation_word=row.target,
                    relation_address=a104.exact_word_address(row.target),
                    actor_address=a104.exact_word_address(actor),
                    patient_address=a104.exact_word_address(patient),
                )
                stores.append(store)
                event_address_bytes_max = max(
                    event_address_bytes_max,
                    len(store.relation_address)
                    + len(store.actor_address)
                    + len(store.patient_address),
                )
            for row_index, prediction in enumerate(episode_prediction):
                for role in (ROLE_PATIENT, ROLE_ACTOR):
                    replay_total += 1
                    if role == ROLE_ACTOR:
                        actor_total += 1
                    else:
                        patient_total += 1
                    output_address: bytes | None = None
                    if prediction is not None:
                        selected = stores[prediction]
                        output_address = (
                            selected.actor_address
                            if role == ROLE_ACTOR
                            else selected.patient_address
                        )
                    expected_store = stores[row_index]
                    expected_address = (
                        expected_store.actor_address
                        if role == ROLE_ACTOR
                        else expected_store.patient_address
                    )
                    output_text = (
                        None
                        if output_address is None
                        else decode_exact_word_address(output_address)
                    )
                    expected_text = decode_exact_word_address(
                        expected_address
                    )
                    correct = output_address == expected_address
                    replay_correct += int(correct)
                    if role == ROLE_ACTOR:
                        actor_correct += int(correct)
                    else:
                        patient_correct += int(correct)
                    inverse_mismatches += int(
                        output_address is not None
                        and a104.exact_word_address(output_text)
                        != output_address
                    )
                    key = (row_index, role)
                    outputs_by_swap.setdefault(key, {})[swap] = output_text
                    correct_by_swap.setdefault(key, {})[swap] = correct
        for key, outputs in outputs_by_swap.items():
            corrects = correct_by_swap[key]
            if corrects.get(0, False) and corrects.get(1, False):
                correctly_selected_swap_pairs += 1
                correctly_selected_swap_flips += int(
                    outputs.get(0) is not None
                    and outputs.get(1) is not None
                    and outputs[0] != outputs[1]
                )

    address_texts = {
        row.query for row in directed
    } | {row.target for row in directed} | entity_words_used
    address_to_text: dict[bytes, str] = {}
    address_collisions = 0
    address_inverse_mismatches = 0
    for text in sorted(address_texts):
        address = a104.exact_word_address(text)
        prior = address_to_text.setdefault(address, text)
        address_collisions += int(prior != text)
        address_inverse_mismatches += int(
            decode_exact_word_address(address) != text
        )

    relation_accuracy = aligned_accuracy
    entity_accuracy = replay_correct / replay_total
    actor_accuracy = actor_correct / actor_total
    patient_accuracy = patient_correct / patient_total
    swap_flip = (
        correctly_selected_swap_flips / correctly_selected_swap_pairs
        if correctly_selected_swap_pairs
        else 0.0
    )
    return {
        "relation": {
            "queries": total,
            "aligned_correct": aligned_sum,
            "aligned_accuracy": aligned_accuracy,
            "unique_top1_rate": unique_top1 / total,
            "ties_or_abstentions": total - unique_top1,
            "control_accuracies": [
                value / total for value in control_sums
            ],
            "control_p95_accuracy": control_p95,
            "control_max_accuracy": control_max,
            "strongest_control_index": strongest_control_index,
            "aligned_minus_control_p95": aligned_accuracy - control_p95,
            "aligned_minus_control_max": aligned_accuracy - control_max,
            "component_bootstrap_vs_strongest_control": bootstrap,
        },
        "replay": {
            "queries": replay_total,
            "exact_entity_replay_accuracy": entity_accuracy,
            "actor_accuracy": actor_accuracy,
            "patient_accuracy": patient_accuracy,
            "correctly_selected_swap_pairs": correctly_selected_swap_pairs,
            "correctly_selected_swap_flip_rate": swap_flip,
            "inverse_frame_mismatches": inverse_mismatches,
        },
        "integrity": {
            "packed_xnor_mismatches": packed_xnor_mismatches,
            "exact_address_texts": len(address_texts),
            "exact_address_collisions": address_collisions,
            "exact_address_inverse_mismatches": address_inverse_mismatches,
        },
        "efficiency": {
            "episode_width": EPISODE_WIDTH,
            "signature_bits": c104.SIGNATURE_BITS,
            "logical_64bit_popcounts_per_query": EPISODE_WIDTH
            * (c104.SIGNATURE_BITS // 64),
            "event_address_bytes_max_per_slot": event_address_bytes_max,
        },
        "score_samples": score_samples,
        "pair_outcomes": [
            {
                "directed_id": row.directed_id,
                "query": row.query,
                "target": row.target,
                "component": row.component,
                "occurrences": len(aligned_by_pair[row.directed_id]),
                "aligned_accuracy": float(
                    np.mean(aligned_by_pair[row.directed_id])
                ),
                "strongest_control_accuracy": float(
                    np.mean(control_by_pair[row.directed_id])
                ),
            }
            for row in directed
        ],
        "exact_equalities": {
            "entity_equals_relation_accuracy": entity_accuracy
            == relation_accuracy,
            "actor_equals_relation_accuracy": actor_accuracy
            == relation_accuracy,
            "patient_equals_relation_accuracy": patient_accuracy
            == relation_accuracy,
        },
    }


def self_test() -> dict[str, Any]:
    for word in ("한글", "민준", "오두막집"):
        address = a104.exact_word_address(word)
        if decode_exact_word_address(address) != word:
            raise AssertionError("exact word inverse self-test failed")
    controls = build_derangements(EPISODE_WIDTH, CONTROL_REPEATS, SEED)
    if len(controls) != CONTROL_REPEATS:
        raise AssertionError("derangement count self-test failed")
    if any(
        any(index == mapped for index, mapped in enumerate(mapping))
        for mapping in controls
    ):
        raise AssertionError("derangement fixed-point self-test failed")
    if packed_xnor_popcount(0, 0) != c104.SIGNATURE_BITS:
        raise AssertionError("packed XNOR equality self-test failed")
    if packed_xnor_popcount(
        0, (1 << c104.SIGNATURE_BITS) - 1
    ) != 0:
        raise AssertionError("packed XNOR opposite self-test failed")
    return {
        "exact_word_inverse": True,
        "episode_derangements": len(controls),
        "derangement_fixed_points": 0,
        "packed_xnor": True,
    }


def preflight(
    result_114c: dict[str, Any],
    pair_scores: dict[tuple[str, str], Any],
) -> tuple[list[DirectedRelation], list[Episode], dict[str, Any]]:
    known_near = {
        frozenset(pair)
        for pair, score in pair_scores.items()
        if score >= b114.CONTROL_NEAR_SCORE
    }
    pairs = frozen_pairs_from_result(result_114c)
    directed, pair_audit = directed_relations(pairs)
    episodes, episode_audit = build_episodes(directed, known_near)
    return directed, episodes, {
        "pair_selection": pair_audit,
        "episode_manifest": episode_audit,
        "known_near_pairs_ge_one_fourth": len(known_near),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    verification = self_test()
    print(f"[114D-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    korlex_root = Path(args.korlex_root).resolve()
    relation_path = korlex_root / a114.RELATION_RELATIVE
    inventory_path = korlex_root / a114.INVENTORY_RELATIVE
    card_path = Path(args.card).resolve()
    result_114c_path = Path(args.source_114c).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()
    for required in (
        corpus_path,
        relation_path,
        inventory_path,
        card_path,
        result_114c_path,
    ):
        if not required.is_file():
            raise FileNotFoundError(required)

    result_114c = load_114c_result(result_114c_path)
    integrity_114c = source_integrity(
        result_114c, result_114c_path, relation_path, inventory_path
    )
    if not integrity_114c["passed"]:
        raise RuntimeError(f"114C source integrity failed: {integrity_114c}")
    sense_counts, pair_scores, _, label_audit = a114.load_external_labels(
        relation_path, inventory_path
    )
    del sense_counts
    directed, episodes, preflight_audit = preflight(
        result_114c, pair_scores
    )
    print(
        f"[114D-PREFLIGHT] episodes={len(episodes)} "
        f"queries={preflight_audit['episode_manifest']['relation_queries']} "
        f"manifest={preflight_audit['episode_manifest']['episode_manifest_sha256'][:16]}"
    )
    if args.preflight_only:
        return {
            "verification": verification,
            "source_integrity": integrity_114c,
            "preflight": preflight_audit,
        }

    pairs = frozen_pairs_from_result(result_114c)
    interner, snapshot, raw_context, graph_audit = rebuild_frozen_raw4(
        corpus_path, relation_path, inventory_path, pairs
    )
    evaluation = evaluate_event_replay(
        episodes, directed, interner, raw_context
    )
    relation = evaluation["relation"]
    replay = evaluation["replay"]
    integrity = evaluation["integrity"]
    exact_equalities = evaluation["exact_equalities"]
    episode_audit = preflight_audit["episode_manifest"]

    controls_clean = (
        episode_audit["control_fixed_points"] == 0
        and episode_audit["off_diagonal_known_near_leaks"] == 0
        and episode_audit["off_diagonal_root_overlap_leaks"] == 0
        and episode_audit["control_endpoint_multiset_mismatches"] == 0
        and episode_audit["query_duplicates_within_episode"] == 0
        and episode_audit["target_duplicates_within_episode"] == 0
    )
    selection_exact = (
        preflight_audit["pair_selection"]["undirected_pairs"]
        == EXPECTED_UNDIRECTED_PAIRS
        and preflight_audit["pair_selection"]["directed_pairs"]
        == EXPECTED_DIRECTED_PAIRS
        and preflight_audit["pair_selection"]["endpoints"]
        == EXPECTED_ENDPOINTS
        and preflight_audit["pair_selection"]["components"]
        == EXPECTED_COMPONENTS
    )
    episode_geometry_exact = (
        episode_audit["episodes"] == EXPECTED_DIRECTED_PAIRS
        and episode_audit["width"] == EPISODE_WIDTH
        and episode_audit["directed_anchor_coverage"]
        == EXPECTED_DIRECTED_PAIRS
        and episode_audit["directed_anchor_count_min"] == 1
        and episode_audit["directed_anchor_count_max"] == 1
    )
    gates = {
        "authorized_114c_source_integrity": integrity_114c["passed"],
        "frozen_pair_endpoint_component_exact": selection_exact,
        "episode_144_width8_anchor_coverage_exact": episode_geometry_exact,
        "episode_and_control_alignment_clean": controls_clean,
        "unique_top1_relation_accuracy_ge_020": relation[
            "aligned_accuracy"
        ]
        >= MIN_RELATION_ACCURACY,
        "aligned_minus_control_p95_ge_005": relation[
            "aligned_minus_control_p95"
        ]
        >= MIN_RELATION_GAP,
        "component_bootstrap_ci95_low_gt_zero": relation[
            "component_bootstrap_vs_strongest_control"
        ]["ci95_low"]
        > 0,
        "exact_entity_replay_equals_relation_accuracy": exact_equalities[
            "entity_equals_relation_accuracy"
        ],
        "actor_patient_each_equal_relation_accuracy": exact_equalities[
            "actor_equals_relation_accuracy"
        ]
        and exact_equalities["patient_equals_relation_accuracy"],
        "correctly_selected_counterfactual_swap_flip_exact": replay[
            "correctly_selected_swap_flip_rate"
        ]
        == 1.0,
        "inverse_address_and_packed_xnor_mismatch_zero": replay[
            "inverse_frame_mismatches"
        ]
        == 0
        and integrity["exact_address_inverse_mismatches"] == 0
        and integrity["exact_address_collisions"] == 0
        and integrity["packed_xnor_mismatches"] == 0,
        "bounded_o_vk_no_v2_or_persistent_addition": graph_audit[
            "row_max"
        ]
        <= a104.TOP_K,
        "no_learned_float_backward_or_optimizer": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "RAW4_SEMANTIC_EVENT_REPLAY_PASS"
        if gates["passed"]
        else "RAW4_SEMANTIC_EVENT_REPLAY_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "A pass is task-level compositional evidence on the same sealed "
            "KorLex relation set used by 114C: corpus-derived raw4 signatures "
            "can select one of eight semantic event slots and exactly replay "
            "an entity frame address. It is not an independent-label "
            "replication, natural sentence event scanner, coreference result, "
            "unknown-query abstention solution, BPC gain, generation gain, or "
            "101 integration result."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": a114.sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": a114.sha256_file(card_path),
            "source_114c_results": str(result_114c_path),
            "source_114c_results_sha256": a114.sha256_file(
                result_114c_path
            ),
            "corpus": str(corpus_path),
            "corpus_sha256": result_114c["source"]["corpus_sha256"],
            "korlex_root": str(korlex_root),
            "korlex_commit": args.korlex_commit,
            "relation_labels": str(relation_path),
            "relation_labels_sha256": a114.sha256_file(relation_path),
            "sense_inventory": str(inventory_path),
            "sense_inventory_sha256": a114.sha256_file(inventory_path),
            "dependency_104a_sha256": a114.sha256_file(
                Path(a104.__file__).resolve()
            ),
            "dependency_104c_sha256": a114.sha256_file(
                Path(c104.__file__).resolve()
            ),
            "dependency_114a_sha256": a114.sha256_file(
                Path(a114.__file__).resolve()
            ),
            "dependency_114b_sha256": a114.sha256_file(
                Path(b114.__file__).resolve()
            ),
            "dependency_114c_sha256": a114.sha256_file(
                Path(c114.__file__).resolve()
            ),
        },
        "configuration": {
            "seed": SEED,
            "selection_chars": c114.SELECTION_CHARS,
            "collision_observation_chars": c114.COLLISION_CHARS,
            "vocabulary": a104.MAX_VOCAB,
            "top_k_per_direction": a104.TOP_K,
            "raw4_weight": "min(exact_count,15) for count>=2",
            "signature_bits": c104.SIGNATURE_BITS,
            "episode_width": EPISODE_WIDTH,
            "episodes": len(episodes),
            "episode_controls": CONTROL_REPEATS,
            "roles": 2,
            "entity_swaps": 2,
            "tie_policy": "abstain",
        },
        "verification": verification,
        "source_114c_integrity": integrity_114c,
        "external_label_audit": label_audit,
        "preflight": preflight_audit,
        "graph": graph_audit,
        "relation": relation,
        "replay": replay,
        "integrity": integrity,
        "efficiency": {
            **evaluation["efficiency"],
            "signature_storage_bytes": len(interner.words)
            * c104.SIGNATURE_BYTES,
            "exact_address_payload_bytes": interner.address_bytes,
            "outgoing_edges": snapshot.edges,
            "incoming_edges": sum(
                len(row) for row in snapshot.incoming
            ),
            "graph_storage_order": "O(V*K)",
            "signature_storage_order": "O(V)",
            "vocabulary_pair_table_entries": 0,
            "attention_n2": 0,
            "persistent_hidden_or_logit_addition": 0,
            "learned_float_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "runtime_relation_read": (
                "8 candidates x packed 256-bit XNOR+popcount"
            ),
        },
        "score_samples": evaluation["score_samples"],
        "pair_outcomes": evaluation["pair_outcomes"],
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    a114.atomic_json_dump(result, results_path)
    print(
        f"[114D-RESULT] verdict={verdict} "
        f"relation={relation['aligned_accuracy']:.3%} "
        f"control_p95={relation['control_p95_accuracy']:.3%} "
        f"gap={relation['aligned_minus_control_p95']:+.3%} "
        f"bootstrap_low="
        f"{relation['component_bootstrap_vs_strongest_control']['ci95_low']:+.3%} "
        f"replay={replay['exact_entity_replay_accuracy']:.3%}"
    )
    print(f"[114D-SAVED] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(b114.DEFAULT_CORPUS))
    parser.add_argument("--korlex-root", default=str(b114.DEFAULT_KORLEX_ROOT))
    parser.add_argument(
        "--korlex-commit",
        default="d80fc8444e4aff125816820ce652fefb3f1da9ee",
    )
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--source-114c", default=str(DEFAULT_114C_RESULTS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
