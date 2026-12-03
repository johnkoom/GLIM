#!/usr/bin/env python3
"""GLIM3 109A: exact-event argument-pivot binary relation signatures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL as f104
import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as d105
import GLIM3_106A_MULTICONTEXT_TRANSITION_FINGERPRINT_LOCAL as a106
import GLIM3_107A_EXPLICIT_MEANING_EVENT_DELTA_LOCAL as a107
import GLIM3_107B_FROZEN_BINARY_RELATION_KEY_LOCAL as b107


CODE_VERSION = "GLIM3_109A_EXACT_EVENT_ARGUMENT_PIVOT_LOCAL"
DEFAULT_CARD = Path("GLIM3_109A_실험카드.md")
DEFAULT_RESULTS = Path("glim3_109a_exact_event_argument_pivot_results.json")
SEED = 1_091_101
TRAIN_CHARS = 25_000_000
KEY_BITS = 64
ROLE_BITS = 32
Q7_LIMIT = 127
MIN_ATOM_SUPPORT = 8
CONTROL_REPEATS = 32
MAX_PREDICATE_WORDS = 6
MAX_ENTITY_CHARS = 8
MAX_ENDPOINT_WEIGHT = 8
MAX_ATOM_WEIGHT = 8

EVENT_RE = re.compile(
    r"(?<![가-힣])"
    r"(?P<subject>[가-힣]{1,8})(?:은|는|이|가)\s+"
    r"(?P<object>[가-힣]{1,8})(?:을|를)\s+"
    r"(?P<predicate>[가-힣]+(?:\s+[가-힣]+){0,5})\s*"
    r"(?=[.!?。！？\n])"
)
EXCLUDED_ENTITIES = frozenset(
    {
        "나",
        "너",
        "저",
        "우리",
        "너희",
        "그",
        "그녀",
        "그들",
        "누구",
        "무엇",
        "이것",
        "그것",
        "저것",
    }
)


@dataclass(frozen=True)
class Event:
    subject_address: bytes
    object_address: bytes
    predicate: str
    atom_addresses: tuple[bytes, ...]


def sha256_file(path: Path) -> str:
    return b107.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    b107.atomic_json_dump(payload, path)


def predicate_atoms(predicate: str) -> tuple[bytes, ...]:
    words = d105.phrase_words(predicate)
    if not 1 <= len(words) <= MAX_PREDICATE_WORDS:
        return ()
    addresses: list[bytes] = []
    seen: set[bytes] = set()
    for word in words:
        for atom in d105.atom_candidates(word):
            if atom.address not in seen:
                seen.add(atom.address)
                addresses.append(atom.address)
    return tuple(addresses)


def extract_events(text: str) -> tuple[list[Event], dict[str, Any]]:
    events: list[Event] = []
    endpoint_text_by_address: dict[bytes, str] = {}
    atom_text_by_address: dict[bytes, str] = {}
    excluded_pronoun = 0
    empty_atoms = 0
    exact_pair_counts: Counter[tuple[bytes, bytes]] = Counter()
    predicate_counts: Counter[str] = Counter()
    for match in EVENT_RE.finditer(text):
        subject = match.group("subject")
        object_ = match.group("object")
        predicate = match.group("predicate").strip()
        if subject in EXCLUDED_ENTITIES or object_ in EXCLUDED_ENTITIES:
            excluded_pronoun += 1
            continue
        subject_address = a104.exact_word_address(subject)
        object_address = a104.exact_word_address(object_)
        for address, value in (
            (subject_address, subject),
            (object_address, object_),
        ):
            prior = endpoint_text_by_address.setdefault(address, value)
            if prior != value:
                raise AssertionError("exact entity GLIM address collision")
        atoms = predicate_atoms(predicate)
        if not atoms:
            empty_atoms += 1
            continue
        for word in d105.phrase_words(predicate):
            for atom in d105.atom_candidates(word):
                prior = atom_text_by_address.setdefault(atom.address, atom.text)
                if prior != atom.text:
                    raise AssertionError("exact predicate atom GLIM address collision")
        events.append(Event(subject_address, object_address, predicate, atoms))
        exact_pair_counts[(subject_address, object_address)] += 1
        predicate_counts[predicate] += 1
    repeated_pair_events = sum(
        count for count in exact_pair_counts.values() if count >= 2
    )
    return events, {
        "regex_matches": len(events) + excluded_pronoun + empty_atoms,
        "retained_events": len(events),
        "excluded_pronoun_events": excluded_pronoun,
        "empty_atom_events": empty_atoms,
        "unique_entity_addresses": len(endpoint_text_by_address),
        "entity_address_collisions": 0,
        "unique_atom_addresses": len(atom_text_by_address),
        "atom_address_collisions": 0,
        "unique_exact_entity_pairs": len(exact_pair_counts),
        "repeated_exact_pair_events": repeated_pair_events,
        "repeated_exact_pair_fraction": repeated_pair_events / max(len(events), 1),
        "unique_predicate_tails": len(predicate_counts),
        "top_predicates": predicate_counts.most_common(20),
    }


def address_hash_bits(address: bytes, person: bytes) -> np.ndarray:
    digest = hashlib.blake2b(
        address, digest_size=ROLE_BITS // 8, person=person
    ).digest()
    return np.unpackbits(
        np.frombuffer(digest, dtype=np.uint8), bitorder="little"
    ).astype(np.int16) * 2 - 1


def inverse_support_weight(total: int, support: int, maximum: int) -> int:
    raw = int(round(math.log2((total + 1) / (support + 1))))
    return max(1, min(maximum, raw))


def build_atom_keys(
    events: list[Event],
) -> tuple[list[bytes], np.ndarray, np.ndarray, dict[str, Any]]:
    subject_support = Counter(event.subject_address for event in events)
    object_support = Counter(event.object_address for event in events)
    atom_support: Counter[bytes] = Counter()
    for event in events:
        atom_support.update(event.atom_addresses)
    atoms = sorted(atom_support)
    atom_to_id = {address: index for index, address in enumerate(atoms)}
    accumulators = np.zeros((len(atoms), KEY_BITS), dtype=np.int16)
    subject_hashes = {
        address: address_hash_bits(address, b"GLIM109A-S")
        for address in subject_support
    }
    object_hashes = {
        address: address_hash_bits(address, b"GLIM109A-O")
        for address in object_support
    }
    for event in events:
        subject_weight = inverse_support_weight(
            len(events), subject_support[event.subject_address], MAX_ENDPOINT_WEIGHT
        )
        object_weight = inverse_support_weight(
            len(events), object_support[event.object_address], MAX_ENDPOINT_WEIGHT
        )
        delta = np.concatenate(
            (
                subject_weight * subject_hashes[event.subject_address],
                object_weight * object_hashes[event.object_address],
            )
        ).astype(np.int16, copy=False)
        for atom_address in event.atom_addresses:
            atom_id = atom_to_id[atom_address]
            updated = accumulators[atom_id].astype(np.int32) + delta
            accumulators[atom_id] = np.clip(
                updated, -Q7_LIMIT, Q7_LIMIT
            ).astype(np.int16)
    supports = np.asarray([atom_support[address] for address in atoms], dtype=np.int32)
    tie_rows = np.empty((len(atoms), KEY_BITS), dtype=np.bool_)
    for atom_id, address in enumerate(atoms):
        digest = hashlib.blake2b(
            address, digest_size=KEY_BITS // 8, person=b"GLIM109A-TIE"
        ).digest()
        tie_rows[atom_id] = np.unpackbits(
            np.frombuffer(digest, dtype=np.uint8), bitorder="little"
        ).astype(np.bool_, copy=False)
    keys = (accumulators > 0) | ((accumulators == 0) & tie_rows)
    return atoms, supports, keys, {
        "atoms": len(atoms),
        "support_ge_min": int(np.sum(supports >= MIN_ATOM_SUPPORT)),
        "updates": sum(len(event.atom_addresses) for event in events),
        "maximum_atoms_per_event": max(
            (len(event.atom_addresses) for event in events), default=0
        ),
        "accumulator_min": int(accumulators.min(initial=0)),
        "accumulator_max": int(accumulators.max(initial=0)),
        "q7_saturation_fraction": float(np.mean(np.abs(accumulators) == Q7_LIMIT)),
        "raw_key_positive_fraction": float(keys.mean()),
    }


def try_derangement(
    members: list[int], keys: np.ndarray, seed: int
) -> dict[int, int] | None:
    if len(members) < 2:
        return None
    rng = random.Random(seed)
    order = members.copy()
    for _ in range(512):
        rng.shuffle(order)
        shift = rng.randrange(1, len(order))
        mapping = {
            source: order[(index + shift) % len(order)]
            for index, source in enumerate(order)
        }
        if all(
            source != target and not np.array_equal(keys[source], keys[target])
            for source, target in mapping.items()
        ):
            return mapping
    return None


def build_controls(
    atoms: list[bytes], supports: np.ndarray, keys: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for atom_id, support in enumerate(supports):
        if support < MIN_ATOM_SUPPORT:
            continue
        length = 1 if atoms[atom_id][:1] == b"S" else 2
        groups[(f104.frequency_bin(int(support)), length)].append(atom_id)
    accepted: list[tuple[list[int], list[dict[int, int]]]] = []
    dropped = 0
    for group_index, (_, members) in enumerate(sorted(groups.items())):
        local: list[dict[int, int]] = []
        for repeat in range(CONTROL_REPEATS):
            mapping = try_derangement(
                members, keys, SEED + 10_000 * (repeat + 1) + group_index
            )
            if mapping is None:
                local = []
                break
            local.append(mapping)
        if len(local) != CONTROL_REPEATS:
            dropped += len(members)
            continue
        accepted.append((members, local))
    usable = np.asarray(
        sorted(atom_id for members, _ in accepted for atom_id in members),
        dtype=np.int32,
    )
    if len(usable) < 100:
        raise RuntimeError(f"109A usable atom rows too small: {len(usable)}")
    usable_set = set(int(value) for value in usable)
    mappings: list[np.ndarray] = []
    audits: list[dict[str, Any]] = []
    for repeat in range(CONTROL_REPEATS):
        mapping = np.arange(len(atoms), dtype=np.int32)
        for _, local in accepted:
            for source, target in local[repeat].items():
                mapping[source] = target
        mapped = mapping[usable]
        fixed = int(np.sum(mapped == usable))
        same = sum(
            np.array_equal(keys[int(source)], keys[int(target)])
            for source, target in zip(usable, mapped)
        )
        if set(int(value) for value in mapped) != usable_set or fixed or same:
            raise AssertionError("109A control integrity failure")
        support_bin_ok = all(
            f104.frequency_bin(int(supports[int(source)]))
            == f104.frequency_bin(int(supports[int(target)]))
            for source, target in zip(usable, mapped)
        )
        mappings.append(mapping)
        audits.append(
            {
                "repeat": repeat,
                "rows": len(usable),
                "fixed_points": fixed,
                "same_signatures": same,
                "support_log2_bin_preserved": support_bin_ok,
                "coverage_exact_by_bijection": True,
            }
        )
    return usable, mappings, audits, {
        "raw_valid_atoms": int(np.sum(supports >= MIN_ATOM_SUPPORT)),
        "usable_atoms": len(usable),
        "strata": len(groups),
        "accepted_strata": len(accepted),
        "dropped_atoms": dropped,
    }


def phrase_atom_ids(
    phrase: str, atom_to_id: dict[bytes, int], usable: set[int]
) -> tuple[int, ...]:
    output: list[int] = []
    for word in d105.phrase_words(phrase):
        for atom in d105.atom_candidates(word):
            atom_id = atom_to_id.get(atom.address)
            if atom_id is not None and atom_id in usable:
                output.append(atom_id)
    return tuple(output)


def tie_bits(phrase: str) -> np.ndarray:
    digest = hashlib.blake2b(
        phrase.encode("utf-8"), digest_size=KEY_BITS // 8, person=b"GLIM109A-PH"
    ).digest()
    return np.unpackbits(
        np.frombuffer(digest, dtype=np.uint8), bitorder="little"
    ).astype(np.bool_, copy=False)


def build_phrase_keys(
    phrases: list[str],
    atoms: list[bytes],
    supports: np.ndarray,
    atom_keys: np.ndarray,
    usable_ids: np.ndarray,
    mapping: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    atom_to_id = {address: index for index, address in enumerate(atoms)}
    usable = set(int(value) for value in usable_ids)
    total_support = int(supports[usable_ids].sum())
    keys: dict[str, np.ndarray] = {}
    audit: dict[str, dict[str, Any]] = {}
    for phrase in phrases:
        ids = phrase_atom_ids(phrase, atom_to_id, usable)
        accumulator = np.zeros(KEY_BITS, dtype=np.int32)
        for atom_id in ids:
            weight = inverse_support_weight(
                total_support, int(supports[atom_id]), MAX_ATOM_WEIGHT
            )
            accumulator += weight * np.where(
                atom_keys[int(mapping[atom_id])], 1, -1
            )
        key = (accumulator > 0) | ((accumulator == 0) & tie_bits(phrase))
        keys[phrase] = key
        audit[phrase] = {
            "valid": bool(ids),
            "lookup_count": len(ids),
            "unique_atoms": len(set(ids)),
        }
    return keys, audit


def orientation_score(left: np.ndarray, right: np.ndarray) -> float:
    direct = float(np.mean(left == right))
    swapped = np.concatenate((left[ROLE_BITS:], left[:ROLE_BITS]))
    return max(direct, float(np.mean(swapped == right)))


def relation_scorer(
    keys: dict[str, np.ndarray], phrase_audit: dict[str, dict[str, Any]]
) -> Callable[[list[d105.EvaluationRow]], np.ndarray]:
    def score(rows: list[d105.EvaluationRow]) -> np.ndarray:
        output = []
        for row in rows:
            if not (
                phrase_audit[row.event_phrase]["valid"]
                and phrase_audit[row.query_phrase]["valid"]
            ):
                output.append(0.5)
            else:
                output.append(
                    orientation_score(
                        keys[row.event_phrase], keys[row.query_phrase]
                    )
                )
        return np.asarray(output, dtype=np.float64)

    return score


def packed_audit(
    keys: dict[str, np.ndarray], rows: list[d105.EvaluationRow]
) -> dict[str, Any]:
    mismatches = 0
    half_swap_mismatches = 0
    mask = (1 << ROLE_BITS) - 1
    for row in rows:
        left = keys[row.event_phrase]
        right = keys[row.query_phrase]
        reference = int(round(KEY_BITS * orientation_score(left, right)))
        left_word = int.from_bytes(
            np.packbits(left, bitorder="little").tobytes(), "little"
        )
        right_word = int.from_bytes(
            np.packbits(right, bitorder="little").tobytes(), "little"
        )
        direct = KEY_BITS - (left_word ^ right_word).bit_count()
        swapped_word = ((left_word & mask) << ROLE_BITS) | (left_word >> ROLE_BITS)
        swapped = KEY_BITS - (swapped_word ^ right_word).bit_count()
        mismatches += int(reference != max(direct, swapped))
        double_swap = ((swapped_word & mask) << ROLE_BITS) | (
            swapped_word >> ROLE_BITS
        )
        half_swap_mismatches += int(double_swap != left_word)
    return {
        "rows": len(rows),
        "packed_orientation_xnor_mismatches": mismatches,
        "double_half_swap_mismatches": half_swap_mismatches,
    }


def evaluate_system(
    plan: d105.RelationRowPlan,
    semantic_near_rows: list[d105.EvaluationRow],
    atoms: list[bytes],
    supports: np.ndarray,
    atom_keys: np.ndarray,
    usable_ids: np.ndarray,
    mapping: np.ndarray,
) -> dict[str, Any]:
    all_rows = (
        plan.rows_by_split["train"]
        + plan.rows_by_split["dev"]
        + semantic_near_rows
        + [row for rows in plan.lofo_train_rows.values() for row in rows]
    )
    phrases = sorted(
        {phrase for row in all_rows for phrase in (row.event_phrase, row.query_phrase)}
    )
    keys, phrase_audit = build_phrase_keys(
        phrases, atoms, supports, atom_keys, usable_ids, mapping
    )
    scorer = relation_scorer(keys, phrase_audit)
    raw = a106.evaluate_system(plan, scorer)
    threshold = float(raw["sealed_median_threshold"])
    semantic_scores = scorer(semantic_near_rows)
    semantic_labels = np.asarray(
        [row.label for row in semantic_near_rows], dtype=np.int8
    )
    semantic_ba = d105.balanced_accuracy(
        semantic_labels, semantic_scores >= threshold
    )
    dev_rows = plan.rows_by_split["dev"]
    event_valid = np.asarray(
        [phrase_audit[row.event_phrase]["valid"] for row in dev_rows]
    )
    query_valid = np.asarray(
        [phrase_audit[row.query_phrase]["valid"] for row in dev_rows]
    )
    relation_phrases = sorted(
        {
            phrase
            for row in plan.rows_by_split["train"] + dev_rows
            for phrase in (row.event_phrase, row.query_phrase)
        }
    )
    valid_rows = np.stack(
        [keys[phrase] for phrase in relation_phrases if phrase_audit[phrase]["valid"]]
    )
    unique = len(
        {
            np.packbits(row, bitorder="little").tobytes()
            for row in valid_rows
        }
    )
    return {
        "relation": a106.public_evaluation(raw),
        "semantic_near": {
            "rows": len(semantic_near_rows),
            "balanced_accuracy": semantic_ba,
            "positive_score_mean": float(
                semantic_scores[semantic_labels == 1].mean()
            ),
            "negative_score_mean": float(
                semantic_scores[semantic_labels == 0].mean()
            ),
            "mean_score_gap": float(
                semantic_scores[semantic_labels == 1].mean()
                - semantic_scores[semantic_labels == 0].mean()
            ),
        },
        "coverage": {
            "dev_event_valid_fraction": float(event_valid.mean()),
            "dev_query_valid_fraction": float(query_valid.mean()),
            "dev_both_valid_fraction": float((event_valid & query_valid).mean()),
            "valid_relation_phrases": int(len(valid_rows)),
            "relation_phrases": len(relation_phrases),
        },
        "key_quality": {
            "positive_bit_fraction": float(valid_rows.mean()),
            "unique_keys": unique,
            "unique_key_rate": unique / len(valid_rows),
        },
        "packed_audit": packed_audit(keys, dev_rows),
    }


def percentile_higher(values: list[float], percentile: float) -> float:
    return float(np.quantile(np.asarray(values), percentile, method="higher"))


def self_test() -> dict[str, Any]:
    sample = "철수가 영희를 도왔다. 민수는 지수를 좋은 말로 칭찬했다."
    events, audit = extract_events(sample)
    left = np.zeros(KEY_BITS, dtype=np.bool_)
    left[:ROLE_BITS] = True
    right = np.concatenate((left[ROLE_BITS:], left[:ROLE_BITS]))
    return {
        "sample_events": len(events),
        "sample_event_audit": audit,
        "half_swap_orientation_score": orientation_score(left, right),
        "half_swap_roundtrip": bool(
            np.array_equal(
                left,
                np.concatenate((right[ROLE_BITS:], right[:ROLE_BITS])),
            )
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    test = self_test()
    if (
        test["sample_events"] != 2
        or test["half_swap_orientation_score"] != 1.0
        or not test["half_swap_roundtrip"]
    ):
        raise AssertionError(f"109A self-test failed: {test}")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(TRAIN_CHARS)
    if len(text) < TRAIN_CHARS:
        raise RuntimeError("109A corpus shorter than registered horizon")
    events, event_audit = extract_events(text)
    del text
    if len(events) < 10_000:
        raise RuntimeError(f"109A insufficient exact events: {len(events)}")
    atoms, supports, atom_keys, key_build_audit = build_atom_keys(events)
    usable_ids, controls, control_audits, matching_audit = build_controls(
        atoms, supports, atom_keys
    )
    print(
        f"[109A-DATA] events={len(events):,} pairs={event_audit['unique_exact_entity_pairs']:,} "
        f"atoms={len(atoms):,} usable={len(usable_ids):,}"
    )
    plan = d105.build_relation_row_plan(False)
    semantic_near = d105.semantic_near_rows(d105.relation105b.DEV_FAMILIES)
    identity = np.arange(len(atoms), dtype=np.int32)
    aligned = evaluate_system(
        plan,
        semantic_near,
        atoms,
        supports,
        atom_keys,
        usable_ids,
        identity,
    )
    print(
        f"[109A-ALIGNED] train={aligned['relation']['train_lofo']['style_accuracy']['paraphrase']:.3f} "
        f"dev={aligned['relation']['dev']['style_accuracy']['paraphrase']:.3f} "
        f"gap={aligned['relation']['dev']['mean_score_gap']:+.4f} "
        f"near={aligned['semantic_near']['balanced_accuracy']:.3f}"
    )
    control_results: list[dict[str, Any]] = []
    for repeat, mapping in enumerate(controls):
        evaluation = evaluate_system(
            plan,
            semantic_near,
            atoms,
            supports,
            atom_keys,
            usable_ids,
            mapping,
        )
        control_results.append(
            {
                "repeat": repeat,
                "mapping": control_audits[repeat],
                "evaluation": evaluation,
            }
        )
        print(
            f"[109A-CONTROL/{repeat:02d}] dev="
            f"{evaluation['relation']['dev']['style_accuracy']['paraphrase']:.3f} "
            f"gap={evaluation['relation']['dev']['mean_score_gap']:+.4f}"
        )
    control_dev = [
        row["evaluation"]["relation"]["dev"]["style_accuracy"]["paraphrase"]
        for row in control_results
    ]
    control_max = max(control_dev)
    control_p95 = percentile_higher(control_dev, 0.95)
    train_paraphrase = aligned["relation"]["train_lofo"]["style_accuracy"][
        "paraphrase"
    ]
    dev_paraphrase = aligned["relation"]["dev"]["style_accuracy"]["paraphrase"]
    dev_gap = aligned["relation"]["dev"]["mean_score_gap"]
    coverage = aligned["coverage"]
    quality = aligned["key_quality"]
    packed = aligned["packed_audit"]
    gates = {
        "train_lofo_paraphrase_ge_058": train_paraphrase >= 0.58,
        "dev_paraphrase_ge_060": dev_paraphrase >= 0.60,
        "dev_paraphrase_beats_control_max_by_004": dev_paraphrase
        - control_max
        >= 0.04,
        "dev_score_gap_ge_002": dev_gap >= 0.02,
        "semantic_near_ba_ge_060": aligned["semantic_near"]["balanced_accuracy"]
        >= 0.60,
        "dev_event_coverage_ge_090": coverage["dev_event_valid_fraction"]
        >= 0.90,
        "dev_query_coverage_ge_090": coverage["dev_query_valid_fraction"]
        >= 0.90,
        "key_bit_balance": 0.25 <= quality["positive_bit_fraction"] <= 0.75,
        "unique_phrase_key_rate_ge_090": quality["unique_key_rate"] >= 0.90,
        "all_control_fixed_zero": all(
            row["fixed_points"] == 0 for row in control_audits
        ),
        "all_control_same_signature_zero": all(
            row["same_signatures"] == 0 for row in control_audits
        ),
        "exact_entity_address_collision_zero": event_audit[
            "entity_address_collisions"
        ]
        == 0,
        "exact_atom_address_collision_zero": event_audit["atom_address_collisions"]
        == 0,
        "packed_orientation_xnor_mismatch_zero": packed[
            "packed_orientation_xnor_mismatches"
        ]
        == 0,
        "double_half_swap_mismatch_zero": packed["double_half_swap_mismatches"]
        == 0,
        "vocabulary_pair_v2_zero": True,
        "learned_vocabulary_rows_zero": True,
        "backward_optimizer_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "EXACT_EVENT_ARGUMENT_PIVOT_PASS"
        if gates["passed"]
        else "EXACT_EVENT_ARGUMENT_PIVOT_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Natural-corpus exact-argument relation signature probe on reused 105D dev; "
            "no fresh-sealed, 101 integration, BPC, generation, or hardware-speed claim."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
        },
        "configuration": {
            "seed": SEED,
            "train_characters": TRAIN_CHARS,
            "key_bits": KEY_BITS,
            "role_bits": ROLE_BITS,
            "q7_limit": Q7_LIMIT,
            "minimum_atom_support": MIN_ATOM_SUPPORT,
            "controls": CONTROL_REPEATS,
            "maximum_predicate_words": MAX_PREDICATE_WORDS,
            "maximum_entity_characters": MAX_ENTITY_CHARS,
        },
        "self_test": test,
        "data": {
            "events": event_audit,
            "key_build": key_build_audit,
            "matching": matching_audit,
            "control_mappings": control_audits,
        },
        "aligned": aligned,
        "controls": control_results,
        "control_summary": {
            "dev_paraphrase_values": control_dev,
            "dev_paraphrase_max": control_max,
            "dev_paraphrase_p95": control_p95,
            "aligned_minus_max": dev_paraphrase - control_max,
            "aligned_minus_p95": dev_paraphrase - control_p95,
        },
        "gates": gates,
        "complexity": {
            "atom_key_payload_bytes": int(len(usable_ids) * KEY_BITS // 8),
            "event_atom_updates": key_build_audit["updates"],
            "maximum_atom_updates_per_event": key_build_audit[
                "maximum_atoms_per_event"
            ],
            "inference_word_atoms_max": d105.MAX_ATOMS_PER_WORD,
            "inference_phrase_words_max": MAX_PREDICATE_WORDS,
            "inference_score": "2 uint64 XNOR+POPCNT plus max",
            "sequence_attention_n2": 0,
            "vocabulary_pair_v2": 0,
            "learned_vocabulary_rows": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "bind relation signature to 103N finite exact-frame replay"
            if gates["passed"]
            else "close corpus-cooccurrence relation induction; move to explicit event-operation supervision"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[109A-CONTROL-SUMMARY] {result['control_summary']}")
    print(f"[109A-GATES] {gates}")
    print(f"[109A-VERDICT] {verdict}")
    print(f"[109A-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(a107.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
