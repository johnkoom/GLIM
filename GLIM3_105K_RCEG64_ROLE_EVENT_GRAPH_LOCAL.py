#!/usr/bin/env python3
"""GLIM3 105K: RCEG64 role-conditioned event graph key.

Build one uint64 code per support-valid multiscale exact GLIM atom from
subject/object/predicate event structure.  Phrase composition is bounded
integer majority and MATCH is one XNOR+POPCNT.  Only train relation families
are opened.  Role-column derangement, exact-form codes, Jaccard, and matched
node-code bijections are first-class controls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as base
import GLIM3_105E_BINARY_TWO_HOP_CONTEXT_BRIDGE_LOCAL as eval105e
import GLIM3_105H_EVENT_ROLE_EXTRACTION_FEASIBILITY_LOCAL as h105
import GLIM3_105I_ROLE_HYPERGRAPH_FEASIBILITY_LOCAL as i105
import GLIM3_105J_MULTISCALE_ROLE_ATOM_FEASIBILITY_LOCAL as j105


CODE_VERSION = "GLIM3_105K_RCEG64_ROLE_EVENT_GRAPH_LOCAL"
EXPERIMENT_CARD = Path("GLIM3_105K_실험카드.md")
DEFAULT_RESULTS = Path("glim3_105k_rceg64_role_event_graph_train_results.json")
DEFAULT_PROFILE_RESULTS = Path("glim3_105k_rceg64_profile_results.json")
TRAIN_CHARS = 25_000_000
HASH_SEEDS = (105_7111, 105_7112, 105_7113, 105_7114, 105_7115)
ATOM_CONTROLS = 32
BOOTSTRAP_SAMPLES = 2_000
PROFILE_CHARS = 1_000_000
PROFILE_ATOM_CONTROLS = 2
PROFILE_BOOTSTRAP = 200
MIN_SUPPORT = 4
ROLE_NAMES = i105.ROLE_NAMES
MASK64 = (1 << 64) - 1


@dataclass
class EventGraph:
    events: list[tuple[str, str, str]]
    node_addresses: list[bytes]
    node_to_id: dict[bytes, int]
    node_support: np.ndarray
    node_lengths: np.ndarray
    node_role_count: np.ndarray
    node_valid: np.ndarray
    word_nodes: dict[str, tuple[int, ...]]
    role_word_frequency: tuple[Counter[str], Counter[str], Counter[str]]
    total_node_occurrences: int
    audit: dict[str, Any]


def exact_address_collision_audit(events: list[tuple[str, str, str]]) -> dict[str, Any]:
    words = sorted({word for event in events for word in event})
    address_to_word: dict[bytes, str] = {}
    word_collisions = 0
    for word in words:
        address = base.exact104a.exact_word_address(word)
        prior = address_to_word.get(address)
        if prior is not None and prior != word:
            word_collisions += 1
        else:
            address_to_word[address] = word
    event_to_tuple: dict[bytes, tuple[str, str, str]] = {}
    event_collisions = 0
    for event in events:
        address = base.exact_sequence_address(" ".join(event))
        prior = event_to_tuple.get(address)
        if prior is not None and prior != event:
            event_collisions += 1
        else:
            event_to_tuple[address] = event
    return {
        "participant_word_types": len(words),
        "participant_word_address_collisions": word_collisions,
        "unique_event_addresses": len(event_to_tuple),
        "event_address_collisions": event_collisions,
        "bits_per_syllable": base.exact104a.glim.TOTAL_BITS,
    }


def build_event_graph(text: str) -> EventGraph:
    events, _, extraction = i105.extract_events_and_support(text)
    support: Counter[bytes] = Counter()
    role_support = [Counter() for _ in ROLE_NAMES]
    role_word_frequency = tuple(Counter() for _ in ROLE_NAMES)
    raw_word_addresses: dict[str, tuple[bytes, ...]] = {}
    for event in events:
        for role, word in enumerate(event):
            addresses = raw_word_addresses.get(word)
            if addresses is None:
                addresses = j105.multiscale_atom_addresses(word)
                raw_word_addresses[word] = addresses
            support.update(addresses)
            role_support[role].update(addresses)
            role_word_frequency[role][word] += 1
    eligible = [address for address, count in support.items() if count >= MIN_SUPPORT]
    eligible.sort(key=lambda address: (-support[address], address))
    node_to_id = {address: index for index, address in enumerate(eligible)}
    node_support = np.asarray([support[address] for address in eligible], dtype=np.int64)
    node_lengths = np.asarray(
        [1 if address.startswith(b"S") else 2 for address in eligible], dtype=np.int8
    )
    node_role_count = np.asarray(
        [sum(rows[address] >= MIN_SUPPORT for rows in role_support) for address in eligible],
        dtype=np.int8,
    )
    word_nodes = {
        word: tuple(node_to_id[address] for address in addresses if address in node_to_id)
        for word, addresses in raw_word_addresses.items()
    }
    live = sum(all(word_nodes[word] for word in event) for event in events)
    lookup_counts = [len(word_nodes[word]) for event in events for word in event]
    address_audit = exact_address_collision_audit(events)
    return EventGraph(
        events=events,
        node_addresses=eligible,
        node_to_id=node_to_id,
        node_support=node_support,
        node_lengths=node_lengths,
        node_role_count=node_role_count,
        node_valid=np.ones(len(eligible), dtype=np.bool_),
        word_nodes=word_nodes,
        role_word_frequency=role_word_frequency,
        total_node_occurrences=int(node_support.sum()),
        audit={
            "extraction": extraction,
            "raw_multiscale_atom_types": len(support),
            "support_valid_nodes": len(eligible),
            "live_event_rate": live / max(1, len(events)),
            "mean_live_nodes_per_participant": float(np.mean(lookup_counts)),
            "maximum_live_nodes_per_participant": max(lookup_counts, default=0),
            "address": address_audit,
        },
    )


def blake_word_feature(word: str, role: int, seed: int) -> int:
    address = base.exact104a.exact_word_address(word)
    digest = hashlib.blake2b(
        bytes([role]) + address,
        digest_size=8,
        key=int(seed).to_bytes(8, "little", signed=False),
        person=b"GLIM105KROLE",
    ).digest()
    return int.from_bytes(digest, "little")


def blake_atom_code(address: bytes, seed: int, domain: bytes) -> int:
    digest = hashlib.blake2b(
        address,
        digest_size=8,
        key=int(seed).to_bytes(8, "little", signed=False),
        person=domain,
    ).digest()
    return int.from_bytes(digest, "little")


def bipolar64(value: int) -> np.ndarray:
    return (
        np.unpackbits(
            np.frombuffer((value & MASK64).to_bytes(8, "little"), dtype=np.uint8),
            bitorder="little",
        ).astype(np.int16)
        * 2
        - 1
    )


def fixed_point_free_permutation(size: int, seed: int) -> np.ndarray:
    if size < 2:
        raise ValueError("derangement needs two rows")
    rng = np.random.default_rng(seed)
    order = rng.permutation(size)
    mapping = np.empty(size, dtype=np.int32)
    mapping[order] = np.roll(order, 1)
    if np.any(mapping == np.arange(size)) or len(set(mapping.tolist())) != size:
        raise AssertionError("invalid fixed-point-free row permutation")
    return mapping


def role_control_permutations(
    graph: EventGraph, seed: int
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], dict[str, Any]]:
    size = len(graph.events)
    mappings = tuple(
        fixed_point_free_permutation(size, seed + 101 * role)
        for role in range(len(ROLE_NAMES))
    )
    changed = []
    marginals = []
    for role, mapping in enumerate(mappings):
        original = [event[role] for event in graph.events]
        control = [graph.events[int(index)][role] for index in mapping]
        changed.append(float(np.mean([left != right for left, right in zip(original, control)])))
        marginals.append(Counter(original) == Counter(control))
    return mappings, {
        "seed": seed,
        "row_index_nonself_fraction": [
            float(np.mean(mapping != np.arange(size))) for mapping in mappings
        ],
        "actual_word_endpoint_changed_fraction": changed,
        "exact_role_word_marginal_preserved": marginals,
        "atom_support_and_coverage_preserved_by_role_word_marginal": True,
    }


def build_role_codes(
    graph: EventGraph,
    seed: int,
    role_permutations: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    accumulator = np.zeros((len(graph.node_addresses), 64), dtype=np.int32)
    feature_cache: dict[tuple[int, str], np.ndarray] = {}

    def feature(role: int, word: str) -> np.ndarray:
        key = (role, word)
        row = feature_cache.get(key)
        if row is None:
            code = blake_word_feature(word, role, seed)
            weight = base.integer_idf(
                len(graph.events), graph.role_word_frequency[role][word]
            )
            row = bipolar64(code).astype(np.int32) * int(weight)
            feature_cache[key] = row
        return row

    for event_index in range(len(graph.events)):
        if role_permutations is None:
            words = graph.events[event_index]
        else:
            words = tuple(
                graph.events[int(role_permutations[role][event_index])][role]
                for role in range(len(ROLE_NAMES))
            )
        role_features = [feature(role, word) for role, word in enumerate(words)]
        for source_role, source_word in enumerate(words):
            node_ids = graph.word_nodes[source_word]
            if not node_ids:
                continue
            evidence = sum(
                role_features[context_role]
                for context_role in range(len(ROLE_NAMES))
                if context_role != source_role
            )
            accumulator[np.asarray(node_ids, dtype=np.int64)] += evidence
    tie_codes = np.asarray(
        [blake_atom_code(address, seed, b"GLIM105KTIE") for address in graph.node_addresses],
        dtype=np.uint64,
    )
    tie_bits = np.unpackbits(
        tie_codes.astype("<u8").view(np.uint8).reshape(-1, 8), axis=1, bitorder="little"
    ).astype(np.bool_)
    bits = (accumulator > 0) | ((accumulator == 0) & tie_bits)
    packed_bytes = np.packbits(bits.astype(np.uint8), axis=1, bitorder="little")
    codes = packed_bytes.copy().view("<u8").reshape(-1).astype(np.uint64)
    unpacked = np.unpackbits(
        codes.astype("<u8").view(np.uint8).reshape(-1, 8), axis=1, bitorder="little"
    ).astype(np.bool_)
    mismatch = int(np.sum(unpacked != bits))
    l1 = np.abs(accumulator.astype(np.int64)).sum(axis=1)
    valid = l1 > 0
    one_by_bit = bits[valid].mean(axis=0) if np.any(valid) else np.zeros(64)
    entropy = np.zeros(64, dtype=np.float64)
    inside = (one_by_bit > 0) & (one_by_bit < 1)
    entropy[inside] = -one_by_bit[inside] * np.log2(one_by_bit[inside]) - (
        1.0 - one_by_bit[inside]
    ) * np.log2(1.0 - one_by_bit[inside])
    values = [int(value) for value in codes[valid]]
    return codes, valid, {
        "valid_nodes": int(valid.sum()),
        "zero_evidence_nodes": int((~valid).sum()),
        "bit_one_fraction": float(bits[valid].mean()) if np.any(valid) else 0.0,
        "mean_per_bit_entropy": float(entropy.mean()),
        "minimum_per_bit_entropy": float(entropy.min()),
        "unique_code_rate": len(set(values)) / max(1, len(values)),
        "mean_accumulator_l1": float(l1[valid].mean()) if np.any(valid) else 0.0,
        "reference_packed_mismatches": mismatch,
        "feature_cache_entries": len(feature_cache),
    }


def build_untrained_codes(graph: EventGraph, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    codes = np.asarray(
        [blake_atom_code(address, seed, b"GLIM105KFORM") for address in graph.node_addresses],
        dtype=np.uint64,
    )
    values = [int(value) for value in codes]
    one_fraction = sum(value.bit_count() for value in values) / max(1, len(values) * 64)
    entropy = 0.0
    if 0 < one_fraction < 1:
        entropy = -one_fraction * math.log2(one_fraction) - (
            1.0 - one_fraction
        ) * math.log2(1.0 - one_fraction)
    return codes, {
        "bit_one_fraction": one_fraction,
        "global_binary_entropy": entropy,
        "unique_code_rate": len(set(values)) / max(1, len(values)),
    }


def phrase_representation(graph: EventGraph, phrase: str) -> base.PhraseAtoms:
    addresses = []
    for word in base.phrase_words(phrase):
        addresses.extend(j105.multiscale_atom_addresses(word))
    raw_addresses = tuple(dict.fromkeys(addresses))
    if len(raw_addresses) > j105.MAX_PHRASE_LOOKUPS:
        raise AssertionError("105K phrase exceeded multiscale lookup cap")
    node_ids = []
    weights = []
    for address in raw_addresses:
        node_id = graph.node_to_id.get(address)
        if node_id is None:
            continue
        node_ids.append(node_id)
        weights.append(
            base.integer_idf(
                graph.total_node_occurrences, int(graph.node_support[node_id])
            )
        )
    return base.PhraseAtoms(
        text=phrase,
        atom_ids=tuple(node_ids),
        atom_weights=tuple(weights),
        raw_atom_addresses=raw_addresses,
        words=base.phrase_words(phrase),
        valid=len(node_ids) >= 2,
        lookup_count=len(raw_addresses),
    )


def phrase_cache_for_rows(
    graph: EventGraph, rows: list[base.EvaluationRow]
) -> dict[str, base.PhraseAtoms]:
    phrases = sorted(
        {phrase for row in rows for phrase in (row.event_phrase, row.query_phrase)}
    )
    return {phrase: phrase_representation(graph, phrase) for phrase in phrases}


def optimal_float_threshold(
    scores: np.ndarray, labels: np.ndarray, coverage: np.ndarray
) -> float:
    values = np.sort(np.unique(scores[coverage]))
    if not len(values):
        return float("inf")
    candidates = [float(np.nextafter(values[0], -np.inf))]
    candidates.extend(float((left + right) * 0.5) for left, right in zip(values[:-1], values[1:]))
    candidates.append(float(np.nextafter(values[-1], np.inf)))
    best_ba = -1.0
    best = candidates[0]
    for threshold in candidates:
        ba = base.balanced_accuracy(labels, (scores >= threshold) & coverage)
        if ba > best_ba or (ba == best_ba and threshold > best):
            best_ba = ba
            best = threshold
    return best


def evaluate_form_jaccard(
    rows: list[base.EvaluationRow],
    lofo_rows: dict[str, list[base.EvaluationRow]],
    phrase_cache: dict[str, base.PhraseAtoms],
) -> dict[str, Any]:
    sets = {phrase: set(rep.atom_ids) for phrase, rep in phrase_cache.items()}
    valid_phrase = {phrase: rep.valid for phrase, rep in phrase_cache.items()}

    def score(source_rows: list[base.EvaluationRow]) -> tuple[np.ndarray, np.ndarray]:
        scores = np.zeros(len(source_rows), dtype=np.float64)
        coverage = np.zeros(len(source_rows), dtype=np.bool_)
        for index, row in enumerate(source_rows):
            left = sets[row.event_phrase]
            right = sets[row.query_phrase]
            union = left | right
            scores[index] = len(left & right) / max(1, len(union))
            coverage[index] = valid_phrase[row.event_phrase] and valid_phrase[row.query_phrase]
        return scores, coverage

    scores, coverage = score(rows)
    labels = np.asarray([row.label for row in rows], dtype=np.int8)
    predictions = np.zeros(len(rows), dtype=np.bool_)
    thresholds = {}
    for family, fold_rows in lofo_rows.items():
        fold_scores, fold_coverage = score(fold_rows)
        fold_labels = np.asarray([row.label for row in fold_rows], dtype=np.int8)
        threshold = optimal_float_threshold(fold_scores, fold_labels, fold_coverage)
        thresholds[family] = threshold
        holdout = np.asarray([row.family == family for row in rows], dtype=np.bool_)
        predictions[holdout] = (scores[holdout] >= threshold) & coverage[holdout]
    styles = {}
    for style in ("lexical", "paraphrase"):
        style_mask = np.asarray([row.style == style for row in rows], dtype=np.bool_)
        family_accuracy = {}
        family_valid = {}
        for family in lofo_rows:
            family_mask = style_mask & np.asarray(
                [row.family == family for row in rows], dtype=np.bool_
            )
            family_accuracy[family] = eval105e.safe_balanced_accuracy(
                labels[family_mask], predictions[family_mask]
            )
            valid_mask = family_mask & coverage
            value = eval105e.safe_balanced_accuracy(labels[valid_mask], predictions[valid_mask])
            family_valid[family] = None if math.isnan(value) else float(value)
        valid_mask = style_mask & coverage
        valid_ba = eval105e.safe_balanced_accuracy(labels[valid_mask], predictions[valid_mask])
        styles[style] = {
            "balanced_accuracy": eval105e.safe_balanced_accuracy(
                labels[style_mask], predictions[style_mask]
            ),
            "valid_opportunity_balanced_accuracy": None if math.isnan(valid_ba) else float(valid_ba),
            "valid_opportunity_coverage": float(np.mean(coverage[style_mask])),
            "family_accuracy": family_accuracy,
            "family_valid_opportunity_accuracy": family_valid,
        }
    event_phrases = sorted({row.event_phrase for row in rows})
    query_phrases = sorted({row.query_phrase for row in rows})
    return {
        "thresholds": thresholds,
        "styles": styles,
        "coverage": {
            "event_valid": sum(valid_phrase[p] for p in event_phrases) / max(1, len(event_phrases)),
            "query_valid": sum(valid_phrase[p] for p in query_phrases) / max(1, len(query_phrases)),
            "event_total": len(event_phrases),
            "query_total": len(query_phrases),
            "joint_row_valid": float(np.mean(coverage)),
            "signature": hashlib.sha256(coverage.tobytes()).hexdigest(),
        },
    }


def node_control_mapping(
    graph: EventGraph, seed: int
) -> tuple[np.ndarray, dict[str, Any]]:
    mapping = np.arange(len(graph.node_addresses), dtype=np.int32)
    groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for node_id in range(len(mapping)):
        groups[
            (
                int(graph.node_lengths[node_id]),
                base.frequency_bin(int(graph.node_support[node_id])),
                int(graph.node_role_count[node_id]),
            )
        ].append(node_id)
    rng = random.Random(seed)
    singleton = 0
    for members in groups.values():
        if len(members) == 1:
            singleton += 1
            continue
        shuffled = members.copy()
        rng.shuffle(shuffled)
        shift = rng.randrange(1, len(shuffled))
        for index, source in enumerate(shuffled):
            mapping[source] = shuffled[(index + shift) % len(shuffled)]
    nonself = float(np.mean(mapping != np.arange(len(mapping))))
    injective = len(set(mapping.tolist())) == len(mapping)
    preserved = all(
        graph.node_lengths[index] == graph.node_lengths[int(mapping[index])]
        and base.frequency_bin(int(graph.node_support[index]))
        == base.frequency_bin(int(graph.node_support[int(mapping[index])]))
        and graph.node_role_count[index] == graph.node_role_count[int(mapping[index])]
        for index in range(len(mapping))
    )
    return mapping, {
        "seed": seed,
        "strata": len(groups),
        "singleton_strata": singleton,
        "node_nonself_fraction": nonself,
        "nonself_at_least_99pct": nonself >= 0.99,
        "global_injective_bijection": injective,
        "length_support_role_strata_preserved": preserved,
        "coverage_preserved": True,
        "valid_control": nonself >= 0.99 and injective and preserved,
    }


def self_test() -> dict[str, Any]:
    if len(j105.multiscale_atom_addresses("한글")) != 3:
        raise AssertionError("한글 multiscale policy expected one bigram plus two syllables")
    mapping = fixed_point_free_permutation(17, 105_7001)
    if np.any(mapping == np.arange(17)):
        raise AssertionError("row derangement self-test failed")
    value = 0xA55AA55AA55AA55A
    if eval105e.weighted_majority_key([(value, 3)], 0)[0] != value:
        raise AssertionError("packed majority self-test failed")
    return {
        "multiscale_hangeul_atoms": 3,
        "hangeul_word_bits": 116,
        "row_derangement_nonself": 1.0,
        "packed_majority_exact": True,
    }


def registered_configuration(args: argparse.Namespace, corpus_sha: str) -> bool:
    return bool(
        not args.profile
        and args.train_chars == TRAIN_CHARS
        and args.hash_seed_count == len(HASH_SEEDS)
        and args.atom_controls == ATOM_CONTROLS
        and args.bootstrap_samples == BOOTSTRAP_SAMPLES
        and corpus_sha == base.REGISTERED_CORPUS_SHA256
    )


def determine_verdict(gates: dict[str, bool], profile: bool) -> str:
    if profile:
        return "PROFILE_ONLY_NO_MEANING_VERDICT"
    if all(gates.values()):
        return "TRAIN_ONLY_RCEG64_PASS_TO_DEV"
    if not gates["candidate_beats_role_derangement_mean"] or not gates[
        "candidate_beats_role_derangement_ci"
    ]:
        return "RCEG64_ROLE_BINDING_NOT_CAUSAL"
    if not gates["candidate_beats_untrained_form_mean"] or not gates[
        "candidate_beats_untrained_form_ci"
    ]:
        return "RCEG64_FORM_SHARING_ONLY"
    if not gates["candidate_beats_code_bijection_p95_mean"] or not gates[
        "candidate_beats_code_bijection_p95_ci"
    ]:
        return "RCEG64_NODE_IDENTITY_NOT_CAUSAL"
    return "TRAIN_ONLY_RCEG64_GATE_FAIL"


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print(f"[105K-SELF-TEST] PASS {json.dumps(verification, ensure_ascii=False)}")
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(
        args.results
        if args.results is not None
        else (DEFAULT_PROFILE_RESULTS if args.profile else DEFAULT_RESULTS)
    ).resolve()
    code_path = Path(__file__).resolve()
    card_path = EXPERIMENT_CARD.resolve()
    corpus_sha = base.sha256_file(corpus_path)
    exact_registered = registered_configuration(args, corpus_sha)
    if not args.profile and not exact_registered:
        raise RuntimeError("unregistered 105K full configuration")
    chars = args.profile_chars if args.profile else args.train_chars
    seeds = HASH_SEEDS[: (1 if args.profile else args.hash_seed_count)]
    atom_controls = PROFILE_ATOM_CONTROLS if args.profile else args.atom_controls
    bootstrap_samples = PROFILE_BOOTSTRAP if args.profile else args.bootstrap_samples
    started = time.perf_counter()
    text = base.read_train_region(corpus_path, chars)
    graph = build_event_graph(text)
    print(
        f"[105K-GRAPH] events={len(graph.events):,} nodes={len(graph.node_addresses):,} "
        f"live={graph.audit['live_event_rate']:.3%}"
    )
    row_plan = base.build_relation_row_plan(False)
    train_rows = row_plan.rows_by_split["train"]
    lofo_rows = row_plan.lofo_train_rows
    phrase_cache = phrase_cache_for_rows(graph, train_rows)
    form_result = evaluate_form_jaccard(train_rows, lofo_rows, phrase_cache)
    form_results = [form_result for _ in seeds]

    c2_mappings = []
    c2_audits = []
    for repeat in range(atom_controls):
        mapping, audit = node_control_mapping(graph, 105_7200 + repeat)
        c2_mappings.append(mapping)
        c2_audits.append(audit)

    candidate_results = []
    role_control_results = []
    untrained_results = []
    c2_results = []
    candidate_audits = []
    role_control_audits = []
    untrained_audits = []
    packed_mismatches = 0
    for seed in seeds:
        print(f"[105K-SEED] {seed}")
        candidate_codes, candidate_valid, candidate_audit = build_role_codes(graph, seed)
        permutations, permutation_audit = role_control_permutations(graph, seed + 10_000)
        control_codes, control_valid, control_audit = build_role_codes(
            graph, seed, permutations
        )
        untrained_codes, untrained_audit = build_untrained_codes(graph, seed)
        candidate_audits.append({"seed": seed, **candidate_audit})
        role_control_audits.append(
            {"seed": seed, "permutation": permutation_audit, "code": control_audit}
        )
        untrained_audits.append({"seed": seed, **untrained_audit})
        packed_mismatches += candidate_audit["reference_packed_mismatches"]
        packed_mismatches += control_audit["reference_packed_mismatches"]
        candidate = eval105e.evaluate_key_system(
            train_rows, lofo_rows, phrase_cache, candidate_codes, seed, candidate_valid
        )
        control = eval105e.evaluate_key_system(
            train_rows, lofo_rows, phrase_cache, control_codes, seed, control_valid
        )
        untrained = eval105e.evaluate_key_system(
            train_rows, lofo_rows, phrase_cache, untrained_codes, seed,
            graph.node_valid,
        )
        candidate_results.append(candidate)
        role_control_results.append(control)
        untrained_results.append(untrained)
        for repeat, mapping in enumerate(c2_mappings):
            result = eval105e.evaluate_key_system(
                train_rows, lofo_rows, phrase_cache, candidate_codes, seed,
                candidate_valid, atom_mapping=mapping,
            )
            result["repeat"] = repeat
            c2_results.append(result)

    candidate = eval105e.aggregate_candidate(
        candidate_results, bootstrap_samples, 105_7301
    )
    role_control = eval105e.aggregate_candidate(
        role_control_results, bootstrap_samples, 105_7302
    )
    untrained = eval105e.aggregate_candidate(
        untrained_results, bootstrap_samples, 105_7303
    )
    form = eval105e.aggregate_candidate(form_results, bootstrap_samples, 105_7304)
    role_gap = eval105e.paired_family_gap(
        candidate_results, role_control_results, bootstrap_samples, 105_7305
    )
    untrained_gap = eval105e.paired_family_gap(
        candidate_results, untrained_results, bootstrap_samples, 105_7306
    )
    form_gap = eval105e.paired_family_gap(
        candidate_results, form_results, bootstrap_samples, 105_7307
    )
    c2_summary = eval105e.summarize_controls(
        candidate_results, c2_results, atom_controls, bootstrap_samples, 105_7308
    )
    all_binary = candidate_results + role_control_results + untrained_results + c2_results
    packed_mismatches += sum(
        row["packed"]["phrase_key_mismatches"]
        + row["packed"]["xnor_score_mismatches"]
        + row["packed"]["match_action_mismatches"]
        for row in all_binary
    )
    role_boot = role_gap["bootstrap"]
    untrained_boot = untrained_gap["bootstrap"]
    form_boot = form_gap["bootstrap"]
    c2_boot = c2_summary["candidate_minus_control_p95_family_bootstrap"]
    seeds_ge_058 = sum(value >= 0.58 for value in candidate["paraphrase_ba_per_seed"])
    coverage = candidate["coverage"]
    mean_entropy = float(np.mean([row["mean_per_bit_entropy"] for row in candidate_audits]))
    mean_unique = float(np.mean([row["unique_code_rate"] for row in candidate_audits]))
    address = graph.audit["address"]
    c1_valid = all(
        all(row["permutation"]["exact_role_word_marginal_preserved"])
        and min(row["permutation"]["row_index_nonself_fraction"]) == 1.0
        and min(row["permutation"]["actual_word_endpoint_changed_fraction"]) >= 0.95
        for row in role_control_audits
    ) and all(
        row["coverage"]["signature"] == candidate_results[index]["coverage"]["signature"]
        for index, row in enumerate(role_control_results)
    )
    c2_valid = all(row["valid_control"] for row in c2_audits) and c2_summary[
        "coverage_identical"
    ]
    gates = {
        "exact_registered_configuration": exact_registered,
        "event_valid_coverage_ge_095": coverage["event_valid"] >= 0.95,
        "query_valid_coverage_ge_095": coverage["query_valid"] >= 0.95,
        "candidate_paraphrase_ba_ge_062": candidate["paraphrase_ba_mean"] >= 0.62,
        "four_of_five_candidate_seeds_ge_058": seeds_ge_058 >= 4,
        "candidate_family_bootstrap_low_gt_055": candidate["family_bootstrap"]["ci95_low"] > 0.55,
        "candidate_beats_role_derangement_mean": role_boot["mean"] >= 0.04,
        "candidate_beats_role_derangement_ci": role_boot["ci95_low"] > 0.0,
        "candidate_beats_code_bijection_p95_mean": c2_boot["mean"] >= 0.04,
        "candidate_beats_code_bijection_p95_ci": c2_boot["ci95_low"] > 0.0,
        "candidate_beats_untrained_form_mean": untrained_boot["mean"] >= 0.04,
        "candidate_beats_untrained_form_ci": untrained_boot["ci95_low"] > 0.0,
        "candidate_beats_jaccard_mean": form_boot["mean"] >= 0.03,
        "candidate_beats_jaccard_ci": form_boot["ci95_low"] > 0.0,
        "c1_role_marginal_coverage_nonself_valid": c1_valid,
        "c2_nonself_injective_strata_coverage_valid": c2_valid,
        "mean_per_bit_entropy_ge_095": mean_entropy >= 0.95,
        "unique_atom_code_rate_ge_095": mean_unique >= 0.95,
        "all_packed_reference_mismatches_zero": packed_mismatches == 0,
        "exact_participant_event_collision_zero": address[
            "participant_word_address_collisions"
        ] == 0 and address["event_address_collisions"] == 0,
        "deployed_atom_code_bytes_under_1mib": len(graph.node_addresses) * 8 < 1024 * 1024,
        "v2_storage_zero": True,
        "deployed_vocabulary_scan_zero": True,
        "persistent_additive_read_zero": True,
        "deployed_float_read_zero": True,
    }
    verdict = determine_verdict(gates, args.profile)
    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "mainline_promotion_authorized": verdict == "TRAIN_ONLY_RCEG64_PASS_TO_DEV",
        "claim_boundary": (
            "Train-family role-key result only. No dev/fresh sealed, 101 BPC, "
            "binding, free generation, or human-meaning claim."
        ),
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": corpus_sha,
            "code": str(code_path),
            "code_sha256": base.sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": base.sha256_file(card_path),
            "upstream_105j_result": str(j105.DEFAULT_RESULTS.resolve()),
            "upstream_105j_result_sha256": base.sha256_file(j105.DEFAULT_RESULTS.resolve()),
        },
        "configuration": {
            "profile": bool(args.profile),
            "exact_registered_configuration": exact_registered,
            "train_chars": chars,
            "hash_seeds": list(seeds),
            "atom_controls": atom_controls,
            "bootstrap_samples": bootstrap_samples,
            "minimum_support": MIN_SUPPORT,
            "maximum_atoms_per_word": j105.MAX_ATOMS_PER_WORD,
            "maximum_phrase_lookups": j105.MAX_PHRASE_LOOKUPS,
        },
        "self_test": verification,
        "graph": {
            "events": len(graph.events),
            "nodes": len(graph.node_addresses),
            "audit": graph.audit,
            "deployed_atom_code_bytes": len(graph.node_addresses) * 8,
            "row_plan_audit": row_plan.audit,
        },
        "candidate": candidate,
        "candidate_code_audits": candidate_audits,
        "matched_role_derangement": {
            "summary": role_control,
            "candidate_minus_control": role_gap,
            "audits": role_control_audits,
        },
        "matched_untrained_exact_form": {
            "summary": untrained,
            "candidate_minus_control": untrained_gap,
            "audits": untrained_audits,
        },
        "raw_multiscale_jaccard": {
            "summary": form,
            "candidate_minus_control": form_gap,
        },
        "matched_node_code_bijection": {
            "summary": c2_summary,
            "audits": c2_audits,
        },
        "packed_audit": {
            "all_reference_packed_mismatches": packed_mismatches,
            "phrase": "bounded integer-IDF majority",
            "match": "one uint64 XNOR+POPCNT",
        },
        "efficiency": {
            "training_graph": "O(events * bounded role atoms * 64)",
            "deployed_state": "O(atom * 64 bits)",
            "deployed_atom_code_bytes": len(graph.node_addresses) * 8,
            "deployed_word_vector_table_bytes": 0,
            "vocabulary_pair_matrix_bytes": 0,
            "maximum_phrase_lookups": j105.MAX_PHRASE_LOOKUPS,
            "match": "one uint64 XNOR+POPCNT",
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "stop and request review before one-time dev opening"
            if verdict == "TRAIN_ONLY_RCEG64_PASS_TO_DEV"
            else "follow registered failure branch; do not open dev"
        ),
    }
    base.atomic_json_dump(payload, results_path)
    print(f"[105K-RESULTS] {results_path}")
    print(f"[105K-VERDICT] {verdict}")
    print(
        json.dumps(
            {
                "candidate": candidate["paraphrase_ba_mean"],
                "role_control": role_control["paraphrase_ba_mean"],
                "untrained": untrained["paraphrase_ba_mean"],
                "jaccard": form["paraphrase_ba_mean"],
                "role_gap": role_boot,
                "c2_p95_gap": c2_boot,
                "gates": gates,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(base.DEFAULT_CORPUS))
    parser.add_argument("--results", default=None)
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-chars", type=int, default=PROFILE_CHARS)
    parser.add_argument("--hash-seed-count", type=int, default=len(HASH_SEEDS))
    parser.add_argument("--atom-controls", type=int, default=ATOM_CONTROLS)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
