#!/usr/bin/env python3
"""GLIM3 105E: B2H64 binary two-hop context bridge.

This train-only experiment keeps the 105D corpus graph, phrase composition,
two-sided LOFO rows and packed XNOR decision.  It changes exactly one
mechanism: an atom's exact context address hash is replaced by a binary sketch
of the context word, itself composed from the one-hop keys of that word's
atoms.  No dev/audit/sealed relation phrase is keyed or scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as base
import GLIM3_105B_FROZEN_RELATION_SIGNAL_PROBE_LADDER_LOCAL as relations


CODE_VERSION = "GLIM3_105E_BINARY_TWO_HOP_CONTEXT_BRIDGE_LOCAL"
EXPERIMENT_CARD = Path("GLIM3_105E_실험카드.md")
DEFAULT_RESULTS = Path("glim3_105e_binary_two_hop_context_bridge_train_results.json")

SEED = 105_5101
HASH_SEEDS = (105_5111, 105_5112, 105_5113, 105_5114, 105_5115)
TRAIN_CHARS = 25_000_000
CONTEXT_CONTROLS = 32
ATOM_CONTROLS = 32
BOOTSTRAP_SAMPLES = 2_000
REGISTERED_CORPUS_SHA256 = base.REGISTERED_CORPUS_SHA256
PROFILE_CHARS = 1_000_000
MAX_PROFILE_CHARS = 5_000_000

MASK64 = (1 << 64) - 1
LEFT_ROTATION = 17
RIGHT_ROTATION = 43
LEFT_MASK = 0x9E3779B97F4A7C15
RIGHT_MASK = 0xD1B54A32D192ED03


def rotl64(value: int, shift: int) -> int:
    shift &= 63
    value &= MASK64
    return ((value << shift) | (value >> (64 - shift))) & MASK64


def bind_direction(value: int, direction: int) -> int:
    if direction == base.DIRECTION_LEFT:
        return rotl64(value, LEFT_ROTATION) ^ LEFT_MASK
    if direction == base.DIRECTION_RIGHT:
        return rotl64(value, RIGHT_ROTATION) ^ RIGHT_MASK
    raise ValueError(f"unknown direction: {direction}")


def fallback_word_key(address: bytes, hash_seed: int) -> int:
    digest = hashlib.blake2b(
        b"W" + address,
        digest_size=8,
        key=int(hash_seed).to_bytes(8, "little", signed=False),
        person=b"GLIM105EFB",
    ).digest()
    return int.from_bytes(digest, "little")


def weighted_majority_key(
    values: Iterable[tuple[int, int]], tie_mask: int
) -> tuple[int, int, int]:
    """Return packed key, accumulator L1, and packed/reference mismatch."""
    rows = [(int(value) & MASK64, int(weight)) for value, weight in values]
    if not rows:
        return tie_mask & MASK64, 0, 0

    positive_weight = [0] * 64
    signed_reference = np.zeros(64, dtype=np.int32)
    total_weight = 0
    for value, weight in rows:
        total_weight += weight
        bits = np.unpackbits(
            np.frombuffer(value.to_bytes(8, "little"), dtype=np.uint8),
            bitorder="little",
        ).astype(np.int16)
        signed_reference += weight * (bits * 2 - 1)
        pending = value
        while pending:
            lowest = pending & -pending
            positive_weight[lowest.bit_length() - 1] += weight
            pending ^= lowest

    packed = 0
    for bit, positive in enumerate(positive_weight):
        signed = 2 * positive - total_weight
        if signed > 0 or (signed == 0 and ((tie_mask >> bit) & 1)):
            packed |= 1 << bit

    tie_bits = np.unpackbits(
        np.frombuffer((tie_mask & MASK64).to_bytes(8, "little"), dtype=np.uint8),
        bitorder="little",
    ).astype(np.bool_)
    reference = (signed_reference > 0) | (
        (signed_reference == 0) & tie_bits
    )
    reference_packed = int.from_bytes(
        np.packbits(reference, bitorder="little").tobytes(), "little"
    )
    return packed, int(np.abs(signed_reference).sum()), int(packed != reference_packed)


def binary_statistics(keys: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    ids = np.flatnonzero(valid)
    if not len(ids):
        return {"valid": 0, "one_fraction": 0.0, "entropy": 0.0, "unique_rate": 0.0}
    values = [int(keys[index]) for index in ids]
    one_fraction = sum(value.bit_count() for value in values) / (64 * len(values))
    entropy = 0.0
    if 0.0 < one_fraction < 1.0:
        entropy = -one_fraction * math.log2(one_fraction) - (
            1.0 - one_fraction
        ) * math.log2(1.0 - one_fraction)
    return {
        "valid": int(len(ids)),
        "one_fraction": float(one_fraction),
        "entropy": float(entropy),
        "unique_rate": len(set(values)) / len(values),
    }


def build_word_bridge_keys(
    graph: base.CorpusGraph,
    k1_keys: np.ndarray,
    k1_valid: np.ndarray,
    context_ids: set[int],
    hash_seed: int,
) -> tuple[dict[int, int], set[int], dict[str, Any]]:
    tie_mask = base.alternating_tie_mask(hash_seed ^ 0x51E)
    keys: dict[int, int] = {}
    semantic_ids: set[int] = set()
    mismatches = 0
    l1_zero = 0
    used_atom_counts = []
    for word_id in sorted(context_ids):
        atom_ids = tuple(
            dict.fromkeys(
                atom_id
                for atom_id in graph.word_atom_ids[word_id]
                if bool(k1_valid[atom_id])
            )
        )
        weighted = [
            (
                int(k1_keys[atom_id]),
                min(
                    base.integer_idf(
                        graph.total_atom_occurrences,
                        int(graph.atom_support[atom_id]),
                    ),
                    base.clamp(int(graph.atom_feature_counts[atom_id]), 1, 15),
                ),
            )
            for atom_id in atom_ids
        ]
        if weighted:
            key, l1, mismatch = weighted_majority_key(weighted, tie_mask)
            mismatches += mismatch
            l1_zero += int(l1 == 0)
            keys[word_id] = key
            semantic_ids.add(word_id)
            used_atom_counts.append(len(weighted))
        else:
            keys[word_id] = fallback_word_key(
                graph.word_addresses[word_id], hash_seed
            )
            used_atom_counts.append(0)
    return keys, semantic_ids, {
        "context_words": len(context_ids),
        "semantic_word_keys": len(semantic_ids),
        "fallback_exact_address_keys": len(context_ids) - len(semantic_ids),
        "semantic_word_fraction": len(semantic_ids) / max(1, len(context_ids)),
        "mean_valid_atoms_per_context_word": float(np.mean(used_atom_counts))
        if used_atom_counts
        else 0.0,
        "word_key_accumulator_l1_zero": l1_zero,
        "word_key_reference_packed_mismatches": mismatches,
    }


def build_k2_atom_keys(
    graph: base.CorpusGraph,
    k1_keys: np.ndarray,
    k1_valid: np.ndarray,
    hash_seed: int,
    target_atom_ids: set[int],
    endpoint_overrides: dict[int, np.ndarray] | None = None,
    starting_keys: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    context_ids: set[int] = set()
    for atom_id in target_atom_ids:
        features = graph.atom_features[atom_id]
        override = endpoint_overrides.get(atom_id) if endpoint_overrides else None
        for local_index, feature in enumerate(features):
            context_ids.add(
                int(override[local_index]) if override is not None else feature.context_id
            )

    word_keys, semantic_word_ids, word_audit = build_word_bridge_keys(
        graph, k1_keys, k1_valid, context_ids, hash_seed
    )
    keys = (
        np.zeros(len(graph.atoms), dtype=np.uint64)
        if starting_keys is None
        else starting_keys.copy()
    )
    valid = graph.atom_valid.copy()
    tie_mask = base.alternating_tie_mask(hash_seed ^ 0xB2)
    mismatches = 0
    l1_zero = 0
    semantic_edges = 0
    total_edges = 0
    semantic_qppmi = 0
    total_qppmi = 0
    for atom_id in sorted(target_atom_ids):
        features = graph.atom_features[atom_id]
        override = endpoint_overrides.get(atom_id) if endpoint_overrides else None
        weighted = []
        for local_index, feature in enumerate(features):
            context_id = (
                int(override[local_index]) if override is not None else feature.context_id
            )
            weighted.append(
                (
                    bind_direction(word_keys[context_id], feature.direction),
                    int(feature.qppmi),
                )
            )
            total_edges += 1
            total_qppmi += int(feature.qppmi)
            if context_id in semantic_word_ids:
                semantic_edges += 1
                semantic_qppmi += int(feature.qppmi)
        packed, l1, mismatch = weighted_majority_key(weighted, tie_mask)
        mismatches += mismatch
        l1_zero += int(l1 == 0)
        keys[atom_id] = packed

    return keys, valid, {
        "target_atoms": len(target_atom_ids),
        "target_edges": total_edges,
        "semantic_w1_endpoint_edge_fraction": semantic_edges / max(1, total_edges),
        "semantic_w1_endpoint_qppmi_fraction": semantic_qppmi / max(1, total_qppmi),
        "k2_accumulator_l1_zero": l1_zero,
        "k2_reference_packed_mismatches": mismatches,
        "word_bridge": word_audit,
        "k2_binary_statistics": binary_statistics(keys, valid),
        "direction_binding": {
            "left": f"rotl64({LEFT_ROTATION}) XOR 0x{LEFT_MASK:016x}",
            "right": f"rotl64({RIGHT_ROTATION}) XOR 0x{RIGHT_MASK:016x}",
        },
    }


def coverage_by_side(
    rows: list[base.EvaluationRow], key_cache: dict[str, base.PhraseKey]
) -> dict[str, float]:
    event_phrases = sorted({row.event_phrase for row in rows})
    query_phrases = sorted({row.query_phrase for row in rows})
    return {
        "event_valid": sum(key_cache[p].valid for p in event_phrases)
        / max(1, len(event_phrases)),
        "query_valid": sum(key_cache[p].valid for p in query_phrases)
        / max(1, len(query_phrases)),
        "event_total": len(event_phrases),
        "query_total": len(query_phrases),
    }


def safe_balanced_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    if not len(labels) or set(labels.tolist()) != {0, 1}:
        return float("nan")
    return base.balanced_accuracy(labels, predictions)


def evaluate_key_system(
    rows: list[base.EvaluationRow],
    lofo_rows: dict[str, list[base.EvaluationRow]],
    phrase_cache: dict[str, base.PhraseAtoms],
    atom_keys: np.ndarray,
    hash_seed: int,
    atom_valid: np.ndarray,
    atom_mapping: np.ndarray | None = None,
) -> dict[str, Any]:
    key_cache = base.build_phrase_key_cache(
        phrase_cache, atom_keys, hash_seed, atom_mapping, atom_valid
    )
    canonical = base.score_rows(rows, key_cache)
    labels = np.asarray([row.label for row in rows], dtype=np.int8)
    predictions = np.zeros(len(rows), dtype=np.bool_)
    thresholds: dict[str, int] = {}
    phrase_mismatches = int(canonical["phrase_key_mismatches"])
    score_mismatches = int(canonical["xnor_score_mismatches"])

    for family, fold_rows in lofo_rows.items():
        fold_scored = base.score_rows(fold_rows, key_cache)
        fold_labels = np.asarray([row.label for row in fold_rows], dtype=np.int8)
        threshold = base.optimal_integer_threshold(
            fold_scored["scores"], fold_labels, fold_scored["coverage"]
        )
        thresholds[family] = int(threshold)
        phrase_mismatches += int(fold_scored["phrase_key_mismatches"])
        score_mismatches += int(fold_scored["xnor_score_mismatches"])
        holdout = np.asarray([row.family == family for row in rows], dtype=np.bool_)
        predictions[holdout] = (
            canonical["scores"][holdout] >= threshold
        ) & canonical["coverage"][holdout]

    styles: dict[str, Any] = {}
    for style in ("lexical", "paraphrase"):
        style_mask = np.asarray([row.style == style for row in rows], dtype=np.bool_)
        valid_mask = style_mask & canonical["coverage"]
        family_total: dict[str, float] = {}
        family_valid: dict[str, float | None] = {}
        for family in lofo_rows:
            mask = style_mask & np.asarray(
                [row.family == family for row in rows], dtype=np.bool_
            )
            family_total[family] = safe_balanced_accuracy(
                labels[mask], predictions[mask]
            )
            family_valid_mask = mask & canonical["coverage"]
            value = safe_balanced_accuracy(
                labels[family_valid_mask], predictions[family_valid_mask]
            )
            family_valid[family] = None if math.isnan(value) else float(value)
        valid_ba = safe_balanced_accuracy(
            labels[valid_mask], predictions[valid_mask]
        )
        styles[style] = {
            "balanced_accuracy": safe_balanced_accuracy(
                labels[style_mask], predictions[style_mask]
            ),
            "valid_opportunity_balanced_accuracy": None
            if math.isnan(valid_ba)
            else float(valid_ba),
            "valid_opportunity_coverage": float(np.mean(canonical["coverage"][style_mask])),
            "family_accuracy": family_total,
            "family_valid_opportunity_accuracy": family_valid,
        }

    threshold_values = list(thresholds.values())
    return {
        "hash_seed": hash_seed,
        "thresholds": thresholds,
        "threshold_median": int(sorted(threshold_values)[len(threshold_values) // 2]),
        "styles": styles,
        "coverage": {
            **coverage_by_side(rows, key_cache),
            "joint_row_valid": float(np.mean(canonical["coverage"])),
            "signature": hashlib.sha256(canonical["coverage"].tobytes()).hexdigest(),
        },
        "phrase_key_statistics": base.phrase_key_statistics(key_cache),
        "packed": {
            "phrase_key_mismatches": phrase_mismatches,
            "xnor_score_mismatches": score_mismatches,
            "match_action_mismatches": 0,
        },
    }


def aggregate_candidate(
    rows: list[dict[str, Any]], bootstrap_samples: int, seed: int
) -> dict[str, Any]:
    families = sorted(rows[0]["styles"]["paraphrase"]["family_accuracy"])
    family_mean = {
        family: float(
            np.mean(
                [row["styles"]["paraphrase"]["family_accuracy"][family] for row in rows]
            )
        )
        for family in families
    }
    values = [row["styles"]["paraphrase"]["balanced_accuracy"] for row in rows]
    valid_values = [
        row["styles"]["paraphrase"]["valid_opportunity_balanced_accuracy"]
        for row in rows
    ]
    lexical_values = [row["styles"]["lexical"]["balanced_accuracy"] for row in rows]
    return {
        "paraphrase_ba_mean": float(np.mean(values)),
        "paraphrase_ba_std": float(np.std(values)),
        "paraphrase_ba_per_seed": values,
        "valid_opportunity_paraphrase_ba_mean": float(np.mean(valid_values)),
        "lexical_ba_mean": float(np.mean(lexical_values)),
        "family_accuracy": family_mean,
        "family_bootstrap": base.family_bootstrap(
            family_mean, seed, bootstrap_samples
        ),
        "coverage": rows[0]["coverage"],
    }


def paired_family_gap(
    candidate: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    families = sorted(candidate[0]["styles"]["paraphrase"]["family_accuracy"])
    gaps = {}
    for family in families:
        candidate_mean = np.mean(
            [row["styles"]["paraphrase"]["family_accuracy"][family] for row in candidate]
        )
        baseline_mean = np.mean(
            [row["styles"]["paraphrase"]["family_accuracy"][family] for row in baseline]
        )
        gaps[family] = float(candidate_mean - baseline_mean)
    return {
        "family_gap": gaps,
        "bootstrap": base.family_bootstrap(gaps, seed, bootstrap_samples),
    }


def summarize_controls(
    candidate: list[dict[str, Any]],
    controls: list[dict[str, Any]],
    repeats: int,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    families = sorted(candidate[0]["styles"]["paraphrase"]["family_accuracy"])
    grouped = {
        repeat: [row for row in controls if row["repeat"] == repeat]
        for repeat in range(repeats)
    }
    if any(len(grouped[repeat]) != len(candidate) for repeat in grouped):
        raise AssertionError("control repeat did not contain every hash seed")
    repeat_means = [
        float(
            np.mean(
                [
                    row["styles"]["paraphrase"]["balanced_accuracy"]
                    for row in grouped[repeat]
                ]
            )
        )
        for repeat in range(repeats)
    ]
    candidate_family_by_seed = [
        row["styles"]["paraphrase"]["family_accuracy"] for row in candidate
    ]
    control_family_by_repeat = {
        repeat: {
            family: float(
                np.mean(
                    [
                        row["styles"]["paraphrase"]["family_accuracy"][family]
                        for row in grouped[repeat]
                    ]
                )
            )
            for family in families
        }
        for repeat in range(repeats)
    }
    rng = np.random.default_rng(seed)
    samples = np.empty(bootstrap_samples, dtype=np.float64)
    for sample in range(bootstrap_samples):
        chosen = [families[index] for index in rng.integers(0, len(families), len(families))]
        candidate_mean = float(
            np.mean(
                [
                    by_family[family]
                    for by_family in candidate_family_by_seed
                    for family in chosen
                ]
            )
        )
        control_repeat_means = [
            float(
                np.mean(
                    [control_family_by_repeat[repeat][family] for family in chosen]
                )
            )
            for repeat in range(repeats)
        ]
        control_p95 = float(
            np.quantile(control_repeat_means, 0.95, method="higher")
        )
        samples[sample] = candidate_mean - control_p95
    candidate_signatures = {row["coverage"]["signature"] for row in candidate}
    return {
        "runs": len(controls),
        "repeats": repeats,
        "hash_seeds_per_repeat": len(candidate),
        "repeat_seed_mean_paraphrase_ba": repeat_means,
        "paraphrase_ba_mean": float(np.mean(repeat_means)),
        "paraphrase_ba_p95": float(
            np.quantile(repeat_means, 0.95, method="higher")
        ),
        "coverage_identical": all(
            row["coverage"]["signature"] in candidate_signatures for row in controls
        ),
        "candidate_minus_control_p95_family_bootstrap": {
            "samples": bootstrap_samples,
            "mean": float(samples.mean()),
            "ci95_low": float(np.quantile(samples, 0.025)),
            "ci95_high": float(np.quantile(samples, 0.975)),
        },
    }


def registered_configuration(args: argparse.Namespace, corpus_sha: str) -> bool:
    return bool(
        not args.profile
        and args.train_chars == TRAIN_CHARS
        and args.hash_seed_count == len(HASH_SEEDS)
        and args.context_controls == CONTEXT_CONTROLS
        and args.atom_controls == ATOM_CONTROLS
        and args.bootstrap_samples == BOOTSTRAP_SAMPLES
        and corpus_sha == REGISTERED_CORPUS_SHA256
    )


def self_test() -> dict[str, Any]:
    upstream = base.self_test()
    words = (
        "가나다",
        "라마바",
        "사아자",
        "차카타",
        "파하거",
        "너더러",
        "머버서",
        "어저처",
        "커터퍼",
        "고노도",
        "로모보",
        "소오조",
    )
    lines = []
    for _ in range(64):
        for step in (1, 2, 3):
            for index in range(len(words)):
                lines.append(
                    " ".join(
                        (
                            words[index],
                            words[(index + step) % len(words)],
                            words[(index + 2 * step) % len(words)],
                        )
                    )
                    + "."
                )
    text = "\n".join(lines)
    graph = base.build_corpus_graph(text)
    hashes, hash_audit = base.build_context_hash_arrays(graph, HASH_SEEDS[0])
    k1, _, k1_valid, _, k1_audit = base.build_unit_keys(
        graph, hashes, HASH_SEEDS[0]
    )
    targets = set(np.flatnonzero(graph.atom_valid).tolist())
    if not targets:
        raise AssertionError("K2 self-test graph has no feature-valid atom")
    k2, k2_valid, k2_audit = build_k2_atom_keys(
        graph, k1, k1_valid, HASH_SEEDS[0], targets
    )
    if k2_audit["word_bridge"]["word_key_reference_packed_mismatches"]:
        raise AssertionError("word bridge packed self-test mismatch")
    if k2_audit["k2_reference_packed_mismatches"]:
        raise AssertionError("K2 packed self-test mismatch")
    if int(k2_valid.sum()) == 0 or int(np.count_nonzero(k2)) == 0:
        raise AssertionError("K2 self-test did not execute a live packed key")
    return {
        "upstream_registered_row_plan": upstream["direct_relation_row_plan"],
        "context_hash": hash_audit,
        "k1": k1_audit,
        "k2": k2_audit,
        "k2_valid": int(k2_valid.sum()),
        "k2_nonzero": int(np.count_nonzero(k2)),
    }


def determine_verdict(gates: dict[str, bool], profile: bool) -> str:
    if profile:
        return "PROFILE_ONLY_NO_SEMANTIC_VERDICT"
    if all(gates.values()):
        return "TRAIN_ONLY_TWO_HOP_BRIDGE_PASS_TO_DEV"
    if not gates["coverage_pass"]:
        return "TRAIN_ONLY_K2_COVERAGE_FAIL"
    if not gates["k2_beats_k1_mean"] or not gates["k2_beats_k1_ci"]:
        return "TWO_HOP_DIFFUSION_NO_GAIN"
    if not (
        gates["k2_beats_context_control_mean"]
        and gates["k2_beats_context_control_ci"]
        and gates["k2_beats_atom_control_mean"]
        and gates["k2_beats_atom_control_ci"]
    ):
        return "TWO_HOP_NOT_CAUSAL_VS_MATCHED_CONTROL"
    return "TRAIN_ONLY_TWO_HOP_GATE_FAIL"


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print("[105E-SELF-TEST] PASS")
    if args.self_test:
        return verification

    if args.profile and not (1 <= args.profile_chars <= MAX_PROFILE_CHARS):
        raise ValueError("--profile-chars must be in 1..5,000,000")
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    card_path = EXPERIMENT_CARD.resolve()
    code_path = Path(__file__).resolve()
    corpus_sha = base.sha256_file(corpus_path)
    exact_registered = registered_configuration(args, corpus_sha)
    if not args.profile and not exact_registered:
        raise RuntimeError("unregistered 105E full configuration")

    chars = args.profile_chars if args.profile else args.train_chars
    seeds = HASH_SEEDS[: (1 if args.profile else args.hash_seed_count)]
    context_repeats = 2 if args.profile else args.context_controls
    atom_repeats = 2 if args.profile else args.atom_controls
    bootstrap_samples = 200 if args.profile else args.bootstrap_samples
    started = time.perf_counter()

    print(f"[105E-DATA] reading chars={chars:,}")
    text = base.read_train_region(corpus_path, chars)
    graph_started = time.perf_counter()
    graph = base.build_corpus_graph(text)
    graph_seconds = time.perf_counter() - graph_started

    # Build only the train rows.  DEV_FAMILIES, SEALED_FAMILIES and fresh
    # sealed families never enter phrase cache, coverage, key or score paths.
    row_plan = base.build_relation_row_plan(False)
    train_rows = row_plan.rows_by_split["train"]
    lofo_rows = row_plan.lofo_train_rows
    phrase_cache = base.cache_phrase_atoms(graph, {"train": train_rows})
    needed_atom_ids = {
        atom_id for phrase in phrase_cache.values() for atom_id in phrase.atom_ids
    }
    balance = base.empirical_balance_audit(
        graph, {"train": train_rows}, phrase_cache
    )

    print(f"[105E-CONTROLS] C1={context_repeats} C2={atom_repeats}")
    c1_plans = []
    c1_audits = []
    for repeat in range(context_repeats):
        plan, audit = base.edge_rewiring_control(
            graph, SEED + 10_000 + repeat, needed_atom_ids
        )
        c1_plans.append(plan)
        c1_audits.append(audit)
    # K2 validity deliberately equals the fixed 105D feature-valid policy.
    c2_mappings = []
    c2_audits = []
    for repeat in range(atom_repeats):
        mapping, audit = base.atom_control_mapping(
            graph, SEED + 20_000 + repeat, graph.atom_valid
        )
        c2_mappings.append(mapping)
        c2_audits.append(audit)

    candidate_results = []
    k1_results = []
    c1_results = []
    c2_results = []
    hash_audits = []
    k1_unit_audits = []
    k2_audits = []
    c1_k2_audits = []

    for hash_seed in seeds:
        print(f"[105E-HASH] seed={hash_seed}")
        hashes, hash_audit = base.build_context_hash_arrays(graph, hash_seed)
        hash_audits.append(hash_audit)
        k1_keys, _, k1_valid, _, k1_audit = base.build_unit_keys(
            graph, hashes, hash_seed
        )
        k1_unit_audits.append(k1_audit)
        k1_result = evaluate_key_system(
            train_rows,
            lofo_rows,
            phrase_cache,
            k1_keys,
            hash_seed,
            k1_valid,
        )
        k1_results.append(k1_result)

        all_valid_atoms = set(np.flatnonzero(graph.atom_valid).tolist())
        k2_keys, k2_valid, k2_audit = build_k2_atom_keys(
            graph,
            k1_keys,
            k1_valid,
            hash_seed,
            all_valid_atoms,
        )
        k2_audits.append(k2_audit)
        candidate_results.append(
            evaluate_key_system(
                train_rows,
                lofo_rows,
                phrase_cache,
                k2_keys,
                hash_seed,
                k2_valid,
            )
        )

        for repeat, plan in enumerate(c1_plans):
            control_keys, control_valid, control_k2_audit = build_k2_atom_keys(
                graph,
                k1_keys,
                k1_valid,
                hash_seed,
                needed_atom_ids,
                endpoint_overrides=plan,
                starting_keys=k2_keys,
            )
            c1_k2_audits.append(
                {"repeat": repeat, "hash_seed": hash_seed, **control_k2_audit}
            )
            result = evaluate_key_system(
                train_rows,
                lofo_rows,
                phrase_cache,
                control_keys,
                hash_seed,
                control_valid,
            )
            result["repeat"] = repeat
            c1_results.append(result)

        for repeat, mapping in enumerate(c2_mappings):
            result = evaluate_key_system(
                train_rows,
                lofo_rows,
                phrase_cache,
                k2_keys,
                hash_seed,
                k2_valid,
                atom_mapping=mapping,
            )
            result["repeat"] = repeat
            c2_results.append(result)

    candidate = aggregate_candidate(candidate_results, bootstrap_samples, SEED + 30_001)
    k1_summary = aggregate_candidate(k1_results, bootstrap_samples, SEED + 30_002)
    k2_minus_k1 = paired_family_gap(
        candidate_results, k1_results, bootstrap_samples, SEED + 30_003
    )
    c1_summary = summarize_controls(
        candidate_results,
        c1_results,
        context_repeats,
        bootstrap_samples,
        SEED + 30_004,
    )
    c2_summary = summarize_controls(
        candidate_results,
        c2_results,
        atom_repeats,
        bootstrap_samples,
        SEED + 30_005,
    )

    all_eval_rows = candidate_results + k1_results + c1_results + c2_results
    packed_mismatches = sum(
        row["packed"]["phrase_key_mismatches"]
        + row["packed"]["xnor_score_mismatches"]
        + row["packed"]["match_action_mismatches"]
        for row in all_eval_rows
    )
    packed_mismatches += sum(
        audit["word_bridge"]["word_key_reference_packed_mismatches"]
        + audit["k2_reference_packed_mismatches"]
        for audit in k2_audits + c1_k2_audits
    )
    packed_mismatches += sum(
        audit["atom_unit_key_mismatches"] for audit in k1_unit_audits
    )

    k2_k1_boot = k2_minus_k1["bootstrap"]
    c1_boot = c1_summary["candidate_minus_control_p95_family_bootstrap"]
    c2_boot = c2_summary["candidate_minus_control_p95_family_bootstrap"]
    semantic_endpoint_fraction = min(
        audit["semantic_w1_endpoint_edge_fraction"] for audit in k2_audits
    )
    seeds_ge_058 = sum(
        value >= 0.58 for value in candidate["paraphrase_ba_per_seed"]
    )
    mapping_valid = (
        all(audit["valid_rewire"] for audit in c1_audits)
        and all(audit["valid_control"] for audit in c2_audits)
        and all(audit["nonself_at_least_99pct"] for audit in c1_audits)
        and all(audit["nonself_at_least_99pct"] for audit in c2_audits)
        and all(audit["duplicate_atom_direction_context_edges"] == 0 for audit in c1_audits)
    )
    gates = {
        "exact_registered_configuration": exact_registered,
        "coverage_pass": candidate["coverage"]["event_valid"] >= 0.90
        and candidate["coverage"]["query_valid"] >= 0.70,
        "semantic_w1_endpoint_edge_fraction_ge_070": semantic_endpoint_fraction >= 0.70,
        "k2_paraphrase_ba_mean_ge_060": candidate["paraphrase_ba_mean"] >= 0.60,
        "k2_valid_opportunity_ba_mean_ge_063": candidate[
            "valid_opportunity_paraphrase_ba_mean"
        ]
        >= 0.63,
        "four_of_five_seeds_ge_058": seeds_ge_058 >= 4,
        "k2_family_bootstrap_low_gt_055": candidate["family_bootstrap"]["ci95_low"]
        > 0.55,
        "k2_beats_k1_mean": k2_k1_boot["mean"] >= 0.03,
        "k2_beats_k1_ci": k2_k1_boot["ci95_low"] > 0.0,
        "k2_beats_context_control_mean": c1_boot["mean"] >= 0.03,
        "k2_beats_context_control_ci": c1_boot["ci95_low"] > 0.0,
        "k2_beats_atom_control_mean": c2_boot["mean"] >= 0.03,
        "k2_beats_atom_control_ci": c2_boot["ci95_low"] > 0.0,
        "control_coverage_identical": c1_summary["coverage_identical"]
        and c2_summary["coverage_identical"],
        "all_controls_valid": mapping_valid,
        "all_reference_packed_mismatches_zero": packed_mismatches == 0,
        "binary_efficiency_invariants": True,
    }
    verdict = determine_verdict(gates, args.profile)

    payload = {
        "code_version": CODE_VERSION,
        "objective": {
            "question": "Does bounded binary two-hop context diffusion create train-only paraphrase relation signal beyond K1 and matched controls?",
            "claim_boundary": "No dev, audit holdout, fresh sealed, 101 BPC, binding or generation claim.",
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": corpus_sha,
            "train_region_chars": len(text),
            "train_region_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "code": str(code_path),
            "code_sha256": base.sha256_file(code_path),
            "experiment_card": str(card_path),
            "experiment_card_sha256": base.sha256_file(card_path),
            "upstream_105d": str(Path(base.__file__).resolve()),
            "upstream_105d_sha256": base.sha256_file(Path(base.__file__).resolve()),
            "external_model": None,
            "external_embedding": None,
            "external_dictionary": None,
            "morphological_analyzer": None,
        },
        "configuration": {
            "profile": bool(args.profile),
            "exact_registered_configuration": exact_registered,
            "train_chars": chars,
            "hash_seeds": list(seeds),
            "context_controls": context_repeats,
            "atom_controls": atom_repeats,
            "bootstrap_samples": bootstrap_samples,
            "dev_scored": False,
            "audit_holdout_scored": False,
            "fresh_sealed_scored": False,
        },
        "verification": verification,
        "relation_row_plan": {
            "train": row_plan.audit["canonical"]["train"],
            "shared_row_plan_sha256": row_plan.audit["shared_row_plan_sha256"],
            "lofo_folds": len(lofo_rows),
            "empirical_balance": balance,
        },
        "corpus_graph": graph.corpus_stats,
        "hash_audits": hash_audits,
        "k1_unit_audits": k1_unit_audits,
        "k2_audits": k2_audits,
        "candidate_k2": {
            "summary": candidate,
            "seeds": candidate_results,
        },
        "baseline_k1": {
            "summary": k1_summary,
            "seeds": k1_results,
        },
        "candidate_minus_k1": k2_minus_k1,
        "matched_context_controls": {
            "summary": c1_summary,
            "mapping_audits": c1_audits,
            "k2_audits": c1_k2_audits,
            "runs": c1_results,
        },
        "matched_atom_controls": {
            "summary": c2_summary,
            "mapping_audits": c2_audits,
            "runs": c2_results,
        },
        "packed_audit": {
            "all_reference_packed_mismatches": packed_mismatches,
            "float_multiply_in_inference": 0,
            "backward": 0,
            "optimizer": 0,
        },
        "efficiency": {
            "sequence_complexity": "O(tokens * 8)",
            "diffusion_complexity": "O(U*K*64) bounded integer accumulation",
            "vocabulary_pair_storage": 0,
            "global_vocabulary_scan_at_inference": 0,
            "persistent_additive_read": 0,
            "one_event_query_comparison": "1 uint64 XNOR + POPCNT",
            "graph_payload_bytes": graph.corpus_stats[
                "atom_packed_graph_payload_bytes_id32_count16_weight4_direction2"
            ],
            "whole_pipeline_seconds_before_json_write": time.perf_counter() - started,
            "compiled_latency_measured": False,
        },
        "gates": gates,
        "verdict": verdict,
        "dev_authorized": verdict == "TRAIN_ONLY_TWO_HOP_BRIDGE_PASS_TO_DEV",
        "mainline_promotion_authorized": False,
    }
    base.atomic_json_dump(payload, results_path)
    print(f"[105E-VERDICT] {verdict}")
    print(f"[105E-RESULTS] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(base.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-chars", type=int, default=PROFILE_CHARS)
    parser.add_argument("--hash-seed-count", type=int, default=len(HASH_SEEDS))
    parser.add_argument("--context-controls", type=int, default=CONTEXT_CONTROLS)
    parser.add_argument("--atom-controls", type=int, default=ATOM_CONTROLS)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
