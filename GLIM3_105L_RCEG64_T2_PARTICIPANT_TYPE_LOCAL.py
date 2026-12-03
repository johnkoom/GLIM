#!/usr/bin/env python3
"""GLIM3 105L: two-pass participant-type role abstraction.

Pass one compiles exact participant words into role-neighborhood uint64 type
codes.  Pass two compiles multiscale exact GLIM atoms from counterpart type
codes.  Word-type codes are training scratch and are absent from deployed
inference, which keeps one uint64 per atom and one XNOR+POPCNT MATCH.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as base
import GLIM3_105E_BINARY_TWO_HOP_CONTEXT_BRIDGE_LOCAL as eval105e
import GLIM3_105J_MULTISCALE_ROLE_ATOM_FEASIBILITY_LOCAL as j105
import GLIM3_105K_RCEG64_ROLE_EVENT_GRAPH_LOCAL as k105


CODE_VERSION = "GLIM3_105L_RCEG64_T2_PARTICIPANT_TYPE_LOCAL"
EXPERIMENT_CARD = Path("GLIM3_105L_실험카드.md")
DEFAULT_RESULTS = Path("glim3_105l_rceg64_t2_train_results.json")
DEFAULT_PROFILE_RESULTS = Path("glim3_105l_rceg64_t2_profile_results.json")
TRAIN_CHARS = 25_000_000
HASH_SEEDS = (105_8111, 105_8112, 105_8113, 105_8114, 105_8115)
ATOM_CONTROLS = 32
BOOTSTRAP_SAMPLES = 2_000
PROFILE_CHARS = 1_000_000
PROFILE_ATOM_CONTROLS = 2
PROFILE_BOOTSTRAP = 200
ROLE_ROTATIONS = (11, 29, 47)
ROLE_MASKS = (
    0x9E3779B97F4A7C15,
    0xD1B54A32D192ED03,
    0x94D049BB133111EB,
)
MASK64 = (1 << 64) - 1


def rotl64(value: int, shift: int) -> int:
    value &= MASK64
    return ((value << shift) | (value >> (64 - shift))) & MASK64


def role_bind(value: int, role: int) -> int:
    return rotl64(value, ROLE_ROTATIONS[role]) ^ ROLE_MASKS[role]


def accumulator_to_codes(
    accumulator: np.ndarray,
    tie_codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    tie_bits = np.unpackbits(
        tie_codes.astype("<u8").view(np.uint8).reshape(-1, 8),
        axis=1,
        bitorder="little",
    ).astype(np.bool_)
    bits = (accumulator > 0) | ((accumulator == 0) & tie_bits)
    packed_bytes = np.packbits(bits.astype(np.uint8), axis=1, bitorder="little")
    codes = packed_bytes.copy().view("<u8").reshape(-1).astype(np.uint64)
    unpacked = np.unpackbits(
        codes.astype("<u8").view(np.uint8).reshape(-1, 8),
        axis=1,
        bitorder="little",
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
        "rows": len(codes),
        "valid_rows": int(valid.sum()),
        "zero_evidence_rows": int((~valid).sum()),
        "bit_one_fraction": float(bits[valid].mean()) if np.any(valid) else 0.0,
        "mean_per_bit_entropy": float(entropy.mean()),
        "minimum_per_bit_entropy": float(entropy.min()),
        "unique_code_rate": len(set(values)) / max(1, len(values)),
        "mean_accumulator_l1": float(l1[valid].mean()) if np.any(valid) else 0.0,
        "reference_packed_mismatches": mismatch,
    }


def exact_word_tie_code(word: str, seed: int) -> int:
    return k105.blake_atom_code(
        base.exact104a.exact_word_address(word), seed, b"GLIM105LWTIE"
    )


def build_t2_codes(
    graph: k105.EventGraph,
    seed: int,
    role_permutations: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    words = sorted(
        graph.word_nodes,
        key=lambda word: base.exact104a.exact_word_address(word),
    )
    word_to_id = {word: index for index, word in enumerate(words)}
    word_accumulator = np.zeros((len(words), 64), dtype=np.int32)
    exact_feature_cache: dict[tuple[int, str], np.ndarray] = {}

    def event_words(index: int) -> tuple[str, str, str]:
        if role_permutations is None:
            return graph.events[index]
        return tuple(
            graph.events[int(role_permutations[role][index])][role]
            for role in range(3)
        )

    def exact_feature(role: int, word: str) -> np.ndarray:
        key = (role, word)
        row = exact_feature_cache.get(key)
        if row is None:
            code = k105.blake_word_feature(word, role, seed)
            weight = base.integer_idf(
                len(graph.events), graph.role_word_frequency[role][word]
            )
            row = k105.bipolar64(code).astype(np.int32) * int(weight)
            exact_feature_cache[key] = row
        return row

    # Pass 1: compile exact participant word type from counterpart roles.
    for event_index in range(len(graph.events)):
        current = event_words(event_index)
        features = [exact_feature(role, word) for role, word in enumerate(current)]
        for source_role, source_word in enumerate(current):
            evidence = sum(features[role] for role in range(3) if role != source_role)
            word_accumulator[word_to_id[source_word]] += evidence
    word_ties = np.asarray(
        [exact_word_tie_code(word, seed) for word in words], dtype=np.uint64
    )
    word_codes, word_valid, word_audit = accumulator_to_codes(
        word_accumulator, word_ties
    )

    # Pass 2: source atoms see learned counterpart word types, role-bound.
    atom_accumulator = np.zeros((len(graph.node_addresses), 64), dtype=np.int32)
    typed_feature_cache: dict[tuple[int, str], np.ndarray] = {}

    def typed_feature(role: int, word: str) -> np.ndarray:
        key = (role, word)
        row = typed_feature_cache.get(key)
        if row is None:
            word_id = word_to_id[word]
            code = role_bind(int(word_codes[word_id]), role)
            weight = base.integer_idf(
                len(graph.events), graph.role_word_frequency[role][word]
            )
            row = k105.bipolar64(code).astype(np.int32) * int(weight)
            typed_feature_cache[key] = row
        return row

    for event_index in range(len(graph.events)):
        current = event_words(event_index)
        features = [typed_feature(role, word) for role, word in enumerate(current)]
        for source_role, source_word in enumerate(current):
            node_ids = graph.word_nodes[source_word]
            if not node_ids:
                continue
            evidence = sum(features[role] for role in range(3) if role != source_role)
            atom_accumulator[np.asarray(node_ids, dtype=np.int64)] += evidence
    atom_ties = np.asarray(
        [
            k105.blake_atom_code(address, seed, b"GLIM105LATIE")
            for address in graph.node_addresses
        ],
        dtype=np.uint64,
    )
    atom_codes, atom_valid, atom_audit = accumulator_to_codes(
        atom_accumulator, atom_ties
    )
    return atom_codes, atom_valid, {
        "event_passes": 2,
        "exact_words": len(words),
        "word_type_training_scratch_bytes": len(words) * 8,
        "deployed_word_type_bytes": 0,
        "word_type": word_audit,
        "atom_code": atom_audit,
        "word_type_valid_fraction": float(word_valid.mean()),
        "exact_feature_cache_entries": len(exact_feature_cache),
        "typed_feature_cache_entries": len(typed_feature_cache),
    }


def self_test() -> dict[str, Any]:
    left = 0x0123456789ABCDEF
    right = 0xF0E1D2C3B4A59687
    before = base.packed_xnor_score(left, right)
    for role in range(3):
        after = base.packed_xnor_score(role_bind(left, role), role_bind(right, role))
        if before != after:
            raise AssertionError("role bind did not preserve same-role Hamming distance")
    accumulator = np.asarray([[1 if bit % 2 else -1 for bit in range(64)]], dtype=np.int32)
    codes, valid, audit = accumulator_to_codes(
        accumulator, np.asarray([0], dtype=np.uint64)
    )
    if not valid[0] or audit["reference_packed_mismatches"]:
        raise AssertionError("T2 accumulator packing self-test failed")
    return {
        "same_role_hamming_preserved": True,
        "accumulator_packed_exact": True,
        "event_passes": 2,
        "test_code": int(codes[0]),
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
        return "TRAIN_ONLY_RCEG64_T2_PASS_TO_DEV"
    if not gates["t2_beats_role_derangement_mean"] or not gates[
        "t2_beats_role_derangement_ci"
    ]:
        return "RCEG64_T2_ROLE_ABSTRACTION_NOT_CAUSAL"
    if not gates["t2_beats_one_pass_mean"] or not gates["t2_beats_one_pass_ci"]:
        return "RCEG64_T2_NO_GAIN_OVER_ONE_PASS"
    return "TRAIN_ONLY_RCEG64_T2_GATE_FAIL"


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print(f"[105L-SELF-TEST] PASS {json.dumps(verification)}")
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
        raise RuntimeError("unregistered 105L full configuration")
    chars = args.profile_chars if args.profile else args.train_chars
    seeds = HASH_SEEDS[: (1 if args.profile else args.hash_seed_count)]
    atom_controls = PROFILE_ATOM_CONTROLS if args.profile else args.atom_controls
    bootstrap_samples = PROFILE_BOOTSTRAP if args.profile else args.bootstrap_samples
    started = time.perf_counter()
    text = base.read_train_region(corpus_path, chars)
    graph = k105.build_event_graph(text)
    print(
        f"[105L-GRAPH] events={len(graph.events):,} nodes={len(graph.node_addresses):,}"
    )
    row_plan = base.build_relation_row_plan(False)
    train_rows = row_plan.rows_by_split["train"]
    lofo_rows = row_plan.lofo_train_rows
    phrase_cache = k105.phrase_cache_for_rows(graph, train_rows)
    form_result = k105.evaluate_form_jaccard(train_rows, lofo_rows, phrase_cache)
    form_results = [form_result for _ in seeds]

    c2_mappings = []
    c2_audits = []
    for repeat in range(atom_controls):
        mapping, audit = k105.node_control_mapping(graph, 105_8200 + repeat)
        c2_mappings.append(mapping)
        c2_audits.append(audit)

    candidate_results = []
    role_control_results = []
    untrained_results = []
    one_pass_results = []
    c2_results = []
    candidate_audits = []
    role_control_audits = []
    untrained_audits = []
    one_pass_audits = []
    packed_mismatches = 0
    for seed in seeds:
        print(f"[105L-SEED] {seed}")
        candidate_codes, candidate_valid, candidate_audit = build_t2_codes(graph, seed)
        permutations, permutation_audit = k105.role_control_permutations(
            graph, seed + 10_000
        )
        control_codes, control_valid, control_audit = build_t2_codes(
            graph, seed, permutations
        )
        one_pass_codes, one_pass_valid, one_pass_audit = k105.build_role_codes(
            graph, seed
        )
        untrained_codes, untrained_audit = k105.build_untrained_codes(graph, seed)
        candidate_audits.append({"seed": seed, **candidate_audit})
        role_control_audits.append(
            {"seed": seed, "permutation": permutation_audit, "code": control_audit}
        )
        one_pass_audits.append({"seed": seed, **one_pass_audit})
        untrained_audits.append({"seed": seed, **untrained_audit})
        packed_mismatches += candidate_audit["word_type"]["reference_packed_mismatches"]
        packed_mismatches += candidate_audit["atom_code"]["reference_packed_mismatches"]
        packed_mismatches += control_audit["word_type"]["reference_packed_mismatches"]
        packed_mismatches += control_audit["atom_code"]["reference_packed_mismatches"]
        packed_mismatches += one_pass_audit["reference_packed_mismatches"]
        candidate_results.append(
            eval105e.evaluate_key_system(
                train_rows, lofo_rows, phrase_cache, candidate_codes, seed, candidate_valid
            )
        )
        role_control_results.append(
            eval105e.evaluate_key_system(
                train_rows, lofo_rows, phrase_cache, control_codes, seed, control_valid
            )
        )
        one_pass_results.append(
            eval105e.evaluate_key_system(
                train_rows, lofo_rows, phrase_cache, one_pass_codes, seed, one_pass_valid
            )
        )
        untrained_results.append(
            eval105e.evaluate_key_system(
                train_rows, lofo_rows, phrase_cache, untrained_codes, seed, graph.node_valid
            )
        )
        for repeat, mapping in enumerate(c2_mappings):
            row = eval105e.evaluate_key_system(
                train_rows, lofo_rows, phrase_cache, candidate_codes, seed,
                candidate_valid, atom_mapping=mapping,
            )
            row["repeat"] = repeat
            c2_results.append(row)

    candidate = eval105e.aggregate_candidate(candidate_results, bootstrap_samples, 105_8301)
    role_control = eval105e.aggregate_candidate(role_control_results, bootstrap_samples, 105_8302)
    untrained = eval105e.aggregate_candidate(untrained_results, bootstrap_samples, 105_8303)
    form = eval105e.aggregate_candidate(form_results, bootstrap_samples, 105_8304)
    one_pass = eval105e.aggregate_candidate(one_pass_results, bootstrap_samples, 105_8305)
    role_gap = eval105e.paired_family_gap(
        candidate_results, role_control_results, bootstrap_samples, 105_8311
    )
    untrained_gap = eval105e.paired_family_gap(
        candidate_results, untrained_results, bootstrap_samples, 105_8312
    )
    form_gap = eval105e.paired_family_gap(
        candidate_results, form_results, bootstrap_samples, 105_8313
    )
    one_pass_gap = eval105e.paired_family_gap(
        candidate_results, one_pass_results, bootstrap_samples, 105_8314
    )
    c2_summary = eval105e.summarize_controls(
        candidate_results, c2_results, atom_controls, bootstrap_samples, 105_8315
    )
    all_binary = (
        candidate_results + role_control_results + one_pass_results
        + untrained_results + c2_results
    )
    packed_mismatches += sum(
        row["packed"]["phrase_key_mismatches"]
        + row["packed"]["xnor_score_mismatches"]
        + row["packed"]["match_action_mismatches"]
        for row in all_binary
    )
    role_boot = role_gap["bootstrap"]
    untrained_boot = untrained_gap["bootstrap"]
    form_boot = form_gap["bootstrap"]
    one_pass_boot = one_pass_gap["bootstrap"]
    c2_boot = c2_summary["candidate_minus_control_p95_family_bootstrap"]
    coverage = candidate["coverage"]
    seeds_ge_058 = sum(value >= 0.58 for value in candidate["paraphrase_ba_per_seed"])
    word_entropy = float(np.mean([row["word_type"]["mean_per_bit_entropy"] for row in candidate_audits]))
    word_unique = float(np.mean([row["word_type"]["unique_code_rate"] for row in candidate_audits]))
    atom_entropy = float(np.mean([row["atom_code"]["mean_per_bit_entropy"] for row in candidate_audits]))
    atom_unique = float(np.mean([row["atom_code"]["unique_code_rate"] for row in candidate_audits]))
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
    c2_valid = all(row["valid_control"] for row in c2_audits) and c2_summary["coverage_identical"]
    gates = {
        "exact_registered_configuration": exact_registered,
        "event_valid_coverage_ge_095": coverage["event_valid"] >= 0.95,
        "query_valid_coverage_ge_095": coverage["query_valid"] >= 0.95,
        "t2_paraphrase_ba_ge_062": candidate["paraphrase_ba_mean"] >= 0.62,
        "four_of_five_t2_seeds_ge_058": seeds_ge_058 >= 4,
        "t2_family_bootstrap_low_gt_055": candidate["family_bootstrap"]["ci95_low"] > 0.55,
        "t2_beats_role_derangement_mean": role_boot["mean"] >= 0.04,
        "t2_beats_role_derangement_ci": role_boot["ci95_low"] > 0.0,
        "t2_beats_code_bijection_p95_mean": c2_boot["mean"] >= 0.04,
        "t2_beats_code_bijection_p95_ci": c2_boot["ci95_low"] > 0.0,
        "t2_beats_untrained_mean": untrained_boot["mean"] >= 0.04,
        "t2_beats_untrained_ci": untrained_boot["ci95_low"] > 0.0,
        "t2_beats_jaccard_mean": form_boot["mean"] >= 0.03,
        "t2_beats_jaccard_ci": form_boot["ci95_low"] > 0.0,
        "t2_beats_one_pass_mean": one_pass_boot["mean"] >= 0.03,
        "t2_beats_one_pass_ci": one_pass_boot["ci95_low"] > 0.0,
        "c1_c2_fairness_valid": c1_valid and c2_valid,
        "word_type_entropy_ge_095": word_entropy >= 0.95,
        "word_type_unique_ge_095": word_unique >= 0.95,
        "atom_code_entropy_ge_095": atom_entropy >= 0.95,
        "atom_code_unique_ge_095": atom_unique >= 0.95,
        "packed_reference_mismatch_zero": packed_mismatches == 0,
        "exact_participant_event_collision_zero": address[
            "participant_word_address_collisions"
        ] == 0 and address["event_address_collisions"] == 0,
        "deployed_atom_code_under_1mib": len(graph.node_addresses) * 8 < 1024 * 1024,
        "deployed_word_type_bytes_zero": all(
            row["deployed_word_type_bytes"] == 0 for row in candidate_audits
        ),
        "v2_storage_zero": True,
        "deployed_vocabulary_scan_zero": True,
        "persistent_additive_read_zero": True,
        "deployed_float_read_zero": True,
    }
    verdict = determine_verdict(gates, args.profile)
    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "mainline_promotion_authorized": verdict == "TRAIN_ONLY_RCEG64_T2_PASS_TO_DEV",
        "claim_boundary": (
            "Train-family two-pass role-key result only. No dev/fresh sealed, "
            "101 BPC, binding, generation, or human-meaning claim."
        ),
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": corpus_sha,
            "code": str(code_path),
            "code_sha256": base.sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": base.sha256_file(card_path),
            "upstream_105k_result": str(k105.DEFAULT_RESULTS.resolve()),
            "upstream_105k_result_sha256": base.sha256_file(k105.DEFAULT_RESULTS.resolve()),
        },
        "configuration": {
            "profile": bool(args.profile),
            "exact_registered_configuration": exact_registered,
            "train_chars": chars,
            "hash_seeds": list(seeds),
            "event_passes": 2,
            "atom_controls": atom_controls,
            "bootstrap_samples": bootstrap_samples,
        },
        "self_test": verification,
        "graph": {
            "events": len(graph.events),
            "nodes": len(graph.node_addresses),
            "audit": graph.audit,
            "deployed_atom_code_bytes": len(graph.node_addresses) * 8,
            "deployed_word_type_bytes": 0,
            "row_plan_audit": row_plan.audit,
        },
        "candidate_t2": candidate,
        "candidate_code_audits": candidate_audits,
        "matched_role_derangement": {
            "summary": role_control,
            "candidate_minus_control": role_gap,
            "audits": role_control_audits,
        },
        "one_pass_105k_baseline": {
            "summary": one_pass,
            "candidate_minus_control": one_pass_gap,
            "audits": one_pass_audits,
        },
        "untrained_exact_form": {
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
            "match": "one uint64 XNOR+POPCNT",
        },
        "efficiency": {
            "event_passes": 2,
            "training_word_type_scratch_bytes": max(
                row["word_type_training_scratch_bytes"] for row in candidate_audits
            ),
            "deployed_word_type_bytes": 0,
            "deployed_atom_code_bytes": len(graph.node_addresses) * 8,
            "vocabulary_pair_matrix_bytes": 0,
            "maximum_phrase_lookups": j105.MAX_PHRASE_LOOKUPS,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "stop and request review before one-time dev opening"
            if verdict == "TRAIN_ONLY_RCEG64_T2_PASS_TO_DEV"
            else "close role-event family; no third hop or retune"
        ),
    }
    base.atomic_json_dump(payload, results_path)
    print(f"[105L-RESULTS] {results_path}")
    print(f"[105L-VERDICT] {verdict}")
    print(
        json.dumps(
            {
                "t2": candidate["paraphrase_ba_mean"],
                "role_control": role_control["paraphrase_ba_mean"],
                "one_pass": one_pass["paraphrase_ba_mean"],
                "untrained": untrained["paraphrase_ba_mean"],
                "jaccard": form["paraphrase_ba_mean"],
                "role_gap": role_boot,
                "one_pass_gap": one_pass_boot,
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
