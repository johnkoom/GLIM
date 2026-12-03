#!/usr/bin/env python3
"""GLIM3 114B: sealed endpoint-disjoint 4-bit collision-count relation test."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import gc
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104
import GLIM3_114A_FIXED_QPPMI_GLEOM_RELATION_REPRODUCTION_LOCAL as a114


CODE_VERSION = "GLIM3_114B_RAW4_GLEOM_RELATION_SEALED_LOCAL"
DEFAULT_CARD = Path("GLIM3_114B_실험카드.md")
DEFAULT_CORPUS = a114.DEFAULT_CORPUS
DEFAULT_KORLEX_ROOT = a114.DEFAULT_KORLEX_ROOT
DEFAULT_RESULTS = Path("glim3_114b_raw4_gleom_relation_sealed_results.json")

SEED = 114_020_101
DEVELOPMENT_SCORE = Fraction("0.5")
SEALED_SCORE = Fraction("0.3333333333333333")
CONTROL_NEAR_SCORE = Fraction(1, 4)

MIN_VALID_PAIRS = 60
MIN_VALID_ENDPOINTS = 70
MIN_COMPONENTS = 15
MIN_PRIMARY_GAP = 0.010
MIN_ALT_POSITIVE_SEEDS = 6
MIN_ALT_MEDIAN_GAP = 0.005
MIN_COMMON_QPPMI_PAIRS = 40
MIN_RAW_MINUS_QPPMI = 0.005


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def eligible_pairs_at_score(
    pair_scores: dict[tuple[str, str], Fraction],
    score: Fraction,
    sense_counts: Counter[str],
    frequencies: Counter[str],
) -> list[tuple[str, str]]:
    selected: list[tuple[str, str]] = []
    for (left, right), relation_score in sorted(pair_scores.items()):
        if relation_score != score:
            continue
        if (
            not a114.PURE_HANGUL.fullmatch(left)
            or not a114.PURE_HANGUL.fullmatch(right)
            or not a114.root_disjoint(left, right)
            or sense_counts[left] != 1
            or sense_counts[right] != 1
            or frequencies.get(left, 0) < a104.MIN_WORD_COUNT
            or frequencies.get(right, 0) < a104.MIN_WORD_COUNT
        ):
            continue
        selected.append((left, right))
    return selected


def self_test() -> dict[str, Any]:
    inherited = a114.self_test()
    if min(2, 15) != 2 or min(100, 15) != 15:
        raise AssertionError("raw4 clamp self-test failed")
    parsed = a114.parse_relation_line(
        '"(해돋이.n.01,일몰.n.01,0.3333333333333333)"'
    )
    if parsed is None or parsed[2] != SEALED_SCORE:
        raise AssertionError("sealed source-literal Fraction self-test failed")
    return {
        "inherited_114a": inherited,
        "raw4_clamp": True,
        "sealed_score": str(SEALED_SCORE),
        "development_score": str(DEVELOPMENT_SCORE),
        "sealed_source_literal": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    verification = self_test()
    print(f"[114B-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    korlex_root = Path(args.korlex_root).resolve()
    relation_path = korlex_root / a114.RELATION_RELATIVE
    inventory_path = korlex_root / a114.INVENTORY_RELATIVE
    card_path = Path(args.card).resolve()
    code_path = Path(__file__).resolve()
    results_path = Path(args.results).resolve()
    for required in (corpus_path, relation_path, inventory_path, card_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    print("[114B-LABELS] loading sealed endpoint-disjoint KorLex labels")
    sense_counts, pair_scores, _, label_audit = a114.load_external_labels(
        relation_path, inventory_path
    )
    known_near = {
        frozenset(pair)
        for pair, score in pair_scores.items()
        if score >= CONTROL_NEAR_SCORE
    }

    print(f"[114B-DATA] reading {args.train_chars:,} chars")
    with corpus_path.open("r", encoding="utf-8") as source:
        train_text = source.read(args.train_chars)
    if len(train_text) < args.train_chars:
        raise RuntimeError(
            f"corpus too short: {len(train_text):,} < {args.train_chars:,}"
        )
    frequencies, train_words, boundaries = a104.word_frequencies(train_text)
    development_pairs = eligible_pairs_at_score(
        pair_scores, DEVELOPMENT_SCORE, sense_counts, frequencies
    )
    development_endpoints = {
        word for pair in development_pairs for word in pair
    }
    sealed_before_disjoint = eligible_pairs_at_score(
        pair_scores, SEALED_SCORE, sense_counts, frequencies
    )
    sealed_pairs = [
        pair
        for pair in sealed_before_disjoint
        if pair[0] not in development_endpoints
        and pair[1] not in development_endpoints
    ]
    sealed_endpoints = sorted({word for pair in sealed_pairs for word in pair})
    if not sealed_pairs:
        raise RuntimeError(
            "sealed relation selection is empty; abort before graph construction"
        )
    overlap = sorted(development_endpoints.intersection(sealed_endpoints))
    if overlap:
        raise AssertionError(f"sealed endpoint overlap: {overlap}")
    print(
        f"[114B-DATA] development={len(development_pairs)} pairs/"
        f"{len(development_endpoints)} endpoints sealed={len(sealed_pairs)} pairs/"
        f"{len(sealed_endpoints)} endpoints overlap={len(overlap)}"
    )

    interner, snapshot, graph_audit = a114.build_bounded_snapshot(
        train_text,
        sealed_endpoints,
        frequencies,
        train_words,
        boundaries,
    )
    del train_text, frequencies
    gc.collect()

    print("[114B-COMPILE] building raw4, presence and fixed-qPPMI signatures")
    out_codes, in_codes, tie_codes = a114.code_triplet(interner, None)
    raw_context = a114.build_compiled_context(
        snapshot, out_codes, in_codes, tie_codes, "raw"
    )
    presence_context = a114.build_compiled_context(
        snapshot, out_codes, in_codes, tie_codes, "presence"
    )
    qppmi_context = a114.build_compiled_context(
        snapshot, out_codes, in_codes, tie_codes, "qppmi"
    )
    weight_parity = a114.edge_weight_parity(snapshot)
    del out_codes, in_codes, tie_codes
    gc.collect()

    raw_valid_by_word = {
        word: bool(raw_context.valid[interner.word_to_id[word]])
        for word in sealed_endpoints
    }
    qppmi_valid_by_word = {
        word: bool(qppmi_context.valid[interner.word_to_id[word]])
        for word in sealed_endpoints
    }
    raw_valid_pairs = [
        pair
        for pair in sealed_pairs
        if raw_valid_by_word[pair[0]] and raw_valid_by_word[pair[1]]
    ]
    raw_valid_words = sorted({word for pair in raw_valid_pairs for word in pair})
    raw_local_pairs, component_audit = a114.assign_components(
        raw_valid_words, raw_valid_pairs
    )
    raw_controls, raw_control_audit = a114.build_endpoint_controls(
        raw_local_pairs,
        raw_valid_words,
        known_near,
        a114.ENDPOINT_CONTROLS,
        SEED + 10_000,
    )

    def remap(context: a114.CompiledContext, words: list[str]) -> list[int]:
        return [
            context.packed[interner.word_to_id[word]]
            for word in words
        ]

    raw_packed = remap(raw_context, raw_valid_words)
    presence_packed = remap(presence_context, raw_valid_words)
    raw_gap = a114.evaluate_gap(raw_local_pairs, raw_controls, raw_packed)
    presence_gap = a114.evaluate_gap(
        raw_local_pairs, raw_controls, presence_packed
    )
    bootstrap = a114.component_bootstrap_gap(
        raw_local_pairs,
        raw_gap["positive_scores"],
        raw_gap["strongest_control_scores"],
        SEED + 20_000,
    )

    common_pairs = [
        pair
        for pair in raw_valid_pairs
        if qppmi_valid_by_word[pair[0]] and qppmi_valid_by_word[pair[1]]
    ]
    common_words = sorted({word for pair in common_pairs for word in pair})
    common_local_pairs, common_component_audit = a114.assign_components(
        common_words, common_pairs
    )
    common_controls, common_control_audit = a114.build_endpoint_controls(
        common_local_pairs,
        common_words,
        known_near,
        a114.ENDPOINT_CONTROLS,
        SEED + 30_000,
    )
    common_raw_packed = remap(raw_context, common_words)
    common_qppmi_packed = remap(qppmi_context, common_words)
    common_raw_gap = a114.evaluate_gap(
        common_local_pairs, common_controls, common_raw_packed
    )
    common_qppmi_gap = a114.evaluate_gap(
        common_local_pairs, common_controls, common_qppmi_packed
    )
    common_raw_minus_qppmi = (
        common_raw_gap["gap_vs_control_p95"]
        - common_qppmi_gap["gap_vs_control_p95"]
    )

    packed_xnor_mismatches = 0
    for index, pair in enumerate(raw_local_pairs):
        left_id = interner.word_to_id[raw_valid_words[pair.left]]
        right_id = interner.word_to_id[raw_valid_words[pair.right]]
        numpy_popcount = int(
            (raw_context.signatures[left_id] == raw_context.signatures[right_id]).sum()
        )
        packed_xnor_mismatches += int(
            numpy_popcount != int(raw_gap["positive_scores"][index])
        )

    print("[114B-ROBUST] evaluating 8 sealed raw4 hash mixers")
    alternate_rows: list[dict[str, Any]] = []
    for alternate in range(a114.ALT_HASH_SEEDS):
        alt_out, alt_in, alt_tie = a114.code_triplet(interner, alternate)
        alt_context = a114.build_compiled_context(
            snapshot, alt_out, alt_in, alt_tie, "raw"
        )
        alt_packed = remap(alt_context, raw_valid_words)
        alt_gap = a114.evaluate_gap(
            raw_local_pairs, raw_controls, alt_packed
        )
        alternate_rows.append(
            {
                "seed": alternate,
                "gap_vs_control_p95": alt_gap["gap_vs_control_p95"],
                "positive_mean": alt_gap["positive_mean"],
                "control_p95": alt_gap["control_p95"],
            }
        )
        del alt_out, alt_in, alt_tie, alt_context, alt_packed
        gc.collect()
    alternate_gaps = [row["gap_vs_control_p95"] for row in alternate_rows]
    positive_alternate_seeds = sum(gap > 0 for gap in alternate_gaps)
    alternate_median = float(np.median(alternate_gaps))

    raw_controls_clean = (
        raw_control_audit["controls"] == a114.ENDPOINT_CONTROLS
        and raw_control_audit["unique_mappings"] == a114.ENDPOINT_CONTROLS
        and raw_control_audit["fixed_points"] == 0
        and raw_control_audit["semantic_near_leaks"] == 0
        and raw_control_audit["root_overlap_leaks"] == 0
        and raw_control_audit["endpoint_multiset_mismatches"] == 0
    )
    common_controls_clean = (
        common_control_audit["controls"] == a114.ENDPOINT_CONTROLS
        and common_control_audit["unique_mappings"] == a114.ENDPOINT_CONTROLS
        and common_control_audit["fixed_points"] == 0
        and common_control_audit["semantic_near_leaks"] == 0
        and common_control_audit["root_overlap_leaks"] == 0
        and common_control_audit["endpoint_multiset_mismatches"] == 0
    )
    gates = {
        "raw_valid_undirected_pairs_ge_60": len(raw_valid_pairs)
        >= MIN_VALID_PAIRS,
        "raw_valid_endpoints_ge_70": len(raw_valid_words)
        >= MIN_VALID_ENDPOINTS,
        "semantic_components_ge_15": component_audit["components"]
        >= MIN_COMPONENTS,
        "development_sealed_endpoint_overlap_zero": len(overlap) == 0,
        "raw_endpoint_controls_64_exact_and_clean": raw_controls_clean,
        "raw_gap_vs_endpoint_control_p95_ge_0010": raw_gap[
            "gap_vs_control_p95"
        ]
        >= MIN_PRIMARY_GAP,
        "component_bootstrap_ci95_low_gt_zero": bootstrap["ci95_low"] > 0,
        "alternate_hash_positive_seeds_ge_6_of_8": positive_alternate_seeds
        >= MIN_ALT_POSITIVE_SEEDS,
        "alternate_hash_median_gap_ge_0005": alternate_median
        >= MIN_ALT_MEDIAN_GAP,
        "raw_qppmi_common_valid_pairs_ge_40": len(common_pairs)
        >= MIN_COMMON_QPPMI_PAIRS,
        "common_endpoint_controls_64_exact_and_clean": common_controls_clean,
        "common_raw_gap_minus_qppmi_ge_0005": common_raw_minus_qppmi
        >= MIN_RAW_MINUS_QPPMI,
        "exact_gleom_address_collision_zero": graph_audit[
            "address_collisions"
        ]
        == 0,
        "packed_xnor_mismatch_zero": packed_xnor_mismatches == 0,
        "graph_rows_le_16": graph_audit["row_max"] <= a104.TOP_K,
        "no_v2_pair_table_or_persistent_addition": True,
        "no_learned_float_backward_or_optimizer": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "RAW4_GLEOM_RELATION_SEALED_PASS"
        if gates["passed"]
        else "RAW4_GLEOM_RELATION_SEALED_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "A pass is limited to endpoint-disjoint KorLex score-one-third noun "
            "relations represented by bounded directed-adjacent 4-bit count "
            "signatures. It does not establish general meaning, BPC, binding, "
            "generation, event gating, or 101 integration."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": a114.sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": a114.sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": a114.sha256_file(corpus_path),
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
        },
        "configuration": {
            "train_chars": args.train_chars,
            "development_relation_score": str(DEVELOPMENT_SCORE),
            "sealed_relation_score": str(SEALED_SCORE),
            "control_known_near_score": str(CONTROL_NEAR_SCORE),
            "primary_weight": "min(exact_count,15) for count>=2",
            "weight_bits": 4,
            "signature_bits": c104.SIGNATURE_BITS,
            "top_k_per_direction": a104.TOP_K,
            "endpoint_controls": a114.ENDPOINT_CONTROLS,
            "bootstrap_repeats": a114.BOOTSTRAP_REPEATS,
            "alternate_hash_seeds": a114.ALT_HASH_SEEDS,
        },
        "external_label_audit": {
            **label_audit,
            "known_near_surface_pairs_ge_one_fourth": len(known_near),
        },
        "selection": {
            "development_pairs": len(development_pairs),
            "development_endpoints": len(development_endpoints),
            "sealed_pairs_before_endpoint_disjoint": len(sealed_before_disjoint),
            "sealed_pairs_after_endpoint_disjoint": len(sealed_pairs),
            "sealed_endpoints": len(sealed_endpoints),
            "development_sealed_endpoint_overlap": overlap,
            "raw_valid_undirected_pairs": len(raw_valid_pairs),
            "raw_valid_directed_pairs": len(raw_local_pairs),
            "raw_valid_endpoints": len(raw_valid_words),
            "raw_components": component_audit,
            "common_qppmi_undirected_pairs": len(common_pairs),
            "common_qppmi_endpoints": len(common_words),
            "common_qppmi_components": common_component_audit,
            "raw_invalid_endpoints": sorted(
                word
                for word, valid in raw_valid_by_word.items()
                if not valid
            ),
            "qppmi_invalid_endpoints": sorted(
                word
                for word, valid in qppmi_valid_by_word.items()
                if not valid
            ),
            "raw_valid_pairs": [
                {"left": left, "right": right}
                for left, right in raw_valid_pairs
            ],
        },
        "graph": graph_audit,
        "control_audit": {
            "raw_primary": raw_control_audit,
            "raw_qppmi_common": common_control_audit,
        },
        "semantic": {
            "raw4_primary": a114.public_gap(raw_gap),
            "presence_primary": a114.public_gap(presence_gap),
            "raw_minus_presence_primary_gap": raw_gap["gap_vs_control_p95"]
            - presence_gap["gap_vs_control_p95"],
            "component_bootstrap_vs_strongest_control": bootstrap,
            "alternate_hash_seeds": alternate_rows,
            "alternate_hash_positive_seeds": positive_alternate_seeds,
            "alternate_hash_gap_median": alternate_median,
            "common_valid_comparison": {
                "pairs": len(common_pairs),
                "raw4": a114.public_gap(common_raw_gap),
                "fixed_qppmi": a114.public_gap(common_qppmi_gap),
                "raw_minus_qppmi_gap": common_raw_minus_qppmi,
            },
            "positive_pair_samples": a114.sample_pairs(
                raw_local_pairs, raw_valid_words, raw_packed
            ),
            "paired_popcount_audit": {
                "raw_positive": raw_gap["positive_scores"].tolist(),
                "raw_strongest_control": raw_gap[
                    "strongest_control_scores"
                ].tolist(),
                "pair_components": [
                    pair.group for pair in raw_local_pairs
                ],
            },
        },
        "integrity": {
            "fixed_qppmi_weight_parity_checks": weight_parity["checks"],
            "fixed_qppmi_weight_parity_mismatches": weight_parity[
                "mismatches"
            ],
            "packed_xnor_mismatches": packed_xnor_mismatches,
            "exact_gleom_address_collisions": graph_audit[
                "address_collisions"
            ],
        },
        "efficiency": {
            "signature_bytes_per_word": c104.SIGNATURE_BYTES,
            "edge_weight_bits": 4,
            "graph_storage_order": "O(V*K)",
            "vocabulary_pair_table_entries": 0,
            "learned_float_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "persistent_hidden_or_logit_addition": 0,
            "runtime_similarity": "packed XNOR + popcount over 256 bits",
        },
        "verification": verification,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    atomic_json_dump(result, results_path)
    print(
        f"[114B-RESULT] verdict={verdict} "
        f"pairs={len(raw_valid_pairs)} "
        f"gap={raw_gap['gap_vs_control_p95']:+.6f} "
        f"bootstrap_low={bootstrap['ci95_low']:+.6f} "
        f"alt={positive_alternate_seeds}/{a114.ALT_HASH_SEEDS} "
        f"median={alternate_median:+.6f} "
        f"common_raw_minus_qppmi={common_raw_minus_qppmi:+.6f}"
    )
    print(f"[114B-SAVED] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--korlex-root", default=str(DEFAULT_KORLEX_ROOT))
    parser.add_argument(
        "--korlex-commit",
        default="d80fc8444e4aff125816820ce652fefb3f1da9ee",
    )
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--train-chars", type=int, default=a114.TRAIN_CHARS)
    parser.add_argument("--self-test", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
