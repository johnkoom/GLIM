#!/usr/bin/env python3
"""Confidence-gated exact-path/canonical-address GLIM dual-rail router."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_AUDIT as canonical
import GLIM4_01_DUAL_RAIL_BITPATH_MEMORY_AUDIT as dual
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as fixed
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance
import GLIM4_01_WORD_PATH_RESIDUAL_SCALE_LOCAL as wordscale


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SEALED = canonical.SEALED
PARENT = ROOT / "GLIM4_01_DUAL_RAIL_BITPATH_MEMORY_1M.json"
DESIGN = ROOT / "GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_ROUTER_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_ROUTER_1M.json"
TRAIN_EXAMPLES = 200_000
TRIE_NODE_CAP = dual.TRIE_NODE_CAP
EXACT_CONFIDENCE_COLUMN = dual.CANONICAL_FEATURES + 1
CONFIDENCE_THRESHOLD = 0.5
SEED = 40_101_701
WEIGHTS = fixed.WEIGHTS


def route_mask(matrix: np.ndarray) -> np.ndarray:
    """True selects the exact rail; False selects canonical fallback."""
    return matrix[:, EXACT_CONFIDENCE_COLUMN] >= CONFIDENCE_THRESHOLD


def train_routed_models(
    matrix: np.ndarray,
    phases: np.ndarray,
    targets: np.ndarray,
    exact_route: np.ndarray,
) -> tuple[dict[int, Any], dict[int, Any], dict[str, Any]]:
    exact_phases = canonical.phase.selected_phases(phases[exact_route])
    fallback_phases = canonical.phase.selected_phases(phases[~exact_route])
    exact_matrix = dual.exact_view(matrix[exact_route])
    exact_models = canonical.phase.train_models(
        exact_matrix, phases[exact_route], targets[exact_route], slice(None), exact_phases,
    )
    fallback_models = canonical.phase.train_models(
        matrix[~exact_route], phases[~exact_route], targets[~exact_route],
        slice(0, dual.CANONICAL_FEATURES), fallback_phases,
    )
    audit = {
        "exact_route_examples": int(np.sum(exact_route)),
        "canonical_fallback_examples": int(np.sum(~exact_route)),
        "exact_route_fraction": float(np.mean(exact_route)),
        "exact_phase_candidates": len(exact_phases),
        "canonical_phase_candidates": len(fallback_phases),
        "exact_models": len(exact_models),
        "canonical_models": len(fallback_models),
    }
    del exact_matrix
    return exact_models, fallback_models, audit


def predict_routed(
    matrix: np.ndarray,
    phases: np.ndarray,
    base_probability: np.ndarray,
    exact_route: np.ndarray,
    exact_models: dict[int, Any],
    fallback_models: dict[int, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    exact_matrix = dual.exact_view(matrix)
    exact_raw, _ = canonical.phase.predict_models(
        exact_matrix, phases, base_probability, exact_models, slice(None),
    )
    fallback_raw, _ = canonical.phase.predict_models(
        matrix, phases, base_probability, fallback_models,
        slice(0, dual.CANONICAL_FEATURES),
    )
    exact_covered = exact_route & np.isin(phases, np.asarray(list(exact_models), dtype=phases.dtype))
    fallback_covered = (~exact_route) & np.isin(
        phases, np.asarray(list(fallback_models), dtype=phases.dtype),
    )
    coverage = {
        "exact_route_coverage": float(np.sum(exact_covered) / max(np.sum(exact_route), 1)),
        "canonical_fallback_coverage": float(
            np.sum(fallback_covered) / max(np.sum(~exact_route), 1)
        ),
        "total_route_coverage": float(
            (np.sum(exact_covered) + np.sum(fallback_covered)) / max(len(phases), 1)
        ),
    }
    del exact_matrix
    return exact_raw, fallback_raw, coverage


def mixed_probability(
    base_probability: np.ndarray,
    exact_raw: np.ndarray,
    fallback_raw: np.ndarray,
    exact_route: np.ndarray,
    exact_weight: float,
    fallback_weight: float,
) -> np.ndarray:
    result = base_probability.copy()
    result[exact_route] = (
        (1.0 - exact_weight) * base_probability[exact_route]
        + exact_weight * exact_raw[exact_route]
    )
    result[~exact_route] = (
        (1.0 - fallback_weight) * base_probability[~exact_route]
        + fallback_weight * fallback_raw[~exact_route]
    )
    return np.clip(result, 1e-8, 1.0 - 1e-8)


def bit_loss(targets: np.ndarray, probability: np.ndarray) -> np.ndarray:
    return -np.log2(np.where(targets == 1, probability, 1.0 - probability))


def bpc(targets: np.ndarray, probability: np.ndarray, characters: int) -> float:
    return float(np.sum(bit_loss(targets, probability)) / characters)


def select_weights(
    targets: np.ndarray,
    base_probability: np.ndarray,
    exact_raw: np.ndarray,
    fallback_raw: np.ndarray,
    exact_route: np.ndarray,
    characters: int,
) -> tuple[tuple[int, int], np.ndarray]:
    grid = np.empty((len(WEIGHTS), len(WEIGHTS)), dtype=np.float64)
    for i, exact_weight in enumerate(WEIGHTS):
        for j, fallback_weight in enumerate(WEIGHTS):
            probability = mixed_probability(
                base_probability, exact_raw, fallback_raw, exact_route,
                float(exact_weight), float(fallback_weight),
            )
            grid[i, j] = bpc(targets, probability, characters)
    choice = min(
        np.ndindex(grid.shape),
        key=lambda ij: (grid[ij], WEIGHTS[ij[0]] + WEIGHTS[ij[1]], ij[0], ij[1]),
    )
    return (int(choice[0]), int(choice[1])), grid


def run_arm(
    name: str,
    memory_train: np.ndarray,
    rail_train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    near_columns: np.ndarray,
    boundary: np.ndarray,
    seed_offset: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    payloads, payload_widths = canonical.hcpi.component_parts(codes, lengths)
    signatures = canonical.coarse_signatures(payloads, payload_widths)
    phases_by_token = canonical.phase.phase_lookup(codes, lengths)
    print(f"[CGDR-{name}] train confidence-gated rails", flush=True)
    tables = g713.train_tables_variable(memory_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    trie_tables = wordscale.train_trie_capped(
        memory_train, codes, lengths, boundary, TRIE_NODE_CAP,
    )
    *trie_arrays, trie_stats = trie_tables

    train_x, train_phases, train_y, _, train_audit = dual.examples(
        rail_train, codes, lengths, signatures, phases_by_token, grammar,
        base_arrays, base_stats, near_columns, boundary, trie_arrays, TRAIN_EXAMPLES,
    )
    train_route = route_mask(train_x)
    exact_models, fallback_models, router_train_audit = train_routed_models(
        train_x, train_phases, train_y, train_route,
    )
    del train_x, train_phases, train_y, train_route
    gc.collect()

    cal_x, cal_phases, cal_y, cal_base, cal_audit = dual.examples(
        calibration, codes, lengths, signatures, phases_by_token, grammar,
        base_arrays, base_stats, near_columns, boundary, trie_arrays, None,
    )
    cal_route = route_mask(cal_x)
    cal_exact, cal_fallback, cal_coverage = predict_routed(
        cal_x, cal_phases, cal_base, cal_route, exact_models, fallback_models,
    )
    (full_i, full_j), cal_grid = select_weights(
        cal_y, cal_base, cal_exact, cal_fallback, cal_route, len(calibration),
    )
    exact_i = min(range(len(WEIGHTS)), key=lambda i: (cal_grid[i, 0], WEIGHTS[i]))
    fallback_j = min(range(len(WEIGHTS)), key=lambda j: (cal_grid[0, j], WEIGHTS[j]))
    del cal_x, cal_phases, cal_y, cal_base, cal_route, cal_exact, cal_fallback
    gc.collect()

    test_x, test_phases, test_y, test_base, test_audit = dual.examples(
        test, codes, lengths, signatures, phases_by_token, grammar,
        base_arrays, base_stats, near_columns, boundary, trie_arrays, None,
    )
    test_route = route_mask(test_x)
    test_exact, test_fallback, test_coverage = predict_routed(
        test_x, test_phases, test_base, test_route, exact_models, fallback_models,
    )
    full_probability = mixed_probability(
        test_base, test_exact, test_fallback, test_route,
        float(WEIGHTS[full_i]), float(WEIGHTS[full_j]),
    )
    exact_probability = mixed_probability(
        test_base, test_exact, test_fallback, test_route,
        float(WEIGHTS[exact_i]), 0.0,
    )
    fallback_probability = mixed_probability(
        test_base, test_exact, test_fallback, test_route,
        0.0, float(WEIGHTS[fallback_j]),
    )
    base_bpc = bpc(test_y, test_base, len(test))
    full_bpc = bpc(test_y, full_probability, len(test))
    exact_bpc = bpc(test_y, exact_probability, len(test))
    fallback_bpc = bpc(test_y, fallback_probability, len(test))

    groups = test_phases.astype(np.int32) * 2 + test_route.astype(np.int32)
    permutation = causal.node_permutation(groups, SEED + seed_offset)
    exact_shuffled_x = test_x.copy()
    exact_shuffled_x[:, dual.CANONICAL_FEATURES:] = test_x[
        permutation, dual.CANONICAL_FEATURES:
    ]
    exact_shuffled_raw, _, _ = predict_routed(
        exact_shuffled_x, test_phases, test_base, test_route,
        exact_models, fallback_models,
    )
    exact_shuffled_probability = mixed_probability(
        test_base, exact_shuffled_raw, test_fallback, test_route,
        float(WEIGHTS[full_i]), float(WEIGHTS[full_j]),
    )
    fallback_shuffled_x = test_x.copy()
    fallback_shuffled_x[:, 1:dual.CANONICAL_FEATURES] = test_x[
        permutation, 1:dual.CANONICAL_FEATURES
    ]
    _, fallback_shuffled_raw, _ = predict_routed(
        fallback_shuffled_x, test_phases, test_base, test_route,
        exact_models, fallback_models,
    )
    fallback_shuffled_probability = mixed_probability(
        test_base, test_exact, fallback_shuffled_raw, test_route,
        float(WEIGHTS[full_i]), float(WEIGHTS[full_j]),
    )
    clean_loss = bit_loss(test_y, full_probability)
    exact_shuffle_loss = bit_loss(test_y, exact_shuffled_probability)
    fallback_shuffle_loss = bit_loss(test_y, fallback_shuffled_probability)
    choice_rate = len(test_y) / len(test)
    weak = ~test_route
    fallback_unique_loss = bit_loss(test_y, exact_probability) - clean_loss
    actual_trie_bytes = int(int(trie_stats[0]) * 16)
    result = {
        "arm": name,
        "selected_full_exact_weight": float(WEIGHTS[full_i]),
        "selected_full_fallback_weight": float(WEIGHTS[full_j]),
        "selected_exact_only_weight": float(WEIGHTS[exact_i]),
        "selected_fallback_only_weight": float(WEIGHTS[fallback_j]),
        "base_bpc": base_bpc,
        "full_bpc": full_bpc,
        "exact_only_bpc": exact_bpc,
        "canonical_fallback_only_bpc": fallback_bpc,
        "gain_over_base_bpc": base_bpc - full_bpc,
        "gain_over_exact_only_bpc": exact_bpc - full_bpc,
        "gain_over_canonical_fallback_only_bpc": fallback_bpc - full_bpc,
        "canonical_fallback_unique_mean_bits_per_fallback_choice": float(
            np.mean(fallback_unique_loss[weak]) if np.any(weak) else 0.0
        ),
        "exact_rail_shuffle": causal.block_ci(exact_shuffle_loss - clean_loss, choice_rate),
        "canonical_fallback_shuffle": causal.block_ci(
            fallback_shuffle_loss - clean_loss, choice_rate,
        ),
        "calibration_bpc_grid": {
            str(float(WEIGHTS[i])): {
                str(float(WEIGHTS[j])): float(cal_grid[i, j])
                for j in range(len(WEIGHTS))
            }
            for i in range(len(WEIGHTS))
        },
        "train_audit": train_audit,
        "router_train_audit": router_train_audit,
        "calibration_audit": cal_audit,
        "calibration_route_coverage": cal_coverage,
        "test_audit": test_audit,
        "test_exact_route_fraction": float(np.mean(test_route)),
        "test_route_coverage": test_coverage,
        "trie": {
            "nodes": int(trie_stats[0]),
            "node_cap": int(trie_stats[4]),
            "overflow": int(trie_stats[3]),
            "actual_bytes": actual_trie_bytes,
            "allocated_bytes": int(sum(array.nbytes for array in trie_arrays)),
        },
        "finite": bool(
            np.isfinite(cal_grid).all() and np.isfinite(clean_loss).all()
            and np.isfinite(exact_shuffle_loss).all()
            and np.isfinite(fallback_shuffle_loss).all()
            and np.isfinite(full_probability).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, trie_tables, trie_arrays, trie_stats
    del exact_models, fallback_models, test_x, test_phases, test_y, test_base
    del test_exact, test_fallback, full_probability, exact_probability, fallback_probability
    del exact_shuffled_x, exact_shuffled_raw, exact_shuffled_probability
    del fallback_shuffled_x, fallback_shuffled_raw, fallback_shuffled_probability
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    sealed = json.loads(SEALED.read_text(encoding="utf-8"))
    near_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    memory_train = all_train[:500_000]
    rail_train = all_train[500_000:1_000_000]
    calibration = all_train[1_312_500:1_325_000]
    test = all_train[1_325_000:1_375_000]
    boundary = np.asarray([not g712.is_hangul(char) for char in chars], dtype=np.uint8)
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[:1_000_000], minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, forest.SEED + 1, False,
    )
    grammar = base.LegalGrammar([char for char in chars if not g712.is_hangul(char)])
    arms: dict[str, Any] = {}
    for offset, (name, codes, lengths) in enumerate((
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    )):
        arms[name] = run_arm(
            name, memory_train, rail_train, calibration, test, codes, lengths,
            grammar, near_columns, boundary, offset,
        )
    true = arms["TRUE"]
    margins = {
        name: arms[name]["full_bpc"] - true["full_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    gates = {
        "true_gain_ge_0_40": true["gain_over_base_bpc"] >= 0.40,
        "exact_adds_ge_0_15": true["gain_over_canonical_fallback_only_bpc"] >= 0.15,
        "canonical_fallback_adds_ge_0_05": true["gain_over_exact_only_bpc"] >= 0.05,
        "exact_shuffle_ci_positive": true["exact_rail_shuffle"]["ci95_low"] > 0.0,
        "canonical_fallback_shuffle_ci_positive": (
            true["canonical_fallback_shuffle"]["ci95_low"] > 0.0
        ),
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "trie_overflow_zero": all(row["trie"]["overflow"] == 0 for row in arms.values()),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_CONFIDENCE_GATED_DUAL_RAIL_TO_REPLICATION"
        if all(gates.values()) else "KILL_CONFIDENCE_GATED_DUAL_RAIL"
    )
    result = {
        "schema": "GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_ROUTER_V1",
        "verdict": verdict,
        "configuration": {
            "memory_train_chars": len(memory_train),
            "rail_train_chars": len(rail_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "rail_train_examples": TRAIN_EXAMPLES,
            "base_table_bits": 23,
            "trie_node_cap": TRIE_NODE_CAP,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "confidence_support_threshold": 8,
            "canonical_features": dual.CANONICAL_FEATURES,
            "exact_features": dual.EXACT_FEATURES,
            "weights": WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "fresh 1M routed dual-rail audit; no scale/executable/4-02 claim",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_sha256": provenance.sha256_file(PARENT),
            "dual_rail_source_sha256": provenance.sha256_file(Path(dual.__file__)),
            "cache_sha256": provenance.sha256_file(CACHE),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[CGDR] gain={true['gain_over_base_bpc']:+.6f} "
        f"exact_add={true['gain_over_canonical_fallback_only_bpc']:+.6f} "
        f"fallback_add={true['gain_over_exact_only_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
