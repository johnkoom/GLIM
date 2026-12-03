#!/usr/bin/env python3
"""Preregistered 10M scale audit of confidence-gated GLIM dual rails."""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_ROUTER_AUDIT as router
import GLIM4_01_DUAL_RAIL_BITPATH_MEMORY_AUDIT as dual
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance
import GLIM4_01_WORD_PATH_RESIDUAL_SCALE_LOCAL as wordscale


ROOT = Path(__file__).resolve().parent
PARENT = ROOT / "GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_REPLICATION_1M_50K.json"
DESIGN = ROOT / "GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_SCALE_10M_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_SCALE_10M.json"
TRAIN_EXAMPLES = 400_000
TABLE_BITS = 25
TRIE_NODE_CAP = 25_000_001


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
    payloads, payload_widths = router.canonical.hcpi.component_parts(codes, lengths)
    signatures = router.canonical.coarse_signatures(payloads, payload_widths)
    phases_by_token = router.canonical.phase.phase_lookup(codes, lengths)
    print(f"[CGDR10-{name}] memory=5M rail=5M examples={TRAIN_EXAMPLES}", flush=True)
    tables = g713.train_tables_variable(memory_train, codes, lengths, TABLE_BITS)
    *base_arrays, base_stats = tables
    trie_tables = wordscale.train_trie_capped(
        memory_train, codes, lengths, boundary, TRIE_NODE_CAP,
    )
    *trie_arrays, trie_stats = trie_tables

    train_x, train_phases, train_y, _, train_audit = dual.examples(
        rail_train, codes, lengths, signatures, phases_by_token, grammar,
        base_arrays, base_stats, near_columns, boundary, trie_arrays, TRAIN_EXAMPLES,
    )
    train_route = router.route_mask(train_x)
    exact_models, fallback_models, router_train_audit = router.train_routed_models(
        train_x, train_phases, train_y, train_route,
    )
    del train_x, train_phases, train_y, train_route
    gc.collect()

    cal_x, cal_phases, cal_y, cal_base, cal_audit = dual.examples(
        calibration, codes, lengths, signatures, phases_by_token, grammar,
        base_arrays, base_stats, near_columns, boundary, trie_arrays, None,
    )
    cal_route = router.route_mask(cal_x)
    cal_exact, cal_fallback, cal_coverage = router.predict_routed(
        cal_x, cal_phases, cal_base, cal_route, exact_models, fallback_models,
    )
    (full_i, full_j), cal_grid = router.select_weights(
        cal_y, cal_base, cal_exact, cal_fallback, cal_route, len(calibration),
    )
    exact_i = min(
        range(len(router.WEIGHTS)),
        key=lambda i: (cal_grid[i, 0], router.WEIGHTS[i]),
    )
    fallback_j = min(
        range(len(router.WEIGHTS)),
        key=lambda j: (cal_grid[0, j], router.WEIGHTS[j]),
    )
    del cal_x, cal_phases, cal_y, cal_base, cal_route, cal_exact, cal_fallback
    gc.collect()

    test_x, test_phases, test_y, test_base, test_audit = dual.examples(
        test, codes, lengths, signatures, phases_by_token, grammar,
        base_arrays, base_stats, near_columns, boundary, trie_arrays, None,
    )
    test_route = router.route_mask(test_x)
    test_exact, test_fallback, test_coverage = router.predict_routed(
        test_x, test_phases, test_base, test_route, exact_models, fallback_models,
    )
    full_probability = router.mixed_probability(
        test_base, test_exact, test_fallback, test_route,
        float(router.WEIGHTS[full_i]), float(router.WEIGHTS[full_j]),
    )
    exact_probability = router.mixed_probability(
        test_base, test_exact, test_fallback, test_route,
        float(router.WEIGHTS[exact_i]), 0.0,
    )
    fallback_probability = router.mixed_probability(
        test_base, test_exact, test_fallback, test_route,
        0.0, float(router.WEIGHTS[fallback_j]),
    )
    base_bpc = router.bpc(test_y, test_base, len(test))
    full_bpc = router.bpc(test_y, full_probability, len(test))
    exact_bpc = router.bpc(test_y, exact_probability, len(test))
    fallback_bpc = router.bpc(test_y, fallback_probability, len(test))

    groups = test_phases.astype(np.int32) * 2 + test_route.astype(np.int32)
    permutation = causal.node_permutation(groups, router.SEED + seed_offset + 10_000)
    exact_shuffled_x = test_x.copy()
    exact_shuffled_x[:, dual.CANONICAL_FEATURES:] = test_x[
        permutation, dual.CANONICAL_FEATURES:
    ]
    exact_shuffled_raw, _, _ = router.predict_routed(
        exact_shuffled_x, test_phases, test_base, test_route,
        exact_models, fallback_models,
    )
    exact_shuffled_probability = router.mixed_probability(
        test_base, exact_shuffled_raw, test_fallback, test_route,
        float(router.WEIGHTS[full_i]), float(router.WEIGHTS[full_j]),
    )
    del exact_shuffled_x, exact_shuffled_raw
    gc.collect()
    fallback_shuffled_x = test_x.copy()
    fallback_shuffled_x[:, 1:dual.CANONICAL_FEATURES] = test_x[
        permutation, 1:dual.CANONICAL_FEATURES
    ]
    _, fallback_shuffled_raw, _ = router.predict_routed(
        fallback_shuffled_x, test_phases, test_base, test_route,
        exact_models, fallback_models,
    )
    fallback_shuffled_probability = router.mixed_probability(
        test_base, test_exact, fallback_shuffled_raw, test_route,
        float(router.WEIGHTS[full_i]), float(router.WEIGHTS[full_j]),
    )
    clean_loss = router.bit_loss(test_y, full_probability)
    exact_shuffle_loss = router.bit_loss(test_y, exact_shuffled_probability)
    fallback_shuffle_loss = router.bit_loss(test_y, fallback_shuffled_probability)
    fallback_unique_loss = router.bit_loss(test_y, exact_probability) - clean_loss
    choice_rate = len(test_y) / len(test)
    weak = ~test_route
    result = {
        "arm": name,
        "selected_full_exact_weight": float(router.WEIGHTS[full_i]),
        "selected_full_fallback_weight": float(router.WEIGHTS[full_j]),
        "selected_exact_only_weight": float(router.WEIGHTS[exact_i]),
        "selected_fallback_only_weight": float(router.WEIGHTS[fallback_j]),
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
        "train_audit": train_audit,
        "router_train_audit": router_train_audit,
        "calibration_audit": cal_audit,
        "calibration_route_coverage": cal_coverage,
        "test_audit": test_audit,
        "test_exact_route_fraction": float(np.mean(test_route)),
        "test_route_coverage": test_coverage,
        "base_hash": {
            "inserted": int(base_stats[0]),
            "matched": int(base_stats[1]),
            "dropped": int(base_stats[2]),
            "drop_rate": float(
                base_stats[2] / max(int(base_stats[0] + base_stats[1] + base_stats[2]), 1)
            ),
            "load": float(base_stats[0] / (1 << TABLE_BITS)),
            "allocated_bytes": int(sum(array.nbytes for array in base_arrays)),
        },
        "trie": {
            "nodes": int(trie_stats[0]),
            "node_cap": int(trie_stats[4]),
            "overflow": int(trie_stats[3]),
            "actual_bytes": int(int(trie_stats[0]) * 16),
            "allocated_bytes": int(sum(array.nbytes for array in trie_arrays)),
        },
        "working_set_bytes_at_arm_end": int(psutil.Process(os.getpid()).memory_info().rss),
        "finite": bool(
            np.isfinite(cal_grid).all() and np.isfinite(clean_loss).all()
            and np.isfinite(exact_shuffle_loss).all()
            and np.isfinite(fallback_shuffle_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, trie_tables, trie_arrays, trie_stats
    del exact_models, fallback_models, test_x, test_phases, test_y, test_base
    del test_exact, test_fallback, full_probability, exact_probability, fallback_probability
    del exact_shuffled_probability, fallback_shuffled_x, fallback_shuffled_raw
    del fallback_shuffled_probability, clean_loss, exact_shuffle_loss, fallback_shuffle_loss
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    if parent["verdict"] != "PASS_CONFIDENCE_GATED_DUAL_RAIL_REPLICATION_TO_10M":
        raise RuntimeError("replication parent did not pass")
    sealed = json.loads(router.SEALED.read_text(encoding="utf-8"))
    near_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
    with np.load(router.CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    memory_train = all_train[:5_000_000]
    rail_train = all_train[5_000_000:10_000_000]
    calibration = all_val[200_000:212_500]
    test = all_val[212_500:262_500]
    boundary = np.asarray([not g712.is_hangul(char) for char in chars], dtype=np.uint8)
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[:10_000_000], minlength=len(chars))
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
        "true_gain_ge_0_20": true["gain_over_base_bpc"] >= 0.20,
        "exact_adds_ge_0_10": true["gain_over_canonical_fallback_only_bpc"] >= 0.10,
        "canonical_fallback_adds_ge_0_03": true["gain_over_exact_only_bpc"] >= 0.03,
        "exact_shuffle_ci_positive": true["exact_rail_shuffle"]["ci95_low"] > 0.0,
        "canonical_fallback_shuffle_ci_positive": (
            true["canonical_fallback_shuffle"]["ci95_low"] > 0.0
        ),
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "base_drop_lt_0_01": max(row["base_hash"]["drop_rate"] for row in arms.values()) < 0.01,
        "trie_overflow_zero": all(row["trie"]["overflow"] == 0 for row in arms.values()),
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_CONFIDENCE_GATED_DUAL_RAIL_10M_TO_40M"
        if all(gates.values()) else "KILL_CONFIDENCE_GATED_DUAL_RAIL_AT_10M"
    )
    result = {
        "schema": "GLIM4_01_CONFIDENCE_GATED_DUAL_RAIL_SCALE_10M_V1",
        "verdict": verdict,
        "configuration": {
            "memory_train_chars": len(memory_train),
            "rail_train_chars": len(rail_train),
            "calibration_slice": [200_000, 212_500],
            "test_slice": [212_500, 262_500],
            "rail_train_examples": TRAIN_EXAMPLES,
            "base_table_bits": TABLE_BITS,
            "trie_node_cap": TRIE_NODE_CAP,
            "confidence_threshold": router.CONFIDENCE_THRESHOLD,
            "weights": router.WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "10M scale audit; no 40M/100M/executable/4-02 claim",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_sha256": provenance.sha256_file(PARENT),
            "router_source_sha256": provenance.sha256_file(Path(router.__file__)),
            "cache_sha256": provenance.sha256_file(router.CACHE),
            "memory_train_sha256": provenance.array_sha256(memory_train),
            "rail_train_sha256": provenance.array_sha256(rail_train),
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
        f"[CGDR10] gain={true['gain_over_base_bpc']:+.6f} "
        f"exact_add={true['gain_over_canonical_fallback_only_bpc']:+.6f} "
        f"fallback_add={true['gain_over_exact_only_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
