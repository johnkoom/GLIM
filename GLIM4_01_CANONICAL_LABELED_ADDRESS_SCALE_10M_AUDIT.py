#!/usr/bin/env python3
"""Preregistered 10M scale gate for the replicated canonical labeled-address circuit."""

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
import GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_AUDIT as frozen
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as fixed
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_SCALE_10M.json"
DESIGN = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_SCALE_10M_사전설계.md"
PARENT = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_REPLICATION_1M_50K.json"
TRAIN_EXAMPLES = 400_000
TABLE_BITS = 25


def run_arm(
    name: str,
    base_train: np.ndarray,
    residual_train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    near_columns: np.ndarray,
    seed_offset: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    payloads, payload_widths = frozen.hcpi.component_parts(codes, lengths)
    signatures = frozen.coarse_signatures(payloads, payload_widths)
    phases_by_token = frozen.phase.phase_lookup(codes, lengths)
    far_start = 1 + frozen.NEAR_FEATURES + frozen.QUERY_BITS
    print(f"[CLAP10-{name}] base=5M residual=5M examples={TRAIN_EXAMPLES}", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, TABLE_BITS)
    *base_arrays, base_stats = tables
    train_x, train_phases, train_y, _, train_audit = frozen.examples(
        residual_train, codes, lengths, signatures, phases_by_token,
        grammar, base_arrays, base_stats, near_columns, TRAIN_EXAMPLES,
    )
    phases = frozen.phase.selected_phases(train_phases)
    full_models = frozen.phase.train_models(
        train_x, train_phases, train_y, slice(None), phases,
    )
    near_label_models = frozen.phase.train_models(
        train_x, train_phases, train_y, slice(0, far_start), phases,
    )
    del train_x, train_phases, train_y
    gc.collect()

    cal_x, cal_phases, cal_y, cal_base, cal_audit = frozen.examples(
        calibration, codes, lengths, signatures, phases_by_token,
        grammar, base_arrays, base_stats, near_columns, None,
    )
    cal_full, cal_coverage = frozen.phase.predict_models(
        cal_x, cal_phases, cal_base, full_models, slice(None),
    )
    cal_near, _ = frozen.phase.predict_models(
        cal_x, cal_phases, cal_base, near_label_models, slice(0, far_start),
    )
    cal_full_grid = fixed.bpc_grid(cal_y, cal_base, cal_full, len(calibration))
    cal_near_grid = fixed.bpc_grid(cal_y, cal_base, cal_near, len(calibration))
    full_index = min(
        range(len(frozen.WEIGHTS)),
        key=lambda index: (float(cal_full_grid[index]), float(frozen.WEIGHTS[index])),
    )
    near_index = min(
        range(len(frozen.WEIGHTS)),
        key=lambda index: (float(cal_near_grid[index]), float(frozen.WEIGHTS[index])),
    )
    del cal_x, cal_phases, cal_y, cal_base, cal_full, cal_near
    gc.collect()

    test_x, test_phases, test_y, test_base, test_audit = frozen.examples(
        test, codes, lengths, signatures, phases_by_token,
        grammar, base_arrays, base_stats, near_columns, None,
    )
    test_full, test_coverage = frozen.phase.predict_models(
        test_x, test_phases, test_base, full_models, slice(None),
    )
    test_near, _ = frozen.phase.predict_models(
        test_x, test_phases, test_base, near_label_models, slice(0, far_start),
    )
    test_full_grid = fixed.bpc_grid(test_y, test_base, test_full, len(test))
    test_near_grid = fixed.bpc_grid(test_y, test_base, test_near, len(test))
    permutation = causal.node_permutation(test_phases, frozen.SEED + seed_offset + 1_000)
    shuffled = test_x.copy()
    shuffled[:, far_start:] = test_x[permutation, far_start:]
    shuffled_full, _ = frozen.phase.predict_models(
        shuffled, test_phases, test_base, full_models, slice(None),
    )
    clean_loss = fixed.selected_loss(
        test_y, test_base, test_full, float(frozen.WEIGHTS[full_index]),
    )
    shuffled_loss = fixed.selected_loss(
        test_y, test_base, shuffled_full, float(frozen.WEIGHTS[full_index]),
    )
    choice_rate = len(test_y) / len(test)
    result = {
        "arm": name,
        "selected_full_weight": float(frozen.WEIGHTS[full_index]),
        "selected_near_label_weight": float(frozen.WEIGHTS[near_index]),
        "base_choice_bpc": float(test_full_grid[0]),
        "full_choice_bpc": float(test_full_grid[full_index]),
        "near_label_choice_bpc": float(test_near_grid[near_index]),
        "gain_over_base_bpc": float(test_full_grid[0] - test_full_grid[full_index]),
        "far_gain_over_near_label_bpc": float(test_near_grid[near_index] - test_full_grid[full_index]),
        "far_value_shuffle": causal.block_ci(shuffled_loss - clean_loss, choice_rate),
        "calibration_full_bpc_by_weight": {
            str(float(weight)): float(cal_full_grid[index])
            for index, weight in enumerate(frozen.WEIGHTS)
        },
        "test_full_bpc_by_weight": {
            str(float(weight)): float(test_full_grid[index])
            for index, weight in enumerate(frozen.WEIGHTS)
        },
        "test_near_label_bpc_by_weight": {
            str(float(weight)): float(test_near_grid[index])
            for index, weight in enumerate(frozen.WEIGHTS)
        },
        "train_audit": train_audit,
        "calibration_audit": cal_audit,
        "test_audit": test_audit,
        "trained_phase_models": len(full_models),
        "calibration_coverage": float(cal_coverage),
        "test_coverage": float(test_coverage),
        "base_hash": {
            "inserted": int(base_stats[0]),
            "matched": int(base_stats[1]),
            "dropped": int(base_stats[2]),
            "drop_rate": float(base_stats[2] / max(int(base_stats[0] + base_stats[1] + base_stats[2]), 1)),
            "load": float(base_stats[0] / (1 << TABLE_BITS)),
        },
        "working_set_bytes_at_arm_end": int(psutil.Process(os.getpid()).memory_info().rss),
        "finite": bool(
            np.isfinite(cal_full_grid).all() and np.isfinite(cal_near_grid).all()
            and np.isfinite(test_full_grid).all() and np.isfinite(test_near_grid).all()
            and np.isfinite(clean_loss).all() and np.isfinite(shuffled_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, full_models, near_label_models
    del test_x, test_phases, test_y, test_base, test_full, test_near, shuffled, shuffled_full
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    started = time.perf_counter()
    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    if parent["verdict"] != "PASS_CANONICAL_LABELED_ADDRESS_REPLICATION":
        raise RuntimeError("replication parent did not pass")
    sealed = json.loads(frozen.SEALED.read_text(encoding="utf-8"))
    near_columns = diagnostic.selected_features(sealed["arms"]["TRUE"]["model"])
    with np.load(frozen.CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:5_000_000]
    residual_train = all_train[5_000_000:10_000_000]
    calibration = all_val[137_500:150_000]
    test = all_val[150_000:200_000]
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
            name, base_train, residual_train, calibration, test,
            codes, lengths, grammar, near_columns, offset,
        )
    margins = {
        name: arms[name]["full_choice_bpc"] - arms["TRUE"]["full_choice_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_10": true["gain_over_base_bpc"] >= 0.10,
        "far_over_near_label_ge_0_01": true["far_gain_over_near_label_bpc"] >= 0.01,
        "far_shuffle_ci_positive": true["far_value_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "sources_outside_order64": true["test_audit"]["maximum_source_bit_gap"] >= 64,
        "exact_pairs_excluded": true["test_audit"]["exact_pair_candidates_excluded"] > 0,
        "base_drop_lt_0_01": max(row["base_hash"]["drop_rate"] for row in arms.values()) < 0.01,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_CANONICAL_LABELED_ADDRESS_10M_BUILD_EXECUTABLE"
        if all(gates.values()) else "KILL_CANONICAL_LABELED_ADDRESS_AT_10M"
    )
    result = {
        "schema": "GLIM4_01_CANONICAL_LABELED_ADDRESS_SCALE_10M_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_slice": [137_500, 150_000],
            "test_slice": [150_000, 200_000],
            "test_chars": len(test),
            "base_table_bits": TABLE_BITS,
            "phase_train_examples": TRAIN_EXAMPLES,
            "near_raw_features": frozen.NEAR_FEATURES,
            "query_label_bits": frozen.QUERY_BITS,
            "far_labeled_features": frozen.FAR_FEATURES,
            "weights": frozen.WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "10M scale audit; no 40M/100M claim before executable circuit",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_sha256": provenance.sha256_file(PARENT),
            "frozen_source_sha256": provenance.sha256_file(Path(frozen.__file__)),
            "cache_sha256": provenance.sha256_file(frozen.CACHE),
            "base_train_sha256": provenance.array_sha256(base_train),
            "residual_train_sha256": provenance.array_sha256(residual_train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[CLAP10] gain={true['gain_over_base_bpc']:+.6f} "
        f"far={true['far_gain_over_near_label_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
