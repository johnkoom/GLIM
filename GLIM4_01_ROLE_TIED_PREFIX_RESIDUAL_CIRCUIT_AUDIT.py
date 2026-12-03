#!/usr/bin/env python3
"""Eight-role shared long-prefix residual laws over the order64 floor."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_AUDIT as hcpi
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_PHASE_TIED_PREFIX_RESIDUAL_CIRCUIT_AUDIT as phase
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as fixed
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
PARENT = ROOT / "GLIM4_01_PHASE_TIED_PREFIX_RESIDUAL_CIRCUIT_1M.json"
DESIGN = ROOT / "GLIM4_01_ROLE_TIED_PREFIX_RESIDUAL_CIRCUIT_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_ROLE_TIED_PREFIX_RESIDUAL_CIRCUIT_1M.json"
ROLES = 8
TRAIN_EXAMPLES = phase.TRAIN_EXAMPLES
SEED = 40_101_648
WEIGHTS = fixed.WEIGHTS


PHASE_TO_ROLE = np.asarray(
    [0] + [1] * 5 + [2] * 16 + [3] * 4 + [4] * 10
    + [5] * 5 + [6] * 18 + [7] * 4,
    dtype=np.int16,
)


def role_examples(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    payloads: np.ndarray,
    payload_widths: np.ndarray,
    phases_by_token: np.ndarray,
    grammar: base.LegalGrammar,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
    limit: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    matrix, phase_ids, targets, probability, audit = phase.examples(
        ids, codes, lengths, payloads, payload_widths, phases_by_token,
        grammar, base_arrays, base_stats, limit,
    )
    role_ids = PHASE_TO_ROLE[phase_ids]
    audit = dict(audit)
    audit["active_role_count"] = int(len(np.unique(role_ids)))
    return matrix, role_ids, targets, probability, audit


def run_arm(
    name: str,
    base_train: np.ndarray,
    residual_train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    seed_offset: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    payloads, payload_widths = hcpi.component_parts(codes, lengths)
    phases_by_token = phase.phase_lookup(codes, lengths)
    print(f"[RTPR-{name}] eight shared semantic-role laws", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_x, train_roles, train_y, _, train_audit = role_examples(
        residual_train, codes, lengths, payloads, payload_widths, phases_by_token,
        grammar, base_arrays, base_stats, TRAIN_EXAMPLES,
    )
    roles = phase.selected_phases(train_roles)
    full_models = phase.train_models(train_x, train_roles, train_y, slice(None), roles)
    logit_models = phase.train_models(train_x, train_roles, train_y, slice(0, 1), roles)
    del train_x, train_roles, train_y
    gc.collect()
    cal_x, cal_roles, cal_y, cal_base, cal_audit = role_examples(
        calibration, codes, lengths, payloads, payload_widths, phases_by_token,
        grammar, base_arrays, base_stats, None,
    )
    cal_full, cal_coverage = phase.predict_models(
        cal_x, cal_roles, cal_base, full_models, slice(None),
    )
    cal_logit, _ = phase.predict_models(
        cal_x, cal_roles, cal_base, logit_models, slice(0, 1),
    )
    cal_full_grid = fixed.bpc_grid(cal_y, cal_base, cal_full, len(calibration))
    cal_logit_grid = fixed.bpc_grid(cal_y, cal_base, cal_logit, len(calibration))
    full_index = min(range(len(WEIGHTS)), key=lambda i: (cal_full_grid[i], WEIGHTS[i]))
    logit_index = min(range(len(WEIGHTS)), key=lambda i: (cal_logit_grid[i], WEIGHTS[i]))
    del cal_x, cal_roles, cal_y, cal_base, cal_full, cal_logit
    gc.collect()
    test_x, test_roles, test_y, test_base, test_audit = role_examples(
        test, codes, lengths, payloads, payload_widths, phases_by_token,
        grammar, base_arrays, base_stats, None,
    )
    test_full, test_coverage = phase.predict_models(
        test_x, test_roles, test_base, full_models, slice(None),
    )
    test_logit, _ = phase.predict_models(
        test_x, test_roles, test_base, logit_models, slice(0, 1),
    )
    test_full_grid = fixed.bpc_grid(test_y, test_base, test_full, len(test))
    test_logit_grid = fixed.bpc_grid(test_y, test_base, test_logit, len(test))
    permutation = causal.node_permutation(test_roles, SEED + seed_offset)
    shuffled = test_x.copy()
    shuffled[:, 1:] = test_x[permutation, 1:]
    shuffled_full, _ = phase.predict_models(
        shuffled, test_roles, test_base, full_models, slice(None),
    )
    clean_loss = fixed.selected_loss(test_y, test_base, test_full, float(WEIGHTS[full_index]))
    shuffled_loss = fixed.selected_loss(
        test_y, test_base, shuffled_full, float(WEIGHTS[full_index]),
    )
    choice_rate = len(test_y) / len(test)
    result = {
        "arm": name,
        "selected_full_weight": float(WEIGHTS[full_index]),
        "selected_logit_only_weight": float(WEIGHTS[logit_index]),
        "base_choice_bpc": float(test_full_grid[0]),
        "full_choice_bpc": float(test_full_grid[full_index]),
        "logit_only_choice_bpc": float(test_logit_grid[logit_index]),
        "gain_over_base_bpc": float(test_full_grid[0] - test_full_grid[full_index]),
        "full_gain_over_logit_only_bpc": float(test_logit_grid[logit_index] - test_full_grid[full_index]),
        "prefix_feature_shuffle": causal.block_ci(shuffled_loss - clean_loss, choice_rate),
        "calibration_bpc_by_weight": {
            str(float(weight)): float(cal_full_grid[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "test_bpc_by_weight": {
            str(float(weight)): float(test_full_grid[index])
            for index, weight in enumerate(WEIGHTS)
        },
        "train_audit": train_audit,
        "calibration_audit": cal_audit,
        "test_audit": test_audit,
        "trained_role_models": len(full_models),
        "calibration_coverage": float(cal_coverage),
        "test_coverage": float(test_coverage),
        "finite": bool(
            np.isfinite(cal_full_grid).all() and np.isfinite(cal_logit_grid).all()
            and np.isfinite(test_full_grid).all() and np.isfinite(test_logit_grid).all()
            and np.isfinite(clean_loss).all() and np.isfinite(shuffled_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, full_models, logit_models
    del test_x, test_roles, test_y, test_base, test_full, test_logit, shuffled, shuffled_full
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if len(PHASE_TO_ROLE) != phase.PHASES:
        raise RuntimeError("phase-to-role contract length changed")
    started = time.perf_counter()
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:500_000]
    residual_train = all_train[500_000:1_000_000]
    calibration = all_val[:12_500]
    test = all_val[12_500:25_000]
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
            name, base_train, residual_train, calibration, test,
            codes, lengths, grammar, offset,
        )
    margins = {
        name: arms[name]["full_choice_bpc"] - arms["TRUE"]["full_choice_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_10": true["gain_over_base_bpc"] >= 0.10,
        "full_over_role_logit_ge_0_02": true["full_gain_over_logit_only_bpc"] >= 0.02,
        "prefix_shuffle_ci_positive": true["prefix_feature_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "sources_outside_order64": true["test_audit"]["maximum_source_bit_gap"] >= 64,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_ROLE_TIED_PREFIX_RESIDUAL_TO_BOOLEAN"
        if all(gates.values()) else "KILL_ROLE_TIED_PREFIX_RESIDUAL_CIRCUIT"
    )
    result = {
        "schema": "GLIM4_01_ROLE_TIED_PREFIX_RESIDUAL_CIRCUIT_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "base_table_bits": 23,
            "semantic_roles": ROLES,
            "long_prefix_features": hcpi.FEATURES,
            "history_window_characters": hcpi.WINDOW,
            "train_examples": TRAIN_EXAMPLES,
            "weights": WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "role-tied sklearn diagnostic; no integer model, scaling, or 4-02 promotion",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_audit_sha256": provenance.sha256_file(PARENT),
            "cache_sha256": provenance.sha256_file(CACHE),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[RTPR] gain={true['gain_over_base_bpc']:+.6f} "
        f"prefix={true['full_gain_over_logit_only_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
