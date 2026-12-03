#!/usr/bin/env python3
"""Shared semantic-phase residual laws over causal long-range GLIM prefix addresses."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_AUDIT as hcpi
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_ALIGNED_FOREST_FUSION_AUDIT as fusion
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as fixed
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
PARENT = ROOT / "GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_1M.json"
DESIGN = ROOT / "GLIM4_01_PHASE_TIED_PREFIX_RESIDUAL_CIRCUIT_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_PHASE_TIED_PREFIX_RESIDUAL_CIRCUIT_1M.json"
PHASES = 63
TRAIN_EXAMPLES = 200_000
MINIMUM_PHASE_EXAMPLES = 512
SEED = 40_101_647
WEIGHTS = fixed.WEIGHTS


def phase_lookup(codes: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    lookup = np.full((len(codes), int(lengths.max())), -1, dtype=np.int16)
    for token, (raw_code, raw_length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        code, length = int(raw_code), int(raw_length)
        bits = format(code, f"0{length}b")
        lookup[token, 0] = 0
        if bits[0] == "0":
            if length != 5:
                raise RuntimeError("special variable code length changed")
            lookup[token, 1:5] = np.arange(59, 63, dtype=np.int16)
            continue
        cursor = 1
        lookup[token, cursor:cursor + 5] = np.arange(1, 6, dtype=np.int16)
        cho_length = int(bits[cursor:cursor + 5], 2)
        cursor += 5
        lookup[token, cursor:cursor + cho_length] = np.arange(6, 6 + cho_length, dtype=np.int16)
        cursor += cho_length
        lookup[token, cursor:cursor + 4] = np.arange(22, 26, dtype=np.int16)
        jung_length = int(bits[cursor:cursor + 4], 2)
        cursor += 4
        lookup[token, cursor:cursor + jung_length] = np.arange(26, 26 + jung_length, dtype=np.int16)
        cursor += jung_length
        lookup[token, cursor:cursor + 5] = np.arange(36, 41, dtype=np.int16)
        jong_length = int(bits[cursor:cursor + 5], 2)
        cursor += 5
        lookup[token, cursor:cursor + jong_length] = np.arange(41, 41 + jong_length, dtype=np.int16)
        cursor += jong_length
        if cursor != length or np.any(lookup[token, :length] < 0):
            raise RuntimeError("semantic phase parser did not cover codeword")
    return lookup


def examples(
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
    bits, choices, _nodes, anchors = base.encode_stream(ids, codes, lengths, grammar)
    starts, stream_widths = fixed.character_starts(ids, lengths)
    all_positions = np.flatnonzero(choices)
    all_characters = np.searchsorted(starts, anchors[all_positions], side="left")
    keep = all_characters >= hcpi.WINDOW + 2
    all_positions = all_positions[keep]
    all_characters = all_characters[keep]
    if limit is not None and len(all_positions) > limit:
        selected = np.linspace(0, len(all_positions) - 1, limit, dtype=np.int64)
        positions = all_positions[selected]
        character_indices = all_characters[selected]
    else:
        positions = all_positions
        character_indices = all_characters
    prefix_lengths = positions - anchors[positions]
    all_base = fusion.base_choice_probabilities(bits, choices, *base_arrays, base_stats)
    all_choice_positions = np.flatnonzero(choices)
    probability = all_base[np.searchsorted(all_choice_positions, positions)]
    structural, raw_audit = hcpi.prefix_induction_features(
        ids, codes, lengths, payloads, payload_widths, starts, stream_widths,
        character_indices.astype(np.int64), prefix_lengths.astype(np.int64),
    )
    matrix = np.empty((len(positions), hcpi.FEATURES + 1), dtype=np.float32)
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    matrix[:, 0] = np.log(clipped / (1.0 - clipped)).astype(np.float32)
    matrix[:, 1:] = structural
    target_tokens = ids[character_indices]
    phase_ids = phases_by_token[target_tokens, prefix_lengths].astype(np.int16)
    if np.any(phase_ids < 0):
        raise RuntimeError("choice event lacks a semantic phase")
    targets = bits[positions].astype(np.uint8, copy=True)
    rows = max(len(positions), 1)
    audit = {
        "examples": int(len(positions)),
        "query_coverage": float(raw_audit[0] / rows),
        "mean_active_families": float(raw_audit[1] / rows),
        "maximum_prefix_score": int(raw_audit[7]),
        "maximum_source_bit_gap": int(raw_audit[8]),
        "active_phase_count": int(len(np.unique(phase_ids))),
    }
    del bits, choices, anchors, starts, stream_widths, all_positions, all_characters
    del all_base, all_choice_positions, structural, target_tokens
    return matrix, phase_ids, targets, probability, audit


def selected_phases(phase_ids: np.ndarray) -> list[int]:
    values, counts = np.unique(phase_ids, return_counts=True)
    return [
        int(value) for value, count in zip(values.tolist(), counts.tolist())
        if int(count) >= MINIMUM_PHASE_EXAMPLES
    ]


def train_models(
    matrix: np.ndarray,
    phase_ids: np.ndarray,
    targets: np.ndarray,
    columns: slice,
    phases: list[int],
) -> dict[int, HistGradientBoostingClassifier]:
    models: dict[int, HistGradientBoostingClassifier] = {}
    for phase in phases:
        rows = np.flatnonzero(phase_ids == phase)
        if len(np.unique(targets[rows])) < 2:
            continue
        model = causal.new_model()
        model.fit(matrix[rows, columns], targets[rows])
        models[phase] = model
    return models


def predict_models(
    matrix: np.ndarray,
    phase_ids: np.ndarray,
    base_probability: np.ndarray,
    models: dict[int, HistGradientBoostingClassifier],
    columns: slice,
) -> tuple[np.ndarray, float]:
    result = base_probability.copy()
    covered = 0
    for phase, model in models.items():
        rows = np.flatnonzero(phase_ids == phase)
        if len(rows):
            result[rows] = model.predict_proba(matrix[rows, columns])[:, 1]
            covered += len(rows)
    return result, covered / max(len(phase_ids), 1)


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
    phases_by_token = phase_lookup(codes, lengths)
    print(f"[PTPR-{name}] shared semantic-phase residual laws", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    train_x, train_phases, train_y, _, train_audit = examples(
        residual_train, codes, lengths, payloads, payload_widths, phases_by_token,
        grammar, base_arrays, base_stats, TRAIN_EXAMPLES,
    )
    phases = selected_phases(train_phases)
    full_models = train_models(train_x, train_phases, train_y, slice(None), phases)
    logit_models = train_models(train_x, train_phases, train_y, slice(0, 1), phases)
    del train_x, train_phases, train_y
    gc.collect()
    cal_x, cal_phases, cal_y, cal_base, cal_audit = examples(
        calibration, codes, lengths, payloads, payload_widths, phases_by_token,
        grammar, base_arrays, base_stats, None,
    )
    cal_full, cal_coverage = predict_models(
        cal_x, cal_phases, cal_base, full_models, slice(None),
    )
    cal_logit, _ = predict_models(
        cal_x, cal_phases, cal_base, logit_models, slice(0, 1),
    )
    cal_full_grid = fixed.bpc_grid(cal_y, cal_base, cal_full, len(calibration))
    cal_logit_grid = fixed.bpc_grid(cal_y, cal_base, cal_logit, len(calibration))
    full_index = min(range(len(WEIGHTS)), key=lambda i: (cal_full_grid[i], WEIGHTS[i]))
    logit_index = min(range(len(WEIGHTS)), key=lambda i: (cal_logit_grid[i], WEIGHTS[i]))
    del cal_x, cal_phases, cal_y, cal_base, cal_full, cal_logit
    gc.collect()
    test_x, test_phases, test_y, test_base, test_audit = examples(
        test, codes, lengths, payloads, payload_widths, phases_by_token,
        grammar, base_arrays, base_stats, None,
    )
    test_full, test_coverage = predict_models(
        test_x, test_phases, test_base, full_models, slice(None),
    )
    test_logit, _ = predict_models(
        test_x, test_phases, test_base, logit_models, slice(0, 1),
    )
    test_full_grid = fixed.bpc_grid(test_y, test_base, test_full, len(test))
    test_logit_grid = fixed.bpc_grid(test_y, test_base, test_logit, len(test))
    permutation = causal.node_permutation(test_phases, SEED + seed_offset)
    shuffled = test_x.copy()
    shuffled[:, 1:] = test_x[permutation, 1:]
    shuffled_full, _ = predict_models(
        shuffled, test_phases, test_base, full_models, slice(None),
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
        "trained_phase_models": len(full_models),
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
    del test_x, test_phases, test_y, test_base, test_full, test_logit, shuffled, shuffled_full
    gc.collect()
    return result


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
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
        "full_over_phase_logit_ge_0_02": true["full_gain_over_logit_only_bpc"] >= 0.02,
        "prefix_shuffle_ci_positive": true["prefix_feature_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "sources_outside_order64": true["test_audit"]["maximum_source_bit_gap"] >= 64,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_PHASE_TIED_PREFIX_RESIDUAL_TO_BOOLEAN"
        if all(gates.values()) else "KILL_PHASE_TIED_PREFIX_RESIDUAL_CIRCUIT"
    )
    result = {
        "schema": "GLIM4_01_PHASE_TIED_PREFIX_RESIDUAL_CIRCUIT_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "residual_train_chars": len(residual_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "base_table_bits": 23,
            "semantic_phases": PHASES,
            "long_prefix_features": hcpi.FEATURES,
            "history_window_characters": hcpi.WINDOW,
            "train_examples": TRAIN_EXAMPLES,
            "weights": WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "phase-tied sklearn diagnostic; no integer model, scaling, or 4-02 promotion",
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
        f"[PTPR] gain={true['gain_over_base_bpc']:+.6f} "
        f"prefix={true['full_gain_over_logit_only_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
