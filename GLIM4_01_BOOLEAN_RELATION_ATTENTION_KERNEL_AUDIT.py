#!/usr/bin/env python3
"""Learned Boolean query-key relation kernel over native GLIM component bits."""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit
from sklearn.ensemble import HistGradientBoostingClassifier

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_AUDIT as local
import GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL as forest
import GLIM4_01_ORDER64_RESIDUAL_BIT_BOOST_DIAGNOSTIC as diagnostic
import GLIM4_01_RESIDUAL_BIT_BOOST_CAUSAL_AUDIT as causal
import GLIM4_01_STRUCTURAL_INDUCTION_RESIDUAL_CIRCUIT_AUDIT as fixed
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SEALED = local.SEALED
PARENT = ROOT / "GLIM4_01_CANONICAL_LABELED_ADDRESS_REPLICATION_1M_50K.json"
DESIGN = ROOT / "GLIM4_01_BOOLEAN_RELATION_ATTENTION_KERNEL_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_BOOLEAN_RELATION_ATTENTION_KERNEL_1M.json"
WINDOW = 64
CANDIDATE_CAP = 8
PAIR_FEATURES = 46
KERNEL_TRAIN_EVENTS = 100_000
KERNEL_TRAIN_PAIRS = 600_000
FINAL_TRAIN_EVENTS = 200_000
KERNEL_OUTPUTS = 6
MINIMUM_PAIR_PHASE = 2048
SEED = 40_101_656
WEIGHTS = fixed.WEIGHTS


def new_kernel_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        loss="log_loss", learning_rate=0.1, max_iter=32,
        max_leaf_nodes=15, max_depth=4, min_samples_leaf=128,
        l2_regularization=8.0, random_state=SEED, early_stopping=False,
    )


def prepare_events(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases_by_token: np.ndarray,
    grammar: base.LegalGrammar,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
    limit: int | None,
) -> dict[str, np.ndarray]:
    bits, choices, _nodes, anchors = base.encode_stream(ids, codes, lengths, grammar)
    starts, widths = fixed.character_starts(ids, lengths)
    all_positions = np.flatnonzero(choices)
    all_characters = np.searchsorted(starts, anchors[all_positions], side="left")
    keep = all_characters >= WINDOW + 2
    all_positions = all_positions[keep]
    all_characters = all_characters[keep]
    if limit is not None and len(all_positions) > limit:
        selected = np.linspace(0, len(all_positions) - 1, limit, dtype=np.int64)
        positions = all_positions[selected]
        characters = all_characters[selected]
    else:
        positions = all_positions
        characters = all_characters
    prefix_lengths = positions - anchors[positions]
    all_base = local.fusion.base_choice_probabilities(bits, choices, *base_arrays, base_stats)
    all_choice_positions = np.flatnonzero(choices)
    probability = all_base[np.searchsorted(all_choice_positions, positions)]
    target_tokens = ids[characters]
    phases = phases_by_token[target_tokens, prefix_lengths].astype(np.int16)
    targets = bits[positions].astype(np.uint8, copy=True)
    return {
        "bits": bits,
        "choices": choices,
        "anchors": anchors,
        "starts": starts,
        "widths": widths,
        "positions": positions.astype(np.int64, copy=False),
        "characters": characters.astype(np.int64, copy=False),
        "prefix_lengths": prefix_lengths.astype(np.int64, copy=False),
        "probability": probability.astype(np.float64, copy=False),
        "phases": phases,
        "targets": targets,
    }


@njit
def extract_pair_records(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    signatures: np.ndarray,
    starts: np.ndarray,
    widths: np.ndarray,
    characters: np.ndarray,
    prefix_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    maximum = len(characters) * CANDIDATE_CAP
    features = np.zeros((maximum, PAIR_FEATURES), dtype=np.uint8)
    event_rows = np.empty(maximum, dtype=np.int32)
    audit = np.zeros(7, dtype=np.int64)
    cursor = 0
    for event in range(len(characters)):
        current = int(characters[event])
        query0 = int(ids[current - 2])
        query1 = int(ids[current - 1])
        current_token = int(ids[current])
        current_length = int(lengths[current_token])
        prefix_length = int(prefix_lengths[event])
        current_prefix = np.uint64(0)
        if prefix_length > 0:
            current_prefix = codes[current_token] >> np.uint64(current_length - prefix_length)
        accepted = 0
        lower = max(1, current - WINDOW - 1)
        for memory1 in range(current - 2, lower - 1, -1):
            if accepted >= CANDIDATE_CAP:
                break
            successor = memory1 + 1
            bit_gap = int(starts[current] - (starts[successor] + widths[successor]))
            if bit_gap < 64:
                continue
            memory0 = int(ids[memory1 - 1])
            memory1_token = int(ids[memory1])
            if (
                codes[query0] == codes[memory0]
                and lengths[query0] == lengths[memory0]
                and codes[query1] == codes[memory1_token]
                and lengths[query1] == lengths[memory1_token]
            ):
                audit[2] += 1
                continue
            successor_token = int(ids[successor])
            successor_length = int(lengths[successor_token])
            if successor_length <= prefix_length:
                continue
            if prefix_length > 0:
                candidate_prefix = codes[successor_token] >> np.uint64(successor_length - prefix_length)
                if candidate_prefix != current_prefix:
                    continue
            shift = successor_length - 1 - prefix_length
            next_bit = int((codes[successor_token] >> np.uint64(shift)) & np.uint64(1))
            features[cursor, 0] = next_bit
            component = 0
            column = 1
            for side in range(2):
                query_token = query0 if side == 0 else query1
                candidate_token = memory0 if side == 0 else memory1_token
                for role in range(3):
                    query_signature = int(signatures[query_token, role])
                    candidate_signature = int(signatures[candidate_token, role])
                    for bit in range(6):
                        query_bit = (query_signature >> bit) & 1
                        candidate_bit = (candidate_signature >> bit) & 1
                        features[cursor, column] = 1 if query_bit == candidate_bit else 0
                        column += 1
                    features[cursor, 37 + component] = 1 if query_signature == candidate_signature else 0
                    component += 1
            gap = current - successor
            if gap <= 8:
                features[cursor, 43] = 1
            elif gap <= 24:
                features[cursor, 44] = 1
            else:
                features[cursor, 45] = 1
            event_rows[cursor] = event
            cursor += 1
            accepted += 1
            audit[3] += gap
            if bit_gap > audit[4]:
                audit[4] = bit_gap
        if accepted > 0:
            audit[0] += 1
            audit[1] += accepted
        if accepted == CANDIDATE_CAP:
            audit[5] += 1
    audit[6] = cursor
    return features[:cursor], event_rows[:cursor], audit


def train_kernel_models(
    pair_x: np.ndarray,
    pair_events: np.ndarray,
    phases: np.ndarray,
    targets: np.ndarray,
) -> tuple[dict[int, HistGradientBoostingClassifier], dict[int, float], dict[str, Any]]:
    pair_phases = phases[pair_events]
    pair_targets = targets[pair_events]
    if len(pair_x) > KERNEL_TRAIN_PAIRS:
        selected = np.linspace(0, len(pair_x) - 1, KERNEL_TRAIN_PAIRS, dtype=np.int64)
        pair_x = pair_x[selected]
        pair_phases = pair_phases[selected]
        pair_targets = pair_targets[selected]
    models: dict[int, HistGradientBoostingClassifier] = {}
    priors: dict[int, float] = {}
    counts: dict[str, int] = {}
    for phase in np.unique(pair_phases):
        value = int(phase)
        rows = np.flatnonzero(pair_phases == phase)
        counts[str(value)] = int(len(rows))
        prior = (float(pair_targets[rows].sum()) + 0.5) / (len(rows) + 1.0)
        priors[value] = prior
        if len(rows) < MINIMUM_PAIR_PHASE or len(np.unique(pair_targets[rows])) < 2:
            continue
        model = new_kernel_model()
        model.fit(pair_x[rows], pair_targets[rows])
        models[value] = model
    return models, priors, {
        "sampled_pairs": int(len(pair_x)),
        "trained_phase_models": len(models),
        "pair_counts_by_phase": counts,
    }


@njit
def aggregate_pair_residuals(
    pair_events: np.ndarray,
    pair_probability: np.ndarray,
    pair_prior: np.ndarray,
    pair_nextbit: np.ndarray,
    event_count: int,
) -> np.ndarray:
    output = np.zeros((event_count, KERNEL_OUTPUTS), dtype=np.float32)
    count = np.zeros(event_count, dtype=np.int64)
    residual_sum = np.zeros(event_count, dtype=np.float64)
    absolute_sum = np.zeros(event_count, dtype=np.float64)
    maximum = np.full(event_count, -20.0, dtype=np.float64)
    minimum = np.full(event_count, 20.0, dtype=np.float64)
    nextbit_sum = np.zeros(event_count, dtype=np.float64)
    for row in range(len(pair_events)):
        event = int(pair_events[row])
        p = min(max(float(pair_probability[row]), 1e-6), 1.0 - 1e-6)
        prior = min(max(float(pair_prior[row]), 1e-6), 1.0 - 1e-6)
        residual = math.log(p / (1.0 - p)) - math.log(prior / (1.0 - prior))
        count[event] += 1
        residual_sum[event] += residual
        absolute_sum[event] += abs(residual)
        if residual > maximum[event]:
            maximum[event] = residual
        if residual < minimum[event]:
            minimum[event] = residual
        nextbit_sum[event] += pair_nextbit[row]
    denominator = math.log1p(CANDIDATE_CAP)
    for event in range(event_count):
        n = count[event]
        if n == 0:
            continue
        output[event, 0] = math.log1p(n) / denominator
        output[event, 1] = residual_sum[event] / n
        output[event, 2] = absolute_sum[event] / n
        output[event, 3] = maximum[event]
        output[event, 4] = minimum[event]
        output[event, 5] = nextbit_sum[event] / n
    return output


def kernel_outputs(
    pair_x: np.ndarray,
    pair_events: np.ndarray,
    phases: np.ndarray,
    models: dict[int, HistGradientBoostingClassifier],
    priors: dict[int, float],
) -> tuple[np.ndarray, dict[str, Any]]:
    pair_phases = phases[pair_events]
    probability = np.empty(len(pair_x), dtype=np.float64)
    prior_values = np.empty(len(pair_x), dtype=np.float64)
    covered = 0
    for phase in np.unique(pair_phases):
        value = int(phase)
        rows = np.flatnonzero(pair_phases == phase)
        prior = priors.get(value, 0.5)
        prior_values[rows] = prior
        model = models.get(value)
        if model is None:
            probability[rows] = prior
        else:
            probability[rows] = model.predict_proba(pair_x[rows])[:, 1]
            covered += len(rows)
    outputs = aggregate_pair_residuals(
        pair_events, probability, prior_values, pair_x[:, 0], len(phases),
    )
    return outputs, {
        "pairs": int(len(pair_x)),
        "model_pair_coverage": float(covered / max(len(pair_x), 1)),
        "event_coverage": float(np.count_nonzero(outputs[:, 0]) / max(len(outputs), 1)),
    }


def event_matrix(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    payloads: np.ndarray,
    payload_widths: np.ndarray,
    signatures: np.ndarray,
    phases_by_token: np.ndarray,
    grammar: base.LegalGrammar,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
    near_columns: np.ndarray,
    kernel_models: dict[int, HistGradientBoostingClassifier],
    kernel_priors: dict[int, float],
    limit: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    events = prepare_events(
        ids, codes, lengths, phases_by_token, grammar, base_arrays, base_stats, limit,
    )
    pair_x, pair_events, pair_audit = extract_pair_records(
        ids, codes, lengths, signatures, events["starts"], events["widths"],
        events["characters"], events["prefix_lengths"],
    )
    kernel, kernel_audit = kernel_outputs(
        pair_x, pair_events, events["phases"], kernel_models, kernel_priors,
    )
    local_values, local_audit = local.labeled_address_features(
        ids, codes, lengths, signatures, events["starts"], events["widths"],
        events["characters"], events["prefix_lengths"],
    )
    near_full = local.aligned.aligned_history_matrix(
        ids, codes, lengths, events["anchors"], events["positions"], 256, 8, 49,
    )
    comparator_end = 1 + local.NEAR_FEATURES + local.QUERY_BITS + local.FAR_FEATURES
    matrix = np.empty((len(events["positions"]), comparator_end + KERNEL_OUTPUTS), dtype=np.float32)
    clipped = np.clip(events["probability"], 1e-6, 1.0 - 1e-6)
    matrix[:, 0] = np.log(clipped / (1.0 - clipped)).astype(np.float32)
    matrix[:, 1:1 + local.NEAR_FEATURES] = near_full[:, near_columns]
    matrix[:, 1 + local.NEAR_FEATURES:comparator_end] = local_values
    matrix[:, comparator_end:] = kernel
    rows = max(len(matrix), 1)
    audit = {
        "examples": int(len(matrix)),
        "local_address_coverage": float(local_audit[0] / rows),
        "kernel_event_coverage": kernel_audit["event_coverage"],
        "kernel_pair_coverage": kernel_audit["model_pair_coverage"],
        "candidate_pairs": kernel_audit["pairs"],
        "mean_candidates": float(pair_audit[1] / rows),
        "exact_pair_candidates_excluded": int(pair_audit[2]),
        "maximum_source_bit_gap": int(pair_audit[4]),
        "candidate_cap_hit_rate": float(pair_audit[5] / rows),
        "active_phase_count": int(len(np.unique(events["phases"]))),
    }
    phases = events["phases"]
    targets = events["targets"]
    probability = events["probability"]
    del events, pair_x, pair_events, pair_audit, kernel, local_values, near_full
    gc.collect()
    return matrix, phases, targets, probability, audit


def run_arm(
    name: str,
    base_train: np.ndarray,
    kernel_train: np.ndarray,
    circuit_train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: base.LegalGrammar,
    near_columns: np.ndarray,
    seed_offset: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    payloads, payload_widths = local.hcpi.component_parts(codes, lengths)
    signatures = local.coarse_signatures(payloads, payload_widths)
    phases_by_token = local.phase.phase_lookup(codes, lengths)
    comparator_end = 1 + local.NEAR_FEATURES + local.QUERY_BITS + local.FAR_FEATURES
    print(f"[BRAK-{name}] train disjoint Boolean relation kernel", flush=True)
    tables = g713.train_tables_variable(base_train, codes, lengths, 23)
    *base_arrays, base_stats = tables
    kernel_events = prepare_events(
        kernel_train, codes, lengths, phases_by_token,
        grammar, base_arrays, base_stats, KERNEL_TRAIN_EVENTS,
    )
    pair_x, pair_events, kernel_pair_audit = extract_pair_records(
        kernel_train, codes, lengths, signatures,
        kernel_events["starts"], kernel_events["widths"],
        kernel_events["characters"], kernel_events["prefix_lengths"],
    )
    kernel_models, kernel_priors, kernel_train_audit = train_kernel_models(
        pair_x, pair_events, kernel_events["phases"], kernel_events["targets"],
    )
    del kernel_events, pair_x, pair_events
    gc.collect()
    train_x, train_phases, train_y, _, train_audit = event_matrix(
        circuit_train, codes, lengths, payloads, payload_widths, signatures,
        phases_by_token, grammar, base_arrays, base_stats, near_columns,
        kernel_models, kernel_priors, FINAL_TRAIN_EVENTS,
    )
    phases = local.phase.selected_phases(train_phases)
    full_models = local.phase.train_models(train_x, train_phases, train_y, slice(None), phases)
    comparator_models = local.phase.train_models(
        train_x, train_phases, train_y, slice(0, comparator_end), phases,
    )
    del train_x, train_phases, train_y
    gc.collect()
    cal_x, cal_phases, cal_y, cal_base, cal_audit = event_matrix(
        calibration, codes, lengths, payloads, payload_widths, signatures,
        phases_by_token, grammar, base_arrays, base_stats, near_columns,
        kernel_models, kernel_priors, None,
    )
    cal_full, cal_coverage = local.phase.predict_models(cal_x, cal_phases, cal_base, full_models, slice(None))
    cal_comparator, _ = local.phase.predict_models(
        cal_x, cal_phases, cal_base, comparator_models, slice(0, comparator_end),
    )
    cal_full_grid = fixed.bpc_grid(cal_y, cal_base, cal_full, len(calibration))
    cal_comparator_grid = fixed.bpc_grid(cal_y, cal_base, cal_comparator, len(calibration))
    full_index = min(range(len(WEIGHTS)), key=lambda i: (cal_full_grid[i], WEIGHTS[i]))
    comparator_index = min(range(len(WEIGHTS)), key=lambda i: (cal_comparator_grid[i], WEIGHTS[i]))
    del cal_x, cal_phases, cal_y, cal_base, cal_full, cal_comparator
    gc.collect()
    test_x, test_phases, test_y, test_base, test_audit = event_matrix(
        test, codes, lengths, payloads, payload_widths, signatures,
        phases_by_token, grammar, base_arrays, base_stats, near_columns,
        kernel_models, kernel_priors, None,
    )
    test_full, test_coverage = local.phase.predict_models(test_x, test_phases, test_base, full_models, slice(None))
    test_comparator, _ = local.phase.predict_models(
        test_x, test_phases, test_base, comparator_models, slice(0, comparator_end),
    )
    test_full_grid = fixed.bpc_grid(test_y, test_base, test_full, len(test))
    test_comparator_grid = fixed.bpc_grid(test_y, test_base, test_comparator, len(test))
    permutation = causal.node_permutation(test_phases, SEED + seed_offset)
    shuffled = test_x.copy()
    shuffled[:, comparator_end:] = test_x[permutation, comparator_end:]
    shuffled_full, _ = local.phase.predict_models(shuffled, test_phases, test_base, full_models, slice(None))
    clean_loss = fixed.selected_loss(test_y, test_base, test_full, float(WEIGHTS[full_index]))
    shuffled_loss = fixed.selected_loss(test_y, test_base, shuffled_full, float(WEIGHTS[full_index]))
    choice_rate = len(test_y) / len(test)
    result = {
        "arm": name,
        "selected_full_weight": float(WEIGHTS[full_index]),
        "selected_comparator_weight": float(WEIGHTS[comparator_index]),
        "base_bpc": float(test_full_grid[0]),
        "comparator_bpc": float(test_comparator_grid[comparator_index]),
        "full_bpc": float(test_full_grid[full_index]),
        "gain_over_base_bpc": float(test_full_grid[0] - test_full_grid[full_index]),
        "kernel_gain_over_comparator_bpc": float(
            test_comparator_grid[comparator_index] - test_full_grid[full_index]
        ),
        "kernel_shuffle": causal.block_ci(shuffled_loss - clean_loss, choice_rate),
        "calibration_full_bpc_by_weight": {
            str(float(weight)): float(cal_full_grid[index]) for index, weight in enumerate(WEIGHTS)
        },
        "test_full_bpc_by_weight": {
            str(float(weight)): float(test_full_grid[index]) for index, weight in enumerate(WEIGHTS)
        },
        "kernel_train_audit": kernel_train_audit,
        "kernel_pair_audit_raw": kernel_pair_audit.tolist(),
        "circuit_train_audit": train_audit,
        "calibration_audit": cal_audit,
        "test_audit": test_audit,
        "trained_kernel_phase_models": len(kernel_models),
        "trained_final_phase_models": len(full_models),
        "calibration_coverage": float(cal_coverage),
        "test_coverage": float(test_coverage),
        "finite": bool(
            np.isfinite(cal_full_grid).all() and np.isfinite(cal_comparator_grid).all()
            and np.isfinite(test_full_grid).all() and np.isfinite(test_comparator_grid).all()
            and np.isfinite(clean_loss).all() and np.isfinite(shuffled_loss).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, kernel_models, kernel_priors
    del full_models, comparator_models, test_x, test_phases, test_y, test_base
    del test_full, test_comparator, shuffled, shuffled_full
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
    base_train = all_train[:500_000]
    kernel_train = all_train[500_000:750_000]
    circuit_train = all_train[750_000:1_000_000]
    calibration = all_train[1_187_500:1_200_000]
    test = all_train[1_200_000:1_250_000]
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
            name, base_train, kernel_train, circuit_train, calibration, test,
            codes, lengths, grammar, near_columns, offset,
        )
    margins = {
        name: arms[name]["full_bpc"] - arms["TRUE"]["full_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    true = arms["TRUE"]
    gates = {
        "true_gain_ge_0_20": true["gain_over_base_bpc"] >= 0.20,
        "kernel_gain_ge_0_02": true["kernel_gain_over_comparator_bpc"] >= 0.02,
        "kernel_shuffle_ci_positive": true["kernel_shuffle"]["ci95_low"] > 0.0,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "source_outside_order64": true["test_audit"]["maximum_source_bit_gap"] >= 64,
        "exact_pairs_excluded": true["test_audit"]["exact_pair_candidates_excluded"] > 0,
        "disjoint_kernel_and_circuit_train": True,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_BOOLEAN_RELATION_ATTENTION_TO_SCALE"
        if all(gates.values()) else "KILL_BOOLEAN_RELATION_ATTENTION_KERNEL"
    )
    result = {
        "schema": "GLIM4_01_BOOLEAN_RELATION_ATTENTION_KERNEL_V1",
        "verdict": verdict,
        "configuration": {
            "base_train_chars": len(base_train),
            "kernel_train_chars": len(kernel_train),
            "circuit_train_chars": len(circuit_train),
            "calibration_chars": len(calibration),
            "test_chars": len(test),
            "kernel_train_events": KERNEL_TRAIN_EVENTS,
            "kernel_train_pair_cap": KERNEL_TRAIN_PAIRS,
            "final_train_events": FINAL_TRAIN_EVENTS,
            "candidate_cap": CANDIDATE_CAP,
            "pair_boolean_features": PAIR_FEATURES,
            "kernel_output_features": KERNEL_OUTPUTS,
            "window_characters": WINDOW,
            "weights": WEIGHTS.tolist(),
        },
        "arms": arms,
        "margins": margins,
        "gates": gates,
        "claim_boundary": "1M Boolean relation-attention audit; no scale/executable/4-02 claim",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_sha256": provenance.sha256_file(PARENT),
            "cache_sha256": provenance.sha256_file(CACHE),
            "kernel_train_sha256": provenance.array_sha256(kernel_train),
            "circuit_train_sha256": provenance.array_sha256(circuit_train),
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
        f"[BRAK] gain={true['gain_over_base_bpc']:+.6f} "
        f"kernel={true['kernel_gain_over_comparator_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
