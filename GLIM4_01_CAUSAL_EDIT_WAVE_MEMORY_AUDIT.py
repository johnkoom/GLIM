#!/usr/bin/env python3
"""Causal integer edit-wave memory over the variable GLIM executable stream."""

from __future__ import annotations

import gc
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_AUDIT as canonical
import GLIM4_01_PHASE_PARSED_BINARY_BITFLOW_10M_LOCAL as phasecore
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = core.CACHE
DESIGN = ROOT / "GLIM4_01_CAUSAL_EDIT_WAVE_MEMORY_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_CAUSAL_EDIT_WAVE_MEMORY_10M_SCOUT.json"
TRAIN_CHARS = 10_000_000
CALIBRATION_SLICE = (0, 2_500)
TEST_SLICE = (2_500, 12_500)
TABLE_BITS = 25
MEMORY_BITS = 2_048
MINIMUM_DISTANCE = 64
TOP_K = 4
SCORE_CAP = 255
SCORE_BITS = 2_048
ALPHAS = np.asarray((0.0, 0.125, 0.25, 0.5, 1.0), dtype=np.float64)
SEED = 40_101_701


@njit(cache=True, nogil=True)
def edit_wave_one_window(
    bits: np.ndarray,
    phases: np.ndarray,
    base_probability: np.ndarray,
    start: int,
) -> tuple[np.ndarray, np.ndarray]:
    window_bits = MEMORY_BITS + SCORE_BITS
    residual = np.zeros(SCORE_BITS, dtype=np.float32)
    audit = np.zeros(4, dtype=np.int64)
    exact_previous = np.zeros(MEMORY_BITS + 2, dtype=np.int16)
    exact_current = np.zeros(MEMORY_BITS + 2, dtype=np.int16)
    structural_previous = np.zeros(MEMORY_BITS + 2, dtype=np.int16)
    structural_current = np.zeros(MEMORY_BITS + 2, dtype=np.int16)
    top_score = np.zeros(TOP_K, dtype=np.int16)
    top_bit = np.zeros(TOP_K, dtype=np.uint8)

    for local_position in range(1, window_bits):
        position = start + local_position
        maximum_distance = min(MEMORY_BITS, local_position)
        if local_position >= MEMORY_BITS:
            output = local_position - MEMORY_BITS
            if 1e-6 < base_probability[position] < 1.0 - 1e-6:
                for slot in range(TOP_K):
                    top_score[slot] = 0
                    top_bit[slot] = 0
                candidates = 0
                for distance in range(MINIMUM_DISTANCE, maximum_distance + 1):
                    past_successor = position - distance
                    score = structural_previous[distance]
                    if score <= 0 or phases[past_successor] != phases[position]:
                        continue
                    candidates += 1
                    slot = TOP_K - 1
                    if score <= top_score[slot]:
                        continue
                    while slot > 0 and score > top_score[slot - 1]:
                        top_score[slot] = top_score[slot - 1]
                        top_bit[slot] = top_bit[slot - 1]
                        slot -= 1
                    top_score[slot] = score
                    top_bit[slot] = bits[past_successor]
                if top_score[0] > 0:
                    one_weight = 0.5
                    zero_weight = 0.5
                    used = 0
                    for slot in range(TOP_K):
                        score = int(top_score[slot])
                        if score <= 0:
                            continue
                        used += 1
                        if top_bit[slot] == 1:
                            one_weight += score
                        else:
                            zero_weight += score
                    residual[output] = np.float32(math.log(one_weight / zero_weight))
                    audit[0] += 1
                    audit[1] += candidates
                    audit[2] += used
                    audit[3] += int(top_score[0])

        for distance in range(1, MEMORY_BITS + 1):
            if distance > maximum_distance:
                exact_current[distance] = 0
                structural_current[distance] = 0
                continue
            past = position - distance
            same_phase = phases[position] == phases[past]
            same_bit = bits[position] == bits[past]
            exact_match = same_phase and same_bit
            if exact_match:
                value = int(exact_previous[distance]) + 2
                exact_current[distance] = min(value, SCORE_CAP)
                match_score = 2
            else:
                exact_current[distance] = 0
                match_score = 0 if same_phase else -2

            best = int(structural_previous[distance])
            entered = -32768
            if not exact_match:
                entered = int(exact_previous[distance])
            if distance > 1:
                left_structural = int(structural_previous[distance - 1]) - 1
                if left_structural > best:
                    best = left_structural
                left_exact = int(exact_previous[distance - 1]) - 1
                if left_exact > entered:
                    entered = left_exact
            if distance < MEMORY_BITS:
                right_structural = int(structural_previous[distance + 1]) - 1
                if right_structural > best:
                    best = right_structural
                right_exact = int(exact_previous[distance + 1]) - 1
                if right_exact > entered:
                    entered = right_exact
            if entered > best:
                best = entered
            value = best + match_score
            if value < 0:
                value = 0
            elif value > SCORE_CAP:
                value = SCORE_CAP
            structural_current[distance] = value

        exact_previous, exact_current = exact_current, exact_previous
        structural_previous, structural_current = structural_current, structural_previous
    return residual, audit


def edit_wave_windows(
    bits: np.ndarray,
    phases: np.ndarray,
    base_probability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    window_bits = MEMORY_BITS + SCORE_BITS
    if len(bits) < window_bits:
        return (
            np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32), np.zeros(5, dtype=np.int64),
        )
    windows = 1 + (len(bits) - window_bits) // SCORE_BITS
    scored = windows * SCORE_BITS
    targets = bits[MEMORY_BITS:MEMORY_BITS + scored].astype(np.uint8, copy=True)
    probabilities = base_probability[MEMORY_BITS:MEMORY_BITS + scored].astype(np.float64, copy=True)
    residual = np.empty(scored, dtype=np.float32)
    audit = np.zeros(5, dtype=np.int64)

    first_residual, first_audit = edit_wave_one_window(bits, phases, base_probability, 0)
    residual[:SCORE_BITS] = first_residual
    audit[:4] += first_audit
    starts = [window * SCORE_BITS for window in range(1, windows)]
    if starts:
        workers = min(len(starts), max(1, os.cpu_count() or 1))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = pool.map(
                lambda start: edit_wave_one_window(bits, phases, base_probability, start),
                starts,
            )
            for window, (window_residual, window_audit) in enumerate(rows, start=1):
                lo = window * SCORE_BITS
                residual[lo:lo + SCORE_BITS] = window_residual
                audit[:4] += window_audit
    audit[4] = scored
    return targets, probabilities, residual, audit


def logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability.astype(np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def loss_bits(bits: np.ndarray, logits: np.ndarray) -> np.ndarray:
    return (np.logaddexp(0.0, logits) - bits.astype(np.float64) * logits) / math.log(2.0)


def score_grid(
    bits: np.ndarray,
    base_probability: np.ndarray,
    residual: np.ndarray,
    effective_characters: float,
) -> np.ndarray:
    base_logit = logit(base_probability)
    return np.asarray([
        loss_bits(bits, base_logit + float(alpha) * residual).sum() / effective_characters
        for alpha in ALPHAS
    ], dtype=np.float64)


def run_arm(
    name: str,
    base_train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
) -> dict[str, Any]:
    started = time.perf_counter()
    phases_by_token = canonical.phase.phase_lookup(codes, lengths)
    tables = g713.train_tables_variable(base_train, codes, lengths, TABLE_BITS)
    *base_arrays, base_stats = tables
    cal_bits, cal_phases, cal_p, cal_invalid = phasecore.encode_with_base_and_phase(
        calibration, codes, lengths, phases_by_token, *base_arrays, base_stats,
    )
    test_bits, test_phases, test_p, test_invalid = phasecore.encode_with_base_and_phase(
        test, codes, lengths, phases_by_token, *base_arrays, base_stats,
    )
    if cal_invalid or test_invalid:
        raise RuntimeError("phase lookup missed an executable bit")
    cal_y, cal_base, cal_residual, cal_audit = edit_wave_windows(cal_bits, cal_phases, cal_p)
    cal_effective_characters = len(calibration) * len(cal_y) / max(len(cal_bits), 1)
    cal_grid = score_grid(cal_y, cal_base, cal_residual, cal_effective_characters)
    selected = min(range(len(ALPHAS)), key=lambda index: (cal_grid[index], ALPHAS[index]))
    test_y, test_base, test_residual, test_audit = edit_wave_windows(test_bits, test_phases, test_p)
    test_effective_characters = len(test) * len(test_y) / max(len(test_bits), 1)
    test_grid = score_grid(test_y, test_base, test_residual, test_effective_characters)
    active = int(test_audit[0])
    result = {
        "arm": name,
        "selected_alpha": float(ALPHAS[selected]),
        "base_bpc": float(test_grid[0]),
        "combined_bpc": float(test_grid[selected]),
        "gain_over_base_bpc": float(test_grid[0] - test_grid[selected]),
        "calibration_bpc_by_alpha": {
            str(float(alpha)): float(cal_grid[index]) for index, alpha in enumerate(ALPHAS)
        },
        "test_bpc_by_alpha": {
            str(float(alpha)): float(test_grid[index]) for index, alpha in enumerate(ALPHAS)
        },
        "calibration_audit_raw": cal_audit.tolist(),
        "test_audit": {
            "active_bits": active,
            "active_fraction": float(active / max(len(test_y), 1)),
            "mean_candidates_when_active": float(test_audit[1] / max(active, 1)),
            "mean_topk_used_when_active": float(test_audit[2] / max(active, 1)),
            "mean_top_score_when_active": float(test_audit[3] / max(active, 1)),
            "scored_bits": int(test_audit[4]),
            "stream_bits": int(len(test_bits)),
            "effective_characters": float(test_effective_characters),
        },
        "finite": bool(np.isfinite(cal_grid).all() and np.isfinite(test_grid).all()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, cal_bits, cal_phases, cal_p, cal_y, cal_base, cal_residual
    del test_bits, test_phases, test_p, test_y, test_base, test_residual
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
    base_train = all_train[:TRAIN_CHARS]
    calibration = all_val[CALIBRATION_SLICE[0]:CALIBRATION_SLICE[1]]
    test = all_val[TEST_SLICE[0]:TEST_SLICE[1]]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(base_train, minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 200, False,
    )
    arms = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
        ("TOKEN", token_codes, token_lengths),
    ):
        print(f"[CEWM-{name}] integer causal edit wave", flush=True)
        arms[name] = run_arm(name, base_train, calibration, test, codes, lengths)
        print(
            f"[CEWM-{name}] base={arms[name]['base_bpc']:.6f} "
            f"full={arms[name]['combined_bpc']:.6f} "
            f"gain={arms[name]['gain_over_base_bpc']:+.6f}", flush=True,
        )
    margins = {
        name: arms["TRUE"]["gain_over_base_bpc"] - arms[name]["gain_over_base_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    gates = {
        "true_gain_ge_0_05": arms["TRUE"]["gain_over_base_bpc"] >= 0.05,
        "true_gain_minus_shuffle_ge_0_01": margins["SHUFFLE"] >= 0.01,
        "true_gain_minus_token_ge_0_02": margins["TOKEN"] >= 0.02,
        "true_active_coverage_positive": arms["TRUE"]["test_audit"]["active_fraction"] > 0.0,
        "controls_moved": shuffle_audit["moved_rate"] == 1.0 and token_audit["moved_rate"] == 1.0,
        "control_pair_multisets_equal": shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"],
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_EDIT_WAVE_TO_LARGE_AUDIT" if all(gates.values()) else "KILL_CAUSAL_EDIT_WAVE_MEMORY"
    result = {
        "schema": "GLIM4_01_CAUSAL_EDIT_WAVE_MEMORY_SCOUT_V1",
        "verdict": verdict,
        "configuration": {
            "train_chars": TRAIN_CHARS,
            "calibration_slice": list(CALIBRATION_SLICE),
            "test_slice": list(TEST_SLICE),
            "table_bits": TABLE_BITS,
            "memory_bits": MEMORY_BITS,
            "minimum_distance_bits": MINIMUM_DISTANCE,
            "top_k": TOP_K,
            "score_bits_per_independent_window": SCORE_BITS,
            "score_cap": SCORE_CAP,
            "match_same_phase_same_bit": 2,
            "match_same_phase_different_bit": 0,
            "phase_mismatch": -2,
            "offset_move_penalty": -1,
            "alphas": ALPHAS.tolist(),
        },
        "algorithm": {
            "state": "exact and edited 8-bit integer resonance waves over causal offsets",
            "structural_lane_requires_edit": True,
            "learned_projection_embedding_attention": False,
        },
        "arms": arms,
        "gain_margins": margins,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "cache_sha256": provenance.sha256_file(CACHE),
            "base_train_sha256": provenance.array_sha256(base_train),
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
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
