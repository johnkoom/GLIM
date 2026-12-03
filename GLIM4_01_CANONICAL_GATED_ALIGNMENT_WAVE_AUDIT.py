#!/usr/bin/env python3
"""Sparse long-range alignment wave gated by causal canonical GLIM addresses."""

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
import GLIM4_01_CAUSAL_EDIT_WAVE_MEMORY_AUDIT as edit
import GLIM4_01_CANONICAL_LABELED_ADDRESS_PHASE_CIRCUIT_AUDIT as canonical
import GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_AUDIT as hcpi
import GLIM4_01_PHASE_PARSED_BINARY_BITFLOW_10M_LOCAL as phasecore
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = edit.CACHE
DESIGN = ROOT / "GLIM4_01_CANONICAL_GATED_ALIGNMENT_WAVE_사전설계.md"
OUTPUT = ROOT / "GLIM4_01_CANONICAL_GATED_ALIGNMENT_WAVE_10M_SCOUT.json"
TRAIN_CHARS = 10_000_000
CALIBRATION_SLICE = (1_000_000, 1_002_500)
TEST_SLICE = (1_002_500, 1_012_500)
TABLE_BITS = 25
MEMORY_BITS = 2_048
SCORE_BITS = 2_048
MINIMUM_DISTANCE = 64
TOP_K = 4
SCORE_CAP = 255
MINIMUM_TRACK_SCORE = 12
FAMILIES = 7
PAIRED_FAMILY_START = 3
ALPHAS = np.asarray((0.0, 0.125, 0.25, 0.5, 1.0), dtype=np.float64)
SEED = 40_101_702


@njit(cache=True)
def stream_context_keys(
    ids: np.ndarray,
    lengths: np.ndarray,
    signatures: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    total_bits = 0
    for raw_token in ids:
        total_bits += int(lengths[int(raw_token)])
    keys = np.zeros((total_bits, FAMILIES), dtype=np.uint16)
    exact_pairs = np.zeros(total_bits, dtype=np.uint32)
    vocab_stride = len(signatures) + 1
    cursor = 0
    for character in range(len(ids)):
        token = int(ids[character])
        width = int(lengths[token])
        if character >= 2:
            query0 = int(ids[character - 2])
            query1 = int(ids[character - 1])
            q0_cho = int(signatures[query0, 0])
            q0_jung = int(signatures[query0, 1])
            q0_jong = int(signatures[query0, 2])
            q1_cho = int(signatures[query1, 0])
            q1_jung = int(signatures[query1, 1])
            q1_jong = int(signatures[query1, 2])
            row = np.empty(FAMILIES, dtype=np.uint16)
            row[0] = np.uint16(q1_cho)
            row[1] = np.uint16(q1_jung)
            row[2] = np.uint16(q1_jong)
            row[3] = np.uint16((q0_jong << 6) | q1_cho)
            row[4] = np.uint16((q0_jung << 6) | q1_jung)
            row[5] = np.uint16((q1_cho << 6) | q1_jung)
            row[6] = np.uint16((q1_jung << 6) | q1_jong)
            exact_pair = np.uint32((query0 + 1) * vocab_stride + query1 + 1)
            for bit in range(width):
                for family in range(FAMILIES):
                    keys[cursor + bit, family] = row[family]
                exact_pairs[cursor + bit] = exact_pair
        cursor += width
    return keys, exact_pairs


@njit(cache=True, nogil=True)
def canonical_wave_one_window(
    bits: np.ndarray,
    phases: np.ndarray,
    base_probability: np.ndarray,
    context_keys: np.ndarray,
    exact_pairs: np.ndarray,
    start: int,
) -> tuple[np.ndarray, np.ndarray]:
    window_bits = MEMORY_BITS + SCORE_BITS
    residual = np.zeros(SCORE_BITS, dtype=np.float32)
    audit = np.zeros(6, dtype=np.int64)
    previous = np.zeros(MEMORY_BITS + 2, dtype=np.int16)
    current = np.zeros(MEMORY_BITS + 2, dtype=np.int16)
    top_rank = np.zeros(TOP_K, dtype=np.int16)
    top_score = np.zeros(TOP_K, dtype=np.int16)
    top_matches = np.zeros(TOP_K, dtype=np.uint8)
    top_bit = np.zeros(TOP_K, dtype=np.uint8)

    for local_position in range(1, window_bits):
        position = start + local_position
        maximum_distance = min(MEMORY_BITS, local_position)
        if local_position >= MEMORY_BITS:
            output = local_position - MEMORY_BITS
            if 1e-6 < base_probability[position] < 1.0 - 1e-6:
                for slot in range(TOP_K):
                    top_rank[slot] = 0
                    top_score[slot] = 0
                    top_matches[slot] = 0
                    top_bit[slot] = 0
                candidates = 0
                for distance in range(MINIMUM_DISTANCE, maximum_distance + 1):
                    track_score = int(previous[distance])
                    if track_score < MINIMUM_TRACK_SCORE:
                        continue
                    past_successor = position - distance
                    if phases[past_successor] != phases[position]:
                        continue
                    pair = exact_pairs[position]
                    if pair == 0:
                        continue
                    if pair == exact_pairs[past_successor]:
                        audit[5] += 1
                        continue
                    matches = 0
                    paired_match = False
                    for family in range(FAMILIES):
                        if context_keys[position, family] == context_keys[past_successor, family]:
                            matches += 1
                            if family >= PAIRED_FAMILY_START:
                                paired_match = True
                    if not paired_match:
                        continue
                    candidates += 1
                    rank = matches * 256 + track_score
                    slot = TOP_K - 1
                    if rank <= top_rank[slot]:
                        continue
                    while slot > 0 and rank > top_rank[slot - 1]:
                        top_rank[slot] = top_rank[slot - 1]
                        top_score[slot] = top_score[slot - 1]
                        top_matches[slot] = top_matches[slot - 1]
                        top_bit[slot] = top_bit[slot - 1]
                        slot -= 1
                    top_rank[slot] = np.int16(rank)
                    top_score[slot] = np.int16(track_score)
                    top_matches[slot] = np.uint8(matches)
                    top_bit[slot] = bits[past_successor]
                if top_rank[0] > 0:
                    one_weight = 0.5
                    zero_weight = 0.5
                    used = 0
                    for slot in range(TOP_K):
                        track_score = int(top_score[slot])
                        matches = int(top_matches[slot])
                        if track_score <= 0 or matches <= 0:
                            continue
                        used += 1
                        weight = track_score * matches
                        if top_bit[slot] == 1:
                            one_weight += weight
                        else:
                            zero_weight += weight
                    residual[output] = np.float32(math.log(one_weight / zero_weight))
                    audit[0] += 1
                    audit[1] += candidates
                    audit[2] += used
                    audit[3] += int(top_score[0])
                    audit[4] += int(top_matches[0])

        for distance in range(1, MEMORY_BITS + 1):
            if distance > maximum_distance:
                current[distance] = 0
                continue
            past = position - distance
            pair = exact_pairs[position]
            if pair == 0:
                current[distance] = 0
                continue
            if pair == exact_pairs[past]:
                audit[5] += 1
                current[distance] = 0
                continue
            paired_match = False
            for family in range(PAIRED_FAMILY_START, FAMILIES):
                if context_keys[position, family] == context_keys[past, family]:
                    paired_match = True
                    break
            if not paired_match:
                current[distance] = 0
                continue
            same_phase = phases[position] == phases[past]
            same_bit = bits[position] == bits[past]
            if same_phase and same_bit:
                match_score = 2
            elif same_phase:
                match_score = 0
            else:
                match_score = -2
            best = int(previous[distance])
            if distance > 1:
                shifted = int(previous[distance - 1]) - 1
                if shifted > best:
                    best = shifted
            if distance < MEMORY_BITS:
                shifted = int(previous[distance + 1]) - 1
                if shifted > best:
                    best = shifted
            value = best + match_score
            if value < 0:
                value = 0
            elif value > SCORE_CAP:
                value = SCORE_CAP
            current[distance] = value
        previous, current = current, previous
    return residual, audit


def canonical_wave_windows(
    bits: np.ndarray,
    phases: np.ndarray,
    base_probability: np.ndarray,
    context_keys: np.ndarray,
    exact_pairs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    window_bits = MEMORY_BITS + SCORE_BITS
    if len(bits) < window_bits:
        return (
            np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float32), np.zeros(7, dtype=np.int64),
        )
    windows = 1 + (len(bits) - window_bits) // SCORE_BITS
    scored = windows * SCORE_BITS
    targets = bits[MEMORY_BITS:MEMORY_BITS + scored].astype(np.uint8, copy=True)
    probabilities = base_probability[MEMORY_BITS:MEMORY_BITS + scored].astype(np.float64, copy=True)
    residual = np.empty(scored, dtype=np.float32)
    audit = np.zeros(7, dtype=np.int64)

    first_residual, first_audit = canonical_wave_one_window(
        bits, phases, base_probability, context_keys, exact_pairs, 0,
    )
    residual[:SCORE_BITS] = first_residual
    audit[:6] += first_audit
    starts = [window * SCORE_BITS for window in range(1, windows)]
    if starts:
        workers = min(len(starts), max(1, os.cpu_count() or 1))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = pool.map(
                lambda start: canonical_wave_one_window(
                    bits, phases, base_probability, context_keys, exact_pairs, start,
                ),
                starts,
            )
            for window, (window_residual, window_audit) in enumerate(rows, start=1):
                lo = window * SCORE_BITS
                residual[lo:lo + SCORE_BITS] = window_residual
                audit[:6] += window_audit
    audit[6] = scored
    return targets, probabilities, residual, audit


def score_grid(
    bits: np.ndarray,
    base_probability: np.ndarray,
    residual: np.ndarray,
    effective_characters: float,
) -> np.ndarray:
    base_logit = edit.logit(base_probability)
    return np.asarray([
        edit.loss_bits(bits, base_logit + float(alpha) * residual).sum() / effective_characters
        for alpha in ALPHAS
    ], dtype=np.float64)


def encode_arm(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases_by_token: np.ndarray,
    signatures: np.ndarray,
    base_arrays: list[np.ndarray],
    base_stats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bits, phases, probability, invalid = phasecore.encode_with_base_and_phase(
        ids, codes, lengths, phases_by_token, *base_arrays, base_stats,
    )
    if invalid:
        raise RuntimeError("phase lookup missed an executable bit")
    context_keys, exact_pairs = stream_context_keys(ids, lengths, signatures)
    if len(context_keys) != len(bits) or len(exact_pairs) != len(bits):
        raise RuntimeError("causal context stream length mismatch")
    return bits, phases, probability, context_keys, exact_pairs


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
    payloads, payload_widths = hcpi.component_parts(codes, lengths)
    signatures = canonical.coarse_signatures(payloads, payload_widths)
    tables = g713.train_tables_variable(base_train, codes, lengths, TABLE_BITS)
    *base_arrays, base_stats = tables
    cal = encode_arm(
        calibration, codes, lengths, phases_by_token, signatures, base_arrays, base_stats,
    )
    test_row = encode_arm(
        test, codes, lengths, phases_by_token, signatures, base_arrays, base_stats,
    )
    cal_bits, cal_phases, cal_p, cal_keys, cal_pairs = cal
    test_bits, test_phases, test_p, test_keys, test_pairs = test_row
    cal_y, cal_base, cal_residual, cal_audit = canonical_wave_windows(
        cal_bits, cal_phases, cal_p, cal_keys, cal_pairs,
    )
    cal_effective_characters = len(calibration) * len(cal_y) / max(len(cal_bits), 1)
    cal_grid = score_grid(cal_y, cal_base, cal_residual, cal_effective_characters)
    selected = min(range(len(ALPHAS)), key=lambda index: (cal_grid[index], ALPHAS[index]))
    test_y, test_base, test_residual, test_audit = canonical_wave_windows(
        test_bits, test_phases, test_p, test_keys, test_pairs,
    )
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
            "mean_top_family_matches_when_active": float(test_audit[4] / max(active, 1)),
            "exact_pair_candidates_excluded": int(test_audit[5]),
            "scored_bits": int(test_audit[6]),
            "stream_bits": int(len(test_bits)),
            "effective_characters": float(test_effective_characters),
        },
        "runtime_ring_state_bytes": int(MEMORY_BITS * (FAMILIES * 2 + 4 + 2)),
        "finite": bool(np.isfinite(cal_grid).all() and np.isfinite(test_grid).all()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del tables, base_arrays, base_stats, cal, test_row
    del cal_bits, cal_phases, cal_p, cal_keys, cal_pairs, cal_y, cal_base, cal_residual
    del test_bits, test_phases, test_p, test_keys, test_pairs, test_y, test_base, test_residual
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
        print(f"[CGAW-{name}] canonical-gated alignment wave", flush=True)
        arms[name] = run_arm(name, base_train, calibration, test, codes, lengths)
        print(
            f"[CGAW-{name}] base={arms[name]['base_bpc']:.6f} "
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
        "true_canonical_gate_active": arms["TRUE"]["test_audit"]["active_fraction"] > 0.0,
        "true_exact_pair_exclusion_active": arms["TRUE"]["test_audit"]["exact_pair_candidates_excluded"] > 0,
        "controls_moved": shuffle_audit["moved_rate"] == 1.0 and token_audit["moved_rate"] == 1.0,
        "control_pair_multisets_equal": shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"],
        "same_runtime_state_bytes": len({row["runtime_ring_state_bytes"] for row in arms.values()}) == 1,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_CANONICAL_GATED_WAVE_TO_LARGE_AUDIT" if all(gates.values()) else "KILL_CANONICAL_GATED_ALIGNMENT_WAVE"
    result = {
        "schema": "GLIM4_01_CANONICAL_GATED_ALIGNMENT_WAVE_SCOUT_V1",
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
            "minimum_track_score": MINIMUM_TRACK_SCORE,
            "canonical_families": FAMILIES,
            "paired_families": FAMILIES - PAIRED_FAMILY_START,
            "alphas": ALPHAS.tolist(),
        },
        "algorithm": {
            "state": "integer variable-offset wave gated at every step by paired canonical GLIM addresses",
            "exact_two_character_context_excluded": True,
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
