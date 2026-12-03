#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Integer-only modular rotor helpers for GLIM3 402P."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


MODULI = (19, 21, 28)
Q31_MAX = (1 << 31) - 1
READ_WEIGHT_BITS = 30
BOOTSTRAP_REPS = 5_000


def hangul_components(character: str) -> tuple[int, int, int] | None:
    if len(character) != 1:
        return None
    offset = ord(character) - 0xAC00
    if not 0 <= offset < 19 * 21 * 28:
        return None
    return (
        offset // (21 * 28),
        (offset % (21 * 28)) // 28,
        offset % 28,
    )


def hangul_from_components(components: tuple[int, int, int]) -> str:
    cho, jung, jong = (int(value) for value in components)
    if not (0 <= cho < 19 and 0 <= jung < 21 and 0 <= jong < 28):
        raise ValueError("Hangul component escaped canonical product")
    return chr(0xAC00 + cho * 21 * 28 + jung * 28 + jong)


def rotate_hangul(character: str, delta: tuple[int, int, int]) -> str:
    source = hangul_components(character)
    if source is None:
        return character
    target = tuple(
        (source[index] + int(delta[index])) % MODULI[index]
        for index in range(3)
    )
    return hangul_from_components(target)


def frame_bits(character: str, encoder: Any) -> np.ndarray | None:
    encoded = encoder.encode_syllable(character)
    if encoded is None:
        return None
    if len(encoded) != 58 or set(encoded) - {"0", "1"}:
        raise ValueError("noncanonical GLIM58 serialization")
    return np.fromiter((bit == "1" for bit in encoded), dtype=np.uint8, count=58)


def unique_argmax(scores: np.ndarray) -> tuple[int, bool]:
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError("unique_argmax expects one nonempty vector")
    maximum = int(scores.max())
    winners = np.flatnonzero(scores == maximum)
    if winners.size != 1:
        return 0, False
    return int(winners[0]), True


def compile_q31(
    histograms: list[np.ndarray], totals: np.ndarray
) -> list[np.ndarray]:
    if len(histograms) != 3 or totals.ndim != 1:
        raise ValueError("invalid categorical histogram payload")
    vocabulary_size = len(totals)
    observed = np.flatnonzero(totals > 0)
    compiled: list[np.ndarray] = []
    for modulus, histogram in zip(MODULI, histograms):
        if histogram.shape != (modulus, vocabulary_size):
            raise ValueError("histogram shape mismatch")
        output = np.zeros((vocabulary_size, modulus), dtype=np.int64)
        for lender in observed:
            denominator = int(totals[lender])
            column = histogram[:, lender]
            if int(column.sum()) != denominator:
                raise ValueError("component histogram mass mismatch")
            for value in np.flatnonzero(column):
                numerator = int(column[value]) * Q31_MAX
                output[lender, value] = (
                    numerator + denominator // 2
                ) // denominator
        if np.any(output < 0) or np.any(output > Q31_MAX):
            raise ValueError("Q31 categorical value outside range")
        compiled.append(output)
    return compiled


def scale_read_weights(weights: np.ndarray) -> tuple[np.ndarray, int]:
    if weights.ndim != 1:
        raise ValueError("read weights must be one-dimensional")
    total = sum(int(value) for value in weights)
    if total <= 0:
        return np.empty(0, dtype=np.int64), 0
    shift = max(0, total.bit_length() - READ_WEIGHT_BITS)
    scaled = np.right_shift(weights, shift).astype(np.int64, copy=False)
    positive = weights > 0
    scaled[positive & (scaled == 0)] = 1
    if sum(int(value) for value in scaled) >= (1 << 31):
        raise OverflowError("scaled read mass exceeds Q31 dot safety")
    return scaled, shift


def read_q31(
    intermediate: np.ndarray,
    compiled: list[np.ndarray],
    totals: np.ndarray,
) -> tuple[tuple[int, int, int], int, int, list[bool]]:
    if len(compiled) != 3 or intermediate.shape != totals.shape:
        raise ValueError("categorical read shape mismatch")
    lenders = np.flatnonzero((intermediate > 0) & (totals > 0))
    if lenders.size == 0:
        return (0, 0, 0), 0, 0, [False, False, False]
    weights, shift = scale_read_weights(intermediate[lenders].astype(np.int64))
    deltas: list[int] = []
    unique: list[bool] = []
    for modulus, table in zip(MODULI, compiled):
        if table.shape != (len(totals), modulus):
            raise ValueError("compiled table shape mismatch")
        scores = weights @ table[lenders]
        if np.any(scores < 0):
            raise OverflowError("categorical vote overflow")
        value, is_unique = unique_argmax(scores)
        deltas.append(value if is_unique else 0)
        unique.append(is_unique)
    return tuple(deltas), int(lenders.size), shift, unique


def component_cycle_q31(compiled: list[np.ndarray]) -> list[np.ndarray]:
    shifted: list[np.ndarray] = []
    for modulus, table in zip(MODULI, compiled):
        if table.shape[1] != modulus:
            raise ValueError("component table width mismatch")
        output = np.zeros_like(table)
        output[:, 0] = table[:, 0]
        for source in range(1, modulus):
            target = source % (modulus - 1) + 1
            output[:, target] = table[:, source]
        shifted.append(output)
    return shifted


def _bit_bin(value: int) -> int:
    return max(0, int(value).bit_length() - 1)


def matched_lender_permutation(
    totals: np.ndarray,
    csr: Any,
    csc: Any,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    vocabulary_size = len(totals)
    if csr.shape != (vocabulary_size, vocabulary_size) or csc.shape != csr.shape:
        raise ValueError("CCTC graph/permutation shape mismatch")
    row_degree = np.diff(csr.indptr)
    column_degree = np.diff(csc.indptr)
    groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    learned = np.flatnonzero(totals > 0)
    for lender in learned:
        key = (
            _bit_bin(int(totals[lender])),
            _bit_bin(int(row_degree[lender]) + 1),
            _bit_bin(int(column_degree[lender]) + 1),
        )
        groups[key].append(int(lender))
    permutation = np.arange(vocabulary_size, dtype=np.int32)
    rng = np.random.default_rng(seed)
    permuted = 0
    multi_groups = 0
    for key in sorted(groups):
        rows = np.asarray(groups[key], dtype=np.int32)
        if rows.size < 2:
            continue
        rng.shuffle(rows)
        permutation[rows] = np.roll(rows, 1)
        permuted += int(rows.size)
        multi_groups += 1
    fixed_learned = int(np.sum(permutation[learned] == learned))
    audit = {
        "seed": seed,
        "learned_rows": int(learned.size),
        "strata": len(groups),
        "multirow_strata": multi_groups,
        "permuted_learned_rows": permuted,
        "fixed_learned_rows": fixed_learned,
        "fixed_learned_rate": fixed_learned / len(learned) if len(learned) else 0.0,
        "mass_log2_bin_preserved": True,
        "row_degree_log2_bin_preserved": True,
        "column_degree_log2_bin_preserved": True,
    }
    return permutation, audit


def apply_row_permutation(
    compiled: list[np.ndarray], totals: np.ndarray, permutation: np.ndarray
) -> tuple[list[np.ndarray], np.ndarray]:
    if permutation.shape != totals.shape:
        raise ValueError("row permutation shape mismatch")
    return [table[permutation].copy() for table in compiled], totals[permutation].copy()


def _unique_modes(histogram: np.ndarray, totals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = histogram.T
    mode = values.argmax(axis=1).astype(np.int16)
    maximum = values[np.arange(len(values)), mode]
    unique = (totals > 0) & (maximum > 0) & ((values == maximum[:, None]).sum(axis=1) == 1)
    return mode, unique


def _bootstrap_interval(difference: np.ndarray, seed: int) -> list[float]:
    if difference.size == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPS):
        sample = rng.integers(0, len(difference), size=len(difference))
        draws[index] = float(difference[sample].mean())
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def cross_split_consistency(
    even_histograms: list[np.ndarray],
    even_totals: np.ndarray,
    odd_histograms: list[np.ndarray],
    odd_totals: np.ndarray,
    permutation: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    combined_differences: list[np.ndarray] = []
    for component, (name, even_hist, odd_hist) in enumerate(
        zip(("cho", "jung", "jong"), even_histograms, odd_histograms)
    ):
        even_mode, even_valid = _unique_modes(even_hist, even_totals)
        odd_mode, odd_valid = _unique_modes(odd_hist, odd_totals)
        valid = even_valid & odd_valid & odd_valid[permutation]
        indices = np.flatnonzero(valid)
        same = (even_mode[indices] == odd_mode[indices]).astype(np.float64)
        rotated = (
            even_mode[indices] == odd_mode[permutation[indices]]
        ).astype(np.float64)
        difference = same - rotated
        combined_differences.append(difference)
        rows[name] = {
            "common_unique_lenders": int(indices.size),
            "same_lender_mode_agreement": float(same.mean()) if same.size else 0.0,
            "matched_rotated_mode_agreement": (
                float(rotated.mean()) if rotated.size else 0.0
            ),
            "same_minus_rotated_pp": (
                100.0 * float(difference.mean()) if difference.size else 0.0
            ),
            "bootstrap95_pp": [
                100.0 * value
                for value in _bootstrap_interval(difference, seed + component)
            ],
        }
    combined = np.concatenate(combined_differences)
    rows["combined"] = {
        "paired_lender_components": int(combined.size),
        "same_minus_rotated_pp": (
            100.0 * float(combined.mean()) if combined.size else 0.0
        ),
        "bootstrap95_pp": [
            100.0 * value
            for value in _bootstrap_interval(combined, seed + 10)
        ],
    }
    return rows


def selftest(encoder: Any) -> dict[str, Any]:
    roundtrip_errors = 0
    inverse_errors = 0
    frame_errors = 0
    for offset in range(19 * 21 * 28):
        character = chr(0xAC00 + offset)
        components = hangul_components(character)
        if components is None or hangul_from_components(components) != character:
            roundtrip_errors += 1
            continue
        delta = (offset % 19, (offset // 19) % 21, (offset // (19 * 21)) % 28)
        rotated = rotate_hangul(character, delta)
        inverse = tuple((-value) % modulus for value, modulus in zip(delta, MODULI))
        if rotate_hangul(rotated, inverse) != character:
            inverse_errors += 1
        encoded = frame_bits(character, encoder)
        if encoded is None or len(encoded) != 58 or encoder.decode_syllable(
            "".join("1" if bit else "0" for bit in encoded)
        ) != character:
            frame_errors += 1

    rng = np.random.default_rng(402_019)
    vocabulary_size = 64
    totals = rng.integers(1, 1_000_001, size=vocabulary_size, dtype=np.int64)
    totals[0] = 0
    histograms = []
    for modulus in MODULI:
        histogram = np.zeros((modulus, vocabulary_size), dtype=np.int64)
        for lender in range(1, vocabulary_size):
            histogram[:, lender] = rng.multinomial(
                int(totals[lender]), np.full(modulus, 1.0 / modulus)
            )
        histograms.append(histogram)
    compiled = compile_q31(histograms, totals)
    integer_reference_errors = 0
    for component, histogram in enumerate(histograms):
        for lender in range(vocabulary_size):
            denominator = int(totals[lender])
            for value in range(MODULI[component]):
                reference = (
                    (int(histogram[value, lender]) * Q31_MAX + denominator // 2)
                    // denominator
                    if denominator
                    else 0
                )
                integer_reference_errors += int(
                    int(compiled[component][lender, value]) != reference
                )
    read_reference_errors = 0
    for _case in range(256):
        intermediate = rng.integers(
            0, 1_000_001, size=vocabulary_size, dtype=np.int64
        )
        intermediate[rng.random(vocabulary_size) < 0.35] = 0
        actual, lender_count, _shift, _unique = read_q31(
            intermediate, compiled, totals
        )
        lenders = np.flatnonzero((intermediate > 0) & (totals > 0))
        weights, _reference_shift = scale_read_weights(intermediate[lenders])
        expected = []
        for component in range(3):
            scores = np.asarray(
                [
                    sum(
                        int(weight)
                        * int(compiled[component][lender, value])
                        for lender, weight in zip(lenders, weights)
                    )
                    for value in range(MODULI[component])
                ],
                dtype=np.int64,
            )
            value, is_unique = unique_argmax(scores)
            expected.append(value if is_unique else 0)
        read_reference_errors += int(tuple(expected) != actual)
        read_reference_errors += int(lender_count != len(lenders))
    cycle = component_cycle_q31(compiled)
    zero_preservation_errors = sum(
        int(not np.array_equal(original[:, 0], shifted[:, 0]))
        for original, shifted in zip(compiled, cycle)
    )
    nonzero_fixed_points = 0
    for modulus in MODULI:
        nonzero_fixed_points += sum(
            int(value % (modulus - 1) + 1 == value)
            for value in range(1, modulus)
        )
    return {
        "hangul_syllables_checked": 19 * 21 * 28,
        "component_roundtrip_errors": roundtrip_errors,
        "rotor_inverse_errors": inverse_errors,
        "glim58_roundtrip_errors": frame_errors,
        "component_cycle_zero_preservation_errors": zero_preservation_errors,
        "component_cycle_nonzero_fixed_points": nonzero_fixed_points,
        "q31_bigint_reference_errors": integer_reference_errors,
        "q31_read_reference_errors_256": read_reference_errors,
        "passed": not any(
            (
                roundtrip_errors,
                inverse_errors,
                frame_errors,
                zero_preservation_errors,
                nonzero_fixed_points,
                integer_reference_errors,
                read_reference_errors,
            )
        ),
    }
