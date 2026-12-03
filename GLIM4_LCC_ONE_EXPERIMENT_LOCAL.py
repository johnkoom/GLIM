#!/usr/bin/env python3
"""Exact live-context compaction and the single sealed LCC natural experiment."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_01_EXECUTABLE_GRAMMAR_MODEL_LOCAL as g4model


ROOT = Path(__file__).resolve().parent
SCHEMA = "GLIM4_LCC_ONE_EXPERIMENT_V1"
ARMS = ("TRUE", "SHUFFLE", "TOKEN")
SENTINEL = 65_535
PACKED_KEYS = {
    "keys", "zero16", "one16", "overflow_positions", "overflow_zero",
    "overflow_one", "short_zero", "short_one", "stats", "codes", "lengths",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def save_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_npz_once(path: Path, arrays: dict[str, np.ndarray]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    np.savez(path, **arrays)


def pack_live_rows(
    keys: np.ndarray,
    zero: np.ndarray,
    one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    used: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if used is None:
        active_keys = keys
        active_zero = zero
        active_one = one
    else:
        active = np.flatnonzero(used).astype(np.int64, copy=False)
        active_keys = keys[active]
        active_zero = zero[active]
        active_one = one[active]

    totals = active_zero.astype(np.uint64) + active_one.astype(np.uint64)
    if len(totals) and not np.all(totals >= 1):
        raise RuntimeError("active row with zero total")
    live_mask = totals >= 2
    dead_mask = ~live_mask
    if dead_mask.any() and not np.all(totals[dead_mask] == 1):
        raise RuntimeError("dead rows are not exactly total=1")

    live_keys = active_keys[live_mask]
    live_zero = active_zero[live_mask]
    live_one = active_one[live_mask]
    order = np.argsort(live_keys)
    live_keys = np.ascontiguousarray(live_keys[order], dtype=np.uint64)
    live_zero = np.ascontiguousarray(live_zero[order], dtype=np.uint32)
    live_one = np.ascontiguousarray(live_one[order], dtype=np.uint32)
    if len(live_keys) and np.any(live_keys[1:] <= live_keys[:-1]):
        raise RuntimeError("live keys are not strictly sorted and unique")

    overflow_mask = (live_zero >= SENTINEL) | (live_one >= SENTINEL)
    overflow_positions = np.flatnonzero(overflow_mask).astype(np.uint32, copy=False)
    zero16 = np.minimum(live_zero, SENTINEL).astype(np.uint16, copy=False)
    one16 = np.minimum(live_one, SENTINEL).astype(np.uint16, copy=False)
    overflow_zero = np.ascontiguousarray(live_zero[overflow_mask], dtype=np.uint32)
    overflow_one = np.ascontiguousarray(live_one[overflow_mask], dtype=np.uint32)

    arrays = {
        "keys": live_keys,
        "zero16": np.ascontiguousarray(zero16),
        "one16": np.ascontiguousarray(one16),
        "overflow_positions": np.ascontiguousarray(overflow_positions),
        "overflow_zero": overflow_zero,
        "overflow_one": overflow_one,
        "short_zero": np.ascontiguousarray(short_zero, dtype=np.uint32),
        "short_one": np.ascontiguousarray(short_one, dtype=np.uint32),
        "stats": np.ascontiguousarray(stats, dtype=np.int64),
        "codes": np.ascontiguousarray(codes, dtype=np.uint64),
        "lengths": np.ascontiguousarray(lengths, dtype=np.uint8),
    }

    non_overflow = ~overflow_mask
    exact_checks = {
        "dead_rows_exactly_count_one": bool(not dead_mask.any() or np.all(totals[dead_mask] == 1)),
        "nonoverflow_zero_exact": bool(np.array_equal(zero16[non_overflow].astype(np.uint32), live_zero[non_overflow])),
        "nonoverflow_one_exact": bool(np.array_equal(one16[non_overflow].astype(np.uint32), live_one[non_overflow])),
        "overflow_positions_exact": bool(np.array_equal(overflow_positions.astype(np.int64), np.flatnonzero(overflow_mask))),
        "overflow_zero_exact": bool(np.array_equal(overflow_zero, live_zero[overflow_mask])),
        "overflow_one_exact": bool(np.array_equal(overflow_one, live_one[overflow_mask])),
        "strictly_sorted_unique": True,
    }
    if not all(exact_checks.values()):
        raise RuntimeError(f"packing exactness failure: {exact_checks}")

    audit = {
        "active_rows": int(len(active_keys)),
        "dead_rows": int(dead_mask.sum()),
        "dead_row_rate": float(dead_mask.mean()) if len(dead_mask) else 0.0,
        "live_rows": int(len(live_keys)),
        "overflow_rows": int(len(overflow_positions)),
        "resident_array_bytes": int(sum(array.nbytes for array in arrays.values())),
        "exact_checks": exact_checks,
        "keys_sha256": array_sha256(live_keys),
        "zero16_sha256": array_sha256(zero16),
        "one16_sha256": array_sha256(one16),
    }
    return arrays, audit


def strict_load_packed(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as payload:
        found = set(payload.files)
        if found != PACKED_KEYS:
            raise RuntimeError(f"packed key mismatch: {sorted(found)}")
        arrays = {name: payload[name] for name in sorted(PACKED_KEYS)}
    keys = arrays["keys"]
    zero16 = arrays["zero16"]
    one16 = arrays["one16"]
    positions = arrays["overflow_positions"]
    if keys.dtype != np.uint64 or zero16.dtype != np.uint16 or one16.dtype != np.uint16:
        raise RuntimeError("packed primary dtype mismatch")
    if positions.dtype != np.uint32:
        raise RuntimeError("packed overflow position dtype mismatch")
    if arrays["overflow_zero"].dtype != np.uint32 or arrays["overflow_one"].dtype != np.uint32:
        raise RuntimeError("packed overflow value dtype mismatch")
    if arrays["short_zero"].dtype != np.uint32 or arrays["short_one"].dtype != np.uint32:
        raise RuntimeError("packed short dtype mismatch")
    if arrays["stats"].dtype != np.int64 or arrays["codes"].dtype != np.uint64 or arrays["lengths"].dtype != np.uint8:
        raise RuntimeError("packed metadata dtype mismatch")
    if not (len(keys) == len(zero16) == len(one16)):
        raise RuntimeError("packed primary shape mismatch")
    if not (len(positions) == len(arrays["overflow_zero"]) == len(arrays["overflow_one"])):
        raise RuntimeError("packed overflow shape mismatch")
    if len(keys) and np.any(keys[1:] <= keys[:-1]):
        raise RuntimeError("packed keys not sorted unique")
    if len(positions) and np.any(positions[1:] <= positions[:-1]):
        raise RuntimeError("packed overflow positions not sorted unique")
    expected_positions = np.flatnonzero((zero16 == SENTINEL) | (one16 == SENTINEL)).astype(np.uint32)
    if not np.array_equal(positions, expected_positions):
        raise RuntimeError("packed sentinel sidecar incomplete")
    if arrays["short_zero"].shape != (1 << g712.SHORT_ORDER,) or arrays["short_one"].shape != (1 << g712.SHORT_ORDER,):
        raise RuntimeError("packed short table shape mismatch")
    audit = {
        "strict": True,
        "checkpoint_sha256": sha256(path),
        "checkpoint_bytes": path.stat().st_size,
        "resident_array_bytes": int(sum(array.nbytes for array in arrays.values())),
        "live_rows": int(len(keys)),
        "overflow_rows": int(len(positions)),
    }
    return arrays, audit


@njit
def packed_counts(
    position: int,
    zero16: np.ndarray,
    one16: np.ndarray,
    overflow_positions: np.ndarray,
    overflow_zero: np.ndarray,
    overflow_one: np.ndarray,
) -> tuple[int, int]:
    zero = int(zero16[position])
    one = int(one16[position])
    if zero == SENTINEL or one == SENTINEL:
        target = np.uint32(position)
        slot = np.searchsorted(overflow_positions, target)
        if slot < len(overflow_positions) and overflow_positions[slot] == target:
            zero = int(overflow_zero[slot])
            one = int(overflow_one[slot])
    return zero, one


@njit
def packed_probability_one(
    rolling: np.uint64,
    bits_seen: int,
    keys: np.ndarray,
    zero16: np.ndarray,
    one16: np.ndarray,
    overflow_positions: np.ndarray,
    overflow_zero: np.ndarray,
    overflow_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
) -> float:
    result = (float(stats[4]) + 0.5) / (float(stats[3] + stats[4]) + 1.0)
    selected = 0
    if bits_seen >= g712.LONG_ORDER:
        position = np.searchsorted(keys, rolling)
        if position < len(keys) and keys[position] == rolling:
            local_zero, local_one = packed_counts(
                position, zero16, one16, overflow_positions, overflow_zero, overflow_one,
            )
            total = float(local_zero + local_one)
            if total >= 2.0:
                result = (float(local_one) + 0.5) / (total + 1.0)
                selected = 1
    if selected == 0 and bits_seen >= g712.SHORT_ORDER:
        short = int(rolling & np.uint64(len(short_zero) - 1))
        local_zero = float(short_zero[short])
        local_one = float(short_one[short])
        total = local_zero + local_one
        if total >= 1.0:
            result = (local_one + 0.5) / (total + 1.0)
    if result < g712.PROBABILITY_FLOOR:
        result = g712.PROBABILITY_FLOOR
    elif result > 1.0 - g712.PROBABILITY_FLOOR:
        result = 1.0 - g712.PROBABILITY_FLOOR
    return result


@njit
def score_packed_raw(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    keys: np.ndarray,
    zero16: np.ndarray,
    one16: np.ndarray,
    overflow_positions: np.ndarray,
    overflow_zero: np.ndarray,
    overflow_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
) -> np.ndarray:
    rolling = np.uint64(0)
    bits_seen = 0
    loss = 0.0
    scored = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            one_probability = packed_probability_one(
                rolling, bits_seen, keys, zero16, one16, overflow_positions,
                overflow_zero, overflow_one, short_zero, short_one, stats,
            )
            probability = one_probability if bit == 1 else 1.0 - one_probability
            loss -= math.log2(max(probability, g712.PROBABILITY_FLOOR))
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            scored += 1
    return np.asarray([loss, scored], dtype=np.float64)


@njit
def score_packed_projected_losses(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    token_terminals: np.ndarray,
    selected_positions: np.ndarray,
    parents: np.ndarray,
    edge_bits: np.ndarray,
    depths: np.ndarray,
    legal_terminals: np.ndarray,
    keys: np.ndarray,
    zero16: np.ndarray,
    one16: np.ndarray,
    overflow_positions: np.ndarray,
    overflow_zero: np.ndarray,
    overflow_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    raw_losses = np.empty(len(selected_positions), dtype=np.float64)
    projected_losses = np.empty(len(selected_positions), dtype=np.float64)
    normalization_errors = np.empty(len(selected_positions), dtype=np.float64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    target_outside = 0
    for position in range(len(ids)):
        token = int(ids[position])
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
            node_log2[0] = 0.0
            node_rolling[0] = rolling
            for node in range(1, len(parents)):
                parent = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent]
                one_probability = packed_probability_one(
                    parent_rolling, bits_seen + int(depths[parent]), keys, zero16, one16,
                    overflow_positions, overflow_zero, overflow_one, short_zero, short_one, stats,
                )
                probability = one_probability if bit == 1 else 1.0 - one_probability
                node_log2[node] = node_log2[parent] + math.log2(probability)
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)
            maximum = -1.0e300
            for terminal in legal_terminals:
                value = node_log2[int(terminal)]
                if value > maximum:
                    maximum = value
            scaled_sum = 0.0
            for terminal in legal_terminals:
                scaled_sum += 2.0 ** (node_log2[int(terminal)] - maximum)
            log2_mass = maximum + math.log2(scaled_sum)
            normalized_sum = 0.0
            for terminal in legal_terminals:
                normalized_sum += 2.0 ** (node_log2[int(terminal)] - log2_mass)
            normalization_errors[cursor] = abs(normalized_sum - 1.0)
            target_terminal = int(token_terminals[token])
            target_log2 = node_log2[target_terminal]
            if target_log2 > log2_mass + 1.0e-10:
                target_outside += 1
            raw_losses[cursor] = -target_log2
            projected_losses[cursor] = -target_log2 + log2_mass
            cursor += 1
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return raw_losses[:cursor], projected_losses[:cursor], normalization_errors[:cursor], target_outside


@njit
def score_sorted_projected_losses(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    token_terminals: np.ndarray,
    selected_positions: np.ndarray,
    parents: np.ndarray,
    edge_bits: np.ndarray,
    depths: np.ndarray,
    legal_terminals: np.ndarray,
    keys: np.ndarray,
    zero: np.ndarray,
    one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    raw_losses = np.empty(len(selected_positions), dtype=np.float64)
    projected_losses = np.empty(len(selected_positions), dtype=np.float64)
    normalization_errors = np.empty(len(selected_positions), dtype=np.float64)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    target_outside = 0
    for position in range(len(ids)):
        token = int(ids[position])
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
            node_log2[0] = 0.0
            node_rolling[0] = rolling
            for node in range(1, len(parents)):
                parent = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent]
                one_probability = g4model.sparse_probability_one(
                    parent_rolling, bits_seen + int(depths[parent]), keys, zero, one,
                    short_zero, short_one, stats,
                )
                probability = one_probability if bit == 1 else 1.0 - one_probability
                node_log2[node] = node_log2[parent] + math.log2(probability)
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)
            maximum = -1.0e300
            for terminal in legal_terminals:
                value = node_log2[int(terminal)]
                if value > maximum:
                    maximum = value
            scaled_sum = 0.0
            for terminal in legal_terminals:
                scaled_sum += 2.0 ** (node_log2[int(terminal)] - maximum)
            log2_mass = maximum + math.log2(scaled_sum)
            normalized_sum = 0.0
            for terminal in legal_terminals:
                normalized_sum += 2.0 ** (node_log2[int(terminal)] - log2_mass)
            normalization_errors[cursor] = abs(normalized_sum - 1.0)
            target_terminal = int(token_terminals[token])
            target_log2 = node_log2[target_terminal]
            if target_log2 > log2_mass + 1.0e-10:
                target_outside += 1
            raw_losses[cursor] = -target_log2
            projected_losses[cursor] = -target_log2 + log2_mass
            cursor += 1
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return raw_losses[:cursor], projected_losses[:cursor], normalization_errors[:cursor], target_outside


def code_tables(chars: list[str], train: np.ndarray, seed: int) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(train, minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, seed + 100, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, seed + 200, False,
    )
    return {
        "TRUE": (true_codes, true_lengths),
        "SHUFFLE": (shuffle_codes, shuffle_lengths),
        "TOKEN": (token_codes, token_lengths),
    }, {"TRUE": true_audit, "SHUFFLE": shuffle_audit, "TOKEN": token_audit}


def bootstrap(values: np.ndarray, seed: int, reps: int = 5_000) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(reps, dtype=np.float64)
    for start in range(0, reps, 250):
        stop = min(reps, start + 250)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        means[start:stop] = values[indices].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95": [float(value) for value in np.quantile(means, [0.025, 0.975])],
        "positive_rate": float((values > 0).mean()),
    }


def summarize_projected(
    raw: np.ndarray, projected: np.ndarray, normalization: np.ndarray, outside: int,
) -> dict[str, Any]:
    return {
        "sample_count": int(len(projected)),
        "raw_bpc": float(raw.mean()),
        "projected_bpc": float(projected.mean()),
        "projection_gain_bpc": float((raw - projected).mean()),
        "normalization_error_max": float(normalization.max(initial=0.0)),
        "target_outside_count": int(outside),
        "finite": bool(np.isfinite(raw).all() and np.isfinite(projected).all() and np.isfinite(normalization).all()),
    }


def benchmark_raw(
    validation: np.ndarray,
    original: dict[str, np.ndarray],
    packed: dict[str, np.ndarray],
    repeats: int,
) -> dict[str, Any]:
    codes = packed["codes"]
    lengths = packed["lengths"]
    warm = validation[: min(2_000, len(validation))]
    g4model.score_sparse(
        warm, codes, lengths, original["keys"], original["zero"], original["one"],
        original["short_zero"], original["short_one"], original["stats"],
    )
    score_packed_raw(
        warm, codes, lengths, packed["keys"], packed["zero16"], packed["one16"],
        packed["overflow_positions"], packed["overflow_zero"], packed["overflow_one"],
        packed["short_zero"], packed["short_one"], packed["stats"],
    )
    times = {"uncompressed": [], "packed": []}
    outputs: dict[str, list[np.ndarray]] = {"uncompressed": [], "packed": []}
    for repeat in range(repeats):
        order = ("uncompressed", "packed") if repeat % 2 == 0 else ("packed", "uncompressed")
        for name in order:
            started = time.perf_counter()
            if name == "uncompressed":
                score = g4model.score_sparse(
                    validation, codes, lengths, original["keys"], original["zero"], original["one"],
                    original["short_zero"], original["short_one"], original["stats"],
                )
            else:
                score = score_packed_raw(
                    validation, codes, lengths, packed["keys"], packed["zero16"], packed["one16"],
                    packed["overflow_positions"], packed["overflow_zero"], packed["overflow_one"],
                    packed["short_zero"], packed["short_one"], packed["stats"],
                )
            times[name].append(float(time.perf_counter() - started))
            outputs[name].append(score)
    reference = outputs["uncompressed"][0]
    maximum_output_error = max(
        float(np.max(np.abs(value - reference))) for group in outputs.values() for value in group
    )
    unpacked = np.asarray(times["uncompressed"], dtype=np.float64)
    compact = np.asarray(times["packed"], dtype=np.float64)
    return {
        "repeats": repeats,
        "stream_characters": int(len(validation)),
        "scored_bits": int(reference[1]),
        "maximum_output_error": maximum_output_error,
        "uncompressed_seconds": times["uncompressed"],
        "packed_seconds": times["packed"],
        "uncompressed_p50": float(np.median(unpacked)),
        "uncompressed_p95": float(np.quantile(unpacked, 0.95)),
        "packed_p50": float(np.median(compact)),
        "packed_p95": float(np.quantile(compact, 0.95)),
        "p50_ratio": float(np.median(compact) / np.median(unpacked)),
        "p95_ratio": float(np.quantile(compact, 0.95) / np.quantile(unpacked, 0.95)),
    }


def run_audit(args: argparse.Namespace) -> int:
    if args.output.exists() or args.packed40.exists():
        raise FileExistsError("audit output or packed40 already exists")
    original, original_audit = g4model.strict_load(args.reference40)
    arrays, pack_audit = pack_live_rows(
        original["keys"], original["zero"], original["one"],
        original["short_zero"], original["short_one"], original["stats"],
        original["vocab_codes"], original["vocab_lengths"], None,
    )
    synthetic = np.tile(np.arange(len(arrays["codes"]), dtype=np.int64), 2)
    reference_score = g4model.score_sparse(
        synthetic, arrays["codes"], arrays["lengths"], original["keys"], original["zero"],
        original["one"], original["short_zero"], original["short_one"], original["stats"],
    )
    packed_score = score_packed_raw(
        synthetic, arrays["codes"], arrays["lengths"], arrays["keys"], arrays["zero16"],
        arrays["one16"], arrays["overflow_positions"], arrays["overflow_zero"],
        arrays["overflow_one"], arrays["short_zero"], arrays["short_one"], arrays["stats"],
    )
    synthetic_error = float(np.max(np.abs(reference_score - packed_score)))
    save_npz_once(args.packed40, arrays)
    loaded, load_audit = strict_load_packed(args.packed40)
    reload_error = max(
        float(np.max(np.abs(loaded[name].astype(np.float64) - arrays[name].astype(np.float64))))
        if arrays[name].size else 0.0
        for name in PACKED_KEYS
    )
    checks = {
        **pack_audit["exact_checks"],
        "synthetic_raw_score_error_le_1e_12": synthetic_error <= 1.0e-12,
        "strict_reload_error_zero": reload_error == 0.0,
        "packed40_checkpoint_lt_half_reference": load_audit["checkpoint_bytes"] <= 0.5 * original_audit["checkpoint_bytes"],
    }
    report = {
        "schema": SCHEMA,
        "mode": "audit_only",
        "verdict": "LCC_EXACT_GATE_PASS" if all(checks.values()) else "LCC_EXACT_GATE_FAIL",
        "reference40": original_audit,
        "packing": pack_audit,
        "strict_load": load_audit,
        "synthetic": {
            "tokens": int(len(synthetic)),
            "uncompressed": reference_score.tolist(),
            "packed": packed_score.tolist(),
            "maximum_error": synthetic_error,
        },
        "checks": checks,
        "provenance": {
            "code_sha256": sha256(Path(__file__)),
            "reference40_sha256": sha256(args.reference40),
            "packed40_sha256": sha256(args.packed40),
        },
        "claim_boundary": "Exact engineering gate only; no natural validation values read.",
    }
    save_json_once(args.output, report)
    print(json.dumps({"verdict": report["verdict"], "checks": checks, "packed_bytes": load_audit["checkpoint_bytes"]}, indent=2))
    return 0 if all(checks.values()) else 1


def run_natural(args: argparse.Namespace) -> int:
    output_paths = [args.output, args.true100, args.shuffle100, args.token100]
    if any(path.exists() for path in output_paths):
        raise FileExistsError(f"refusing to overwrite natural artifacts: {[str(p) for p in output_paths if p.exists()]}")
    gate = json.loads(args.exact_gate.read_text(encoding="utf-8"))
    current_code_sha = sha256(Path(__file__))
    if gate["verdict"] != "LCC_EXACT_GATE_PASS" or gate["provenance"]["code_sha256"] != current_code_sha:
        raise RuntimeError("exact gate missing or code SHA changed")
    if gate["provenance"]["packed40_sha256"] != sha256(args.packed40):
        raise RuntimeError("packed40 checkpoint changed after exact gate")

    started_all = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    train = payload["train"][: args.train_chars].astype(np.int32, copy=False)
    validation = payload["val"][-args.validation_chars :].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    selected_positions = np.unique(
        np.linspace(1, len(validation) - 1, args.sample_positions, dtype=np.int64)
    )
    tables_by_arm, code_audit = code_tables(chars, train, args.seed)
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    parents, edge_bits, depths, legal_terminals = g714.build_trie(legal_codes, legal_lengths)

    original40, original40_audit = g4model.strict_load(args.reference40)
    packed40, packed40_audit = strict_load_packed(args.packed40)
    true_codes, true_lengths = tables_by_arm["TRUE"]
    if not np.array_equal(true_codes, packed40["codes"]) or not np.array_equal(true_lengths, packed40["lengths"]):
        raise RuntimeError("packed40 TRUE code table mismatch")
    true_terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    baseline_raw, baseline_projected, baseline_norm, baseline_outside = score_sorted_projected_losses(
        validation, true_codes, true_lengths, true_terminals, selected_positions,
        parents, edge_bits, depths, legal_terminals, original40["keys"], original40["zero"],
        original40["one"], original40["short_zero"], original40["short_one"], original40["stats"],
    )
    packed40_raw, packed40_projected, packed40_norm, packed40_outside = score_packed_projected_losses(
        validation, true_codes, true_lengths, true_terminals, selected_positions,
        parents, edge_bits, depths, legal_terminals, packed40["keys"], packed40["zero16"],
        packed40["one16"], packed40["overflow_positions"], packed40["overflow_zero"],
        packed40["overflow_one"], packed40["short_zero"], packed40["short_one"], packed40["stats"],
    )
    exact_validation_error = float(max(
        np.max(np.abs(baseline_raw - packed40_raw)),
        np.max(np.abs(baseline_projected - packed40_projected)),
        np.max(np.abs(baseline_norm - packed40_norm)),
        abs(baseline_outside - packed40_outside),
    ))
    benchmark = benchmark_raw(validation, original40, packed40, args.benchmark_repeats)
    baseline_summary = summarize_projected(
        baseline_raw, baseline_projected, baseline_norm, baseline_outside,
    )
    del packed40, packed40_raw, packed40_projected, packed40_norm
    del original40
    gc.collect()

    arm_paths = {"TRUE": args.true100, "SHUFFLE": args.shuffle100, "TOKEN": args.token100}
    arm_reports: dict[str, Any] = {}
    projected_losses: dict[str, np.ndarray] = {}
    for arm in ARMS:
        arm_started = time.perf_counter()
        codes, lengths = tables_by_arm[arm]
        hash_tables = g713.train_tables_variable(train, codes, lengths, args.table_bits)
        keys, used, zero, one, short_zero, short_one, stats = hash_tables
        arrays, pack_audit = pack_live_rows(
            keys, zero, one, short_zero, short_one, stats, codes, lengths, used,
        )
        hash_attempts = int(stats[0] + stats[1] + stats[2])
        hash_audit = {
            "inserted": int(stats[0]),
            "matched_updates": int(stats[1]),
            "dropped_updates": int(stats[2]),
            "train_bits": int(stats[5]),
            "load": float(stats[0] / (1 << args.table_bits)),
            "drop_rate": float(stats[2] / max(1, hash_attempts)),
        }
        save_npz_once(arm_paths[arm], arrays)
        checkpoint_sha = sha256(arm_paths[arm])
        del hash_tables, keys, used, zero, one, short_zero, short_one, stats, arrays
        gc.collect()

        packed, load_audit = strict_load_packed(arm_paths[arm])
        terminals = g714.token_terminal_nodes(
            codes, lengths, legal_codes, legal_lengths, legal_terminals,
        )
        raw, projected, norm, outside = score_packed_projected_losses(
            validation, codes, lengths, terminals, selected_positions,
            parents, edge_bits, depths, legal_terminals, packed["keys"], packed["zero16"],
            packed["one16"], packed["overflow_positions"], packed["overflow_zero"],
            packed["overflow_one"], packed["short_zero"], packed["short_one"], packed["stats"],
        )
        projected_losses[arm] = projected.copy()
        arm_reports[arm] = {
            "score": summarize_projected(raw, projected, norm, outside),
            "packing": pack_audit,
            "hash_table": hash_audit,
            "strict_load": load_audit,
            "checkpoint_sha256": checkpoint_sha,
            "elapsed_seconds": float(time.perf_counter() - arm_started),
        }
        del packed, terminals, raw, projected, norm
        gc.collect()
        print(f"[LCC-{arm}] bpc={arm_reports[arm]['score']['projected_bpc']:.6f} bytes={load_audit['checkpoint_bytes']:,}", flush=True)

    reinvestment = bootstrap(baseline_projected - projected_losses["TRUE"], args.seed + 1)
    ownership_shuffle = bootstrap(projected_losses["SHUFFLE"] - projected_losses["TRUE"], args.seed + 2)
    ownership_token = bootstrap(projected_losses["TOKEN"] - projected_losses["TRUE"], args.seed + 3)
    checks = {
        "packed40_validation_exact_le_1e_12": exact_validation_error <= 1.0e-12,
        "packed40_raw_benchmark_exact_le_1e_12": benchmark["maximum_output_error"] <= 1.0e-12,
        "normalization_error_le_1e_9": all(report["score"]["normalization_error_max"] <= 1.0e-9 for report in arm_reports.values()),
        "targets_all_legal": all(report["score"]["target_outside_count"] == 0 for report in arm_reports.values()),
        "packed40_bytes_le_half": packed40_audit["checkpoint_bytes"] <= 0.5 * original40_audit["checkpoint_bytes"],
        "true100_bytes_le_uncompressed40": arm_reports["TRUE"]["strict_load"]["checkpoint_bytes"] <= original40_audit["checkpoint_bytes"],
        "reinvestment_gain_ge_005_ci_positive": reinvestment["mean"] >= 0.05 and reinvestment["ci95"][0] > 0.0,
        "true_beats_shuffle_ge_003_ci_positive": ownership_shuffle["mean"] >= 0.03 and ownership_shuffle["ci95"][0] > 0.0,
        "true_beats_token_ge_003_ci_positive": ownership_token["mean"] >= 0.03 and ownership_token["ci95"][0] > 0.0,
        "packed_p95_no_regression": benchmark["p95_ratio"] <= 1.05,
        "all_hash_drop_rates_lt_001": all(report["hash_table"]["drop_rate"] < 0.01 for report in arm_reports.values()),
        "legal_language_prefix_free": bool(legal_audit["prefix_free"]),
    }
    report = {
        "schema": SCHEMA,
        "mode": "natural",
        "verdict": "LCC_ONE_EXPERIMENT_PASS" if all(checks.values()) else "KILL_LCC_ONE_EXPERIMENT_FAIL",
        "configuration": {
            "cache": str(args.cache.resolve()),
            "train_chars": int(len(train)),
            "fresh_validation_slice": f"last_{len(validation)}",
            "sample_positions": int(len(selected_positions)),
            "table_bits": int(args.table_bits),
            "seed": int(args.seed),
            "benchmark_repeats": int(args.benchmark_repeats),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "baseline40": {
            "score": baseline_summary,
            "uncompressed": original40_audit,
            "packed": packed40_audit,
            "validation_exact_max_error": exact_validation_error,
        },
        "arms100": arm_reports,
        "comparisons": {
            "reinvestment_40m_minus_true100": reinvestment,
            "shuffle_minus_true100": ownership_shuffle,
            "token_minus_true100": ownership_token,
        },
        "latency": benchmark,
        "checks": checks,
        "code_audit": code_audit,
        "legal_audit": legal_audit,
        "provenance": {
            "code_sha256": current_code_sha,
            "cache_sha256": sha256(args.cache),
            "reference40_sha256": sha256(args.reference40),
            "packed40_sha256": sha256(args.packed40),
            "exact_gate_sha256": sha256(args.exact_gate),
            "validation_sha256": array_sha256(validation),
            "positions_sha256": array_sha256(selected_positions),
            "dependency_713_sha256": sha256(Path(g713.__file__)),
            "dependency_714_sha256": sha256(Path(g714.__file__)),
        },
        "elapsed_seconds": float(time.perf_counter() - started_all),
        "claim_boundary": "Exact executable-GLIM context-table compaction and fixed-storage 40M-to-100M reinvestment; not Transformer-wide or GPU-energy superiority.",
    }
    save_json_once(args.output, report)
    print(json.dumps({
        "verdict": report["verdict"],
        "checks": checks,
        "baseline40_bpc": baseline_summary["projected_bpc"],
        "true100_bpc": arm_reports["TRUE"]["score"]["projected_bpc"],
        "reinvestment": reinvestment,
        "ownership_shuffle": ownership_shuffle,
        "ownership_token": ownership_token,
        "p50_ratio": benchmark["p50_ratio"],
        "p95_ratio": benchmark["p95_ratio"],
    }, ensure_ascii=False, indent=2))
    return 0 if all(checks.values()) else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--natural", action="store_true")
    parser.add_argument("--cache", type=Path, default=ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz")
    parser.add_argument("--reference40", type=Path, default=ROOT / "GLIM4_01_EXECUTABLE_GRAMMAR_MODEL_40M.npz")
    parser.add_argument("--packed40", type=Path, default=ROOT / "GLIM4_LCC_TRUE_40M_PACKED_20260826.npz")
    parser.add_argument("--exact-gate", type=Path, default=ROOT / "GLIM4_LCC_EXACT_GATE_20260826.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--true100", type=Path, default=ROOT / "GLIM4_LCC_TRUE_100M_PACKED_20260826.npz")
    parser.add_argument("--shuffle100", type=Path, default=ROOT / "GLIM4_LCC_SHUFFLE_100M_PACKED_20260826.npz")
    parser.add_argument("--token100", type=Path, default=ROOT / "GLIM4_LCC_TOKEN_100M_PACKED_20260826.npz")
    parser.add_argument("--train-chars", type=int, default=100_000_000)
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1_024)
    parser.add_argument("--table-bits", type=int, default=27)
    parser.add_argument("--seed", type=int, default=713_101)
    parser.add_argument("--benchmark-repeats", type=int, default=7)
    args = parser.parse_args()
    if args.audit_only == args.natural:
        raise SystemExit("select exactly one of --audit-only or --natural")
    raise SystemExit(run_audit(args) if args.audit_only else run_natural(args))


if __name__ == "__main__":
    main()

