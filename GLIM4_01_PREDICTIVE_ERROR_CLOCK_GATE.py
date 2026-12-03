#!/usr/bin/env python3
"""GLIM4-01 predictive-error-clock necessary-condition gate.

One preregistered experiment: a fixed-size residual probe compares an
error-updated history clock against a parameter-matched raw-bit clock.
"""

from __future__ import annotations

import argparse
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


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_PREDICTIVE_ERROR_CLOCK_10M.json"
SCHEMA = "GLIM4_01_PREDICTIVE_ERROR_CLOCK_GATE_V1"
SEED = 40_101_801

BASE_ORDER = 20
FEATURE_BITS = 18
HISTORY = 8
FEATURES = 4 + HISTORY
LEARNING_RATE = 0.05
ACCUMULATOR_INITIAL = 1.0
WEIGHT_CLIP = 8.0
PROBABILITY_FLOOR = 1.0e-6
SPAN_CAP = 4096


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def code_phases(code: int, length: int) -> list[int]:
    """Return causal parser-phase labels for one variable GLIM codeword."""
    bits = format(code, f"0{length}b")
    if not bits:
        raise ValueError("empty codeword")
    if bits[0] == "0":
        phases = [0] + [59 + index for index in range(length - 1)]
        if length != 5:
            raise ValueError("special codeword is not five bits")
        return phases

    phases = [0]
    cursor = 1
    phases.extend(range(1, 6))
    cho_length = int(bits[cursor : cursor + 5], 2)
    cursor += 5
    phases.extend(6 + index for index in range(cho_length))
    cursor += cho_length

    phases.extend(range(22, 26))
    jung_length = int(bits[cursor : cursor + 4], 2)
    cursor += 4
    phases.extend(26 + index for index in range(jung_length))
    cursor += jung_length

    phases.extend(range(36, 41))
    jong_length = int(bits[cursor : cursor + 5], 2)
    cursor += 5
    phases.extend(41 + index for index in range(jong_length))
    cursor += jong_length
    if cursor != length or len(phases) != length or max(phases) > 62:
        raise ValueError(
            f"phase parse mismatch length={length} cursor={cursor} phases={len(phases)}"
        )
    return phases


def phase_table(codes: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    maximum = int(lengths.max())
    result = np.full((len(codes), maximum), 255, dtype=np.uint8)
    failures = 0
    for index in range(len(codes)):
        try:
            row = code_phases(int(codes[index]), int(lengths[index]))
        except ValueError:
            failures += 1
            continue
        result[index, : len(row)] = np.asarray(row, dtype=np.uint8)
    valid = result != 255
    return result, {
        "rows": len(codes),
        "maximum_code_bits": maximum,
        "parse_failures": failures,
        "maximum_phase": int(result[valid].max()) if valid.any() else -1,
    }


@njit
def mix64(value: np.uint64) -> np.uint64:
    value ^= value >> np.uint64(30)
    value *= np.uint64(0xBF58476D1CE4E5B9)
    value ^= value >> np.uint64(27)
    value *= np.uint64(0x94D049BB133111EB)
    value ^= value >> np.uint64(31)
    return value


@njit
def feature_index(kind: int, a: int, b: int, c: int, mask: int) -> int:
    value = (
        np.uint64(SEED)
        ^ np.uint64(kind + 1) * np.uint64(0x9E3779B185EBCA87)
        ^ np.uint64(a + 1) * np.uint64(0xD6E8FEB86659FD93)
        ^ np.uint64(b + 1) * np.uint64(0xA5A35625AA5A3563)
        ^ np.uint64(c + 1) * np.uint64(0x94D049BB133111EB)
    )
    return int(mix64(value) & np.uint64(mask))


@njit
def fill_features(
    output: np.ndarray,
    history: np.ndarray,
    filled: int,
    phase: int,
    confidence: int,
    mask: int,
) -> int:
    output[0] = feature_index(0, 0, 0, 0, mask)
    output[1] = feature_index(1, phase, 0, 0, mask)
    output[2] = feature_index(2, confidence, 0, 0, mask)
    output[3] = feature_index(3, phase, confidence, 0, mask)
    count = 4
    for lag in range(filled):
        output[count] = feature_index(4 + lag, phase, confidence, int(history[lag]), mask)
        count += 1
    return count


@njit
def sigmoid(value: float) -> float:
    if value >= 0.0:
        inverse = math.exp(-min(value, 30.0))
        return 1.0 / (1.0 + inverse)
    direct = math.exp(max(value, -30.0))
    return direct / (1.0 + direct)


@njit
def clipped_probability(value: float) -> float:
    if value < PROBABILITY_FLOOR:
        return PROBABILITY_FLOOR
    if value > 1.0 - PROBABILITY_FLOOR:
        return 1.0 - PROBABILITY_FLOOR
    return value


@njit
def confidence_bucket(error_probability: float) -> int:
    bucket = int(error_probability * 16.0)
    if bucket < 0:
        return 0
    if bucket > 7:
        return 7
    return bucket


@njit
def gap_bucket(gap: int) -> int:
    value = max(gap, 1)
    bucket = 0
    while value > 1 and bucket < 7:
        value >>= 1
        bucket += 1
    return bucket


@njit
def push_history(history: np.ndarray, descriptor: int, filled: int) -> int:
    limit = min(filled, len(history) - 1)
    for index in range(limit, 0, -1):
        history[index] = history[index - 1]
    history[0] = np.uint16(descriptor)
    return min(filled + 1, len(history))


@njit
def train_base(
    ids: np.ndarray, codes: np.ndarray, lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    size = 1 << BASE_ORDER
    mask = np.uint64(size - 1)
    zero = np.zeros(size, dtype=np.uint32)
    one = np.zeros(size, dtype=np.uint32)
    rolling = np.uint64(0)
    seen = 0
    global_zero = 0
    global_one = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            if seen >= BASE_ORDER:
                slot = int(rolling & mask)
                if bit == 0:
                    zero[slot] += 1
                else:
                    one[slot] += 1
            if bit == 0:
                global_zero += 1
            else:
                global_one += 1
            rolling = ((rolling << np.uint64(1)) | np.uint64(bit)) & mask
            seen += 1
    stats = np.asarray([global_zero, global_one, seen], dtype=np.int64)
    return zero, one, stats


@njit
def base_probability(
    rolling: np.uint64,
    seen: int,
    zero: np.ndarray,
    one: np.ndarray,
    stats: np.ndarray,
) -> float:
    if seen >= BASE_ORDER:
        slot = int(rolling & np.uint64(len(zero) - 1))
        local_zero = float(zero[slot])
        local_one = float(one[slot])
        total = local_zero + local_one
        if total >= 1.0:
            return (local_one + 0.5) / (total + 1.0)
    return (float(stats[1]) + 0.5) / (float(stats[0] + stats[1]) + 1.0)


@njit
def probe_probability(
    weights: np.ndarray,
    features: np.ndarray,
    count: int,
    offset: float,
) -> float:
    score = offset
    for index in range(count):
        score += float(weights[features[index]])
    return clipped_probability(sigmoid(score))


@njit
def update_probe(
    weights: np.ndarray,
    accumulator: np.ndarray,
    features: np.ndarray,
    count: int,
    prediction: float,
    target: int,
) -> None:
    gradient = prediction - float(target)
    square = gradient * gradient
    for index in range(count):
        slot = features[index]
        accumulator[slot] += square
        value = float(weights[slot]) - LEARNING_RATE * gradient / math.sqrt(float(accumulator[slot]))
        if value > WEIGHT_CLIP:
            value = WEIGHT_CLIP
        elif value < -WEIGHT_CLIP:
            value = -WEIGHT_CLIP
        weights[slot] = np.float32(value)


@njit
def train_probes(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases: np.ndarray,
    base_zero: np.ndarray,
    base_one: np.ndarray,
    base_stats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    size = 1 << FEATURE_BITS
    mask = size - 1
    event_weights = np.zeros(size, dtype=np.float32)
    raw_weights = np.zeros(size, dtype=np.float32)
    event_acc = np.full(size, ACCUMULATOR_INITIAL, dtype=np.float32)
    raw_acc = np.full(size, ACCUMULATOR_INITIAL, dtype=np.float32)
    event_history = np.zeros(HISTORY, dtype=np.uint16)
    raw_history = np.zeros(HISTORY, dtype=np.uint16)
    event_filled = 0
    raw_filled = 0
    event_features = np.empty(FEATURES, dtype=np.int64)
    raw_features = np.empty(FEATURES, dtype=np.int64)
    rolling = np.uint64(0)
    rolling_mask = np.uint64((1 << BASE_ORDER) - 1)
    seen = 0
    clock = 0
    last_event = -1
    errors = 0
    reconstruct_mismatches = 0
    event_loss = 0.0
    raw_loss = 0.0

    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for position in range(length):
            shift = length - 1 - position
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            phase = int(phases[index, position])
            probability_one = base_probability(
                rolling, seen, base_zero, base_one, base_stats,
            )
            hard = 1 if probability_one >= 0.5 else 0
            error = bit ^ hard
            reconstruct_mismatches += int((hard ^ error) != bit)
            errors += error
            base_error = probability_one if hard == 0 else 1.0 - probability_one
            base_error = clipped_probability(base_error)
            offset = math.log(base_error / (1.0 - base_error))
            confidence = confidence_bucket(base_error)

            event_count = fill_features(
                event_features, event_history, event_filled, phase, confidence, mask,
            )
            raw_count = fill_features(
                raw_features, raw_history, raw_filled, phase, confidence, mask,
            )
            event_prediction = probe_probability(
                event_weights, event_features, event_count, offset,
            )
            raw_prediction = probe_probability(
                raw_weights, raw_features, raw_count, offset,
            )
            event_loss -= math.log2(event_prediction if error else 1.0 - event_prediction)
            raw_loss -= math.log2(raw_prediction if error else 1.0 - raw_prediction)
            update_probe(
                event_weights, event_acc, event_features, event_count, event_prediction, error,
            )
            update_probe(
                raw_weights, raw_acc, raw_features, raw_count, raw_prediction, error,
            )

            raw_descriptor = (phase << 4) | bit
            raw_filled = push_history(raw_history, raw_descriptor, raw_filled)
            if error == 1:
                gap = clock - last_event if last_event >= 0 else clock + 1
                descriptor = (phase << 4) | (gap_bucket(gap) << 1) | bit
                event_filled = push_history(event_history, descriptor, event_filled)
                last_event = clock

            rolling = ((rolling << np.uint64(1)) | np.uint64(bit)) & rolling_mask
            seen += 1
            clock += 1

    audit = np.asarray(
        [clock, errors, reconstruct_mismatches, event_filled, raw_filled], dtype=np.int64,
    )
    losses = np.asarray([event_loss, raw_loss], dtype=np.float64)
    return event_weights, raw_weights, np.concatenate((audit.astype(np.float64), losses))


@njit
def test_probes(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases: np.ndarray,
    base_zero: np.ndarray,
    base_one: np.ndarray,
    base_stats: np.ndarray,
    event_weights: np.ndarray,
    raw_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mask = (1 << FEATURE_BITS) - 1
    event_history = np.zeros(HISTORY, dtype=np.uint16)
    raw_history = np.zeros(HISTORY, dtype=np.uint16)
    event_positions = np.full(HISTORY, -1, dtype=np.int64)
    event_filled = 0
    raw_filled = 0
    event_features = np.empty(FEATURES, dtype=np.int64)
    raw_features = np.empty(FEATURES, dtype=np.int64)
    span_histogram = np.zeros(SPAN_CAP + 1, dtype=np.int64)
    rolling = np.uint64(0)
    rolling_mask = np.uint64((1 << BASE_ORDER) - 1)
    seen = 0
    clock = 0
    last_event = -1
    errors = 0
    reconstruct_mismatches = 0
    base_loss = 0.0
    event_loss = 0.0
    raw_loss = 0.0

    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for position in range(length):
            shift = length - 1 - position
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            phase = int(phases[index, position])
            probability_one = clipped_probability(base_probability(
                rolling, seen, base_zero, base_one, base_stats,
            ))
            hard = 1 if probability_one >= 0.5 else 0
            error = bit ^ hard
            reconstruct_mismatches += int((hard ^ error) != bit)
            errors += error
            base_error = probability_one if hard == 0 else 1.0 - probability_one
            base_error = clipped_probability(base_error)
            offset = math.log(base_error / (1.0 - base_error))
            confidence = confidence_bucket(base_error)

            event_count = fill_features(
                event_features, event_history, event_filled, phase, confidence, mask,
            )
            raw_count = fill_features(
                raw_features, raw_history, raw_filled, phase, confidence, mask,
            )
            event_error_probability = probe_probability(
                event_weights, event_features, event_count, offset,
            )
            raw_error_probability = probe_probability(
                raw_weights, raw_features, raw_count, offset,
            )
            base_bit_probability = probability_one if bit else 1.0 - probability_one
            event_bit_probability = (
                event_error_probability if error else 1.0 - event_error_probability
            )
            raw_bit_probability = raw_error_probability if error else 1.0 - raw_error_probability
            base_loss -= math.log2(clipped_probability(base_bit_probability))
            event_loss -= math.log2(clipped_probability(event_bit_probability))
            raw_loss -= math.log2(clipped_probability(raw_bit_probability))

            raw_descriptor = (phase << 4) | bit
            raw_filled = push_history(raw_history, raw_descriptor, raw_filled)
            if error == 1:
                gap = clock - last_event if last_event >= 0 else clock + 1
                descriptor = (phase << 4) | (gap_bucket(gap) << 1) | bit
                event_filled = push_history(event_history, descriptor, event_filled)
                position_limit = min(event_filled - 1, HISTORY - 1)
                for history_index in range(position_limit, 0, -1):
                    event_positions[history_index] = event_positions[history_index - 1]
                event_positions[0] = clock
                if event_filled == HISTORY:
                    span = int(event_positions[0] - event_positions[HISTORY - 1] + 1)
                    span_histogram[min(span, SPAN_CAP)] += 1
                last_event = clock

            rolling = ((rolling << np.uint64(1)) | np.uint64(bit)) & rolling_mask
            seen += 1
            clock += 1

    metrics = np.asarray(
        [
            base_loss,
            event_loss,
            raw_loss,
            float(clock),
            float(errors),
            float(reconstruct_mismatches),
        ],
        dtype=np.float64,
    )
    return metrics, span_histogram


def histogram_quantile(histogram: np.ndarray, quantile: float) -> int:
    total = int(histogram.sum())
    if total == 0:
        return 0
    target = max(1, int(math.ceil(total * quantile)))
    cumulative = 0
    for index, count in enumerate(histogram.tolist()):
        cumulative += int(count)
        if cumulative >= target:
            return index
    return len(histogram) - 1


def run_arm(
    name: str,
    base_ids: np.ndarray,
    probe_ids: np.ndarray,
    test_ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
) -> dict[str, Any]:
    started = time.perf_counter()
    phases, phase_audit = phase_table(codes, lengths)
    if phase_audit["parse_failures"] != 0:
        raise RuntimeError(f"{name} phase audit failed: {phase_audit}")
    print(f"[PEC-{name}] base train", flush=True)
    base_zero, base_one, base_stats = train_base(base_ids, codes, lengths)
    print(f"[PEC-{name}] matched probe train", flush=True)
    event_weights, raw_weights, train_audit = train_probes(
        probe_ids, codes, lengths, phases, base_zero, base_one, base_stats,
    )
    print(f"[PEC-{name}] heldout test", flush=True)
    metrics, span_histogram = test_probes(
        test_ids,
        codes,
        lengths,
        phases,
        base_zero,
        base_one,
        base_stats,
        event_weights,
        raw_weights,
    )
    base_bpc = float(metrics[0] / len(test_ids))
    event_bpc = float(metrics[1] / len(test_ids))
    raw_bpc = float(metrics[2] / len(test_ids))
    return {
        "name": name,
        "base_char_bpc": base_bpc,
        "event_char_bpc": event_bpc,
        "raw_char_bpc": raw_bpc,
        "event_gain_over_base": base_bpc - event_bpc,
        "raw_gain_over_base": base_bpc - raw_bpc,
        "event_advantage_over_raw": raw_bpc - event_bpc,
        "test_bits": int(metrics[3]),
        "test_errors": int(metrics[4]),
        "test_error_rate": float(metrics[4] / metrics[3]),
        "exact_reconstruction_mismatches": int(metrics[5]),
        "event_span_8": {
            "observations": int(span_histogram.sum()),
            "p10_bits": histogram_quantile(span_histogram, 0.10),
            "median_bits": histogram_quantile(span_histogram, 0.50),
            "p90_bits": histogram_quantile(span_histogram, 0.90),
            "right_censored_at": SPAN_CAP,
        },
        "phase_audit": phase_audit,
        "probe_train": {
            "bits": int(train_audit[0]),
            "errors": int(train_audit[1]),
            "exact_reconstruction_mismatches": int(train_audit[2]),
            "event_history_filled": int(train_audit[3]),
            "raw_history_filled": int(train_audit[4]),
            "event_online_loss_bits": float(train_audit[5]),
            "raw_online_loss_bits": float(train_audit[6]),
        },
        "weights": {
            "event_parameters": int(event_weights.size),
            "raw_parameters": int(raw_weights.size),
            "event_finite": bool(np.isfinite(event_weights).all()),
            "raw_finite": bool(np.isfinite(raw_weights).all()),
            "event_nonzero": int(np.count_nonzero(event_weights)),
            "raw_nonzero": int(np.count_nonzero(raw_weights)),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }


def self_test() -> None:
    for character in ("가", "각", "힣"):
        bits = g713.encode_variable(character)
        phases = code_phases(int(bits, 2), len(bits))
        if len(phases) != len(bits):
            raise AssertionError("phase self-test failed")
    hard = np.asarray([0, 1, 1, 0], dtype=np.uint8)
    actual = np.asarray([1, 1, 0, 0], dtype=np.uint8)
    error = hard ^ actual
    if not np.array_equal(hard ^ error, actual):
        raise AssertionError("XOR reconstruction self-test failed")
    if (1 << FEATURE_BITS) != 262_144 or HISTORY != 8:
        raise AssertionError("registered budget changed")
    print("[PEC-SELF-TEST] phase/XOR/fixed-budget PASS", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--base-train-chars", type=int, default=10_000_000)
    parser.add_argument("--probe-train-chars", type=int, default=400_000)
    parser.add_argument("--test-chars", type=int, default=400_000)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    self_test()
    if args.self_test:
        return
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    with np.load(args.cache, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_validation = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    probe_start = args.base_train_chars
    probe_stop = probe_start + args.probe_train_chars
    if probe_stop > len(all_train) or args.test_chars > len(all_validation):
        raise ValueError("requested split exceeds cache")
    base_ids = all_train[: args.base_train_chars]
    probe_ids = all_train[probe_start:probe_stop]
    test_ids = all_validation[: args.test_chars]
    vocabulary = len(chars)
    frequency = np.bincount(base_ids, minlength=vocabulary)

    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 200, False,
    )
    if true_audit["roundtrip_failures"] != 0:
        raise RuntimeError(true_audit)
    if not shuffle_audit["pair_multiset_equal"] or not token_audit["pair_multiset_equal"]:
        raise RuntimeError("control codeword-length multiset changed")

    arms = {
        "TRUE": run_arm(
            "TRUE", base_ids, probe_ids, test_ids, true_codes, true_lengths,
        ),
        "SHUFFLE": run_arm(
            "SHUFFLE", base_ids, probe_ids, test_ids, shuffle_codes, shuffle_lengths,
        ),
        "TOKEN": run_arm(
            "TOKEN", base_ids, probe_ids, test_ids, token_codes, token_lengths,
        ),
    }
    true_advantage = arms["TRUE"]["event_advantage_over_raw"]
    ownership_shuffle = true_advantage - arms["SHUFFLE"]["event_advantage_over_raw"]
    ownership_token = true_advantage - arms["TOKEN"]["event_advantage_over_raw"]
    finite = all(
        math.isfinite(float(arm[key]))
        for arm in arms.values()
        for key in ("base_char_bpc", "event_char_bpc", "raw_char_bpc")
    ) and all(
        arm["weights"]["event_finite"] and arm["weights"]["raw_finite"]
        for arm in arms.values()
    )
    exact = all(
        arm["exact_reconstruction_mismatches"] == 0
        and arm["probe_train"]["exact_reconstruction_mismatches"] == 0
        for arm in arms.values()
    )
    matched_parameters = all(
        arm["weights"]["event_parameters"] == arm["weights"]["raw_parameters"]
        == (1 << FEATURE_BITS)
        for arm in arms.values()
    )
    gates = {
        "true_event_gain_ge_0_05_bpc": arms["TRUE"]["event_gain_over_base"] >= 0.05,
        "true_event_advantage_over_raw_ge_0_05_bpc": true_advantage >= 0.05,
        "true_ownership_over_shuffle_ge_0_02_bpc": ownership_shuffle >= 0.02,
        "true_ownership_over_token_ge_0_02_bpc": ownership_token >= 0.02,
        "true_median_8event_span_ge_64_bits": arms["TRUE"]["event_span_8"]["median_bits"] >= 64,
        "exact_xor_reconstruction": exact,
        "matched_probe_parameters": matched_parameters,
        "control_codeword_length_multisets_equal": bool(
            shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"]
        ),
        "controls_fully_moved": bool(
            shuffle_audit["moved_rate"] == 1.0 and token_audit["moved_rate"] == 1.0
        ),
        "all_finite": finite,
    }
    passed = all(gates.values())
    verdict = (
        "PASS_PREDICTIVE_ERROR_CLOCK_NECESSARY_CONDITION"
        if passed
        else "KILL_PREDICTIVE_ERROR_CLOCK_GATE_FAIL"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "claim_boundary": (
            "Fixed-budget linear necessary-condition probe only; not a completed LM, "
            "not general novelty, and not GLIM4-02."
        ),
        "hypothesis": (
            "GLIM lower-prediction errors form a slower, more useful, canonically owned "
            "state clock than matched recent raw bits."
        ),
        "configuration": {
            "cache": str(args.cache),
            "base_train_chars": args.base_train_chars,
            "probe_train_chars": args.probe_train_chars,
            "test_chars": args.test_chars,
            "base_order": BASE_ORDER,
            "feature_weights_per_probe": 1 << FEATURE_BITS,
            "history_slots": HISTORY,
            "features_per_step_max": FEATURES,
            "learning_rate": LEARNING_RATE,
            "accumulator_initial": ACCUMULATOR_INITIAL,
            "weight_clip": WEIGHT_CLIP,
            "seed": SEED,
            "external_model_weight_embedding_teacher": False,
        },
        "invariants": {
            "reconstruction": "bit = hard_prediction XOR error",
            "upper_state_update": "EVENT changes only when error=1",
            "state_and_parameter_count_independent_of_corpus": True,
            "arbitrary_unbounded_history_lossless_claim": False,
        },
        "arms": arms,
        "ownership": {
            "true_event_advantage_over_raw": true_advantage,
            "true_minus_shuffle_event_advantage": ownership_shuffle,
            "true_minus_token_event_advantage": ownership_token,
        },
        "gates": gates,
        "audits": {
            "true_code": true_audit,
            "shuffle_code": shuffle_audit,
            "token_code": token_audit,
        },
        "provenance": {
            "code_sha256": file_sha256(Path(__file__)),
            "preregister_sha256": file_sha256(
                ROOT / "GLIM4_01_PREDICTIVE_ERROR_CLOCK_사전설계.md"
            ),
            "cache_sha256": file_sha256(args.cache),
            "base_ids_sha256": g713.array_sha256(base_ids),
            "probe_ids_sha256": g713.array_sha256(probe_ids),
            "test_ids_sha256": g713.array_sha256(test_ids),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    save_once(args.output, result)
    print(
        f"[PEC] TRUE base/event/raw={arms['TRUE']['base_char_bpc']:.6f}/"
        f"{arms['TRUE']['event_char_bpc']:.6f}/{arms['TRUE']['raw_char_bpc']:.6f}",
        flush=True,
    )
    print(f"[PEC-GATES] {gates}", flush=True)
    print(f"[PEC-VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
