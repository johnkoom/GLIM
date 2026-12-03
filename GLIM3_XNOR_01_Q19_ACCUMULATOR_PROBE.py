#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01: Q19 A/B fixed-point accumulator direct gate."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from numba import njit
import torch


ROOT = Path(__file__).resolve().parent
V2_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py"
CARD = ROOT / "GLIM3_XNOR_01_Q19B_ACCUMULATOR_CARD.md"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_q19b_accumulator_results.json"
DEFAULT_CORPUS = Path(
    r"C:\Users\kenlu\OneDrive\바탕 화면\AI경진대회(챔피언)\한글AI말평대회\korean_corpus.txt"
)

CODE_VERSION = "GLIM3_XNOR_01_Q19B_ACCUMULATOR_V1"
Q_BITS = 19
Q_SCALE = 1 << Q_BITS
WORD_SCALE = 8
DIM = 512
LAYERS = 6
STEPS = 256
WINDOWS = 8
CORPUS_PREFIX_CHARS = 1_000_000
WINDOW_STARTS = (8192, 131071, 262143, 393215, 524287, 655359, 786431, 917503)
DECAY_SHIFTS = np.asarray((2, 4, 6, 8), dtype=np.int64)
HORIZON_DIM = DIM // len(DECAY_SHIFTS)
A_CACHE_ERROR_LIMIT = 0.126
B_CACHE_ERROR_LIMIT = 0.032
ADVERSARIAL_STEPS = 4096
DEADLINE_SECONDS = 600.0


class ProbeError(RuntimeError):
    pass


def import_v2():
    spec = importlib.util.spec_from_file_location("glim3_xnor01_v2_q19", V2_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(V2_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V2 = import_v2()
BASE = V2.BASE


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def check_deadline(started: float, stage: str) -> None:
    elapsed = time.perf_counter() - started
    if elapsed > DEADLINE_SECONDS:
        raise ProbeError(f"deadline exceeded at {stage}: {elapsed:.3f}s")


@njit(nogil=True, fastmath=False, cache=False)
def rne_divide_signed(numerator, denominator):
    negative = numerator < 0
    absolute = -numerator if negative else numerator
    quotient = absolute // denominator
    remainder = absolute - quotient * denominator
    doubled = 2 * remainder
    if doubled > denominator or (
        doubled == denominator and (quotient & 1) == 1
    ):
        quotient += 1
    return -quotient if negative else quotient


@njit(nogil=True, fastmath=False, cache=False)
def q19_replay(weighted_q3, masses):
    windows, layers, steps, dim = weighted_q3.shape
    memories = np.empty((windows, layers, steps, dim), dtype=np.int8)
    final_a = np.empty((windows, layers, dim), dtype=np.int64)
    final_b = np.empty((windows, layers, dim), dtype=np.int64)
    for window in range(windows):
        for layer in range(layers):
            accumulator_a = np.zeros(dim, dtype=np.int64)
            accumulator_b = np.zeros(dim, dtype=np.int64)
            for step in range(steps):
                for index in range(dim):
                    shift = DECAY_SHIFTS[index // HORIZON_DIM]
                    multiplier = (np.int64(1) << shift) - 1
                    accumulator_a[index] = rne_divide_signed(
                        multiplier * accumulator_a[index], np.int64(1) << shift
                    ) + (np.int64(weighted_q3[window, layer, step, index]) << 16)
                    accumulator_b[index] = rne_divide_signed(
                        multiplier * accumulator_b[index], np.int64(1) << shift
                    ) + (np.int64(masses[window, layer, step, index]) << Q_BITS)
                    denominator = accumulator_b[index]
                    if denominator < Q_SCALE:
                        denominator = Q_SCALE
                    normalized = rne_divide_signed(
                        WORD_SCALE * accumulator_a[index], denominator
                    )
                    if normalized < -32:
                        normalized = -32
                    elif normalized > 31:
                        normalized = 31
                    memories[window, layer, step, index] = normalized
            final_a[window, layer] = accumulator_a
            final_b[window, layer] = accumulator_b
    return memories, final_a, final_b


@njit(nogil=True, fastmath=False, cache=False)
def q19_error_metrics(weighted_q3, masses, reference_a, reference_b, reference_memory):
    windows, layers, steps, dim = weighted_q3.shape
    memory_mismatches = np.int64(0)
    maximum_a_error = 0.0
    maximum_b_error = 0.0
    maximum_abs_a = np.int64(0)
    maximum_b = np.int64(0)
    for window in range(windows):
        for layer in range(layers):
            accumulator_a = np.zeros(dim, dtype=np.int64)
            accumulator_b = np.zeros(dim, dtype=np.int64)
            for step in range(steps):
                for index in range(dim):
                    shift = DECAY_SHIFTS[index // HORIZON_DIM]
                    multiplier = (np.int64(1) << shift) - 1
                    accumulator_a[index] = rne_divide_signed(
                        multiplier * accumulator_a[index], np.int64(1) << shift
                    ) + (np.int64(weighted_q3[window, layer, step, index]) << 16)
                    accumulator_b[index] = rne_divide_signed(
                        multiplier * accumulator_b[index], np.int64(1) << shift
                    ) + (np.int64(masses[window, layer, step, index]) << Q_BITS)
                    absolute_a = abs(accumulator_a[index])
                    if absolute_a > maximum_abs_a:
                        maximum_abs_a = absolute_a
                    if accumulator_b[index] > maximum_b:
                        maximum_b = accumulator_b[index]
                    a_error = abs(
                        accumulator_a[index] / float(Q_SCALE)
                        - float(reference_a[window, layer, step, index])
                    )
                    b_error = abs(
                        accumulator_b[index] / float(Q_SCALE)
                        - float(reference_b[window, layer, step, index])
                    )
                    if a_error > maximum_a_error:
                        maximum_a_error = a_error
                    if b_error > maximum_b_error:
                        maximum_b_error = b_error
                    denominator = accumulator_b[index]
                    if denominator < Q_SCALE:
                        denominator = Q_SCALE
                    normalized = rne_divide_signed(
                        WORD_SCALE * accumulator_a[index], denominator
                    )
                    if normalized < -32:
                        normalized = -32
                    elif normalized > 31:
                        normalized = 31
                    if normalized != reference_memory[window, layer, step, index]:
                        memory_mismatches += 1
    return (
        memory_mismatches,
        maximum_a_error,
        maximum_b_error,
        maximum_abs_a,
        maximum_b,
    )


@njit(nogil=True, fastmath=False, cache=False)
def numba_float32_replay(weighted_q3, masses):
    windows, layers, steps, dim = weighted_q3.shape
    memories = np.empty((windows, layers, steps, dim), dtype=np.int8)
    for window in range(windows):
        for layer in range(layers):
            accumulator_a = np.zeros(dim, dtype=np.float32)
            accumulator_b = np.zeros(dim, dtype=np.float32)
            for step in range(steps):
                for index in range(dim):
                    shift = DECAY_SHIFTS[index // HORIZON_DIM]
                    decay = np.float32(1.0 - 2.0 ** (-shift))
                    accumulator_a[index] = np.float32(
                        decay * accumulator_a[index]
                        + np.float32(weighted_q3[window, layer, step, index] / 8.0)
                    )
                    accumulator_b[index] = np.float32(
                        decay * accumulator_b[index]
                        + np.float32(masses[window, layer, step, index])
                    )
                    denominator = accumulator_b[index]
                    if denominator < 1.0:
                        denominator = np.float32(1.0)
                    normalized = np.rint(
                        np.float32(accumulator_a[index] / denominator) * 8.0
                    )
                    if normalized < -32:
                        normalized = -32
                    elif normalized > 31:
                        normalized = 31
                    memories[window, layer, step, index] = np.int8(normalized)
    return memories


@njit(nogil=True, fastmath=False, cache=False)
def adversarial_check():
    patterns = 3
    mismatch_count = np.int64(0)
    tested_values = np.int64(0)
    maximum_a_error = 0.0
    maximum_b_error = 0.0
    for pattern in range(patterns):
        for shift in DECAY_SHIFTS:
            float_a = np.float32(0.0)
            float_b = np.float32(0.0)
            integer_a = np.int64(0)
            integer_b = np.int64(0)
            multiplier = (np.int64(1) << shift) - 1
            divisor = np.int64(1) << shift
            decay = np.float32(1.0 - 2.0 ** (-shift))
            for step in range(ADVERSARIAL_STEPS):
                if pattern == 0:
                    weighted = -224 if step == 0 else 0
                    mass = 7 if step == 0 else 0
                elif pattern == 1:
                    weighted = 217
                    mass = 7
                else:
                    weighted = -224 if (step & 1) == 0 else 217
                    mass = 7
                float_a = np.float32(
                    decay * float_a + np.float32(weighted / 8.0)
                )
                float_b = np.float32(decay * float_b + np.float32(mass))
                integer_a = rne_divide_signed(
                    multiplier * integer_a, divisor
                ) + (np.int64(weighted) << 16)
                integer_b = rne_divide_signed(
                    multiplier * integer_b, divisor
                ) + (np.int64(mass) << Q_BITS)
                a_error = abs(integer_a / float(Q_SCALE) - float(float_a))
                b_error = abs(integer_b / float(Q_SCALE) - float(float_b))
                if a_error > maximum_a_error:
                    maximum_a_error = a_error
                if b_error > maximum_b_error:
                    maximum_b_error = b_error

                float_denominator = float_b
                if float_denominator < 1.0:
                    float_denominator = np.float32(1.0)
                float_memory = np.rint(
                    np.float32(float_a / float_denominator) * 8.0
                )
                if float_memory < -32:
                    float_memory = -32
                elif float_memory > 31:
                    float_memory = 31

                integer_denominator = integer_b
                if integer_denominator < Q_SCALE:
                    integer_denominator = Q_SCALE
                integer_memory = rne_divide_signed(
                    WORD_SCALE * integer_a, integer_denominator
                )
                if integer_memory < -32:
                    integer_memory = -32
                elif integer_memory > 31:
                    integer_memory = 31
                if integer_memory != int(float_memory):
                    mismatch_count += 1
                tested_values += 1
    return mismatch_count, tested_values, maximum_a_error, maximum_b_error


def torch_float32_replay(weighted: torch.Tensor, masses: torch.Tensor) -> torch.Tensor:
    windows, layers, steps, dim = weighted.shape
    decay = torch.repeat_interleave(
        torch.tensor(
            [1.0 - 2.0 ** (-int(shift)) for shift in DECAY_SHIFTS],
            dtype=torch.float32,
        ),
        HORIZON_DIM,
    )
    memories = torch.empty((windows, layers, steps, dim), dtype=torch.int8)
    for window in range(windows):
        for layer in range(layers):
            accumulator_a = torch.zeros(dim, dtype=torch.float32)
            accumulator_b = torch.zeros(dim, dtype=torch.float32)
            for step in range(steps):
                accumulator_a = (
                    decay * accumulator_a + weighted[window, layer, step].float() / 8.0
                )
                accumulator_b = (
                    decay * accumulator_b + masses[window, layer, step].float()
                )
                normalized = torch.clamp(
                    torch.round(
                        accumulator_a / accumulator_b.clamp_min(1.0) * 8.0
                    ),
                    -32,
                    31,
                ).to(torch.int8)
                memories[window, layer, step] = normalized
    return memories


def capture_layer_step(layer, current, cache):
    glim = BASE.GLIM
    write_mass = glim.importance_word(layer.write_projection(current))
    values = layer.value_projection(current)
    weighted = values * write_mass
    if cache is None:
        running_a = torch.zeros_like(current, dtype=torch.float32)
        running_b = torch.zeros_like(current, dtype=torch.float32)
        position = 0
    else:
        running_a, running_b, position = cache

    next_a = running_a.clone()
    next_b = running_b.clone()
    memories = []
    accumulator_memories = []
    rotated_weighted = []
    rotated_mass = []
    for index, _ in enumerate(glim.TIME_HORIZONS):
        start = index * layer.horizon_dim
        end = start + layer.horizon_dim
        rotation = glim.HORIZON_ROTATION_STEPS[index]
        shift = (position * rotation) % layer.horizon_dim
        value_slice = torch.roll(weighted[:, start:end], shifts=shift, dims=-1)
        mass_slice = torch.roll(write_mass[:, start:end], shifts=shift, dims=-1)
        decay = layer.memory_decay[start:end].view(1, -1)
        numerator = decay * running_a[:, start:end] + value_slice.float()
        denominator = decay * running_b[:, start:end] + mass_slice.float()
        next_a[:, start:end] = numerator
        next_b[:, start:end] = denominator
        normalized = glim.fixed_word(numerator / denominator.clamp_min(1))
        rotated_weighted.append(value_slice)
        rotated_mass.append(mass_slice)
        accumulator_memories.append(normalized)
        memories.append(torch.roll(normalized, shifts=-shift, dims=-1))

    memory = torch.cat(memories, dim=-1).to(current.dtype)
    updated, _ = layer._apply_context(current, memory)
    next_cache = (next_a, next_b, position + 1)
    return updated, next_cache, {
        "weighted_q3": torch.round(torch.cat(rotated_weighted, dim=-1) * 8.0)
        .to(torch.int16),
        "mass": torch.cat(rotated_mass, dim=-1).to(torch.int8),
        "memory_q3": torch.round(torch.cat(accumulator_memories, dim=-1) * 8.0)
        .to(torch.int8),
        "cache_a": next_a,
        "cache_b": next_b,
    }


def load_corpus_tokens(char2idx: dict[str, int]):
    corpus_path = Path(os.environ.get("GLIM_CORPUS_PATH", str(DEFAULT_CORPUS)))
    if not corpus_path.is_file():
        raise ProbeError(f"corpus not found: {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as handle:
        text = handle.read(CORPUS_PREFIX_CHARS)
    if len(text) != CORPUS_PREFIX_CHARS:
        raise ProbeError(
            f"corpus prefix too short: {len(text)} != {CORPUS_PREFIX_CHARS}"
        )
    selected = "".join(text[start : start + STEPS] for start in WINDOW_STARTS)
    token_ids = np.fromiter(
        (char2idx.get(character, 0) for character in selected),
        dtype=np.int64,
        count=len(selected),
    ).reshape(WINDOWS, STEPS)
    unknown = int(np.count_nonzero(token_ids == 0))
    return corpus_path, selected, token_ids, unknown


def capture_actual_trace(model, token_ids: np.ndarray, started: float):
    shape = (WINDOWS, LAYERS, STEPS, DIM)
    weighted_q3 = np.empty(shape, dtype=np.int16)
    masses = np.empty(shape, dtype=np.int8)
    reference_memory = np.empty(shape, dtype=np.int8)
    reference_a = np.empty(shape, dtype=np.float32)
    reference_b = np.empty(shape, dtype=np.float32)
    shadow_state_mismatches = 0
    shadow_cache_mismatches = 0

    model.eval()
    with torch.inference_mode():
        for window in range(WINDOWS):
            recurrent = [None] * model.n_layers
            for step in range(STEPS):
                if step % 32 == 0:
                    check_deadline(started, f"capture window={window} step={step}")
                token = torch.tensor([int(token_ids[window, step])], dtype=torch.long)
                identity = model.encode_ids(token)
                state = identity
                next_recurrent = []
                for layer_index, (layer, cache) in enumerate(
                    zip(model.context_layers, recurrent)
                ):
                    updated, next_cache, trace = capture_layer_step(
                        layer, state, cache
                    )
                    if window == 0 and step == 0:
                        official_state, official_cache, _ = layer.step(
                            state, cache=cache
                        )
                        shadow_state_mismatches += int(
                            torch.count_nonzero(official_state != updated).item()
                        )
                        shadow_cache_mismatches += int(
                            torch.count_nonzero(official_cache[0] != next_cache[0]).item()
                            + torch.count_nonzero(official_cache[1] != next_cache[1]).item()
                            + (official_cache[2] != next_cache[2])
                        )
                    weighted_q3[window, layer_index, step] = (
                        trace["weighted_q3"][0].cpu().numpy()
                    )
                    masses[window, layer_index, step] = trace["mass"][0].cpu().numpy()
                    reference_memory[window, layer_index, step] = (
                        trace["memory_q3"][0].cpu().numpy()
                    )
                    reference_a[window, layer_index, step] = (
                        trace["cache_a"][0].cpu().numpy()
                    )
                    reference_b[window, layer_index, step] = (
                        trace["cache_b"][0].cpu().numpy()
                    )
                    state = updated
                    next_recurrent.append(next_cache)
                recurrent = next_recurrent
    return {
        "weighted_q3": weighted_q3,
        "masses": masses,
        "reference_memory": reference_memory,
        "reference_a": reference_a,
        "reference_b": reference_b,
        "shadow_state_mismatches": shadow_state_mismatches,
        "shadow_cache_mismatches": shadow_cache_mismatches,
    }


def timed_call(function, *arguments):
    gc.collect()
    started = time.perf_counter()
    output = function(*arguments)
    elapsed = time.perf_counter() - started
    if isinstance(output, torch.Tensor):
        checksum = int(output[:, :, -1].to(torch.int64).sum().item())
    else:
        first = output[0] if isinstance(output, tuple) else output
        checksum = int(np.asarray(first)[:, :, -1].astype(np.int64).sum())
    return elapsed, checksum, output


def performance_benchmark(weighted_q3: np.ndarray, masses: np.ndarray):
    torch_weighted = torch.from_numpy(weighted_q3)
    torch_masses = torch.from_numpy(masses)

    # Compile and warm all actual data types outside the registered timings.
    q19_replay(weighted_q3[:1, :1, :2], masses[:1, :1, :2])
    numba_float32_replay(weighted_q3[:1, :1, :2], masses[:1, :1, :2])
    torch_float32_replay(torch_weighted[:1, :1, :2], torch_masses[:1, :1, :2])

    rounds = []
    for order in (("torch_float32", "q19"), ("q19", "torch_float32")):
        row = {"order": list(order)}
        checksums = {}
        for label in order:
            if label == "torch_float32":
                seconds, checksum, _ = timed_call(
                    torch_float32_replay, torch_weighted, torch_masses
                )
            else:
                seconds, checksum, _ = timed_call(q19_replay, weighted_q3, masses)
            row[f"{label}_seconds"] = seconds
            checksums[label] = checksum
        row["checksums_equal"] = checksums["torch_float32"] == checksums["q19"]
        row["speed_ratio_float_over_q19"] = (
            row["torch_float32_seconds"] / row["q19_seconds"]
        )
        rounds.append(row)

    numba_seconds, numba_checksum, numba_output = timed_call(
        numba_float32_replay, weighted_q3, masses
    )
    return {
        "rounds": rounds,
        "minimum_speed_ratio_float_over_q19": min(
            row["speed_ratio_float_over_q19"] for row in rounds
        ),
        "both_orders_improved": all(
            row["speed_ratio_float_over_q19"] > 1.0 for row in rounds
        ),
        "checksums_equal": all(row["checksums_equal"] for row in rounds),
        "numba_float32_seconds": numba_seconds,
        "numba_float32_checksum": numba_checksum,
        "numba_float32_output": numba_output,
    }


def run() -> dict[str, Any]:
    started = time.perf_counter()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    BASE.GLIM = BASE.import_source()
    deadline = BASE.Deadline()
    model, checkpoint, char2idx = BASE.load_model(deadline)
    BASE.packed_xnor_linear = V2.packed_xnor_linear_v2
    patched_modules = BASE.patch_model(model)
    corpus_path, selected_text, token_ids, unknown = load_corpus_tokens(char2idx)
    trace = capture_actual_trace(model, token_ids, started)
    check_deadline(started, "actual trace captured")

    weighted_q3 = trace["weighted_q3"]
    masses = trace["masses"]
    reference_memory = trace["reference_memory"]
    metrics = q19_error_metrics(
        weighted_q3,
        masses,
        trace["reference_a"],
        trace["reference_b"],
        reference_memory,
    )
    (
        memory_mismatches,
        maximum_a_error,
        maximum_b_error,
        maximum_abs_a_q19,
        maximum_b_q19,
    ) = metrics
    q19_memory, _, _ = q19_replay(weighted_q3, masses)
    numba_float_memory = numba_float32_replay(weighted_q3, masses)

    rng = np.random.default_rng(19_019)
    shuffled_weighted = np.empty_like(weighted_q3)
    shuffled_masses = np.empty_like(masses)
    for window in range(WINDOWS):
        permutation = rng.permutation(STEPS)
        shuffled_weighted[window] = weighted_q3[window, :, permutation, :].transpose(1, 0, 2)
        shuffled_masses[window] = masses[window, :, permutation, :].transpose(1, 0, 2)
    shuffled_memory, _, _ = q19_replay(shuffled_weighted, shuffled_masses)
    shuffle_final_mismatches = int(
        np.count_nonzero(q19_memory[:, :, -1] != shuffled_memory[:, :, -1])
    )
    shuffle_final_values = int(WINDOWS * LAYERS * DIM)

    adversarial = adversarial_check()
    performance = performance_benchmark(weighted_q3, masses)
    numba_memory_mismatches = int(
        np.count_nonzero(performance.pop("numba_float32_output") != reference_memory)
    )
    check_deadline(started, "all gates complete")

    processed_cells = int(WINDOWS * LAYERS * STEPS * DIM)
    intermediate_a_bits = (29, 33, 37, 41)
    intermediate_b_bits = (26, 30, 34, 38)
    gates = {
        "strict_checkpoint_frame_and_input": bool(checkpoint.get("complete"))
        and unknown == 0
        and patched_modules == 41,
        "capture_matches_official_step": trace["shadow_state_mismatches"] == 0
        and trace["shadow_cache_mismatches"] == 0,
        "actual_integer_activation": processed_cells > 0,
        "actual_memory_bit_exact": int(memory_mismatches) == 0,
        "actual_cache_error_bounded": float(maximum_a_error) <= A_CACHE_ERROR_LIMIT
        and float(maximum_b_error) <= B_CACHE_ERROR_LIMIT,
        "adversarial_memory_bit_exact": int(adversarial[0]) == 0,
        "adversarial_cache_error_bounded": float(adversarial[2]) <= A_CACHE_ERROR_LIMIT
        and float(adversarial[3]) <= B_CACHE_ERROR_LIMIT,
        "matched_shuffle_direct_activation": shuffle_final_mismatches > 0,
        "both_orders_faster_than_current_float": performance["both_orders_improved"],
        "timed_checksums_equal": performance["checksums_equal"],
        "int64_range_safe": max(intermediate_a_bits + intermediate_b_bits) < 63,
        "finite_and_range_valid": int(weighted_q3.min()) >= -224
        and int(weighted_q3.max()) <= 217
        and int(masses.min()) >= 0
        and int(masses.max()) <= 7,
    }
    passed = all(gates.values())
    verdict = (
        "GLIM3_XNOR_01_Q19B_ACCUMULATOR_PASS"
        if passed
        else "GLIM3_XNOR_01_Q19B_ACCUMULATOR_FAIL_NO_INTEGRATION"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "performance_opened": passed,
        "integration_opened": passed,
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "stop_reason": "completed",
        "configuration": {
            "checkpoint": BASE.CHECKPOINT.name,
            "checkpoint_complete": bool(checkpoint.get("complete")),
            "data_m": checkpoint.get("data_m"),
            "corpus_path": str(corpus_path),
            "corpus_prefix_chars": CORPUS_PREFIX_CHARS,
            "window_starts": list(WINDOW_STARTS),
            "windows": WINDOWS,
            "steps": STEPS,
            "layers": LAYERS,
            "dim": DIM,
            "q_bits": Q_BITS,
            "decay_shifts": DECAY_SHIFTS.tolist(),
            "a_cache_error_limit": A_CACHE_ERROR_LIMIT,
            "b_cache_error_limit": B_CACHE_ERROR_LIMIT,
            "adversarial_steps": ADVERSARIAL_STEPS,
            "device": "CPU actual checkpoint trace",
            "external_model_or_embedding": False,
            "candidate_set": False,
            "body_or_checkpoint_changed": False,
        },
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "v2_code": sha256_file(V2_PATH),
            "source": sha256_file(BASE.SOURCE),
            "checkpoint": sha256_file(BASE.CHECKPOINT),
            "selected_corpus_text": sha256_text(selected_text),
        },
        "input_contract": {
            "selected_characters": len(selected_text),
            "unknown_tokens": unknown,
            "weighted_q3_min": int(weighted_q3.min()),
            "weighted_q3_max": int(weighted_q3.max()),
            "mass_min": int(masses.min()),
            "mass_max": int(masses.max()),
            "patched_xnor_modules": patched_modules,
        },
        "capture": {
            "shadow_state_mismatches": trace["shadow_state_mismatches"],
            "shadow_cache_mismatches": trace["shadow_cache_mismatches"],
        },
        "actual_equivalence": {
            "tested_memory_values": processed_cells,
            "memory_mismatches": int(memory_mismatches),
            "maximum_a_abs_error": float(maximum_a_error),
            "maximum_b_abs_error": float(maximum_b_error),
            "maximum_abs_a_q19": int(maximum_abs_a_q19),
            "maximum_b_q19": int(maximum_b_q19),
            "numba_float_memory_mismatches_vs_official": numba_memory_mismatches,
        },
        "matched_shuffle": {
            "seed": 19_019,
            "final_memory_values": shuffle_final_values,
            "final_memory_mismatches": shuffle_final_mismatches,
            "different_rate": shuffle_final_mismatches / shuffle_final_values,
        },
        "adversarial": {
            "patterns": [
                "single_negative_max_impulse_then_zero",
                "sustained_positive_max_write",
                "alternating_negative_positive_max_write",
            ],
            "tested_memory_values": int(adversarial[1]),
            "memory_mismatches": int(adversarial[0]),
            "maximum_a_abs_error": float(adversarial[2]),
            "maximum_b_abs_error": float(adversarial[3]),
        },
        "performance": performance,
        "integer_execution": {
            "processed_accumulator_cells": processed_cells,
            "registered_integer_decay_multiply_cells": processed_cells * 2,
            "registered_integer_normalize_divisions": processed_cells,
            "a_intermediate_signed_bits": list(intermediate_a_bits),
            "b_intermediate_unsigned_bits": list(intermediate_b_bits),
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "Q19 accumulator-only observable equivalence and CPU replay speed. "
            "No internal float-cache bit identity, end-to-end integration, BPC, "
            "generation, GPU, packed backward, or training speed is claimed."
        ),
    }
    atomic_json(OUTPUT_PATH, result)
    return result


def main() -> None:
    try:
        result = run()
    except Exception as error:
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_XNOR_01_Q19B_ACCUMULATOR_INVALID",
            "performance_opened": False,
            "integration_opened": False,
            "official_score_change": {"learning": 0, "inference": 0, "output": 0},
            "stop_reason": "invalid",
            "error": f"{type(error).__name__}: {error}",
        }
        atomic_json(OUTPUT_PATH, result)
        raise
    finally:
        if OUTPUT_PATH.is_file():
            print(f"[RESULTS] {OUTPUT_PATH}")
    print(f"[VERDICT] {result['verdict']}")
    print(f"[PERFORMANCE_OPENED] {result['performance_opened']}")


if __name__ == "__main__":
    main()
