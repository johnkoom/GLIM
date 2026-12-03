#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 V2: fused Numba CPU XNOR/popcount execution probe.

The registered mathematics and STE surrogate are inherited from V1.  V2 only
fuses the six bit-plane XNOR, popcount, signed reconstruction, bias, dyadic
division, ties-to-even rounding, and saturation into one compiled CPU kernel.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from numba import njit
import torch


ROOT = Path(__file__).resolve().parent
V1_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE.py"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v2_results.json"
V2_CARD = ROOT / "GLIM3_XNOR_01_V2_CARD.md"
CODE_VERSION = "GLIM3_XNOR_01_PACKED_CORE_V2_NUMBA_FUSED"
COEFFICIENTS = np.asarray((1, 2, 4, 8, 16, -32), dtype=np.int64)
CONFIRMATION_STRIDE = 53
CONFIRMATION_OFFSET = 17


def import_v1():
    spec = importlib.util.spec_from_file_location("glim3_xnor01_v1", V1_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(V1_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = import_v1()
V1_PACKED_XNOR_LINEAR = BASE.packed_xnor_linear


@njit(nogil=True, fastmath=False, cache=True)
def popcount_u64(value):
    """Portable SWAR popcount kept inside the compiled XNOR kernel."""
    value = value - (
        (value >> np.uint64(1)) & np.uint64(0x5555555555555555)
    )
    value = (
        value & np.uint64(0x3333333333333333)
    ) + (
        (value >> np.uint64(2)) & np.uint64(0x3333333333333333)
    )
    value = (
        value + (value >> np.uint64(4))
    ) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64(
        (value * np.uint64(0x0101010101010101)) >> np.uint64(56)
    )


@njit(nogil=True, fastmath=False, cache=True)
def fused_xnor_int6_kernel(
    input_planes,
    weight_words,
    weight_sums,
    bias_q3,
    padding,
    valid_width,
    divisor,
):
    """Return exact signed Q3 outputs for one BitSliceLinear module."""
    rows = input_planes.shape[0]
    outputs = weight_words.shape[0]
    words = weight_words.shape[1]
    result = np.empty((rows, outputs), dtype=np.int8)

    for row in range(rows):
        for output in range(outputs):
            dot = np.int64(bias_q3[output])
            for plane in range(6):
                matches = np.int64(0)
                for word in range(words):
                    xnor = ~(
                        input_planes[row, plane, word]
                        ^ weight_words[output, word]
                    )
                    matches += popcount_u64(xnor)
                matches -= padding
                correlation = 2 * matches - valid_width
                selected = (correlation + weight_sums[output]) // 2
                dot += COEFFICIENTS[plane] * selected

            negative = dot < 0
            absolute = -dot if negative else dot
            quotient = absolute // divisor
            remainder = absolute - quotient * divisor
            doubled = 2 * remainder
            if doubled > divisor or (
                doubled == divisor and (quotient & 1) == 1
            ):
                quotient += 1
            rounded = -quotient if negative else quotient
            if rounded < -32:
                rounded = -32
            elif rounded > 31:
                rounded = 31
            result[row, output] = rounded
    return result


def pack_int6_planes(values_q3: np.ndarray) -> tuple[np.ndarray, int]:
    values = np.asarray(values_q3, dtype=np.int16)
    if values.ndim != 2:
        raise BASE.ProbeError(f"Q3 pack expects rank two, got {values.shape}")
    width = values.shape[1]
    padding = (-width) % 64
    unsigned = values & 0x3F
    bits = (
        (
            unsigned[None, :, :]
            >> np.arange(6, dtype=np.int16)[:, None, None]
        )
        & 1
    ).astype(np.uint8)
    if padding:
        bits = np.pad(bits, ((0, 0), (0, 0), (0, padding)))
    packed_bytes = np.packbits(bits, axis=-1, bitorder="little")
    packed_words = np.ascontiguousarray(packed_bytes).view(np.uint64)
    return packed_words.transpose(1, 0, 2), padding


def cached_bias_q3(module) -> np.ndarray:
    if module.bias is None:
        return np.zeros(module.out_features, dtype=np.int64)
    version = int(module.bias._version)
    cached = getattr(module, "_xnor01_v2_bias_cache", None)
    if cached is not None and cached[0] == version:
        return cached[1]
    bias = BASE.quantized_int6(module.bias).astype(np.int64)
    module._xnor01_v2_bias_cache = (version, bias)
    return bias


def packed_xnor_linear_v2(module, x: torch.Tensor) -> torch.Tensor:
    if x.device.type != "cpu":
        raise BASE.ProbeError("XNOR_01 V2 is registered for CPU actual execution")
    if x.shape[-1] != module.in_features:
        raise BASE.ProbeError("packed input width mismatch")
    leading = x.shape[:-1]
    q3 = BASE.quantized_int6(x).reshape(-1, module.in_features)
    input_planes, padding = pack_int6_planes(q3)
    weight_words, weight_sums, weight_padding = BASE.packed_weight_metadata(module)
    if padding != weight_padding:
        raise BASE.ProbeError("packed padding mismatch")
    bias_q3 = cached_bias_q3(module)
    output_q3 = fused_xnor_int6_kernel(
        input_planes,
        weight_words,
        weight_sums,
        bias_q3,
        padding,
        module.in_features,
        int(module.divisor),
    )

    rows = q3.shape[0]
    words = input_planes.shape[-1]
    operations = rows * module.out_features * words * 6
    BASE.STATS.calls += 1
    BASE.STATS.input_pack_calls += 1
    BASE.STATS.xnor_words += int(operations)
    BASE.STATS.popcount_words += int(operations)
    BASE.STATS.logical_xnor_bits += int(
        rows * module.out_features * module.in_features * 6
    )
    output = torch.from_numpy(output_q3.astype(np.float32) / 8.0)
    return output.reshape(*leading, module.out_features)


def benchmark_v1_v2() -> dict[str, Any]:
    """Counterbalance V1 NumPy and V2 fused kernels on the same actual model."""
    deadline = BASE.Deadline()
    model, _, char2idx = BASE.load_model(deadline)
    patched = BASE.patch_model(model)
    valid_ids = sorted(index for index in char2idx.values() if index != 0)
    token_ids = [
        valid_ids[
            (CONFIRMATION_OFFSET + index * CONFIRMATION_STRIDE) % len(valid_ids)
        ]
        for index in range(BASE.LONG_HORIZON)
    ]

    # Compile and warm both execution paths outside the timed regions.
    BASE.packed_xnor_linear = packed_xnor_linear_v2
    BASE.run_trajectory(model, token_ids[:2], deadline, "v2 warmup")
    BASE.packed_xnor_linear = V1_PACKED_XNOR_LINEAR
    BASE.run_trajectory(model, token_ids[:2], deadline, "v1 warmup")

    rounds = []
    for order in (("v1", "v2"), ("v2", "v1")):
        timings = {}
        for label in order:
            BASE.packed_xnor_linear = (
                V1_PACKED_XNOR_LINEAR
                if label == "v1"
                else packed_xnor_linear_v2
            )
            run = BASE.run_trajectory(model, token_ids, deadline, label)
            timings[label] = run["seconds"]
        rounds.append(
            {
                "order": list(order),
                "v1_seconds": timings["v1"],
                "v2_seconds": timings["v2"],
                "speed_ratio_v1_over_v2": timings["v1"] / timings["v2"],
            }
        )
    BASE.packed_xnor_linear = packed_xnor_linear_v2
    return {
        "steps": BASE.LONG_HORIZON,
        "token_selection": {
            "offset": CONFIRMATION_OFFSET,
            "stride": CONFIRMATION_STRIDE,
            "exploratory_trace_reused": False,
        },
        "patched_modules": patched,
        "rounds": rounds,
        "minimum_speed_ratio_v1_over_v2": min(
            row["speed_ratio_v1_over_v2"] for row in rounds
        ),
        "both_orders_improved": all(
            row["speed_ratio_v1_over_v2"] > 1.0 for row in rounds
        ),
    }


def run() -> dict[str, Any]:
    # Reuse V1's full equivalence, trajectory, backward, optimizer, checkpoint,
    # frame-table and actual-operation gates, while replacing only the kernel.
    BASE.CODE_VERSION = CODE_VERSION
    BASE.OUTPUT_PATH = OUTPUT_PATH
    BASE.__file__ = str(Path(__file__).resolve())
    BASE.packed_xnor_linear = packed_xnor_linear_v2
    result = BASE.run()
    result["kernel"] = {
        "name": "Numba fused six-plane XNOR-popcount Q3 kernel",
        "compiled": True,
        "fastmath": False,
        "math_changed": False,
        "output_and_accumulator_fused": True,
    }
    result["asset_hashes"]["v2_card"] = BASE.sha256_file(V2_CARD)
    result["v1_v2_counterbalanced"] = benchmark_v1_v2()
    result["performance_opened"] = bool(
        result["verdict"] == "GLIM3_XNOR_01_EQUIVALENCE_PASS"
        and result["trajectory"]["speed_ratio_reference_over_packed"] > 1.0
        and result["v1_v2_counterbalanced"]["both_orders_improved"]
    )
    result["claim_boundary"] = (
        "Bit-exact fused CPU inference values and measured CPU speed only; "
        "no semantic/BPC improvement, GPU speedup, packed backward, or "
        "training acceleration is claimed."
    )
    BASE.atomic_json(OUTPUT_PATH, result)
    return result


def main() -> None:
    try:
        result = run()
    except Exception as error:
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_XNOR_01_V2_INVALID",
            "performance_opened": False,
            "official_score_change": {"learning": 0, "inference": 0, "output": 0},
            "stop_reason": "invalid",
            "error": f"{type(error).__name__}: {error}",
        }
        BASE.atomic_json(OUTPUT_PATH, result)
        raise
    finally:
        if OUTPUT_PATH.is_file():
            print(f"[RESULTS] {OUTPUT_PATH}")
    print(f"[VERDICT] {result['verdict']}")
    print(f"[PERFORMANCE_OPENED] {result['performance_opened']}")


if __name__ == "__main__":
    main()
