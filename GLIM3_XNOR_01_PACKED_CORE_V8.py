#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 V8: exact Q3 packed XNOR with direct float32 kernel egress."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from numba import njit
import torch


ROOT = Path(__file__).resolve().parent
V7_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V7.py"
CODE_VERSION = "GLIM3_XNOR_01_PACKED_CORE_V8_DIRECT_F32_EGRESS"


def _import_v7():
    spec = importlib.util.spec_from_file_location("glim3_xnor01_v7_for_v8", V7_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(V7_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V7 = _import_v7()
V2 = V7.V2
BASE = V7.BASE
V8_STATS = {"calls": 0, "fused_pack_calls": 0, "packed_input_values": 0}


@njit(nogil=True, fastmath=False, cache=False)
def fused_xnor_float32_kernel(
    input_planes, weight_words, weight_sums, bias_q3,
    padding, valid_width, divisor,
):
    rows = input_planes.shape[0]
    outputs = weight_words.shape[0]
    words = weight_words.shape[1]
    result = np.empty((rows, outputs), dtype=np.float32)
    for row in range(rows):
        for output in range(outputs):
            dot = np.int64(bias_q3[output])
            for plane in range(6):
                matches = np.int64(0)
                for word in range(words):
                    xnor = ~(input_planes[row, plane, word] ^ weight_words[output, word])
                    matches += V2.popcount_u64(xnor)
                matches -= padding
                correlation = 2 * matches - valid_width
                selected = (correlation + weight_sums[output]) // 2
                dot += V2.COEFFICIENTS[plane] * selected

            negative = dot < 0
            absolute = -dot if negative else dot
            quotient = absolute // divisor
            remainder = absolute - quotient * divisor
            doubled = 2 * remainder
            if doubled > divisor or (doubled == divisor and (quotient & 1) == 1):
                quotient += 1
            rounded = -quotient if negative else quotient
            if rounded < -32:
                rounded = -32
            elif rounded > 31:
                rounded = 31
            result[row, output] = np.float32(rounded) * np.float32(0.125)
    return result


def packed_xnor_linear_v8(module, x: torch.Tensor) -> torch.Tensor:
    if x.device.type != "cpu":
        raise BASE.ProbeError("XNOR_01 V8 is registered for CPU actual execution")
    if x.dtype != torch.float32:
        raise BASE.ProbeError(f"XNOR_01 V8 requires float32 input, got {x.dtype}")
    if x.shape[-1] != module.in_features:
        raise BASE.ProbeError("packed input width mismatch")
    leading = x.shape[:-1]
    rows = int(x.numel() // module.in_features)
    values = x.detach().reshape(rows, module.in_features)
    if not values.is_contiguous():
        values = values.contiguous()
    input_planes = V7.fused_quantize_pack6_f32(values.numpy())
    padding = (-module.in_features) % 64
    weight_words, weight_sums, weight_padding = BASE.packed_weight_metadata(module)
    if padding != weight_padding:
        raise BASE.ProbeError("packed padding mismatch")
    bias_q3 = V2.cached_bias_q3(module)
    output = fused_xnor_float32_kernel(
        input_planes, weight_words, weight_sums, bias_q3,
        padding, module.in_features, int(module.divisor),
    )

    words = input_planes.shape[-1]
    operations = rows * module.out_features * words * 6
    BASE.STATS.calls += 1
    BASE.STATS.input_pack_calls += 1
    BASE.STATS.xnor_words += int(operations)
    BASE.STATS.popcount_words += int(operations)
    BASE.STATS.logical_xnor_bits += int(rows * module.out_features * module.in_features * 6)
    V8_STATS["calls"] += 1
    V8_STATS["fused_pack_calls"] += 1
    V8_STATS["packed_input_values"] += int(rows * module.in_features)
    return torch.from_numpy(output).reshape(*leading, module.out_features)
