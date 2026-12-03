#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 V7: fused float32 Q3 quantization and six-plane packing."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from numba import njit
import torch


ROOT = Path(__file__).resolve().parent
V2_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py"
CODE_VERSION = "GLIM3_XNOR_01_PACKED_CORE_V7_FUSED_QUANT_PACK6"


def _import_v2():
    spec = importlib.util.spec_from_file_location("glim3_xnor01_v2_for_v7", V2_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(V2_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V2 = _import_v2()
BASE = V2.BASE
V7_STATS = {
    "calls": 0,
    "fused_pack_calls": 0,
    "packed_input_values": 0,
}


@njit(nogil=True, fastmath=False, cache=False)
def fused_quantize_pack6_f32(values):
    """Round/clamp float32 Q3 and pack all six two's-complement planes once."""
    rows = values.shape[0]
    width = values.shape[1]
    words = (width + 63) // 64
    packed = np.zeros((rows, 6, words), dtype=np.uint64)
    for row in range(rows):
        for column in range(width):
            scaled = values[row, column] * np.float32(8.0)
            # Clamp in float before the integer cast. This is equivalent to
            # torch.round(...).clamp(-32, 31) for every finite float32 and also
            # prevents large positive values from overflowing to int64_min.
            if np.isnan(scaled):
                quantized = np.int64(0)
            elif scaled <= np.float32(-32.0):
                quantized = -32
            elif scaled >= np.float32(31.0):
                quantized = 31
            else:
                quantized = np.int64(np.rint(scaled))
            unsigned = quantized & 0x3F
            word = column >> 6
            bit = column & 63
            mask = np.uint64(1) << np.uint64(bit)
            for plane in range(6):
                if unsigned & (1 << plane):
                    packed[row, plane, word] |= mask
    return packed


def packed_xnor_linear_v7(module, x: torch.Tensor) -> torch.Tensor:
    if x.device.type != "cpu":
        raise BASE.ProbeError("XNOR_01 V7 is registered for CPU actual execution")
    if x.dtype != torch.float32:
        raise BASE.ProbeError(f"XNOR_01 V7 requires float32 input, got {x.dtype}")
    if x.shape[-1] != module.in_features:
        raise BASE.ProbeError("packed input width mismatch")
    leading = x.shape[:-1]
    rows = int(x.numel() // module.in_features)
    values = x.detach().reshape(rows, module.in_features)
    if not values.is_contiguous():
        values = values.contiguous()
    input_planes = fused_quantize_pack6_f32(values.numpy())
    padding = (-module.in_features) % 64
    weight_words, weight_sums, weight_padding = BASE.packed_weight_metadata(module)
    if padding != weight_padding:
        raise BASE.ProbeError("packed padding mismatch")
    bias_q3 = V2.cached_bias_q3(module)
    output_q3 = V2.fused_xnor_int6_kernel(
        input_planes,
        weight_words,
        weight_sums,
        bias_q3,
        padding,
        module.in_features,
        int(module.divisor),
    )

    words = input_planes.shape[-1]
    operations = rows * module.out_features * words * 6
    BASE.STATS.calls += 1
    BASE.STATS.input_pack_calls += 1
    BASE.STATS.xnor_words += int(operations)
    BASE.STATS.popcount_words += int(operations)
    BASE.STATS.logical_xnor_bits += int(
        rows * module.out_features * module.in_features * 6
    )
    V7_STATS["calls"] += 1
    V7_STATS["fused_pack_calls"] += 1
    V7_STATS["packed_input_values"] += int(rows * module.in_features)
    output = torch.from_numpy(output_q3.astype(np.float32) / 8.0)
    return output.reshape(*leading, module.out_features)
