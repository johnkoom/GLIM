#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 V9: exact six-plane Q3 pack with 64-bit word accumulators."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from numba import njit
import torch


ROOT = Path(__file__).resolve().parent
V7_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V7.py"
CODE_VERSION = "GLIM3_XNOR_01_PACKED_CORE_V9_WORD_ACCUM_PACK6"


def _import_v7():
    spec = importlib.util.spec_from_file_location("glim3_xnor01_v7_for_v9", V7_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(V7_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V7 = _import_v7()
V2 = V7.V2
BASE = V7.BASE
V9_STATS = {"calls": 0, "word_accum_pack_calls": 0, "packed_input_values": 0}


@njit(nogil=True, fastmath=False, cache=False)
def word_accum_quantize_pack6_f32(values):
    rows = values.shape[0]
    width = values.shape[1]
    words = (width + 63) // 64
    packed = np.empty((rows, 6, words), dtype=np.uint64)
    for row in range(rows):
        for word in range(words):
            plane0 = np.uint64(0)
            plane1 = np.uint64(0)
            plane2 = np.uint64(0)
            plane3 = np.uint64(0)
            plane4 = np.uint64(0)
            plane5 = np.uint64(0)
            start = word * 64
            end = min(start + 64, width)
            for column in range(start, end):
                scaled = values[row, column] * np.float32(8.0)
                if np.isnan(scaled):
                    quantized = np.int64(0)
                elif scaled <= np.float32(-32.0):
                    quantized = np.int64(-32)
                elif scaled >= np.float32(31.0):
                    quantized = np.int64(31)
                else:
                    quantized = np.int64(np.rint(scaled))
                unsigned = quantized & np.int64(0x3F)
                bit = np.uint64(column - start)
                plane0 |= np.uint64(unsigned & 1) << bit
                plane1 |= np.uint64((unsigned >> 1) & 1) << bit
                plane2 |= np.uint64((unsigned >> 2) & 1) << bit
                plane3 |= np.uint64((unsigned >> 3) & 1) << bit
                plane4 |= np.uint64((unsigned >> 4) & 1) << bit
                plane5 |= np.uint64((unsigned >> 5) & 1) << bit
            packed[row, 0, word] = plane0
            packed[row, 1, word] = plane1
            packed[row, 2, word] = plane2
            packed[row, 3, word] = plane3
            packed[row, 4, word] = plane4
            packed[row, 5, word] = plane5
    return packed


def packed_xnor_linear_v9(module, x: torch.Tensor) -> torch.Tensor:
    if x.device.type != "cpu":
        raise BASE.ProbeError("XNOR_01 V9 is registered for CPU actual execution")
    if x.dtype != torch.float32:
        raise BASE.ProbeError(f"XNOR_01 V9 requires float32 input, got {x.dtype}")
    if x.shape[-1] != module.in_features:
        raise BASE.ProbeError("packed input width mismatch")
    leading = x.shape[:-1]
    rows = int(x.numel() // module.in_features)
    values = x.detach().reshape(rows, module.in_features)
    if not values.is_contiguous():
        values = values.contiguous()
    input_planes = word_accum_quantize_pack6_f32(values.numpy())
    padding = (-module.in_features) % 64
    weight_words, weight_sums, weight_padding = BASE.packed_weight_metadata(module)
    if padding != weight_padding:
        raise BASE.ProbeError("packed padding mismatch")
    bias_q3 = V2.cached_bias_q3(module)
    output_q3 = V2.fused_xnor_int6_kernel(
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
    V9_STATS["calls"] += 1
    V9_STATS["word_accum_pack_calls"] += 1
    V9_STATS["packed_input_values"] += int(rows * module.in_features)
    output = torch.from_numpy(output_q3.astype(np.float32) / 8.0)
    return output.reshape(*leading, module.out_features)
