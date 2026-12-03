#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 V3: V2 packed body with LLVM ctpop.i64.

Only the 64-bit population-count primitive changes.  Packing, six-plane XNOR,
signed reconstruction, RNE division, clipping, tensor shape, and statistics are
kept identical to V2.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from llvmlite import ir
import numpy as np
from numba import njit, types
from numba.extending import intrinsic
import torch


ROOT = Path(__file__).resolve().parent
V2_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py"
CODE_VERSION = "GLIM3_XNOR_01_PACKED_CORE_V3_LLVM_CTPOP"
COEFFICIENTS = np.asarray((1, 2, 4, 8, 16, -32), dtype=np.int64)


def _import_v2():
    spec = importlib.util.spec_from_file_location("glim3_xnor01_v2_for_v3", V2_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(V2_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V2 = _import_v2()
BASE = V2.BASE


@intrinsic
def ctpop_u64(typing_context, value):
    """Expose LLVM's exact unsigned 64-bit population count to Numba."""
    if value != types.uint64:
        return None
    signature = types.uint64(types.uint64)

    def codegen(context, builder, signature, arguments):
        intrinsic_function = builder.module.declare_intrinsic(
            "llvm.ctpop", [ir.IntType(64)]
        )
        return builder.call(intrinsic_function, arguments)

    return signature, codegen


@njit(nogil=True, fastmath=False, cache=False)
def fused_xnor_int6_kernel_ctpop(
    input_planes,
    weight_words,
    weight_sums,
    bias_q3,
    padding,
    valid_width,
    divisor,
):
    """V2 kernel with only SWAR popcount replaced by llvm.ctpop.i64."""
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
                    matches += np.int64(ctpop_u64(xnor))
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


def packed_xnor_linear_v3(module, x: torch.Tensor) -> torch.Tensor:
    """Drop-in replacement for V2.packed_xnor_linear_v2."""
    if x.device.type != "cpu":
        raise BASE.ProbeError("XNOR_01 V3 is registered for CPU actual execution")
    if x.shape[-1] != module.in_features:
        raise BASE.ProbeError("packed input width mismatch")
    leading = x.shape[:-1]
    q3 = BASE.quantized_int6(x).reshape(-1, module.in_features)
    input_planes, padding = V2.pack_int6_planes(q3)
    weight_words, weight_sums, weight_padding = BASE.packed_weight_metadata(module)
    if padding != weight_padding:
        raise BASE.ProbeError("packed padding mismatch")
    bias_q3 = V2.cached_bias_q3(module)
    output_q3 = fused_xnor_int6_kernel_ctpop(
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


def llvm_ctpop_receipt() -> dict[str, object]:
    """Compile one real-typed call and verify that LLVM ctpop remains in IR."""
    input_planes = np.zeros((1, 6, 1), dtype=np.uint64)
    weight_words = np.zeros((1, 1), dtype=np.uint64)
    weight_sums = np.zeros(1, dtype=np.int64)
    bias_q3 = np.zeros(1, dtype=np.int64)
    fused_xnor_int6_kernel_ctpop(
        input_planes, weight_words, weight_sums, bias_q3, 0, 64, 64
    )
    signatures = list(fused_xnor_int6_kernel_ctpop.signatures)
    llvm_text = "\n".join(
        fused_xnor_int6_kernel_ctpop.inspect_llvm(signature)
        for signature in signatures
    )
    return {
        "compiled_signatures": len(signatures),
        "llvm_ctpop_i64": "llvm.ctpop.i64" in llvm_text,
    }

