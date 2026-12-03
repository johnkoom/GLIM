#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 V4: batch-1 four-output SoA vector-ctpop body."""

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
CODE_VERSION = "GLIM3_XNOR_01_PACKED_CORE_V4_SOA4_VECTOR_CTPOP"
COEFFICIENTS = np.asarray((1, 2, 4, 8, 16, -32), dtype=np.int64)


def _import_v2():
    spec = importlib.util.spec_from_file_location("glim3_xnor01_v2_for_v4", V2_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(V2_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V2 = _import_v2()
BASE = V2.BASE
V4_STATS = {
    "calls": 0,
    "output_blocks4": 0,
    "physical_popcount_lanes": 0,
}


@intrinsic
def xnor_ctpop4_u64(typing_context, state, word0, word1, word2, word3):
    """Four exact XNOR/popcounts expressed as llvm.ctpop.v4i64."""
    arguments = (state, word0, word1, word2, word3)
    if any(argument != types.uint64 for argument in arguments):
        return None
    return_type = types.UniTuple(types.uint64, 4)
    signature = return_type(state, word0, word1, word2, word3)

    def codegen(context, builder, signature, values):
        i32 = ir.IntType(32)
        i64 = ir.IntType(64)
        vector_type = ir.VectorType(i64, 4)
        zero_vector = ir.Constant(vector_type, [0, 0, 0, 0])
        words = zero_vector
        states = zero_vector
        for lane in range(4):
            lane_index = ir.Constant(i32, lane)
            words = builder.insert_element(words, values[lane + 1], lane_index)
            states = builder.insert_element(states, values[0], lane_index)
        mismatch = builder.xor(states, words)
        all_ones = ir.Constant(vector_type, [-1, -1, -1, -1])
        xnor = builder.xor(mismatch, all_ones)
        intrinsic_name = "llvm.ctpop.v4i64"
        ctpop = builder.module.globals.get(intrinsic_name)
        if ctpop is None:
            ctpop = ir.Function(
                builder.module,
                ir.FunctionType(vector_type, [vector_type]),
                name=intrinsic_name,
            )
        counts = builder.call(ctpop, [xnor])
        lanes = [
            builder.extract_element(counts, ir.Constant(i32, lane))
            for lane in range(4)
        ]
        return context.make_tuple(builder, signature.return_type, lanes)

    return signature, codegen


@njit(nogil=True, fastmath=False, cache=False)
def fused_xnor_int6_kernel_soa4(
    input_planes,
    weight_words_soa,
    weight_sums_padded,
    bias_q3_padded,
    output_count,
    padding,
    valid_width,
    divisor,
):
    rows = input_planes.shape[0]
    words = weight_words_soa.shape[0]
    padded_outputs = weight_words_soa.shape[1]
    result = np.empty((rows, output_count), dtype=np.int8)

    for row in range(rows):
        for block in range(0, padded_outputs, 4):
            dot0 = np.int64(bias_q3_padded[block])
            dot1 = np.int64(bias_q3_padded[block + 1])
            dot2 = np.int64(bias_q3_padded[block + 2])
            dot3 = np.int64(bias_q3_padded[block + 3])
            for plane in range(6):
                matches0 = np.int64(0)
                matches1 = np.int64(0)
                matches2 = np.int64(0)
                matches3 = np.int64(0)
                for word in range(words):
                    counts = xnor_ctpop4_u64(
                        input_planes[row, plane, word],
                        weight_words_soa[word, block],
                        weight_words_soa[word, block + 1],
                        weight_words_soa[word, block + 2],
                        weight_words_soa[word, block + 3],
                    )
                    matches0 += np.int64(counts[0])
                    matches1 += np.int64(counts[1])
                    matches2 += np.int64(counts[2])
                    matches3 += np.int64(counts[3])
                coefficient = COEFFICIENTS[plane]
                matches0 -= padding
                matches1 -= padding
                matches2 -= padding
                matches3 -= padding
                selected0 = (2 * matches0 - valid_width + weight_sums_padded[block]) // 2
                selected1 = (2 * matches1 - valid_width + weight_sums_padded[block + 1]) // 2
                selected2 = (2 * matches2 - valid_width + weight_sums_padded[block + 2]) // 2
                selected3 = (2 * matches3 - valid_width + weight_sums_padded[block + 3]) // 2
                dot0 += coefficient * selected0
                dot1 += coefficient * selected1
                dot2 += coefficient * selected2
                dot3 += coefficient * selected3

            for lane in range(4):
                output = block + lane
                if output >= output_count:
                    continue
                if lane == 0:
                    dot = dot0
                elif lane == 1:
                    dot = dot1
                elif lane == 2:
                    dot = dot2
                else:
                    dot = dot3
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


def cached_soa4_metadata(module):
    weight_version = int(module.weight._version)
    bias_version = int(module.bias._version) if module.bias is not None else -1
    cached = getattr(module, "_xnor01_v4_soa4_cache", None)
    if cached is not None and cached[0] == weight_version and cached[1] == bias_version:
        return cached[2], cached[3], cached[4], cached[5]
    weight_words, weight_sums, padding = BASE.packed_weight_metadata(module)
    output_count, words = weight_words.shape
    padded_outputs = (output_count + 3) & ~3
    weight_words_soa = np.zeros((words, padded_outputs), dtype=np.uint64)
    weight_words_soa[:, :output_count] = weight_words.T
    weight_sums_padded = np.zeros(padded_outputs, dtype=np.int64)
    weight_sums_padded[:output_count] = weight_sums
    bias_q3_padded = np.zeros(padded_outputs, dtype=np.int64)
    bias_q3_padded[:output_count] = V2.cached_bias_q3(module)
    module._xnor01_v4_soa4_cache = (
        weight_version,
        bias_version,
        weight_words_soa,
        weight_sums_padded,
        bias_q3_padded,
        padding,
    )
    return weight_words_soa, weight_sums_padded, bias_q3_padded, padding


def packed_xnor_linear_v4(module, x: torch.Tensor) -> torch.Tensor:
    if x.device.type != "cpu":
        raise BASE.ProbeError("XNOR_01 V4 is registered for CPU actual execution")
    if x.shape[-1] != module.in_features:
        raise BASE.ProbeError("packed input width mismatch")
    leading = x.shape[:-1]
    q3 = BASE.quantized_int6(x).reshape(-1, module.in_features)
    input_planes, padding = V2.pack_int6_planes(q3)
    (
        weight_words_soa,
        weight_sums_padded,
        bias_q3_padded,
        weight_padding,
    ) = cached_soa4_metadata(module)
    if padding != weight_padding:
        raise BASE.ProbeError("packed padding mismatch")
    output_q3 = fused_xnor_int6_kernel_soa4(
        input_planes,
        weight_words_soa,
        weight_sums_padded,
        bias_q3_padded,
        module.out_features,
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
    V4_STATS["calls"] += 1
    V4_STATS["output_blocks4"] += int(rows * weight_words_soa.shape[1] // 4)
    V4_STATS["physical_popcount_lanes"] += int(
        rows * weight_words_soa.shape[1] * words * 6
    )
    output = torch.from_numpy(output_q3.astype(np.float32) / 8.0)
    return output.reshape(*leading, module.out_features)


def vector_assembly_receipt() -> dict[str, object]:
    input_planes = np.zeros((1, 6, 1), dtype=np.uint64)
    weight_words = np.zeros((1, 4), dtype=np.uint64)
    weight_sums = np.zeros(4, dtype=np.int64)
    bias = np.zeros(4, dtype=np.int64)
    fused_xnor_int6_kernel_soa4(
        input_planes, weight_words, weight_sums, bias, 4, 0, 64, 64
    )
    signatures = list(fused_xnor_int6_kernel_soa4.signatures)
    llvm_text = "\n".join(
        fused_xnor_int6_kernel_soa4.inspect_llvm(signature)
        for signature in signatures
    )
    assembly = "\n".join(
        fused_xnor_int6_kernel_soa4.inspect_asm(signature)
        for signature in signatures
    ).lower()
    return {
        "compiled_signatures": len(signatures),
        "llvm_vector_ctpop": "llvm.ctpop.v4i64" in llvm_text,
        "asm_vpshufb": assembly.count("vpshufb"),
        "asm_vpsadbw": assembly.count("vpsadbw"),
        "asm_vpopcnt": assembly.count("vpopcnt"),
        "asm_scalar_popcnt": assembly.count("popcntq"),
        "avx2_vector_popcount_lowered": (
            "vpshufb" in assembly or "vpsadbw" in assembly or "vpopcnt" in assembly
        ),
    }
