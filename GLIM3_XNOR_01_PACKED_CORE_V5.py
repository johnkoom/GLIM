#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 V5: batch-1 four-output AVX2, six-plane fused body."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from llvmlite import ir
import numpy as np
from numba import njit, types
from numba.extending import intrinsic
import torch


ROOT = Path(__file__).resolve().parent
V4_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V4.py"
CODE_VERSION = "GLIM3_XNOR_01_PACKED_CORE_V5_SOA4_FUSED6_VECTOR_CTPOP"


def _import_v4():
    spec = importlib.util.spec_from_file_location("glim3_xnor01_v4_for_v5", V4_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(V4_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V4 = _import_v4()
V2 = V4.V2
BASE = V4.BASE
V5_STATS = {
    "calls": 0,
    "output_blocks4": 0,
    "fused_words": 0,
    "physical_popcount_lanes": 0,
}


@intrinsic
def xnor_weighted6_ctpop4_u64(
    typing_context,
    state0,
    state1,
    state2,
    state3,
    state4,
    state5,
    word0,
    word1,
    word2,
    word3,
):
    """Return four signed sums of c[p]*popcount(XNOR(state[p], word))."""
    arguments = (
        state0, state1, state2, state3, state4, state5,
        word0, word1, word2, word3,
    )
    if any(argument != types.uint64 for argument in arguments):
        return None
    return_type = types.UniTuple(types.int64, 4)
    signature = return_type(*arguments)

    def codegen(context, builder, signature, values):
        i32 = ir.IntType(32)
        i64 = ir.IntType(64)
        vector_type = ir.VectorType(i64, 4)
        zero_vector = ir.Constant(vector_type, [0, 0, 0, 0])
        words = zero_vector
        for lane in range(4):
            words = builder.insert_element(
                words, values[6 + lane], ir.Constant(i32, lane)
            )
        all_ones = ir.Constant(vector_type, [-1, -1, -1, -1])
        intrinsic_name = "llvm.ctpop.v4i64"
        ctpop = builder.module.globals.get(intrinsic_name)
        if ctpop is None:
            ctpop = ir.Function(
                builder.module,
                ir.FunctionType(vector_type, [vector_type]),
                name=intrinsic_name,
            )

        accumulator = zero_vector
        coefficients = (1, 2, 4, 8, 16, -32)
        for plane, coefficient in enumerate(coefficients):
            states = zero_vector
            for lane in range(4):
                states = builder.insert_element(
                    states, values[plane], ir.Constant(i32, lane)
                )
            mismatch = builder.xor(states, words)
            counts = builder.call(ctpop, [builder.xor(mismatch, all_ones)])
            if coefficient == 1:
                weighted = counts
            else:
                coefficient_vector = ir.Constant(
                    vector_type, [coefficient] * 4
                )
                weighted = builder.mul(counts, coefficient_vector)
            accumulator = builder.add(accumulator, weighted)

        lanes = [
            builder.extract_element(accumulator, ir.Constant(i32, lane))
            for lane in range(4)
        ]
        return context.make_tuple(builder, signature.return_type, lanes)

    return signature, codegen


@njit(nogil=True, fastmath=False, cache=False)
def fused6_xnor_int6_kernel_soa4(
    input_planes,
    weight_words_soa,
    base_q3_padded,
    output_count,
    divisor,
):
    rows = input_planes.shape[0]
    words = weight_words_soa.shape[0]
    padded_outputs = weight_words_soa.shape[1]
    result = np.empty((rows, output_count), dtype=np.int8)

    for row in range(rows):
        for block in range(0, padded_outputs, 4):
            dot0 = np.int64(base_q3_padded[block])
            dot1 = np.int64(base_q3_padded[block + 1])
            dot2 = np.int64(base_q3_padded[block + 2])
            dot3 = np.int64(base_q3_padded[block + 3])
            for word in range(words):
                weighted = xnor_weighted6_ctpop4_u64(
                    input_planes[row, 0, word],
                    input_planes[row, 1, word],
                    input_planes[row, 2, word],
                    input_planes[row, 3, word],
                    input_planes[row, 4, word],
                    input_planes[row, 5, word],
                    weight_words_soa[word, block],
                    weight_words_soa[word, block + 1],
                    weight_words_soa[word, block + 2],
                    weight_words_soa[word, block + 3],
                )
                dot0 += weighted[0]
                dot1 += weighted[1]
                dot2 += weighted[2]
                dot3 += weighted[3]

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


def cached_fused6_metadata(module):
    weight_version = int(module.weight._version)
    bias_version = int(module.bias._version) if module.bias is not None else -1
    cached = getattr(module, "_xnor01_v5_fused6_cache", None)
    if cached is not None and cached[0] == weight_version and cached[1] == bias_version:
        return cached[2], cached[3], cached[4]
    weight_words_soa, weight_sums_padded, bias_q3_padded, padding = (
        V4.cached_soa4_metadata(module)
    )
    zeros_padded = (
        int(module.in_features) - weight_sums_padded
    ) // np.int64(2)
    base_q3_padded = np.ascontiguousarray(
        bias_q3_padded + np.int64(padding) + zeros_padded,
        dtype=np.int64,
    )
    module._xnor01_v5_fused6_cache = (
        weight_version,
        bias_version,
        weight_words_soa,
        base_q3_padded,
        padding,
    )
    return weight_words_soa, base_q3_padded, padding


def packed_xnor_linear_v5(module, x: torch.Tensor) -> torch.Tensor:
    if x.device.type != "cpu":
        raise BASE.ProbeError("XNOR_01 V5 is registered for CPU actual execution")
    if x.shape[-1] != module.in_features:
        raise BASE.ProbeError("packed input width mismatch")
    leading = x.shape[:-1]
    q3 = BASE.quantized_int6(x).reshape(-1, module.in_features)
    input_planes, padding = V2.pack_int6_planes(q3)
    weight_words_soa, base_q3_padded, weight_padding = cached_fused6_metadata(module)
    if padding != weight_padding:
        raise BASE.ProbeError("packed padding mismatch")
    output_q3 = fused6_xnor_int6_kernel_soa4(
        input_planes,
        weight_words_soa,
        base_q3_padded,
        module.out_features,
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
    V5_STATS["calls"] += 1
    V5_STATS["output_blocks4"] += int(rows * weight_words_soa.shape[1] // 4)
    V5_STATS["fused_words"] += int(
        rows * weight_words_soa.shape[1] * words // 4
    )
    V5_STATS["physical_popcount_lanes"] += int(
        rows * weight_words_soa.shape[1] * words * 6
    )
    output = torch.from_numpy(output_q3.astype(np.float32) / 8.0)
    return output.reshape(*leading, module.out_features)


def vector_assembly_receipt() -> dict[str, object]:
    input_planes = np.zeros((1, 6, 1), dtype=np.uint64)
    weight_words = np.zeros((1, 4), dtype=np.uint64)
    base = np.zeros(4, dtype=np.int64)
    fused6_xnor_int6_kernel_soa4(input_planes, weight_words, base, 4, 64)
    signatures = list(fused6_xnor_int6_kernel_soa4.signatures)
    llvm_text = "\n".join(
        fused6_xnor_int6_kernel_soa4.inspect_llvm(signature)
        for signature in signatures
    )
    assembly = "\n".join(
        fused6_xnor_int6_kernel_soa4.inspect_asm(signature)
        for signature in signatures
    ).lower()
    return {
        "compiled_signatures": len(signatures),
        "llvm_vector_ctpop": "llvm.ctpop.v4i64" in llvm_text,
        "llvm_vector_ctpop_calls": llvm_text.count("call <4 x i64> @llvm.ctpop.v4i64"),
        "asm_vpshufb": assembly.count("vpshufb"),
        "asm_vpsadbw": assembly.count("vpsadbw"),
        "asm_vpopcnt": assembly.count("vpopcnt"),
        "asm_scalar_popcnt": assembly.count("popcntq"),
        "avx2_vector_popcount_lowered": (
            "vpshufb" in assembly or "vpsadbw" in assembly or "vpopcnt" in assembly
        ),
    }
