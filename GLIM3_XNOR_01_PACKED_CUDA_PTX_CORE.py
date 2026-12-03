#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch-1 CUDA PTX packed-XNOR/popcount core for GLIM3 BitSliceLinear.

The kernel is loaded by the CUDA driver from PTX text, so it needs no nvcc,
Triton, CuPy, or external binary.  One warp owns one output row.  It quantizes
32 input values, uses six warp ballots as the signed-Q3 bit planes, XNORs each
ballot with the cached 1-bit weight word, and accumulates hardware popc.
"""

from __future__ import annotations

import ctypes
import importlib.util
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
V7_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V7.py"
CODE_VERSION = "GLIM3_XNOR_01_PACKED_CUDA_PTX_CORE_V1"
WARPS_PER_BLOCK = 8
THREADS = WARPS_PER_BLOCK * 32
COEFFICIENTS = (1, 2, 4, 8, 16, -32)


def _import(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V7 = _import(V7_PATH, "glim3_v7_for_cuda_ptx")
V2 = V7.V2
BASE = V7.BASE
if BASE.GLIM is None:
    BASE.GLIM = BASE.import_source()


def _ptx() -> str:
    ballot_blocks = []
    for plane in range(6):
        ballot_blocks.append(f"""
        shr.u32 %r_bit, %r_unsigned, {plane};
        and.b32 %r_bit, %r_bit, 1;
        setp.ne.u32 %p_bit, %r_bit, 0;
        vote.sync.ballot.b32 %r_ballot, %p_bit, 0xffffffff;
        @%p_lane0 xor.b32 %r_xnor, %r_ballot, %r_weight;
        @%p_lane0 not.b32 %r_xnor, %r_xnor;
        @%p_lane0 and.b32 %r_xnor, %r_xnor, %r_validmask;
        @%p_lane0 popc.b32 %r_pop, %r_xnor;
        @%p_lane0 add.s32 %r_m{plane}, %r_m{plane}, %r_pop;
        """)
    selected = []
    for plane, coefficient in enumerate(COEFFICIENTS):
        selected.append(f"""
        mul.lo.s32 %r_tmp, %r_m{plane}, 2;
        sub.s32 %r_tmp, %r_tmp, %r_d;
        add.s32 %r_tmp, %r_tmp, %r_wsum;
        shr.s32 %r_tmp, %r_tmp, 1;
        mad.lo.s32 %r_dot, %r_tmp, {coefficient}, %r_dot;
        """)
    q3_ballots = []
    for plane, coefficient in enumerate(COEFFICIENTS):
        q3_ballots.append(f"""
        shr.u32 %qr_bit, %qr_unsigned, {plane};
        and.b32 %qr_bit, %qr_bit, 1;
        setp.ne.u32 %qp_bit, %qr_bit, 0;
        vote.sync.ballot.b32 %qr_b{plane}, %qp_bit, 0xffffffff;
        @%qp_lane0 and.b32 %qr_tmp, %qr_b{plane}, %qr_validmask;
        @%qp_lane0 popc.b32 %qr_pop, %qr_tmp;
        @%qp_lane0 mad.lo.s32 %qr_statesum, %qr_pop, {coefficient}, %qr_statesum;
        """)
    q3_weight_loads = []
    for plane in range(6):
        q3_weight_loads.append(f"""
        mad.lo.u32 %qr_tmp, %qr_outplane, 6, {plane};
        mad.lo.u32 %qr_tmp, %qr_tmp, %qr_words, %qr_word;
        cvt.u64.u32 %qrd14, %qr_tmp;
        shl.b64 %qrd14, %qrd14, 2;
        add.s64 %qrd15, %qrd2, %qrd14;
        ld.global.u32 %qr_w{plane}, [%qrd15];
        """)
    q3_matches = []
    for state_plane, state_coefficient in enumerate(COEFFICIENTS):
        for weight_plane, weight_coefficient in enumerate(COEFFICIENTS):
            q3_matches.append(f"""
        xor.b32 %qr_tmp, %qr_b{state_plane}, %qr_w{weight_plane};
        not.b32 %qr_tmp, %qr_tmp;
        and.b32 %qr_tmp, %qr_tmp, %qr_validmask;
        popc.b32 %qr_pop, %qr_tmp;
        mad.lo.s32 %qr_m, %qr_pop, {state_coefficient * weight_coefficient}, %qr_m;
            """)
    return f"""
.version 7.8
.target sm_86
.address_size 64

.visible .entry xnor_q3_linear(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_ws,
    .param .u64 p_bias,
    .param .u64 p_out,
    .param .u32 p_d,
    .param .u32 p_o,
    .param .u32 p_words,
    .param .u32 p_divisor
)
{{
    .reg .pred %p<16>;
    .reg .b32 %r<64>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<8>;
    .reg .pred %p_validout, %p_lane0, %p_validx, %p_last, %p_bit, %p_nan,
               %p_full, %p_neg, %p_inc, %p_gt, %p_eq, %p_odd;
    .reg .b32 %r_m0, %r_m1, %r_m2, %r_m3, %r_m4, %r_m5,
             %r_bit, %r_unsigned, %r_ballot, %r_xnor, %r_pop,
             %r_weight, %r_validmask, %r_tmp, %r_dot, %r_wsum,
             %r_abs, %r_q, %r_rem, %r_tworem, %r_rounded,
             %r_d, %r_o, %r_words, %r_divisor;

    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_w];
    ld.param.u64 %rd3, [p_ws];
    ld.param.u64 %rd4, [p_bias];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r_d, [p_d];
    ld.param.u32 %r_o, [p_o];
    ld.param.u32 %r_words, [p_words];
    ld.param.u32 %r_divisor, [p_divisor];

    mov.u32 %r0, %tid.x;
    shr.u32 %r1, %r0, 5;
    and.b32 %r2, %r0, 31;
    mov.u32 %r3, %ctaid.x;
    mad.lo.u32 %r4, %r3, {WARPS_PER_BLOCK}, %r1;
    setp.lt.u32 %p_validout, %r4, %r_o;
    @!%p_validout bra DONE;
    setp.eq.u32 %p_lane0, %r2, 0;
    mov.u32 %r5, %ctaid.y;

    cvt.u64.u32 %rd6, %r5;
    cvt.u64.u32 %rd7, %r_d;
    mul.lo.u64 %rd8, %rd6, %rd7;
    shl.b64 %rd8, %rd8, 2;
    add.s64 %rd23, %rd1, %rd8;
    cvt.u64.u32 %rd9, %r4;
    cvt.u64.u32 %rd10, %r_words;
    mul.lo.u64 %rd11, %rd9, %rd10;
    shl.b64 %rd11, %rd11, 2;
    add.s64 %rd24, %rd2, %rd11;

    mov.s32 %r_m0, 0; mov.s32 %r_m1, 0; mov.s32 %r_m2, 0;
    mov.s32 %r_m3, 0; mov.s32 %r_m4, 0; mov.s32 %r_m5, 0;
    mov.u32 %r6, 0;

WORD_LOOP:
    setp.ge.u32 %p0, %r6, %r_words;
    @%p0 bra WORD_DONE;
    mad.lo.u32 %r7, %r6, 32, %r2;
    setp.lt.u32 %p_validx, %r7, %r_d;
    mov.s32 %r8, 0;
    @!%p_validx bra HAVE_Q;
    cvt.u64.u32 %rd12, %r7;
    shl.b64 %rd12, %rd12, 2;
    add.s64 %rd13, %rd23, %rd12;
    ld.global.f32 %f0, [%rd13];
    setp.neu.f32 %p_nan, %f0, %f0;
    @%p_nan bra HAVE_Q;
    mul.f32 %f1, %f0, 8.0;
    max.f32 %f1, %f1, -32.0;
    min.f32 %f1, %f1, 31.0;
    cvt.rni.s32.f32 %r8, %f1;
HAVE_Q:
    and.b32 %r_unsigned, %r8, 63;

    cvt.u64.u32 %rd14, %r6;
    shl.b64 %rd14, %rd14, 2;
    add.s64 %rd15, %rd24, %rd14;
    ld.global.u32 %r_weight, [%rd15];
    mad.lo.u32 %r9, %r6, 32, 0;
    sub.u32 %r10, %r_d, %r9;
    setp.ge.u32 %p_full, %r10, 32;
    mov.b32 %r_validmask, 0xffffffff;
    @!%p_full mov.u32 %r11, 1;
    @!%p_full shl.b32 %r11, %r11, %r10;
    @!%p_full sub.u32 %r_validmask, %r11, 1;

    {''.join(ballot_blocks)}
    add.u32 %r6, %r6, 1;
    bra WORD_LOOP;

WORD_DONE:
    @!%p_lane0 bra DONE;
    cvt.u64.u32 %rd16, %r4;
    shl.b64 %rd17, %rd16, 2;
    add.s64 %rd18, %rd3, %rd17;
    add.s64 %rd19, %rd4, %rd17;
    ld.global.s32 %r_wsum, [%rd18];
    ld.global.s32 %r_dot, [%rd19];
    {''.join(selected)}

    setp.lt.s32 %p_neg, %r_dot, 0;
    abs.s32 %r_abs, %r_dot;
    div.u32 %r_q, %r_abs, %r_divisor;
    mul.lo.u32 %r12, %r_q, %r_divisor;
    sub.u32 %r_rem, %r_abs, %r12;
    shl.b32 %r_tworem, %r_rem, 1;
    setp.gt.u32 %p_gt, %r_tworem, %r_divisor;
    setp.eq.u32 %p_eq, %r_tworem, %r_divisor;
    and.b32 %r13, %r_q, 1;
    setp.ne.u32 %p_odd, %r13, 0;
    and.pred %p_inc, %p_eq, %p_odd;
    or.pred %p_inc, %p_inc, %p_gt;
    selp.u32 %r14, 1, 0, %p_inc;
    add.u32 %r_rounded, %r_q, %r14;
    neg.s32 %r15, %r_rounded;
    selp.s32 %r_rounded, %r15, %r_rounded, %p_neg;
    max.s32 %r_rounded, %r_rounded, -32;
    min.s32 %r_rounded, %r_rounded, 31;
    cvt.rn.f32.s32 %f2, %r_rounded;
    mul.f32 %f2, %f2, 0.125;

    cvt.u64.u32 %rd20, %r5;
    cvt.u64.u32 %rd21, %r_o;
    mul.lo.u64 %rd20, %rd20, %rd21;
    add.u64 %rd20, %rd20, %rd16;
    shl.b64 %rd20, %rd20, 2;
    add.s64 %rd22, %rd5, %rd20;
    st.global.f32 [%rd22], %f2;
DONE:
    ret;
}}

.visible .entry xnor_q3_q3_logits(
    .param .u64 q_x,
    .param .u64 q_w,
    .param .u64 q_ps,
    .param .u64 q_scale,
    .param .u64 q_bias,
    .param .u64 q_out,
    .param .u32 q_d,
    .param .u32 q_o,
    .param .u32 q_words
)
{{
    .reg .pred %qp<16>;
    .reg .pred %qp_validout, %qp_lane0, %qp_validx, %qp_bit, %qp_nan,
               %qp_full, %qp_neg, %qp_gt, %qp_eq, %qp_odd, %qp_inc;
    .reg .b32 %qr<96>;
    .reg .b32 %qr_d, %qr_o, %qr_words, %qr_word, %qr_outplane,
             %qr_unsigned, %qr_bit, %qr_validmask, %qr_tmp, %qr_pop,
             %qr_statesum, %qr_m, %qr_protosum, %qr_dot,
             %qr_b0, %qr_b1, %qr_b2, %qr_b3, %qr_b4, %qr_b5,
             %qr_w0, %qr_w1, %qr_w2, %qr_w3, %qr_w4, %qr_w5;
    .reg .b64 %qrd<40>;
    .reg .b64 %qrd_product, %qrd_abs, %qrd_q, %qrd_rem, %qrd_rounded,
             %qrd_scale, %qrd_bias;
    .reg .f32 %qf<8>;

    ld.param.u64 %qrd1, [q_x];
    ld.param.u64 %qrd2, [q_w];
    ld.param.u64 %qrd3, [q_ps];
    ld.param.u64 %qrd4, [q_scale];
    ld.param.u64 %qrd5, [q_bias];
    ld.param.u64 %qrd6, [q_out];
    ld.param.u32 %qr_d, [q_d];
    ld.param.u32 %qr_o, [q_o];
    ld.param.u32 %qr_words, [q_words];

    mov.u32 %qr0, %tid.x;
    shr.u32 %qr1, %qr0, 5;
    and.b32 %qr2, %qr0, 31;
    mov.u32 %qr3, %ctaid.x;
    mad.lo.u32 %qr_outplane, %qr3, {WARPS_PER_BLOCK}, %qr1;
    setp.lt.u32 %qp_validout, %qr_outplane, %qr_o;
    @!%qp_validout bra Q_DONE;
    setp.eq.u32 %qp_lane0, %qr2, 0;
    mov.u32 %qr4, %ctaid.y;

    cvt.u64.u32 %qrd7, %qr4;
    cvt.u64.u32 %qrd8, %qr_d;
    mul.lo.u64 %qrd9, %qrd7, %qrd8;
    shl.b64 %qrd9, %qrd9, 2;
    add.s64 %qrd10, %qrd1, %qrd9;
    mov.s32 %qr_statesum, 0;
    mov.s32 %qr_m, 0;
    mov.u32 %qr_word, 0;

Q_WORD_LOOP:
    setp.ge.u32 %qp0, %qr_word, %qr_words;
    @%qp0 bra Q_WORD_DONE;
    mad.lo.u32 %qr5, %qr_word, 32, %qr2;
    setp.lt.u32 %qp_validx, %qr5, %qr_d;
    mov.s32 %qr6, 0;
    @!%qp_validx bra Q_HAVE_Q;
    cvt.u64.u32 %qrd11, %qr5;
    shl.b64 %qrd11, %qrd11, 2;
    add.s64 %qrd12, %qrd10, %qrd11;
    ld.global.f32 %qf0, [%qrd12];
    setp.neu.f32 %qp_nan, %qf0, %qf0;
    @%qp_nan bra Q_HAVE_Q;
    mul.f32 %qf1, %qf0, 8.0;
    max.f32 %qf1, %qf1, -32.0;
    min.f32 %qf1, %qf1, 31.0;
    cvt.rni.s32.f32 %qr6, %qf1;
Q_HAVE_Q:
    and.b32 %qr_unsigned, %qr6, 63;
    mad.lo.u32 %qr7, %qr_word, 32, 0;
    sub.u32 %qr8, %qr_d, %qr7;
    setp.ge.u32 %qp_full, %qr8, 32;
    mov.b32 %qr_validmask, 0xffffffff;
    @!%qp_full mov.u32 %qr9, 1;
    @!%qp_full shl.b32 %qr9, %qr9, %qr8;
    @!%qp_full sub.u32 %qr_validmask, %qr9, 1;
    {''.join(q3_ballots)}
    @!%qp_lane0 bra Q_NEXT_WORD;
    {''.join(q3_weight_loads)}
    {''.join(q3_matches)}
Q_NEXT_WORD:
    add.u32 %qr_word, %qr_word, 1;
    bra Q_WORD_LOOP;

Q_WORD_DONE:
    @!%qp_lane0 bra Q_DONE;
    cvt.u64.u32 %qrd16, %qr_outplane;
    shl.b64 %qrd17, %qrd16, 2;
    add.s64 %qrd18, %qrd3, %qrd17;
    ld.global.s32 %qr_protosum, [%qrd18];
    sub.s32 %qr_dot, %qr_m, %qr_d;
    sub.s32 %qr_dot, %qr_dot, %qr_statesum;
    sub.s32 %qr_dot, %qr_dot, %qr_protosum;
    shr.s32 %qr_dot, %qr_dot, 1;

    shl.b64 %qrd19, %qrd16, 3;
    add.s64 %qrd20, %qrd4, %qrd19;
    add.s64 %qrd21, %qrd5, %qrd19;
    ld.global.s64 %qrd_scale, [%qrd20];
    ld.global.s64 %qrd_bias, [%qrd21];
    cvt.s64.s32 %qrd22, %qr_dot;
    mul.lo.s64 %qrd_product, %qrd22, %qrd_scale;
    setp.lt.s64 %qp_neg, %qrd_product, 0;
    abs.s64 %qrd_abs, %qrd_product;
    shr.u64 %qrd_q, %qrd_abs, 3;
    and.b64 %qrd_rem, %qrd_abs, 7;
    setp.gt.u64 %qp_gt, %qrd_rem, 4;
    setp.eq.u64 %qp_eq, %qrd_rem, 4;
    and.b64 %qrd23, %qrd_q, 1;
    setp.ne.u64 %qp_odd, %qrd23, 0;
    and.pred %qp_inc, %qp_eq, %qp_odd;
    or.pred %qp_inc, %qp_inc, %qp_gt;
    selp.u64 %qrd24, 1, 0, %qp_inc;
    add.u64 %qrd_rounded, %qrd_q, %qrd24;
    neg.s64 %qrd25, %qrd_rounded;
    selp.s64 %qrd_rounded, %qrd25, %qrd_rounded, %qp_neg;
    add.s64 %qrd_rounded, %qrd_rounded, %qrd_bias;
    cvt.rn.f32.s64 %qf2, %qrd_rounded;
    mul.f32 %qf2, %qf2, 0.000000000931322574615478515625;

    cvt.u64.u32 %qrd26, %qr4;
    cvt.u64.u32 %qrd27, %qr_o;
    mul.lo.u64 %qrd26, %qrd26, %qrd27;
    add.u64 %qrd26, %qrd26, %qrd16;
    shl.b64 %qrd26, %qrd26, 2;
    add.s64 %qrd28, %qrd6, %qrd26;
    st.global.f32 [%qrd28], %qf2;
Q_DONE:
    ret;
}}

.visible .entry f32f_recurrent(
    .param .u64 f_weighted,
    .param .u64 f_mass,
    .param .u64 f_running_a,
    .param .u64 f_running_b,
    .param .u64 f_next_a,
    .param .u64 f_next_b,
    .param .u64 f_memory,
    .param .u32 f_d,
    .param .u32 f_rows,
    .param .u32 f_position
)
{{
    .reg .pred %fp<8>;
    .reg .pred %fp_done, %fp_h0, %fp_h1, %fp_h2;
    .reg .b32 %fr<32>;
    .reg .b64 %frd<24>;
    .reg .f32 %ff<16>;
    ld.param.u64 %frd1, [f_weighted];
    ld.param.u64 %frd2, [f_mass];
    ld.param.u64 %frd3, [f_running_a];
    ld.param.u64 %frd4, [f_running_b];
    ld.param.u64 %frd5, [f_next_a];
    ld.param.u64 %frd6, [f_next_b];
    ld.param.u64 %frd7, [f_memory];
    ld.param.u32 %fr1, [f_d];
    ld.param.u32 %fr2, [f_rows];
    ld.param.u32 %fr3, [f_position];
    mov.u32 %fr4, %ctaid.x;
    mov.u32 %fr5, %tid.x;
    mad.lo.u32 %fr6, %fr4, 256, %fr5;
    mul.lo.u32 %fr7, %fr1, %fr2;
    setp.ge.u32 %fp_done, %fr6, %fr7;
    @%fp_done bra F_DONE;
    div.u32 %fr8, %fr6, %fr1;
    rem.u32 %fr9, %fr6, %fr1;
    shr.u32 %fr10, %fr9, 7;
    and.b32 %fr11, %fr9, 127;
    mad.lo.u32 %fr12, %fr10, 2, 1;
    mul.lo.u32 %fr13, %fr3, %fr12;
    and.b32 %fr13, %fr13, 127;
    sub.u32 %fr14, %fr11, %fr13;
    and.b32 %fr14, %fr14, 127;
    shl.b32 %fr15, %fr10, 7;
    add.u32 %fr15, %fr15, %fr14;
    mad.lo.u32 %fr16, %fr8, %fr1, %fr15;
    cvt.u64.u32 %frd8, %fr6;
    shl.b64 %frd8, %frd8, 2;
    cvt.u64.u32 %frd9, %fr16;
    shl.b64 %frd9, %frd9, 2;
    add.s64 %frd10, %frd3, %frd8;
    add.s64 %frd11, %frd4, %frd8;
    add.s64 %frd12, %frd1, %frd9;
    add.s64 %frd13, %frd2, %frd9;
    ld.global.f32 %ff0, [%frd10];
    ld.global.f32 %ff1, [%frd11];
    ld.global.f32 %ff2, [%frd12];
    ld.global.f32 %ff3, [%frd13];
    setp.eq.u32 %fp_h0, %fr10, 0;
    setp.eq.u32 %fp_h1, %fr10, 1;
    setp.eq.u32 %fp_h2, %fr10, 2;
    mov.f32 %ff4, 0.99609375;
    @%fp_h2 mov.f32 %ff4, 0.984375;
    @%fp_h1 mov.f32 %ff4, 0.9375;
    @%fp_h0 mov.f32 %ff4, 0.75;
    mul.rn.f32 %ff5, %ff4, %ff0;
    add.rn.f32 %ff6, %ff5, %ff2;
    mul.rn.f32 %ff7, %ff4, %ff1;
    add.rn.f32 %ff8, %ff7, %ff3;
    add.s64 %frd14, %frd5, %frd8;
    add.s64 %frd15, %frd6, %frd8;
    st.global.f32 [%frd14], %ff6;
    st.global.f32 [%frd15], %ff8;
    max.f32 %ff9, %ff8, 1.0;
    div.rn.f32 %ff10, %ff6, %ff9;
    mul.rn.f32 %ff11, %ff10, 8.0;
    cvt.rni.s32.f32 %fr17, %ff11;
    max.s32 %fr17, %fr17, -32;
    min.s32 %fr17, %fr17, 31;
    cvt.rn.f32.s32 %ff12, %fr17;
    mul.rn.f32 %ff12, %ff12, 0.125;
    add.s64 %frd16, %frd7, %frd9;
    st.global.f32 [%frd16], %ff12;
F_DONE:
    ret;
}}
"""


class DriverKernel:
    def __init__(self) -> None:
        if not torch.cuda.is_available():
            raise BASE.ProbeError("CUDA is unavailable")
        torch.empty(1, device="cuda")  # establish PyTorch's primary context
        self.driver = ctypes.WinDLL("nvcuda.dll")
        for name in (
            "cuModuleLoadData", "cuModuleGetFunction", "cuLaunchKernel",
            "cuGetErrorName", "cuGetErrorString",
        ):
            getattr(self.driver, name).restype = ctypes.c_int
        self.module = ctypes.c_void_p()
        code = _ptx().encode("utf-8")
        self._check(self.driver.cuModuleLoadData(
            ctypes.byref(self.module), ctypes.c_char_p(code)
        ), "cuModuleLoadData")
        self.function = ctypes.c_void_p()
        self._check(self.driver.cuModuleGetFunction(
            ctypes.byref(self.function), self.module, ctypes.c_char_p(b"xnor_q3_linear")
        ), "cuModuleGetFunction")
        self.q3_function = ctypes.c_void_p()
        self._check(self.driver.cuModuleGetFunction(
            ctypes.byref(self.q3_function), self.module, ctypes.c_char_p(b"xnor_q3_q3_logits")
        ), "cuModuleGetFunction(q3)")
        self.recurrent_function = ctypes.c_void_p()
        self._check(self.driver.cuModuleGetFunction(
            ctypes.byref(self.recurrent_function), self.module, ctypes.c_char_p(b"f32f_recurrent")
        ), "cuModuleGetFunction(recurrent)")

    def _check(self, error: int, stage: str) -> None:
        if error == 0:
            return
        name = ctypes.c_char_p(); description = ctypes.c_char_p()
        self.driver.cuGetErrorName(error, ctypes.byref(name))
        self.driver.cuGetErrorString(error, ctypes.byref(description))
        raise BASE.ProbeError(
            f"{stage}: {error} {name.value!r} {description.value!r}"
        )

    def launch(
        self, x: torch.Tensor, words: torch.Tensor, sums: torch.Tensor,
        bias: torch.Tensor, output: torch.Tensor, divisor: int,
    ) -> None:
        rows = int(x.numel() // x.shape[-1])
        d = int(x.shape[-1]); o = int(output.numel() // rows); word_count = int(words.shape[1])
        arguments = [
            ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(words.data_ptr()),
            ctypes.c_uint64(sums.data_ptr()), ctypes.c_uint64(bias.data_ptr()),
            ctypes.c_uint64(output.data_ptr()), ctypes.c_uint32(d),
            ctypes.c_uint32(o), ctypes.c_uint32(word_count), ctypes.c_uint32(divisor),
        ]
        params = (ctypes.c_void_p * len(arguments))(*[
            ctypes.cast(ctypes.byref(value), ctypes.c_void_p) for value in arguments
        ])
        stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
        self._check(self.driver.cuLaunchKernel(
            self.function,
            (o + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK, rows, 1,
            THREADS, 1, 1, 0, stream, params, None,
        ), "cuLaunchKernel")

    def launch_q3(
        self, x: torch.Tensor, words: torch.Tensor, prototype_sums: torch.Tensor,
        scale_q30: torch.Tensor, bias_q30: torch.Tensor, output: torch.Tensor,
    ) -> None:
        rows = int(x.numel() // x.shape[-1])
        d = int(x.shape[-1]); o = int(output.numel() // rows); word_count = int(words.shape[2])
        arguments = [
            ctypes.c_uint64(x.data_ptr()), ctypes.c_uint64(words.data_ptr()),
            ctypes.c_uint64(prototype_sums.data_ptr()), ctypes.c_uint64(scale_q30.data_ptr()),
            ctypes.c_uint64(bias_q30.data_ptr()), ctypes.c_uint64(output.data_ptr()),
            ctypes.c_uint32(d), ctypes.c_uint32(o), ctypes.c_uint32(word_count),
        ]
        params = (ctypes.c_void_p * len(arguments))(*[
            ctypes.cast(ctypes.byref(value), ctypes.c_void_p) for value in arguments
        ])
        stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
        self._check(self.driver.cuLaunchKernel(
            self.q3_function,
            (o + WARPS_PER_BLOCK - 1) // WARPS_PER_BLOCK, rows, 1,
            THREADS, 1, 1, 0, stream, params, None,
        ), "cuLaunchKernel(q3)")

    def launch_recurrent(
        self, weighted: torch.Tensor, mass: torch.Tensor,
        running_a: torch.Tensor, running_b: torch.Tensor,
        next_a: torch.Tensor, next_b: torch.Tensor, memory: torch.Tensor,
        position: int,
    ) -> None:
        rows = int(weighted.shape[0]); d = int(weighted.shape[1]); cells = rows * d
        arguments = [
            ctypes.c_uint64(weighted.data_ptr()), ctypes.c_uint64(mass.data_ptr()),
            ctypes.c_uint64(running_a.data_ptr()), ctypes.c_uint64(running_b.data_ptr()),
            ctypes.c_uint64(next_a.data_ptr()), ctypes.c_uint64(next_b.data_ptr()),
            ctypes.c_uint64(memory.data_ptr()), ctypes.c_uint32(d),
            ctypes.c_uint32(rows), ctypes.c_uint32(position),
        ]
        params = (ctypes.c_void_p * len(arguments))(*[
            ctypes.cast(ctypes.byref(value), ctypes.c_void_p) for value in arguments
        ])
        stream = ctypes.c_void_p(torch.cuda.current_stream(weighted.device).cuda_stream)
        self._check(self.driver.cuLaunchKernel(
            self.recurrent_function, (cells + 255) // 256, 1, 1,
            256, 1, 1, 0, stream, params, None,
        ), "cuLaunchKernel(recurrent)")


_KERNEL: DriverKernel | None = None


def kernel() -> DriverKernel:
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = DriverKernel()
    return _KERNEL


def _pack_weight32(module: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weight_version = int(module.weight._version)
    bias_version = -1 if module.bias is None else int(module.bias._version)
    key = (weight_version, bias_version, device.index)
    cached = getattr(module, "_xnor01_cuda_ptx_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2], cached[3]
    positive = (module.weight.detach().cpu().numpy() >= 0).astype(np.uint8)
    padding = (-module.in_features) % 32
    if padding:
        positive = np.pad(positive, ((0, 0), (0, padding)))
    packed = np.packbits(positive, axis=1, bitorder="little")
    words = np.ascontiguousarray(packed).view(np.int32)
    raw_positive = (module.weight.detach().cpu().numpy() >= 0).astype(np.int32)
    sums = 2 * raw_positive.sum(axis=1, dtype=np.int32) - module.in_features
    if module.bias is None:
        bias = np.zeros(module.out_features, dtype=np.int32)
    else:
        bias = BASE.quantized_int6(module.bias).astype(np.int32)
    tensors = (
        torch.from_numpy(words).to(device=device),
        torch.from_numpy(sums.astype(np.int32)).to(device=device),
        torch.from_numpy(bias.astype(np.int32)).to(device=device),
    )
    module._xnor01_cuda_ptx_cache = (key, *tensors)
    return tensors


def packed_xnor_linear_cuda(module: Any, x: torch.Tensor) -> torch.Tensor:
    if x.device.type != "cuda" or x.dtype != torch.float32:
        raise BASE.ProbeError("CUDA PTX core requires contiguous CUDA float32 input")
    if x.shape[-1] != module.in_features:
        raise BASE.ProbeError("CUDA PTX input width mismatch")
    leading = x.shape[:-1]
    values = x.reshape(-1, module.in_features).contiguous()
    words, sums, bias = _pack_weight32(module, x.device)
    output = torch.empty((values.shape[0], module.out_features), device=x.device, dtype=torch.float32)
    kernel().launch(values, words, sums, bias, output, int(module.divisor))
    return output.reshape(*leading, module.out_features)


def pack_q3_prototypes_cuda(
    weight_q3: np.ndarray, scale_q30: np.ndarray, bias_q30: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    weights = np.asarray(weight_q3, dtype=np.int16)
    if weights.ndim != 2 or np.any(weights < -32) or np.any(weights > 31):
        raise BASE.ProbeError("Q3 prototype contract mismatch")
    outputs, width = weights.shape
    padding = (-width) % 32
    unsigned = weights & 0x3F
    planes = ((unsigned[:, None, :] >> np.arange(6, dtype=np.int16)[None, :, None]) & 1).astype(np.uint8)
    if padding:
        planes = np.pad(planes, ((0, 0), (0, 0), (0, padding)))
    packed = np.packbits(planes, axis=2, bitorder="little")
    words = np.ascontiguousarray(packed).view(np.int32)
    sums = weights.sum(axis=1, dtype=np.int32)
    scale = np.asarray(scale_q30, dtype=np.int64)
    bias = np.asarray(bias_q30, dtype=np.int64)
    if scale.shape != (outputs,) or bias.shape != (outputs,):
        raise BASE.ProbeError("Q30 output metadata mismatch")
    return {
        "words": torch.from_numpy(words).to(device=device),
        "prototype_sums": torch.from_numpy(sums).to(device=device),
        "scale_q30": torch.from_numpy(scale).to(device=device),
        "bias_q30": torch.from_numpy(bias).to(device=device),
    }


def packed_q3_logits_cuda(x: torch.Tensor, packed: dict[str, torch.Tensor]) -> torch.Tensor:
    if x.device.type != "cuda" or x.dtype != torch.float32:
        raise BASE.ProbeError("Q3 CUDA logits require CUDA float32 input")
    leading = x.shape[:-1]
    values = x.reshape(-1, x.shape[-1]).contiguous()
    outputs = int(packed["words"].shape[0])
    result = torch.empty((values.shape[0], outputs), device=x.device, dtype=torch.float32)
    kernel().launch_q3(
        values, packed["words"], packed["prototype_sums"],
        packed["scale_q30"], packed["bias_q30"], result,
    )
    return result.reshape(*leading, outputs)


def fused_recurrent_cuda(
    weighted: torch.Tensor, mass: torch.Tensor,
    running_a: torch.Tensor, running_b: torch.Tensor, position: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tensors = (weighted, mass, running_a, running_b)
    if any(value.device.type != "cuda" or value.dtype != torch.float32 for value in tensors):
        raise BASE.ProbeError("recurrent CUDA PTX requires CUDA float32 tensors")
    if any(value.shape != weighted.shape for value in tensors):
        raise BASE.ProbeError("recurrent CUDA PTX shape mismatch")
    weighted = weighted.contiguous(); mass = mass.contiguous()
    running_a = running_a.contiguous(); running_b = running_b.contiguous()
    next_a = torch.empty_like(weighted); next_b = torch.empty_like(weighted)
    memory = torch.empty_like(weighted)
    kernel().launch_recurrent(
        weighted, mass, running_a, running_b, next_a, next_b, memory, int(position)
    )
    return next_a, next_b, memory


def fused_step_cuda(self: Any, current: torch.Tensor, identity=None, cache=None, return_diagnostics=False):
    del identity
    if return_diagnostics or self.training or torch.is_grad_enabled():
        return self._xnor01_cuda_ptx_original_step(
            current, cache=cache, return_diagnostics=return_diagnostics
        )
    if current.device.type != "cuda" or current.ndim != 2:
        raise BASE.ProbeError("CUDA fused step requires rank-two CUDA inference state")
    glim = BASE.GLIM
    write_mass = glim.importance_word(self.write_projection(current))
    values = self.value_projection(current)
    weighted = values * write_mass
    if cache is None:
        running_a = torch.zeros_like(current)
        running_b = torch.zeros_like(current)
        position = 0
    else:
        running_a, running_b, position = cache
    next_a, next_b, memory = fused_recurrent_cuda(
        weighted, write_mass, running_a, running_b, int(position)
    )
    updated, _ = self._apply_context(current, memory)
    return updated, (next_a, next_b, int(position) + 1), None


def patch_recurrent_steps(model: Any) -> int:
    count = 0
    for layer in model.context_layers:
        if not hasattr(layer, "_xnor01_cuda_ptx_original_step"):
            layer._xnor01_cuda_ptx_original_step = layer.step
        layer.step = MethodType(fused_step_cuda, layer)
        count += 1
    return count


def restore_recurrent_steps(model: Any) -> int:
    count = 0
    for layer in model.context_layers:
        original = getattr(layer, "_xnor01_cuda_ptx_original_step", None)
        if original is not None:
            layer.step = original
            del layer._xnor01_cuda_ptx_original_step
            count += 1
    return count


def packed_forward_cuda(module: Any, x: torch.Tensor) -> torch.Tensor:
    packed = packed_xnor_linear_cuda(module, x)
    if module.training and torch.is_grad_enabled():
        reference = BASE.reference_bitslice(module, x)
        return reference + (packed - reference).detach()
    return packed


def patch_module(module: Any) -> None:
    module.forward = MethodType(packed_forward_cuda, module)


def patch_model(model: Any) -> int:
    count = 0
    for module in model.modules():
        if isinstance(module, BASE.GLIM.BitSliceLinear):
            if not hasattr(module, "_xnor01_cuda_ptx_original_forward"):
                module._xnor01_cuda_ptx_original_forward = module.forward
            patch_module(module)
            _pack_weight32(module, next(module.parameters()).device)
            count += 1
    return count


def restore_model(model: Any) -> int:
    count = 0
    for module in model.modules():
        original = getattr(module, "_xnor01_cuda_ptx_original_forward", None)
        if original is not None:
            module.forward = original
            del module._xnor01_cuda_ptx_original_forward
            count += 1
    return count
