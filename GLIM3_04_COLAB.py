#!/usr/bin/env python3
# ============================================================================
# GLIM3 04 - DYADIC BINARY SEMANTIC RECURRENCE + FRAME COMPILER
# ============================================================================
# 목표:
#   RWKV 구조를 복사하지 않고, GLIM5_08에서 처음 문장을 만든 두 원리를 복원한다.
#   각 의미 블록 안에서 6비트 의미워드가 dyadic shift 재귀로 다음 시점에 흐르고,
#   마지막 의미비트는 문자별 vocab head 없이 58비트 GLIM frame compiler로 출력된다.
#
# 01·02·03에서 폐기하는 공통 구조:
#   단일 이진 전처리 상태 + 같은 상태를 읽기만 하는 6층 무상태 MLP + vocab head.
#
# 이번 단일 변경:
#   무상태 semantic reader를 네 개의 GLIM dyadic recurrent semantic cell로 교체한다.
#   각 cell은 s={2,4,6,8} bank, 입력의존 write/read, 6비트 signed word를 갖는다.
#   출력은 58개 bit evidence와 고정 GLIM codebook만 사용한다.
#
# 하지 않는 것:
#   문자별 output weight/bias, 디코딩 repetition penalty, self-fed token 벌점,
#   no-BP 주장, packed-XNOR 실행 주장을 넣지 않는다.
#
# 고정:
#   GLIM2-1K와 같은 corpus/vocab/50M data/val/seq256/effective batch512/seed.
# 대조:
#   GLIM3_01 BPC=4.7502/repeat4=0.6838, GLIM3_02 step500 repeat4=0.5470,
#   GLIM3_03 step250 repeat4=0.8462/cycle=0.8550.
# 판정 우선순위:
#   1) 250/500 greedy 구문 basin 탈출, 2) BPC 비붕괴, 3) 재귀상태 실제 사용.
#   500 update에서 반복 gate를 못 넘으면 이 몸통 공식을 폐기한다.

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SEED = 42
SEQ_LEN = 256
EFFECTIVE_BATCH = 512
TRAIN_STEPS = 500
GEN_STEPS = (250, 500)
LOG_EVERY = 10
MINI_VAL_EVERY = 250
MINI_VAL_WINDOWS = 2_048
FINAL_VAL_WINDOWS = 2_048
TRAIN_STRIDE = 4
VOCAB_CHARS = 200_000_000
DATA_CHARS = 50_000_000
VAL_FRAC = 0.10

HIDDEN = 672
N_LAYERS = 4
FF_HIDDEN = HIDDEN
STATE_BANKS = 4
BANK_SHIFTS = (2, 4, 6, 8)
WORD_BITS = 6
WORD_MIN = -(1 << (WORD_BITS - 1)) + 1
WORD_MAX = (1 << (WORD_BITS - 1)) - 1
ACCUMULATOR_BITS = 16
ACCUMULATOR_MIN = -(1 << (ACCUMULATOR_BITS - 1)) + 1
ACCUMULATOR_MAX = (1 << (ACCUMULATOR_BITS - 1)) - 1
CANDIDATE_DIVISOR = 16.0
LOGICAL_STATE_BITS = N_LAYERS * STATE_BANKS * HIDDEN * ACCUMULATOR_BITS
RECURRENT_MICRO_BATCH_CAP = 64

LR = 8e-4
WARMUP_STEPS = 250
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.1
MAX_GRAD_NORM = 1.0
LOGITS_CAP_GIB = 2.0
FRAME_LOSS_WEIGHT = 0.25

GLIM2_1K_BPC = 3.9198
FAILED_01_BPC = 4.7502
FAILED_01_REPEAT4 = 0.6838
FAILED_02_REPEAT4_500 = 0.5470
FAILED_03_REPEAT4_250 = 0.8462
BPC_GATE = 5.00
MEMORY_BPC_GAIN_GATE = 0.05
REPEAT4_GATE = 0.40
PAIRWISE_NGRAM_JACCARD_GATE = 0.20
SUFFIX_CYCLE_GATE = 0.45
PARAM_RATIO_MIN = 0.95
PARAM_RATIO_MAX = 1.05
GLIM2_RECURRENT_FLOAT_BYTES = 6 * 3 * 512 * 4
EARLY_REPEAT4_LINE = 0.45
EARLY_PAIRWISE_JACCARD_LINE = 0.25
EARLY_SUFFIX_CYCLE_LINE = 0.55
EARLY_UNIQUE_LINE = 0.14
CATASTROPHIC_REPEAT4_LINE = 0.75
CATASTROPHIC_CYCLE_LINE = 0.75
FP32_RELATIVE_TOLERANCE = 5e-4
AMP_RELATIVE_TOLERANCE = 5e-2
MIN_STABLE_WINNER_FRACTION = 0.50

PROMPTS = (
    "봄비가 내리는 저녁",
    "오늘 아침에 일어나니",
    "한글은 세종대왕이 만든",
    "인공지능이란 컴퓨터가",
)
GEN_TOKENS = 120
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40

DEFAULT_CORPUS = Path("/content/drive/MyDrive/korean_corpus.txt")
DEFAULT_SAVE_DIR = Path("/content/drive/MyDrive")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    # Binary dot products should not inherit TF32's shape-dependent mantissa truncation.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
USE_AMP = DEVICE.type == "cuda"
AMP_DTYPE = (
    torch.bfloat16
    if USE_AMP and torch.cuda.is_bf16_supported()
    else torch.float16
)
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16


def autocast_ctx():
    if USE_AMP:
        return torch.amp.autocast(device_type="cuda", dtype=AMP_DTYPE)
    return nullcontext()


# ---------------------------------------------------------------------------
# Deterministic reversible GLIM 58-bit frame
# ---------------------------------------------------------------------------

CHOSUNG_LIST = [
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]
JUNGSUNG_LIST = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
]
JONGSUNG_LIST = [
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ",
    "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ",
    "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]
CONSONANT_BITS = {
    "ㄱ": "1011", "ㄲ": "10111011", "ㄴ": "1110", "ㄷ": "101110",
    "ㄸ": "101110101110", "ㄹ": "1011101110", "ㅁ": "11101110",
    "ㅂ": "11111010", "ㅃ": "1111101011111010", "ㅅ": "1111",
    "ㅆ": "11111111", "ㅇ": "0", "ㅈ": "101111", "ㅉ": "101111101111",
    "ㅊ": "11101111", "ㅋ": "101011", "ㅌ": "10111010",
    "ㅍ": "10111110", "ㅎ": "11100",
}
VOWEL_BITS = {
    "ㅏ": "1111", "ㅐ": "111111", "ㅑ": "11111111", "ㅒ": "1111111111",
    "ㅓ": "1110", "ㅔ": "111011", "ㅕ": "11101110", "ㅖ": "1110111011",
    "ㅗ": "1000", "ㅘ": "10001111", "ㅙ": "1000111111", "ㅚ": "100011",
    "ㅛ": "10001000", "ㅜ": "1001", "ㅝ": "10011110", "ㅞ": "1001111011",
    "ㅟ": "100111", "ㅠ": "10011001", "ㅡ": "10", "ㅢ": "1011", "ㅣ": "11",
}
COMPOUND_JONG_BITS = {
    "ㄳ": CONSONANT_BITS["ㄱ"] + CONSONANT_BITS["ㅅ"],
    "ㄵ": CONSONANT_BITS["ㄴ"] + CONSONANT_BITS["ㅈ"],
    "ㄶ": CONSONANT_BITS["ㄴ"] + CONSONANT_BITS["ㅎ"],
    "ㄺ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㄱ"],
    "ㄻ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅁ"],
    "ㄼ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅂ"],
    "ㄽ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅅ"],
    "ㄾ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅌ"],
    "ㄿ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅍ"],
    "ㅀ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅎ"],
    "ㅄ": CONSONANT_BITS["ㅂ"] + CONSONANT_BITS["ㅅ"],
}


def _int2b(value: int, width: int) -> str:
    return format(value, f"0{width}b")


def _pad(bits: str, width: int) -> str:
    return bits.ljust(width, "0")


def encode_char_58bit(char: str) -> np.ndarray:
    if len(char) != 1:
        return np.zeros(58, dtype=np.int8)
    code = ord(char) - 0xAC00
    if 0 <= code <= 11171:
        cho_i = code // (21 * 28)
        jung_i = (code % (21 * 28)) // 28
        jong_i = code % 28
        cho = CONSONANT_BITS[CHOSUNG_LIST[cho_i]]
        jung = VOWEL_BITS[JUNGSUNG_LIST[jung_i]]
        jong_char = JONGSUNG_LIST[jong_i]
        jong = (
            CONSONANT_BITS.get(jong_char, COMPOUND_JONG_BITS.get(jong_char, ""))
            if jong_char
            else ""
        )
        bits = (
            _int2b(len(cho), 5) + _pad(cho, 16)
            + _int2b(len(jung), 4) + _pad(jung, 10)
            + _int2b(len(jong), 5) + _pad(jong, 18)
        )
    else:
        bits = "0" * 5 + _int2b(ord(char), 21) + "0" * 32
    frame = np.fromiter((1 if bit == "1" else -1 for bit in bits), dtype=np.int8)
    if frame.shape != (58,):
        raise AssertionError(f"invalid GLIM frame for {char!r}: {frame.shape}")
    return frame


def build_frame_table(char2idx: dict[str, int]) -> torch.Tensor:
    table = np.zeros((len(char2idx), 58), dtype=np.int8)
    for char, index in char2idx.items():
        if char != "<UNK>":
            table[index] = encode_char_58bit(char)
    tensor = torch.from_numpy(table)
    valid = tensor[1:]
    unique = torch.unique(valid, dim=0).size(0) / max(valid.size(0), 1)
    print(f"[GLIM-FRAME] shape={tuple(tensor.shape)} raw_unique={unique:.3%}")
    if unique < 0.999:
        raise AssertionError("GLIM frame table contains unexpected collisions")
    return tensor


# ---------------------------------------------------------------------------
# GLIM-native dyadic semantic recurrence
# ---------------------------------------------------------------------------

class ExactForwardSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hard: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
        del ctx, soft
        return hard

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        del ctx
        return None, gradient


def hard_sign(value: torch.Tensor) -> torch.Tensor:
    hard = torch.where(value >= 0, torch.ones_like(value), -torch.ones_like(value))
    soft = torch.tanh(value)
    return ExactForwardSTE.apply(hard, soft)


def hard_gate(score: torch.Tensor) -> torch.Tensor:
    scaled = score / math.sqrt(float(score.size(-1) // STATE_BANKS))
    soft = torch.sigmoid(scaled)
    hard = soft.ge(0.5).to(soft.dtype)
    return ExactForwardSTE.apply(hard, soft)


def six_bit_word(score: torch.Tensor) -> torch.Tensor:
    soft = WORD_MAX * torch.tanh(score / (4.0 * CANDIDATE_DIVISOR))
    hard = torch.round(soft).clamp(WORD_MIN, WORD_MAX)
    return ExactForwardSTE.apply(hard, soft)


class BinLinear(nn.Linear):
    """Signed-weight simulator for XNOR/popcount or conditional add execution."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        hard = torch.where(weight >= 0, torch.ones_like(weight), -torch.ones_like(weight))
        binary = (hard - weight).detach() + weight
        return F.linear(x, binary, self.bias)


class GLIMDyadicSemanticCell(nn.Module):
    """Four int16 dyadic registers fed by signed six-bit semantic words."""

    ROTATIONS = (0, 7, 19, 43)

    def __init__(self):
        super().__init__()
        self.local_in = nn.Linear(HIDDEN, FF_HIDDEN, bias=False)
        self.local_out = nn.Linear(FF_HIDDEN, HIDDEN, bias=False)
        self.candidate = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.write_gate = nn.Linear(HIDDEN, STATE_BANKS * HIDDEN, bias=False)
        self.read_gate = nn.Linear(HIDDEN, STATE_BANKS * HIDDEN, bias=False)
        divisors = torch.tensor(
            [1 << shift for shift in BANK_SHIFTS], dtype=torch.float32
        ).view(1, STATE_BANKS, 1)
        self.register_buffer("bank_divisors", divisors, persistent=False)
        positions = torch.arange(HIDDEN, dtype=torch.long)
        rotation_index = torch.stack(
            [
                (positions - rotation).remainder(HIDDEN)
                for rotation in self.ROTATIONS
            ],
            dim=0,
        )
        self.register_buffer("rotation_index", rotation_index, persistent=False)

    @staticmethod
    def _zero_state(reference: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            reference.size(0), STATE_BANKS, HIDDEN,
            device=reference.device, dtype=reference.dtype,
        )

    def _decay(self, previous: torch.Tensor) -> torch.Tensor:
        hard_previous = torch.round(previous.detach()).clamp(
            ACCUMULATOR_MIN, ACCUMULATOR_MAX
        )
        divisors = self.bank_divisors.to(dtype=previous.dtype)
        quantum = torch.sign(hard_previous) * torch.floor(
            hard_previous.abs() / divisors
        )
        hard = hard_previous - quantum
        soft = previous * (1.0 - divisors.reciprocal())
        return ExactForwardSTE.apply(hard, soft)

    @staticmethod
    def _write(
        decayed: torch.Tensor,
        write: torch.Tensor,
        word: torch.Tensor,
    ) -> torch.Tensor:
        hard = (
            torch.round(decayed.detach())
            + torch.round(write.detach()) * torch.round(word.detach()).unsqueeze(1)
        ).clamp(ACCUMULATOR_MIN, ACCUMULATOR_MAX)
        soft = (decayed + write * word.unsqueeze(1)).clamp(
            ACCUMULATOR_MIN, ACCUMULATOR_MAX
        )
        return ExactForwardSTE.apply(hard, soft)

    def _local_bits(self, inputs: torch.Tensor) -> torch.Tensor:
        inner = hard_sign(self.local_in(inputs) / math.sqrt(float(HIDDEN)))
        residual = self.local_out(inner) / math.sqrt(float(FF_HIDDEN))
        return hard_sign(inputs + residual)

    def _read_context(
        self,
        state: torch.Tensor,
        read: torch.Tensor,
        memory_ablation: bool,
    ) -> torch.Tensor:
        if memory_ablation:
            return torch.zeros_like(state[:, 0])
        index = self.rotation_index.unsqueeze(0).expand(state.size(0), -1, -1)
        rotated = torch.gather(state, dim=2, index=index)
        # A bank's equilibrium magnitude grows with 2**s; normalize before
        # combining horizons so the longest register cannot dominate readout.
        divisors = self.bank_divisors.to(dtype=state.dtype)
        return (read * rotated / divisors).sum(dim=1)

    def _step_bits(
        self,
        local: torch.Tensor,
        candidate_score: torch.Tensor,
        write: torch.Tensor,
        read: torch.Tensor,
        previous: torch.Tensor | None,
        memory_ablation: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if previous is None:
            previous = self._zero_state(local)
        decayed = self._decay(previous)
        context_word = self._read_context(decayed, read, memory_ablation)
        semantic_score = candidate_score / math.sqrt(float(HIDDEN))
        semantic_score = semantic_score + context_word / float(STATE_BANKS * 4)
        output = hard_sign(semantic_score + 0.25 * local)
        word = six_bit_word(semantic_score * CANDIDATE_DIVISOR)
        next_state = self._write(decayed, write, word)
        return output, next_state

    def forward_sequence(
        self,
        inputs: torch.Tensor,
        memory_ablation: bool = False,
        return_trace: bool = False,
    ):
        local = self._local_bits(inputs)
        candidate = self.candidate(local)
        write = hard_gate(self.write_gate(local)).view(
            *local.shape[:-1], STATE_BANKS, HIDDEN
        )
        read = hard_gate(self.read_gate(local)).view(
            *local.shape[:-1], STATE_BANKS, HIDDEN
        )
        state = None
        outputs = []
        states = []
        for position in range(local.size(1)):
            output, state = self._step_bits(
                local[:, position], candidate[:, position], write[:, position],
                read[:, position], state, memory_ablation,
            )
            outputs.append(output)
            if return_trace:
                states.append(state)
        output_sequence = torch.stack(outputs, dim=1)
        if not return_trace:
            return output_sequence
        return output_sequence, {
            "state": torch.stack(states, dim=1),
            "write": write,
            "read": read,
        }

    def step(
        self,
        inputs: torch.Tensor,
        previous: torch.Tensor | None,
        memory_ablation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        local = self._local_bits(inputs)
        candidate = self.candidate(local)
        write = hard_gate(self.write_gate(local)).view(
            local.size(0), STATE_BANKS, HIDDEN
        )
        read = hard_gate(self.read_gate(local)).view(
            local.size(0), STATE_BANKS, HIDDEN
        )
        return self._step_bits(
            local, candidate, write, read, previous, memory_ablation
        )


class GLIMDyadicLanguageCore(nn.Module):
    def __init__(self, frame_table: torch.Tensor):
        super().__init__()
        self.register_buffer("frame_table", frame_table.to(torch.int8))
        self.frame_to_semantic = nn.Linear(58, HIDDEN, bias=False)
        self.cells = nn.ModuleList(GLIMDyadicSemanticCell() for _ in range(N_LAYERS))

    def _compile_input(self, ids: torch.Tensor) -> torch.Tensor:
        frames = self.frame_table[ids].float()
        return hard_sign(self.frame_to_semantic(frames) / math.sqrt(58.0))

    def forward(
        self,
        ids: torch.Tensor,
        memory_ablation: bool = False,
        return_trace: bool = False,
    ):
        semantic = self._compile_input(ids)
        traces = []
        for cell in self.cells:
            if return_trace:
                semantic, trace = cell.forward_sequence(
                    semantic, memory_ablation=memory_ablation, return_trace=True
                )
                traces.append(trace)
            else:
                semantic = cell.forward_sequence(
                    semantic, memory_ablation=memory_ablation
                )
        return (semantic, traces) if return_trace else semantic

    def step(
        self,
        ids: torch.Tensor,
        state: list[torch.Tensor | None] | None,
        memory_ablation: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        semantic = self._compile_input(ids)
        previous = state if state is not None else [None] * len(self.cells)
        next_state = []
        for cell, cell_state in zip(self.cells, previous):
            semantic, cell_state = cell.step(
                semantic, cell_state, memory_ablation=memory_ablation
            )
            next_state.append(cell_state)
        return semantic, next_state

    @torch.no_grad()
    def diagnostics(self, ids: torch.Tensor) -> dict:
        semantic, traces = self.forward(ids, return_trace=True)
        layers = []
        for layer, trace in enumerate(traces):
            states = trace["state"]
            changes = states[:, 1:].ne(states[:, :-1]).float().mean()
            word_error = (states - states.round()).abs().max()
            signatures = states[0].reshape(states.size(1), -1).to(torch.int8)
            unique_ratio = torch.unique(signatures, dim=0).size(0) / max(states.size(1), 1)
            layers.append({
                "layer": layer,
                "state_change": float(changes.item()),
                "state_saturation": float(
                    states.abs().ge(ACCUMULATOR_MAX).float().mean().item()
                ),
                "write_density": float(trace["write"].mean().item()),
                "read_density": float(trace["read"].mean().item()),
                "state_unique_ratio": float(unique_ratio),
                "word_integrality_error": float(word_error.item()),
            })

        state = [trace["state"][:1, -1].clone() for trace in traces]
        repeated = ids[:1, -1]
        signatures = []
        for _ in range(32):
            _, state = self.step(repeated, state)
            signatures.append(torch.cat([item.reshape(1, -1) for item in state], dim=-1))
        repeat_trace = torch.stack(signatures, dim=1)
        terminal_equal_run = 1
        for position in range(repeat_trace.size(1) - 1, 0, -1):
            if torch.equal(repeat_trace[:, position], repeat_trace[:, position - 1]):
                terminal_equal_run += 1
            else:
                break
        semantic_error = (semantic.abs() - 1.0).abs().max()
        return {
            "layers": layers,
            "semantic_binary_error": float(semantic_error.item()),
            "repeat_terminal_equal_run": int(terminal_equal_run),
        }


class GLIMFrameCompiler(nn.Module):
    """Predict 58 frame bits, then score only fixed valid GLIM frames."""

    def __init__(self, frame_table: torch.Tensor):
        super().__init__()
        self.bit_evidence = nn.Linear(HIDDEN, 58, bias=False)
        self.register_buffer("frame_table", frame_table.float())

    def forward(self, semantic: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bit_logits = self.bit_evidence(semantic) / math.sqrt(float(HIDDEN))
        logits = torch.matmul(bit_logits, self.frame_table.t()) / math.sqrt(58.0)
        logits[..., 0] = -1.0e4
        return logits, bit_logits


class GLIM3Model(nn.Module):
    def __init__(self, vocab_size: int, frame_table: torch.Tensor):
        super().__init__()
        del vocab_size
        self.core = GLIMDyadicLanguageCore(frame_table)
        self.compiler = GLIMFrameCompiler(frame_table)

    def forward(
        self,
        ids: torch.Tensor,
        memory_ablation: bool = False,
        return_aux: bool = False,
    ):
        semantic = self.core(ids, memory_ablation=memory_ablation)
        logits, bit_logits = self.compiler(semantic)
        return (logits, bit_logits) if return_aux else logits

    def step_token(
        self,
        ids: torch.Tensor,
        state: list[torch.Tensor | None] | None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        semantic, next_state = self.core.step(ids, state)
        logits, _ = self.compiler(semantic)
        return logits, next_state


def binarize_linears(model: nn.Module) -> tuple[int, int]:
    converted = 0
    for module_name, module in list(model.named_modules()):
        del module_name
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and not isinstance(child, BinLinear):
                replacement = BinLinear(
                    child.in_features,
                    child.out_features,
                    bias=child.bias is not None,
                ).to(device=child.weight.device, dtype=child.weight.dtype)
                replacement.weight = child.weight
                if child.bias is not None:
                    replacement.bias = child.bias
                setattr(module, child_name, replacement)
                converted += 1
    binary_weights = sum(
        module.weight.numel() for module in model.modules() if isinstance(module, BinLinear)
    )
    return converted, binary_weights


def rwkv_reference_binary_params(vocab_size: int) -> int:
    reference_hidden = 512
    reference_layers = 6
    embedding = 58 * reference_hidden
    per_layer = (
        4 * reference_hidden * reference_hidden
        + 2 * reference_hidden * (4 * reference_hidden)
    )
    return embedding + reference_layers * per_layer + reference_hidden * vocab_size


@torch.no_grad()
def verify_full_step(model: GLIM3Model, vocab_size: int) -> dict[str, float]:
    was_training = model.training
    model.eval()
    generator = torch.Generator(device=DEVICE).manual_seed(SEED + 77)
    ids = torch.randint(1, vocab_size, (1, 40), generator=generator, device=DEVICE)
    full_semantic, full_traces = model.core(ids, return_trace=True)
    state = None
    semantic_pieces = []
    for position in range(ids.size(1)):
        semantic, state = model.core.step(ids[:, position], state)
        semantic_pieces.append(semantic)
    stepped_semantic = torch.stack(semantic_pieces, dim=1)
    core_error = float((full_semantic - stepped_semantic).abs().max().item())
    state_error = max(
        float((trace["state"][:, -1] - stepped).abs().max().item())
        for trace, stepped in zip(full_traces, state)
    )

    full_fp32 = model(ids)
    state = None
    fp32_pieces = []
    for position in range(ids.size(1)):
        logits, state = model.step_token(ids[:, position], state)
        fp32_pieces.append(logits)
    stepped_fp32 = torch.stack(fp32_pieces, dim=1)
    fp32_delta = (full_fp32[..., 1:] - stepped_fp32[..., 1:]).abs()
    fp32_error = float(fp32_delta.max().item())
    fp32_scale = float(full_fp32[..., 1:].abs().max().item())
    fp32_relative = fp32_error / max(fp32_scale, 1e-8)
    fp32_mismatch = float(
        full_fp32.argmax(dim=-1).ne(stepped_fp32.argmax(dim=-1)).float().mean().item()
    )
    full_fp32_scores = full_fp32[..., 1:]
    stepped_fp32_scores = stepped_fp32[..., 1:]
    fp32_top2 = torch.topk(full_fp32_scores, k=2, dim=-1).values
    fp32_margin = fp32_top2[..., 0] - fp32_top2[..., 1]
    fp32_error_bound = fp32_delta.max(dim=-1).values * 2.0
    fp32_stable = fp32_margin > fp32_error_bound
    fp32_stable_count = int(fp32_stable.sum().item())
    fp32_stable_fraction = fp32_stable_count / max(ids.numel(), 1)
    fp32_stable_mismatch = float(
        (
            full_fp32_scores.argmax(dim=-1).ne(stepped_fp32_scores.argmax(dim=-1))
            & fp32_stable
        ).float().sum().item()
        / max(fp32_stable_count, 1)
    )

    if USE_AMP:
        with autocast_ctx():
            full_amp = model(ids)
            state = None
            amp_pieces = []
            for position in range(ids.size(1)):
                logits, state = model.step_token(ids[:, position], state)
                amp_pieces.append(logits)
            stepped_amp = torch.stack(amp_pieces, dim=1)
        full_amp_scores = full_amp.float()[..., 1:]
        stepped_amp_scores = stepped_amp.float()[..., 1:]
        amp_delta = (full_amp_scores - stepped_amp_scores).abs()
        amp_error = float(amp_delta.max().item())
        amp_scale = float(full_amp_scores.abs().max().item())
        amp_relative = amp_error / max(amp_scale, 1e-8)
        amp_mismatch = float(
            full_amp.argmax(dim=-1).ne(stepped_amp.argmax(dim=-1)).float().mean().item()
        )
        top2 = torch.topk(full_amp_scores, k=2, dim=-1).values
        winner_margin = top2[..., 0] - top2[..., 1]
        token_error_bound = amp_delta.max(dim=-1).values * 2.0
        stable = winner_margin > token_error_bound
        stable_count = int(stable.sum().item())
        stable_fraction = stable_count / max(ids.numel(), 1)
        stable_mismatch = float(
            (
                full_amp.argmax(dim=-1).ne(stepped_amp.argmax(dim=-1)) & stable
            ).float().sum().item()
            / max(stable_count, 1)
        )
    else:
        amp_error = fp32_error
        amp_relative = fp32_relative
        amp_mismatch = fp32_mismatch
        stable_count = fp32_stable_count
        stable_fraction = fp32_stable_fraction
        stable_mismatch = fp32_stable_mismatch

    print(
        f"[VERIFY] core={core_error:.2e} state={state_error:.2e} | fp32={fp32_error:.2e} "
        f"rel={fp32_relative:.2e} mismatch={fp32_mismatch:.3%} "
        f"stable={fp32_stable_fraction:.1%}/{fp32_stable_mismatch:.3%} | "
        f"AMP={amp_error:.2e} rel={amp_relative:.3%} mismatch={amp_mismatch:.3%} "
        f"stable={stable_fraction:.1%}/{stable_mismatch:.3%} n={stable_count}"
    )
    if core_error != 0 or state_error != 0:
        raise AssertionError(
            "binary recurrent trajectory diverges: "
            f"core={core_error:.3e} state={state_error:.3e}"
        )
    if (
        fp32_relative > FP32_RELATIVE_TOLERANCE
        or fp32_stable_fraction < MIN_STABLE_WINNER_FRACTION
        or fp32_stable_mismatch != 0
    ):
        raise AssertionError(
            "FP32 compiler exceeds scale-aware boundary: "
            f"relative={fp32_relative:.3e} stable_fraction={fp32_stable_fraction:.3f} "
            f"stable_mismatch={fp32_stable_mismatch:.3%}"
        )
    if (
        amp_relative > AMP_RELATIVE_TOLERANCE
        or stable_fraction < MIN_STABLE_WINNER_FRACTION
        or stable_mismatch != 0
    ):
        raise AssertionError(
            "AMP compiler exceeds scale-aware boundary: "
            f"relative={amp_relative:.3e} stable_fraction={stable_fraction:.3f} "
            f"stable_mismatch={stable_mismatch:.3%}"
        )
    if was_training:
        model.train()
    return {
        "core_max_error": core_error,
        "state_max_error": state_error,
        "fp32_max_error": fp32_error,
        "fp32_relative_error": fp32_relative,
        "fp32_argmax_mismatch": fp32_mismatch,
        "fp32_stable_winner_fraction": fp32_stable_fraction,
        "fp32_stable_argmax_mismatch": fp32_stable_mismatch,
        "amp_max_error": amp_error,
        "amp_relative_error": amp_relative,
        "amp_argmax_mismatch": amp_mismatch,
        "amp_stable_winner_fraction": stable_fraction,
        "amp_stable_argmax_count": stable_count,
        "amp_stable_argmax_mismatch": stable_mismatch,
    }


def synthetic_self_test() -> None:
    seed_all(SEED)
    vocab_size = 96
    rng = np.random.default_rng(SEED)
    frames = rng.choice((-1, 1), size=(vocab_size, 58)).astype(np.int8)
    frames[0] = 0
    model = GLIM3Model(vocab_size, torch.from_numpy(frames)).to(DEVICE)
    converted, binary_weights = binarize_linears(model)
    equivalence = verify_full_step(model, vocab_size)
    model.train()
    ids = torch.randint(1, vocab_size, (2, 32), device=DEVICE)
    targets = torch.randint(1, vocab_size, (2, 32), device=DEVICE)
    with autocast_ctx():
        logits, bit_logits = model(ids, return_aux=True)
        language_loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
        structure_loss, bit_accuracy = frame_compiler_loss(
            model, bit_logits, targets, measure_accuracy=True
        )
        loss = language_loss + FRAME_LOSS_WEIGHT * structure_loss
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    if not math.isfinite(float(loss.item())) or not math.isfinite(float(gradient)):
        raise AssertionError("non-finite synthetic backward")
    recurrent_gradient = sum(
        float(parameter.grad.abs().sum().item())
        for parameter in model.core.cells.parameters()
        if parameter.grad is not None
    )
    if recurrent_gradient <= 0 or not math.isfinite(recurrent_gradient):
        raise AssertionError("language/frame loss did not reach the dyadic semantic cells")
    diagnostics = model.core.diagnostics(ids[:1])
    if diagnostics["semantic_binary_error"] != 0:
        raise AssertionError("semantic forward path is not exact bipolar")
    if any(layer["word_integrality_error"] != 0 for layer in diagnostics["layers"]):
        raise AssertionError("dyadic recurrent state is not an exact six-bit word")
    if model.compiler.bit_evidence.out_features != 58:
        raise AssertionError("output is not a 58-bit frame compiler")

    collapsed_suite = {
        "greedy": {
            prompt: prompt + ("그러나 그것은 있는 것이다. " * 12)[:GEN_TOKENS]
            for prompt in PROMPTS
        }
    }
    diverse_suite = {
        "greedy": {
            prompt: prompt
            + "".join(chr(0xAC00 + ((index * 97 + offset * 389) % 11172)) for index in range(GEN_TOKENS))
            for offset, prompt in enumerate(PROMPTS)
        }
    }
    collapsed_metrics = greedy_collapse_metrics(collapsed_suite)
    diverse_metrics = greedy_collapse_metrics(diverse_suite)
    if not collapsed_metrics["collapse"] or diverse_metrics["collapse"]:
        raise AssertionError("500-step attractor gate counterexample failed")
    print(
        f"[SELF-TEST] loss={loss.item():.4f} grad={float(gradient):.4f} "
        f"recurrent_grad={recurrent_gradient:.4f} frame_acc={bit_accuracy:.3f} "
        f"linears={converted} binary_weights={binary_weights:,} "
        f"core_err={equivalence['core_max_error']:.2e} "
        f"collapse_gate={collapsed_metrics['collapse']}/{diverse_metrics['collapse']}"
    )


# ---------------------------------------------------------------------------
# Data, training, evaluation, generation
# ---------------------------------------------------------------------------

def mount_drive_if_needed() -> None:
    if DEFAULT_CORPUS.exists():
        return
    try:
        from google.colab import drive

        drive.mount("/content/drive")
    except ImportError:
        return


def load_data(corpus_path: Path):
    if not corpus_path.exists():
        raise FileNotFoundError(f"corpus not found: {corpus_path}")
    print(f"[DATA] reading {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as stream:
        reference_text = stream.read(VOCAB_CHARS)
    if len(reference_text) < DATA_CHARS:
        raise RuntimeError(
            f"corpus has {len(reference_text):,} chars; need at least {DATA_CHARS:,}"
        )
    chars = sorted(set(reference_text))
    char2idx = {char: index + 1 for index, char in enumerate(chars)}
    char2idx["<UNK>"] = 0
    idx2char = {index: char for char, index in char2idx.items()}
    train_text = reference_text[:DATA_CHARS]
    ids = np.fromiter(
        (char2idx.get(char, 0) for char in train_text),
        dtype=np.int32,
        count=len(train_text),
    )
    del reference_text, train_text

    val_start = int(DATA_CHARS * (1.0 - VAL_FRAC))
    val_ids = ids[val_start:DATA_CHARS]
    train_ids = ids
    train_starts = np.arange(
        0, val_start - SEQ_LEN - 1, TRAIN_STRIDE, dtype=np.int64
    )
    rng = np.random.RandomState(SEED + 1001)
    rng.shuffle(train_starts)
    val_start_count = len(val_ids) - SEQ_LEN - 1
    if val_start_count <= 0:
        raise RuntimeError("validation slice is shorter than SEQ_LEN")
    unk_rate = float((ids == 0).mean())
    print(
        f"[DATA] vocab={len(char2idx):,} train_starts={len(train_starts):,} "
        f"val_chars={len(val_ids):,} unk={unk_rate:.6%}"
    )
    return char2idx, idx2char, train_ids, val_ids, train_starts, val_start_count


def pack_batch(starts: np.ndarray, ids: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)
    sequences = ids[starts[:, None] + offsets[None, :]]
    x = torch.from_numpy(sequences[:, :-1].astype(np.int64, copy=False)).to(DEVICE)
    y = torch.from_numpy(sequences[:, 1:].astype(np.int64, copy=False)).to(DEVICE)
    return x, y


def raw_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def train_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        label_smoothing=LABEL_SMOOTHING,
    )


def frame_compiler_loss(
    model: GLIM3Model,
    bit_logits: torch.Tensor,
    targets: torch.Tensor,
    measure_accuracy: bool = False,
) -> tuple[torch.Tensor, float]:
    target_frame = model.compiler.frame_table[targets].float()
    target_bits = (target_frame + 1.0) * 0.5
    loss = F.binary_cross_entropy_with_logits(bit_logits, target_bits)
    if not measure_accuracy:
        return loss, 0.0
    predicted_bits = bit_logits.ge(0)
    accuracy = float(predicted_bits.eq(target_bits.bool()).float().mean().item())
    return loss, accuracy


@torch.no_grad()
def evaluate(
    model: GLIM3Model,
    val_ids: np.ndarray,
    val_start_count: int,
    starts: np.ndarray,
    micro_batch: int,
    memory_ablation: bool = False,
) -> float:
    model.eval()
    total = 0.0
    weight = 0
    for offset in range(0, len(starts), micro_batch):
        part = starts[offset : offset + micro_batch]
        x, y = pack_batch(part, val_ids)
        with autocast_ctx():
            logits = model(x, memory_ablation=memory_ablation)
            loss = raw_ce(logits, y)
        total += float(loss.item()) * len(part)
        weight += len(part)
    del val_start_count
    return total / max(weight, 1)


def sample_next(logits: torch.Tensor, unk_id: int, temperature: float) -> int:
    scores = logits.float().clone()
    scores[unk_id] = -1e9
    if temperature <= 0:
        return int(scores.argmax().item())
    values, indices = torch.topk(scores / temperature, min(GEN_TOP_K, scores.numel()))
    probability = torch.softmax(values, dim=-1)
    return int(indices[torch.multinomial(probability, 1)].item())


@torch.no_grad()
def generate(
    model: GLIM3Model,
    prompt: str,
    char2idx: dict[str, int],
    idx2char: dict[int, str],
    temperature: float,
) -> str:
    model.eval()
    state = None
    logits = None
    for char in prompt:
        token = torch.tensor([char2idx.get(char, 0)], device=DEVICE, dtype=torch.long)
        logits, state = model.step_token(token, state)
    if logits is None:
        token = torch.tensor([char2idx.get(" ", 0)], device=DEVICE, dtype=torch.long)
        logits, state = model.step_token(token, state)
    output = list(prompt)
    for _ in range(GEN_TOKENS):
        chosen = sample_next(logits[0], char2idx["<UNK>"], temperature)
        char = idx2char.get(chosen, " ")
        if char == "<UNK>":
            char = " "
        output.append(char)
        token = torch.tensor([chosen], device=DEVICE, dtype=torch.long)
        logits, state = model.step_token(token, state)
    return "".join(output)


def repeat4(text: str) -> float:
    if len(text) < 4:
        return 0.0
    grams = [text[index : index + 4] for index in range(len(text) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


def dominant_char_ratio(text: str) -> float:
    if not text:
        return 1.0
    counts: dict[str, int] = {}
    for char in text:
        counts[char] = counts.get(char, 0) + 1
    return max(counts.values()) / len(text)


def unique_char_ratio(text: str) -> float:
    return len(set(text)) / max(len(text), 1)


def _ngram_set(text: str, width: int = 6) -> set[str]:
    compact = "".join(text.split())
    if len(compact) < width:
        return set()
    return {compact[index : index + width] for index in range(len(compact) - width + 1)}


def pairwise_ngram_jaccard(texts: list[str], width: int = 6) -> float:
    sets = [_ngram_set(text, width) for text in texts]
    scores = []
    for left in range(len(sets)):
        for right in range(left + 1, len(sets)):
            union = sets[left] | sets[right]
            scores.append(len(sets[left] & sets[right]) / max(len(union), 1))
    return float(np.mean(scores)) if scores else 0.0


def suffix_cycle_ratio(text: str, window: int = 96, max_period: int = 32) -> float:
    compact = "".join(text.split())[-window:]
    if len(compact) < 8:
        return 0.0
    best = 0.0
    for period in range(2, min(max_period, len(compact) // 2) + 1):
        comparisons = len(compact) - period
        matches = sum(
            compact[index] == compact[index - period]
            for index in range(period, len(compact))
        )
        best = max(best, matches / max(comparisons, 1))
    return best


def greedy_collapse_metrics(generation: dict) -> dict:
    continuations = [
        text[len(prompt) :]
        for prompt, text in generation["greedy"].items()
    ]
    mean_repeat = float(np.mean([repeat4(text) for text in continuations]))
    mean_dominant = float(np.mean([dominant_char_ratio(text) for text in continuations]))
    mean_unique = float(np.mean([unique_char_ratio(text) for text in continuations]))
    mean_cycle = float(np.mean([suffix_cycle_ratio(text) for text in continuations]))
    cross_prompt = pairwise_ngram_jaccard(continuations)
    failed_lines = {
        "repeat4": mean_repeat >= EARLY_REPEAT4_LINE,
        "cross_prompt_jaccard": cross_prompt >= EARLY_PAIRWISE_JACCARD_LINE,
        "suffix_cycle": mean_cycle >= EARLY_SUFFIX_CYCLE_LINE,
        "unique": mean_unique <= EARLY_UNIQUE_LINE,
    }
    collapse = (
        failed_lines["repeat4"]
        or failed_lines["suffix_cycle"]
        or (failed_lines["cross_prompt_jaccard"] and failed_lines["unique"])
    )
    return {
        "repeat4": mean_repeat,
        "dominant_char_ratio": mean_dominant,
        "unique_char_ratio": mean_unique,
        "suffix_cycle_ratio": mean_cycle,
        "pairwise_6gram_jaccard": cross_prompt,
        "failed_lines": failed_lines,
        "collapse": bool(collapse),
    }


def generation_suite(
    model: GLIM3Model,
    step: int,
    char2idx: dict[str, int],
    idx2char: dict[int, str],
) -> dict:
    numpy_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    was_training = model.training
    result = {"sample": {}, "greedy": {}}
    try:
        for mode, temperature in (("sample", GEN_TEMPERATURE), ("greedy", 0.0)):
            seed_all(SEED + 2000 + step + (0 if mode == "sample" else 10000))
            for prompt in PROMPTS:
                text = generate(model, prompt, char2idx, idx2char, temperature)
                result[mode][prompt] = text
                print(f"[3-04-GEN/{step}/{mode}] {text}")
    finally:
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        model.train(was_training)
    return result


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def make_scheduler(optimizer, scheduled_steps: int):
    def factor(step: int) -> float:
        if step < WARMUP_STEPS:
            return step / max(WARMUP_STEPS, 1)
        progress = (step - WARMUP_STEPS) / max(scheduled_steps - WARMUP_STEPS, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def run(args) -> None:
    mount_drive_if_needed()
    seed_all(SEED)
    char2idx, idx2char, train_ids, val_ids, train_starts, val_start_count = load_data(
        args.corpus
    )
    vocab_size = len(char2idx)
    frame_table = build_frame_table(char2idx)

    bytes_per_logit = 2 if USE_AMP else 4
    cap_bytes = int(LOGITS_CAP_GIB * (1024**3))
    micro_batch = max(
        1,
        min(
            EFFECTIVE_BATCH,
            RECURRENT_MICRO_BATCH_CAP,
            cap_bytes // max(SEQ_LEN * vocab_size * bytes_per_logit, 1),
        ),
    )
    accumulation = math.ceil(EFFECTIVE_BATCH / micro_batch)
    estimated_logits_gib = micro_batch * SEQ_LEN * vocab_size * bytes_per_logit / 1024**3
    print(
        f"[DEVICE] {DEVICE} AMP={USE_AMP} dtype={AMP_DTYPE} | "
        f"micro_batch={micro_batch} accumulation<={accumulation} "
        f"logits≈{estimated_logits_gib:.3f} GiB | recurrent-BPTT cap={RECURRENT_MICRO_BATCH_CAP}"
    )

    model = GLIM3Model(vocab_size, frame_table).to(DEVICE)
    converted, binary_weights = binarize_linears(model)
    total_params = sum(parameter.numel() for parameter in model.parameters())
    rwkv_binary_weights = rwkv_reference_binary_params(vocab_size)
    param_ratio = binary_weights / rwkv_binary_weights
    logical_state_bits = LOGICAL_STATE_BITS
    logical_state_bytes = math.ceil(logical_state_bits / 8)
    state_storage_ratio = logical_state_bytes / GLIM2_RECURRENT_FLOAT_BYTES
    runtime_float_bytes = N_LAYERS * STATE_BANKS * HIDDEN * 4
    recurrent_xnor_eligible = sum(
        module.weight.numel()
        for module in model.core.modules()
        if isinstance(module, BinLinear)
    )
    compiler_xnor_eligible = sum(
        module.weight.numel()
        for module in model.compiler.modules()
        if isinstance(module, BinLinear)
    )
    print(
        f"[MODEL] params={total_params:,} binary_linears={converted}/{binary_weights:,} "
        f"GLIM2-linear-ratio={param_ratio:.4f}"
    )
    print(
        f"[STATE] logical={logical_state_bits} bits ({logical_state_bytes} bytes)/stream | "
        f"vs GLIM2 float recurrent={state_storage_ratio:.3f}x | "
        f"current STE simulator={runtime_float_bytes:,} bytes/stream | "
        f"core XNOR-eligible={recurrent_xnor_eligible:,}/tok | "
        f"compiler XNOR-eligible={compiler_xnor_eligible:,}/tok | packed-XNOR executed=0"
    )
    if not PARAM_RATIO_MIN <= param_ratio <= PARAM_RATIO_MAX:
        raise AssertionError(
            f"parameter match failed: {param_ratio:.4f} not in "
            f"[{PARAM_RATIO_MIN:.2f}, {PARAM_RATIO_MAX:.2f}]"
        )
    equivalence_error = verify_full_step(model, vocab_size)

    binary_weight_ids = {
        id(module.weight) for module in model.modules() if isinstance(module, BinLinear)
    }
    decay_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in binary_weight_ids
    ]
    binary_parameters = [
        parameter for parameter in model.parameters() if id(parameter) in binary_weight_ids
    ]
    parameter_groups = []
    if decay_parameters:
        parameter_groups.append({"params": decay_parameters, "weight_decay": WEIGHT_DECAY})
    if binary_parameters:
        parameter_groups.append({"params": binary_parameters, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(parameter_groups, lr=LR)
    scheduled_steps = math.ceil(len(train_starts) / EFFECTIVE_BATCH)
    scheduler = make_scheduler(optimizer, scheduled_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER) if USE_SCALER else None

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    generation_history = {}
    generation_metrics_history = {}
    gradient_norms = []
    train_raw_ce = []
    train_frame_loss = []
    train_frame_accuracy = []
    mini_history = []
    start_time = time.time()
    trained_steps = 0
    terminated_early = False
    early_stop_reason = None
    model.train()

    for update in range(1, TRAIN_STEPS + 1):
        trained_steps = update
        update_starts = train_starts[(update - 1) * EFFECTIVE_BATCH : update * EFFECTIVE_BATCH]
        if len(update_starts) == 0:
            raise RuntimeError("training starts exhausted before TRAIN_STEPS")
        optimizer.zero_grad(set_to_none=True)
        update_raw = 0.0
        update_frame = 0.0
        update_accuracy = 0.0
        measure_accuracy = update == 1 or update % LOG_EVERY == 0
        for offset in range(0, len(update_starts), micro_batch):
            part = update_starts[offset : offset + micro_batch]
            x, y = pack_batch(part, train_ids)
            fraction = len(part) / len(update_starts)
            with autocast_ctx():
                logits, bit_logits = model(x, return_aux=True)
                language_loss = train_ce(logits, y)
                structure_loss, bit_accuracy = frame_compiler_loss(
                    model, bit_logits, y,
                    measure_accuracy=measure_accuracy,
                )
                loss = language_loss + FRAME_LOSS_WEIGHT * structure_loss
            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"non-finite train loss at update {update}")
            update_raw += float(raw_ce(logits.detach().float(), y).item()) * fraction
            update_frame += float(structure_loss.detach().float().item()) * fraction
            if measure_accuracy:
                update_accuracy += bit_accuracy * fraction
            scaled_loss = loss * fraction
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        if scaler is not None:
            scaler.unscale_(optimizer)
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        gradient_value = float(gradient)
        if not math.isfinite(gradient_value):
            raise RuntimeError(f"non-finite gradient at update {update}")
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        gradient_norms.append(gradient_value)
        train_raw_ce.append(update_raw)
        train_frame_loss.append(update_frame)
        train_frame_accuracy.append(update_accuracy)

        if update == 1 or update % LOG_EVERY == 0:
            elapsed = max(time.time() - start_time, 1e-9)
            updates_per_second = update / elapsed
            eta_seconds = (TRAIN_STEPS - update) / max(updates_per_second, 1e-9)
            print(
                f"[3-04-TRAIN] {update}/{TRAIN_STEPS} rawCE={update_raw:.4f} "
                f"BPC={update_raw / math.log(2):.4f} frame={update_frame:.4f} "
                f"frame-bit={update_accuracy:.3f} "
                f"grad={gradient_value:.3f} elapsed={elapsed / 60:.1f}m "
                f"ETA={eta_seconds / 60:.1f}m"
            )
        if update % MINI_VAL_EVERY == 0:
            rng = np.random.default_rng(SEED + 9000 + update)
            starts = rng.choice(
                val_start_count, size=min(MINI_VAL_WINDOWS, val_start_count), replace=False
            ).astype(np.int64)
            mini_ce = evaluate(
                model, val_ids, val_start_count, starts, micro_batch, memory_ablation=False
            )
            mini_bpc = mini_ce / math.log(2)
            mini_history.append({"step": update, "ce": mini_ce, "bpc": mini_bpc})
            print(f"[3-04-MINI] step={update} CE={mini_ce:.4f} BPC={mini_bpc:.4f}")
            model.train()
        if update in GEN_STEPS:
            suite = generation_suite(
                model, update, char2idx, idx2char
            )
            generation_history[str(update)] = suite
            collapse_metrics = greedy_collapse_metrics(suite)
            generation_metrics_history[str(update)] = collapse_metrics
            print(
                f"[3-04-COLLAPSE/{update}] repeat4={collapse_metrics['repeat4']:.4f} "
                f"dominant={collapse_metrics['dominant_char_ratio']:.4f} "
                f"unique={collapse_metrics['unique_char_ratio']:.4f} "
                f"cycle={collapse_metrics['suffix_cycle_ratio']:.4f} "
                f"cross6={collapse_metrics['pairwise_6gram_jaccard']:.4f} "
                f"failed={collapse_metrics['failed_lines']} collapse={collapse_metrics['collapse']}"
            )
            catastrophic = (
                collapse_metrics["repeat4"] >= CATASTROPHIC_REPEAT4_LINE
                or collapse_metrics["suffix_cycle_ratio"] >= CATASTROPHIC_CYCLE_LINE
            )
            if update == 250 and catastrophic:
                terminated_early = True
                early_stop_reason = "250-step greedy entered a catastrophic phrase attractor"
                print(f"[3-04-EARLY-STOP] {early_stop_reason}")
                break
            if update == 500 and collapse_metrics["collapse"]:
                terminated_early = True
                early_stop_reason = "500-step greedy entered a registered phrase-attractor boundary"
                print(f"[3-04-EARLY-STOP] {early_stop_reason}")
                break

    final_rng = np.random.default_rng(SEED + 9000)
    final_starts = final_rng.choice(
        val_start_count, size=min(FINAL_VAL_WINDOWS, val_start_count), replace=False
    ).astype(np.int64)
    final_ce = evaluate(
        model, val_ids, val_start_count, final_starts, micro_batch, memory_ablation=False
    )
    ablated_ce = evaluate(
        model, val_ids, val_start_count, final_starts, micro_batch, memory_ablation=True
    )
    final_bpc = final_ce / math.log(2)
    ablated_bpc = ablated_ce / math.log(2)
    memory_bpc_gain = ablated_bpc - final_bpc

    diagnostic_starts = final_starts[: min(16, len(final_starts))]
    diagnostic_ids, _ = pack_batch(diagnostic_starts, val_ids)
    state_diagnostics = model.core.diagnostics(diagnostic_ids)

    last_generation = generation_history[str(trained_steps)]
    greedy_repeats = []
    for prompt, text in last_generation["greedy"].items():
        greedy_repeats.append(repeat4(text[len(prompt) :]))
    mean_repeat4 = float(np.mean(greedy_repeats))
    final_generation_metrics = generation_metrics_history[str(trained_steps)]
    mean_dominant = float(final_generation_metrics["dominant_char_ratio"])
    mean_unique = float(final_generation_metrics["unique_char_ratio"])
    mean_cycle = float(final_generation_metrics["suffix_cycle_ratio"])
    cross_prompt_jaccard = float(final_generation_metrics["pairwise_6gram_jaccard"])
    gradient_array = np.asarray(gradient_norms, dtype=np.float64)
    peak_gib = (
        torch.cuda.max_memory_allocated() / 1024**3 if DEVICE.type == "cuda" else 0.0
    )

    gates = {
        "bpc": final_bpc <= BPC_GATE,
        "memory_use": memory_bpc_gain >= MEMORY_BPC_GAIN_GATE,
        "repeat4": mean_repeat4 <= REPEAT4_GATE,
        "cross_prompt_diversity": cross_prompt_jaccard <= PAIRWISE_NGRAM_JACCARD_GATE,
        "no_suffix_cycle": mean_cycle <= SUFFIX_CYCLE_GATE,
        "binary_state": (
            state_diagnostics["semantic_binary_error"] == 0
            and all(
                layer["word_integrality_error"] == 0
                for layer in state_diagnostics["layers"]
            )
        ),
        "beats_failed_01_bpc": final_bpc < FAILED_01_BPC,
        "beats_failed_01_repeat": mean_repeat4 < FAILED_01_REPEAT4,
        "beats_failed_02_repeat": mean_repeat4 < FAILED_02_REPEAT4_500,
        "beats_failed_03_repeat": mean_repeat4 < FAILED_03_REPEAT4_250,
        "no_early_attractor": not terminated_early,
        "parameter_match": PARAM_RATIO_MIN <= param_ratio <= PARAM_RATIO_MAX,
        "state_efficiency": state_storage_ratio < 1.0,
        "finite_gradient": bool(np.isfinite(gradient_array).all()),
    }
    if terminated_early:
        verdict = "REPETITION_FORMULA_REJECT"
    elif all(gates.values()):
        verdict = "REPETITION_BASIN_BROKEN_500"
    elif (
        gates["repeat4"]
        and gates["cross_prompt_diversity"]
        and gates["no_suffix_cycle"]
        and gates["beats_failed_02_repeat"]
    ):
        verdict = "REPETITION_PASS_QUALITY_FAIL"
    else:
        verdict = "REPETITION_AND_LANGUAGE_FAIL"

    result = {
        "experiment": "GLIM3_04_DYADIC_BINARY_SEMANTIC_RECURRENCE",
        "operator": {
            "state": "four layers x four int16 dyadic banks x 640 channels",
            "semantic_word_bits": WORD_BITS,
            "accumulator_bits": ACCUMULATOR_BITS,
            "state_banks": STATE_BANKS,
            "bank_shifts": list(BANK_SHIFTS),
            "transition": "A -= symmetric_shift(A,s); A += write * six_bit_semantic_word",
            "read": "input-conditioned bit gate over rotated multi-timescale word banks",
            "output": "58-bit frame evidence + fixed valid GLIM codebook; no vocab parameters",
        },
        "trained_steps": trained_steps,
        "terminated_early": terminated_early,
        "early_stop_reason": early_stop_reason,
        "data_chars": DATA_CHARS,
        "sequence_length": SEQ_LEN,
        "effective_batch": EFFECTIVE_BATCH,
        "micro_batch": micro_batch,
        "vocab_size": vocab_size,
        "params": total_params,
        "binary_linear_weights": binary_weights,
        "glim2_reference_binary_weights": rwkv_binary_weights,
        "parameter_ratio": param_ratio,
        "logical_state_bits_per_stream": logical_state_bits,
        "packed_state_bytes_per_stream": logical_state_bytes,
        "glim2_float_recurrent_state_bytes": GLIM2_RECURRENT_FLOAT_BYTES,
        "state_storage_ratio_vs_glim2_float": state_storage_ratio,
        "runtime_float_state_bytes_per_stream": runtime_float_bytes,
        "recurrent_xnor_eligible_per_token": recurrent_xnor_eligible,
        "compiler_xnor_eligible_per_token": compiler_xnor_eligible,
        "executed_packed_xnor": 0,
        "equivalence_error": equivalence_error,
        "train_raw_ce_last": train_raw_ce[-1],
        "train_frame_loss_last": train_frame_loss[-1],
        "train_frame_bit_accuracy_last": train_frame_accuracy[-1],
        "val_ce": final_ce,
        "bpc": final_bpc,
        "glim2_1k_bpc_reference": GLIM2_1K_BPC,
        "memory_off_bpc": ablated_bpc,
        "memory_bpc_gain": memory_bpc_gain,
        "greedy_repeat4": mean_repeat4,
        "greedy_dominant_char_ratio": mean_dominant,
        "greedy_unique_char_ratio": mean_unique,
        "greedy_suffix_cycle_ratio": mean_cycle,
        "greedy_pairwise_6gram_jaccard": cross_prompt_jaccard,
        "failed_01_bpc_margin": FAILED_01_BPC - final_bpc,
        "failed_01_repeat4_margin": FAILED_01_REPEAT4 - mean_repeat4,
        "gradient_median": float(np.median(gradient_array)),
        "gradient_p95": float(np.quantile(gradient_array, 0.95)),
        "gradient_max": float(gradient_array.max()),
        "peak_gpu_gib": peak_gib,
        "elapsed_seconds": time.time() - start_time,
        "state_diagnostics": state_diagnostics,
        "mini_validation": mini_history,
        "generation_history": generation_history,
        "generation_metrics_history": generation_metrics_history,
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": (
            "This run does not establish packed-XNOR execution, no-BP learning, "
            "long-horizon quality, or superiority over a freshly rerun RWKV control. "
            "It tests the jointly required GLIM5_08 principles: recurrent six-bit dyadic "
            "semantic words and direct frame compilation. A pass does not isolate either one."
        ),
    }

    results_path = args.save_dir / "glim3_04_results.json"
    checkpoint_path = args.save_dir / "glim3_04_checkpoint.pt"
    atomic_json(results_path, result)
    atomic_checkpoint(
        checkpoint_path,
        {
            "model_state": model.state_dict(),
            "char2idx": char2idx,
            "result": result,
        },
    )
    print("\n" + "=" * 118)
    print("GLIM3 04 - DYADIC BINARY SEMANTIC RECURRENCE VERDICT")
    print("=" * 118)
    print(
        f"BPC={final_bpc:.4f} (gate {BPC_GATE:.4f}) | memory-off={ablated_bpc:.4f} "
        f"gain={memory_bpc_gain:+.4f} | greedy 4gram repeat={mean_repeat4:.4f} "
        f"cycle={mean_cycle:.4f} cross6={cross_prompt_jaccard:.4f} "
        f"dominant={mean_dominant:.4f} unique={mean_unique:.4f}"
    )
    print(
        f"trained={trained_steps}/{TRAIN_STEPS} params={param_ratio:.4f}x GLIM2 | "
        f"state={logical_state_bits} bits/stream ({state_storage_ratio:.3f}x GLIM2 float) | "
        f"grad p95={np.quantile(gradient_array, 0.95):.3f} | peak={peak_gib:.2f} GiB"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    print(f"[SAVE] {checkpoint_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--save-dir", type=Path, default=DEFAULT_SAVE_DIR)
    # Colab/Jupyter launches the kernel with its own `-f kernel.json` pair.
    # Keep the experiment's explicit arguments while ignoring kernel-only flags.
    arguments, _unknown = parser.parse_known_args()
    return arguments


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.self_test:
        synthetic_self_test()
    else:
        run(arguments)
