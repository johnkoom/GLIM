#!/usr/bin/env python3
# ============================================================================
# GLIM3 03 - PREDICTIVE BINARY TRAJECTORY, REPETITION-FIRST GATE
# ============================================================================
# 목표:
#   현재 GLIM 58비트와 이전 1/0 상태가 직접 write/retain/erase를 학습하고,
#   다음 1·2·4·8 GLIM 프레임 궤적을 보존해 self-fed 구문 반복 basin을 없앤다.
#
# 단일 핵심 원리:
#   고정 기억공식 대신 언어 loss를 받는 학습 가능한 이진 재귀 전이를 사용한다.
#   미래 프레임 보조목적은 서로 다른 문맥이 같은 이진 상태로 합쳐지는 aliasing을 막는다.
#
# 16번 교훈 반영:
#   문자별 자유 output bias는 고빈도 winner-take-all을 증폭했다. 따라서 출력은
#   bias-free vocab evidence + 고정 GLIM codebook evidence만 사용한다.
#
# 하지 않는 것:
#   디코딩 repetition penalty, self-fed token 벌점, 고정 decay/counter/XOR 처방,
#   no-BP 주장, packed-XNOR 실행 주장을 넣지 않는다.
#
# 고정:
#   GLIM2-1K와 같은 corpus/vocab/50M data/val/seq256/effective batch512/seed.
# 대조:
#   GLIM3_01 BPC=4.7502/repeat4=0.6838, GLIM3_02 step500 repeat4=0.5470.
# 판정 우선순위:
#   1) greedy 구문 반복과 교차 프롬프트 수렴, 2) BPC 비붕괴, 3) 이진 상태 사용.
#   500 update에서 반복 gate를 못 넘으면 즉시 이 공식을 폐기한다.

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
LOG_EVERY = 100
MINI_VAL_EVERY = 250
MINI_VAL_WINDOWS = 2_048
FINAL_VAL_WINDOWS = 2_048
TRAIN_STRIDE = 4
VOCAB_CHARS = 200_000_000
DATA_CHARS = 50_000_000
VAL_FRAC = 0.10

HIDDEN = 512
N_LAYERS = 6
FF_HIDDEN = HIDDEN * 6 - 32
STATE_FEATURES = 58 * 5
STATE_BITS = STATE_FEATURES - 58
STATE_BANKS = 4
FUTURE_HORIZONS = (1, 2, 4, 8)
MAX_FUTURE_HORIZON = max(FUTURE_HORIZONS)
LOGICAL_STATE_BITS = STATE_BITS
RECURRENT_MICRO_BATCH_CAP = 128

LR = 8e-4
WARMUP_STEPS = 250
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.1
MAX_GRAD_NORM = 1.0
DROPOUT = 0.1
LOGITS_CAP_GIB = 2.0
FUTURE_LOSS_WEIGHT = 0.25
WRITE_BIAS_INIT = -0.50
ERASE_BIAS_INIT = -1.00

GLIM2_1K_BPC = 3.9198
FAILED_01_BPC = 4.7502
FAILED_01_REPEAT4 = 0.6838
FAILED_02_REPEAT4_500 = 0.5470
BPC_GATE = 5.00
MEMORY_BPC_GAIN_GATE = 0.05
REPEAT4_GATE = 0.40
PAIRWISE_NGRAM_JACCARD_GATE = 0.20
SUFFIX_CYCLE_GATE = 0.45
PARAM_RATIO_GATE = 1.05
EARLY_REPEAT4_LINE = 0.45
EARLY_PAIRWISE_JACCARD_LINE = 0.25
EARLY_SUFFIX_CYCLE_LINE = 0.55
EARLY_UNIQUE_LINE = 0.14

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
# Learnable GLIM-native 1/0 recurrent transition
# ---------------------------------------------------------------------------

class ExactHardStateSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hard: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
        del ctx, soft
        return hard

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        del ctx
        return None, gradient


class GLIMPredictiveBinaryTransition(nn.Module):
    """Input-gated write/erase with a learned binary recurrent candidate."""

    def __init__(self, frame_table: torch.Tensor):
        super().__init__()
        self.register_buffer("frame_table", frame_table.to(torch.int8))
        self.candidate_input = nn.Linear(58, STATE_BITS, bias=True)
        self.candidate_state = nn.Linear(STATE_BITS, STATE_BITS, bias=False)
        # Input-only gates prevent the state from reinforcing its own write decision.
        self.input_gates = nn.Linear(58, STATE_BITS * 2, bias=True)
        with torch.no_grad():
            self.input_gates.bias[:STATE_BITS].fill_(WRITE_BIAS_INIT)
            self.input_gates.bias[STATE_BITS:].fill_(ERASE_BIAS_INIT)

    def _step_frame(
        self,
        current: torch.Tensor,
        state: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        current_bipolar = current.float()
        if state is None:
            previous = torch.zeros(
                current.size(0), STATE_BITS, device=current.device, dtype=current_bipolar.dtype
            )
        else:
            previous = state["bits"]

        previous_bipolar = previous * 2.0 - 1.0
        candidate_probability = torch.sigmoid(
            self.candidate_input(current_bipolar)
            + self.candidate_state(previous_bipolar)
        )
        gate_logits = self.input_gates(current_bipolar)
        write_probability, erase_probability = gate_logits.chunk(2, dim=-1)
        write_probability = torch.sigmoid(write_probability)
        erase_probability = torch.sigmoid(erase_probability)

        candidate_hard = candidate_probability.ge(0.5).to(candidate_probability.dtype)
        write_hard = write_probability.ge(0.5).to(write_probability.dtype)
        erase_hard = (
            erase_probability.ge(0.5).to(erase_probability.dtype) * (1.0 - write_hard)
        )
        previous_hard = previous.ge(0.5).to(previous.dtype)
        next_hard = write_hard * candidate_hard + (
            (1.0 - write_hard) * (1.0 - erase_hard) * previous_hard
        )

        soft_next = write_probability * candidate_probability + (
            (1.0 - write_probability) * (1.0 - erase_probability) * previous
        )
        next_bits = ExactHardStateSTE.apply(next_hard, soft_next)
        state_bipolar = next_bits * 2.0 - 1.0
        features = torch.cat((current_bipolar, state_bipolar), dim=-1)
        next_state = {
            "bits": next_bits,
            "write": write_hard.detach(),
            "erase": erase_hard.detach(),
        }
        return features, next_state

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        frames = self.frame_table[ids]
        state = None
        pieces = []
        for position in range(frames.size(1)):
            features, state = self._step_frame(frames[:, position], state)
            pieces.append(features)
        return torch.stack(pieces, dim=1)

    def step(
        self,
        ids: torch.Tensor,
        state: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self._step_frame(self.frame_table[ids], state)

    @torch.no_grad()
    def diagnostics(self, ids: torch.Tensor) -> dict[str, float]:
        state = None
        state_trace = []
        write_trace = []
        erase_trace = []
        for position in range(ids.size(1)):
            _, state = self.step(ids[:, position], state)
            state_trace.append(state["bits"])
            write_trace.append(state["write"])
            erase_trace.append(state["erase"])
        states = torch.stack(state_trace, dim=1)
        writes = torch.stack(write_trace, dim=1)
        erases = torch.stack(erase_trace, dim=1)
        flips = states[:, 1:].ne(states[:, :-1]).float().mean()
        binary_error = torch.minimum(states.abs(), (states - 1.0).abs()).max()

        repeat_state = {"bits": state["bits"][:1]}
        repeated = ids[:1, -1]
        repeated_states = []
        for _ in range(32):
            _, repeat_state = self.step(repeated, repeat_state)
            repeated_states.append(repeat_state["bits"])
        repeat_trace = torch.stack(repeated_states, dim=1)
        terminal_equal_run = 1
        for position in range(repeat_trace.size(1) - 1, 0, -1):
            if torch.equal(repeat_trace[:, position], repeat_trace[:, position - 1]):
                terminal_equal_run += 1
            else:
                break

        flat = states[0].to(torch.uint8)
        unique_ratio = torch.unique(flat, dim=0).size(0) / max(flat.size(0), 1)
        return {
            "state_density": float(states.mean().item()),
            "state_flip": float(flips.item()),
            "write_density": float(writes.mean().item()),
            "erase_density": float(erases.mean().item()),
            "state_unique_ratio": float(unique_ratio),
            "binary_forward_error": float(binary_error.item()),
            "repeat_terminal_equal_run": int(terminal_equal_run),
        }


# ---------------------------------------------------------------------------
# Parameter-matched binary semantic reader
# ---------------------------------------------------------------------------

class BinLinear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        alpha = weight.abs().mean(dim=1, keepdim=True).detach()
        binary = alpha * torch.sign(weight)
        binary = torch.where(binary == 0, alpha, binary)
        ste = (binary - weight).detach() + weight
        return F.linear(x, ste, self.bias)


class BinAct(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = x.abs().mean(dim=-1, keepdim=True).detach()
        sign = torch.sign(x)
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
        clipped = torch.clamp(x, -1.0, 1.0)
        return alpha * ((sign - clipped).detach() + clipped)


class SemanticBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.state_norm = nn.LayerNorm(STATE_FEATURES)
        self.state_act = BinAct()
        self.state_proj = nn.Linear(STATE_FEATURES, HIDDEN)
        self.hidden_norm = nn.LayerNorm(HIDDEN)
        self.hidden_act = BinAct()
        self.ffn = nn.Sequential(
            nn.Linear(HIDDEN, FF_HIDDEN),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(FF_HIDDEN, HIDDEN),
        )
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, hidden: torch.Tensor, state_features: torch.Tensor) -> torch.Tensor:
        state_read = self.state_proj(self.state_act(self.state_norm(state_features)))
        hidden = hidden + self.drop(state_read)
        hidden = hidden + self.drop(self.ffn(self.hidden_act(self.hidden_norm(hidden))))
        return hidden


class BiasFreeGLIMReadout(nn.Module):
    """No per-character additive prior; combine context and GLIM-frame evidence."""

    def __init__(self, vocab_size: int, frame_table: torch.Tensor):
        super().__init__()
        self.vocab_evidence = nn.Linear(HIDDEN, vocab_size, bias=False)
        self.frame_evidence = nn.Linear(HIDDEN, 58, bias=False)
        self.vocab_scale_raw = nn.Parameter(torch.tensor(0.5413249))
        self.frame_scale_raw = nn.Parameter(torch.tensor(-1.2586915))
        self.register_buffer("frame_table", frame_table.float())

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        vocab_scale = F.softplus(self.vocab_scale_raw)
        frame_scale = F.softplus(self.frame_scale_raw)
        direct = self.vocab_evidence(hidden) * vocab_scale
        predicted_frame = self.frame_evidence(hidden)
        structural = torch.matmul(predicted_frame, self.frame_table.t()) / math.sqrt(58.0)
        logits = direct + structural * frame_scale
        # <UNK> has an all-zero pseudo-frame and is never a valid generation target.
        logits[..., 0] = -1.0e4
        return logits


class GLIM3Model(nn.Module):
    def __init__(self, vocab_size: int, frame_table: torch.Tensor):
        super().__init__()
        self.temporal = GLIMPredictiveBinaryTransition(frame_table)
        self.input_proj = nn.Linear(58, HIDDEN)
        self.input_norm = nn.LayerNorm(HIDDEN)
        self.input_drop = nn.Dropout(DROPOUT)
        self.blocks = nn.ModuleList(SemanticBlock() for _ in range(N_LAYERS))
        self.readout = BiasFreeGLIMReadout(vocab_size, frame_table)
        self.future_heads = nn.ModuleDict(
            {str(horizon): nn.Linear(STATE_BITS, 58, bias=False) for horizon in FUTURE_HORIZONS}
        )

    def read_hidden(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.input_drop(self.input_norm(self.input_proj(features[:, :, :58])))
        for block in self.blocks:
            hidden = block(hidden, features)
        return hidden

    def forward(
        self,
        ids: torch.Tensor,
        memory_ablation: bool = False,
        return_aux: bool = False,
    ):
        features = self.temporal(ids)
        if memory_ablation:
            features = features.clone()
            features[:, :, 58:] = 0
        logits = self.readout(self.read_hidden(features))
        if not return_aux:
            return logits
        state_bipolar = features[:, :, 58:]
        future_logits = {
            horizon: self.future_heads[str(horizon)](state_bipolar)
            for horizon in FUTURE_HORIZONS
        }
        return logits, future_logits

    def step_token(
        self,
        ids: torch.Tensor,
        state: dict[str, torch.Tensor | int] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | int]]:
        features, next_state = self.temporal.step(ids, state)
        features = features.unsqueeze(1)
        logits = self.readout(self.read_hidden(features)).squeeze(1)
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
    embedding = 58 * HIDDEN
    per_layer = 4 * HIDDEN * HIDDEN + 2 * HIDDEN * (4 * HIDDEN)
    return embedding + N_LAYERS * per_layer + HIDDEN * vocab_size


@torch.no_grad()
def verify_full_step(model: GLIM3Model, vocab_size: int) -> dict[str, float]:
    was_training = model.training
    model.eval()
    generator = torch.Generator(device=DEVICE).manual_seed(SEED + 77)
    ids = torch.randint(1, vocab_size, (1, 140), generator=generator, device=DEVICE)
    full_features = model.temporal(ids)
    state = None
    feature_pieces = []
    for position in range(ids.size(1)):
        features, state = model.temporal.step(ids[:, position], state)
        feature_pieces.append(features)
    stepped_features = torch.stack(feature_pieces, dim=1)
    core_error = float((full_features - stepped_features).abs().max().item())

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
        stable_count = ids.numel()
        stable_mismatch = fp32_mismatch

    print(
        f"[VERIFY] core={core_error:.2e} | fp32={fp32_error:.2e} "
        f"rel={fp32_relative:.2e} mismatch={fp32_mismatch:.3%} | "
        f"AMP={amp_error:.2e} rel={amp_relative:.3%} mismatch={amp_mismatch:.3%} "
        f"stable-mismatch={stable_mismatch:.3%} n={stable_count}"
    )
    if core_error != 0 or fp32_relative > 1e-5 or fp32_mismatch != 0:
        raise AssertionError("binary core or FP32 training/generation algebra diverges")
    if amp_relative > 0.03 or stable_mismatch != 0:
        raise AssertionError("AMP finite-precision boundary exceeds registered tolerance")
    if was_training:
        model.train()
    return {
        "core_max_error": core_error,
        "fp32_max_error": fp32_error,
        "fp32_relative_error": fp32_relative,
        "fp32_argmax_mismatch": fp32_mismatch,
        "amp_max_error": amp_error,
        "amp_relative_error": amp_relative,
        "amp_argmax_mismatch": amp_mismatch,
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
    ids = torch.randint(1, vocab_size, (2, 140), device=DEVICE)
    targets = torch.randint(1, vocab_size, (2, 140), device=DEVICE)
    with autocast_ctx():
        logits, future_predictions = model(ids, return_aux=True)
        language_loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
        future_targets = {horizon: targets for horizon in FUTURE_HORIZONS}
        trajectory_loss, _ = future_frame_loss(
            model, future_predictions, future_targets, measure_accuracy=True
        )
        loss = language_loss + FUTURE_LOSS_WEIGHT * trajectory_loss
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    if not math.isfinite(float(loss.item())) or not math.isfinite(float(gradient)):
        raise AssertionError("non-finite synthetic backward")
    temporal_gradient = sum(
        float(parameter.grad.abs().sum().item())
        for parameter in model.temporal.parameters()
        if parameter.grad is not None
    )
    if temporal_gradient <= 0 or not math.isfinite(temporal_gradient):
        raise AssertionError("language/future loss did not reach the binary transition")
    diagnostics = model.temporal.diagnostics(ids[:1])
    if diagnostics["binary_forward_error"] != 0:
        raise AssertionError("recurrent forward state is not exact 1/0")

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
        f"temporal_grad={temporal_gradient:.4f} "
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
        0, val_start - SEQ_LEN - MAX_FUTURE_HORIZON, TRAIN_STRIDE, dtype=np.int64
    )
    rng = np.random.RandomState(SEED + 1001)
    rng.shuffle(train_starts)
    val_start_count = len(val_ids) - SEQ_LEN - MAX_FUTURE_HORIZON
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


def pack_future_batch(
    starts: np.ndarray,
    ids: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
    offsets = np.arange(SEQ_LEN + MAX_FUTURE_HORIZON, dtype=np.int64)
    sequences = ids[starts[:, None] + offsets[None, :]]
    x = torch.from_numpy(sequences[:, :SEQ_LEN].astype(np.int64, copy=False)).to(DEVICE)
    future = {
        horizon: torch.from_numpy(
            sequences[:, horizon : horizon + SEQ_LEN].astype(np.int64, copy=False)
        ).to(DEVICE)
        for horizon in FUTURE_HORIZONS
    }
    return x, future[1], future


def raw_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def train_ce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        label_smoothing=LABEL_SMOOTHING,
    )


def future_frame_loss(
    model: GLIM3Model,
    predictions: dict[int, torch.Tensor],
    future_targets: dict[int, torch.Tensor],
    measure_accuracy: bool = False,
) -> tuple[torch.Tensor, dict[int, float]]:
    losses = []
    bit_accuracy = {}
    for horizon in FUTURE_HORIZONS:
        target_frame = model.temporal.frame_table[future_targets[horizon]].float()
        target_bits = (target_frame + 1.0) * 0.5
        prediction = predictions[horizon]
        losses.append(F.binary_cross_entropy_with_logits(prediction, target_bits))
        if measure_accuracy:
            predicted_bits = prediction.ge(0)
            bit_accuracy[horizon] = float(predicted_bits.eq(target_bits.bool()).float().mean().item())
    return torch.stack(losses).mean(), bit_accuracy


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
                print(f"[3-03-GEN/{step}/{mode}] {text}")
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
    runtime_float_bytes = STATE_BITS * 4
    recurrent_xnor_eligible = sum(
        module.weight.numel()
        for module in model.temporal.modules()
        if isinstance(module, BinLinear)
    )
    print(
        f"[MODEL] params={total_params:,} binary_linears={converted}/{binary_weights:,} "
        f"GLIM2-linear-ratio={param_ratio:.4f}"
    )
    print(
        f"[STATE] logical={logical_state_bits} bits ({logical_state_bytes} bytes)/stream | "
        f"current STE simulator={runtime_float_bytes:,} bytes/stream | "
        f"recurrent XNOR-eligible={recurrent_xnor_eligible:,}/tok | packed-XNOR executed=0"
    )
    if param_ratio > PARAM_RATIO_GATE:
        raise AssertionError(f"parameter match failed: {param_ratio:.4f} > {PARAM_RATIO_GATE}")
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
    optimizer = torch.optim.AdamW(
        (
            {"params": decay_parameters, "weight_decay": WEIGHT_DECAY},
            {"params": binary_parameters, "weight_decay": 0.0},
        ),
        lr=LR,
    )
    scheduled_steps = math.ceil(len(train_starts) / EFFECTIVE_BATCH)
    scheduler = make_scheduler(optimizer, scheduled_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_SCALER) if USE_SCALER else None

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    generation_history = {}
    generation_metrics_history = {}
    gradient_norms = []
    train_raw_ce = []
    train_future_loss = []
    train_future_accuracy = []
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
        update_future = 0.0
        update_accuracy = {horizon: 0.0 for horizon in FUTURE_HORIZONS}
        measure_accuracy = update == 1 or update % LOG_EVERY == 0
        for offset in range(0, len(update_starts), micro_batch):
            part = update_starts[offset : offset + micro_batch]
            x, y, future_targets = pack_future_batch(part, train_ids)
            fraction = len(part) / len(update_starts)
            with autocast_ctx():
                logits, future_predictions = model(x, return_aux=True)
                language_loss = train_ce(logits, y)
                trajectory_loss, bit_accuracy = future_frame_loss(
                    model,
                    future_predictions,
                    future_targets,
                    measure_accuracy=measure_accuracy,
                )
                loss = language_loss + FUTURE_LOSS_WEIGHT * trajectory_loss
            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"non-finite train loss at update {update}")
            update_raw += float(raw_ce(logits.detach().float(), y).item()) * fraction
            update_future += float(trajectory_loss.detach().float().item()) * fraction
            if measure_accuracy:
                for horizon in FUTURE_HORIZONS:
                    update_accuracy[horizon] += bit_accuracy[horizon] * fraction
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
        train_future_loss.append(update_future)
        train_future_accuracy.append(update_accuracy)

        if update == 1 or update % LOG_EVERY == 0:
            print(
                f"[3-03-TRAIN] {update}/{TRAIN_STEPS} rawCE={update_raw:.4f} "
                f"BPC={update_raw / math.log(2):.4f} future={update_future:.4f} "
                f"bit1/8={update_accuracy[1]:.3f}/{update_accuracy[8]:.3f} "
                f"grad={gradient_value:.3f}"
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
            print(f"[3-03-MINI] step={update} CE={mini_ce:.4f} BPC={mini_bpc:.4f}")
            model.train()
        if update in GEN_STEPS:
            suite = generation_suite(
                model, update, char2idx, idx2char
            )
            generation_history[str(update)] = suite
            collapse_metrics = greedy_collapse_metrics(suite)
            generation_metrics_history[str(update)] = collapse_metrics
            print(
                f"[3-03-COLLAPSE/{update}] repeat4={collapse_metrics['repeat4']:.4f} "
                f"dominant={collapse_metrics['dominant_char_ratio']:.4f} "
                f"unique={collapse_metrics['unique_char_ratio']:.4f} "
                f"cycle={collapse_metrics['suffix_cycle_ratio']:.4f} "
                f"cross6={collapse_metrics['pairwise_6gram_jaccard']:.4f} "
                f"failed={collapse_metrics['failed_lines']} collapse={collapse_metrics['collapse']}"
            )
            if update == 500 and collapse_metrics["collapse"]:
                terminated_early = True
                early_stop_reason = "500-step greedy entered a registered phrase-attractor boundary"
                print(f"[3-03-EARLY-STOP] {early_stop_reason}")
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
    state_diagnostics = model.temporal.diagnostics(diagnostic_ids)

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
        "binary_state": state_diagnostics["binary_forward_error"] == 0,
        "beats_failed_01_bpc": final_bpc < FAILED_01_BPC,
        "beats_failed_01_repeat": mean_repeat4 < FAILED_01_REPEAT4,
        "beats_failed_02_repeat": mean_repeat4 < FAILED_02_REPEAT4_500,
        "no_early_attractor": not terminated_early,
        "parameter_match": param_ratio <= PARAM_RATIO_GATE,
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
        "experiment": "GLIM3_03_PREDICTIVE_BINARY_TRAJECTORY",
        "operator": {
            "state": "232 exact 1/0 bits",
            "state_banks": STATE_BANKS,
            "transition": "input-only write/erase gates + recurrent binary candidate",
            "future_horizons": list(FUTURE_HORIZONS),
            "output": "bias-free vocab evidence + fixed GLIM codebook evidence",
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
        "runtime_float_state_bytes_per_stream": runtime_float_bytes,
        "recurrent_xnor_eligible_per_token": recurrent_xnor_eligible,
        "executed_packed_xnor": 0,
        "equivalence_error": equivalence_error,
        "train_raw_ce_last": train_raw_ce[-1],
        "train_future_loss_last": train_future_loss[-1],
        "train_future_bit_accuracy_last": train_future_accuracy[-1],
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
            "The combined branch tests a predictive binary transition with a bias-free readout; "
            "a pass does not isolate which component contributes more."
        ),
    }

    results_path = args.save_dir / "glim3_03_results.json"
    checkpoint_path = args.save_dir / "glim3_03_checkpoint.pt"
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
    print("GLIM3 03 - PREDICTIVE BINARY TRAJECTORY REPETITION VERDICT")
    print("=" * 118)
    print(
        f"BPC={final_bpc:.4f} (gate {BPC_GATE:.4f}) | memory-off={ablated_bpc:.4f} "
        f"gain={memory_bpc_gain:+.4f} | greedy 4gram repeat={mean_repeat4:.4f} "
        f"cycle={mean_cycle:.4f} cross6={cross_prompt_jaccard:.4f} "
        f"dominant={mean_dominant:.4f} unique={mean_unique:.4f}"
    )
    print(
        f"trained={trained_steps}/{TRAIN_STEPS} params={param_ratio:.4f}x GLIM2 | "
        f"state={logical_state_bits} bits/stream | "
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
