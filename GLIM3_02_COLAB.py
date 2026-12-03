#!/usr/bin/env python3
# ============================================================================
# GLIM3 02 - XOR/LAST/XOR/DELAY EVENT-STATE LANGUAGE GATE
# ============================================================================
# 목표를 매번 다시 적는다.
#   RWKV가 만든 언어 동역학을 복사하는 게 아니라, 현재 GLIM 58비트와 이전
#   이진 상태만으로 가장 단순하고 효율적인 GLIM 고유 언어 동역학을 만든다.
#
# 새 GLIM3_00 A→B→C→D 실험실에서 54개 후보와 2세대를 거쳐 선발된 단일식:
#   current GLIM frame
#     -> rotate7 XOR content, current-frame bind read
#     -> last edge event
#     -> rotate1 XOR ordered current/previous binding
#     -> exact binary frame at t-4
#     -> 290d fixed binary-state readout
#
# 질문: 기억만 하고 '그' 고정점으로 붕괴한 GLIM3_01과 달리, 이 사건 상태계는
# 1,000 update 안에 실제 한국어 문장 동역학을 만들고 GLIM2-1K 품질선에 접근하는가?
#
# 고정: GLIM2-1K의 corpus/vocab/50M data/공통 val/seq256/effective batch512/
#       seed/LR/label smoothing/250·500·1000 generation.
# 변경: RWKV time mixing만 제거. 6층 per-token semantic mixer는 parameter match용.
# 대조: GLIM2-1K BPC=3.9198, 실패한 GLIM3_01 BPC=4.7502/repeat=0.6838,
#       그리고 같은 체크포인트의 memory-off 평가.
# 조기중단: 500-step greedy가 repeat4/dominant/unique 중 2개 이상 붕괴선을 넘으면
#           즉시 EARLY_ATTRACTOR_REJECT. 1,000이나 2,000으로 연장하지 않는다.
# 판정: BPC<=4.1198, memory-off 대비 >=0.05 BPC 이득, 4gram repeat<=0.65,
#       반복입력 fixed-point 없음, params<=1.05x, finite gradient를 모두 만족해야 PASS.
# 경계: 통과해도 packed-XNOR, RWKV 우월, 장기 학습, bit-native backward는 미증명.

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
TRAIN_STEPS = 1_000
GEN_STEPS = (250, 500, 1_000)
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
FF_MULT = 6
FF_HIDDEN = HIDDEN * FF_MULT
STATE_FEATURES = 58 * 5
DELAY_STEPS = 4
DELAY_BUFFER = DELAY_STEPS + 1
LOGICAL_STATE_BITS = 699
INTEGER_CORE_OPS = 754

LR = 8e-4
WARMUP_STEPS = 500
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.1
MAX_GRAD_NORM = 1.0
DROPOUT = 0.1
LOGITS_CAP_GIB = 2.0

GLIM2_1K_BPC = 3.9198
FAILED_01_BPC = 4.7502
FAILED_01_REPEAT4 = 0.6838
BPC_GATE = GLIM2_1K_BPC + 0.20
MEMORY_BPC_GAIN_GATE = 0.05
REPEAT4_GATE = 0.65
PARAM_RATIO_GATE = 1.05
EARLY_REPEAT4_LINE = 0.60
EARLY_DOMINANT_LINE = 0.30
EARLY_UNIQUE_LINE = 0.10
FIXED_POINT_RUN_GATE = 8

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
# Fixed GLIM binary temporal state
# ---------------------------------------------------------------------------

class GLIMBinaryTemporalCore(nn.Module):
    """Fixed integer event state: rotate-XOR, last edge, rotate-XOR, t-4."""

    def __init__(self, frame_table: torch.Tensor):
        super().__init__()
        self.register_buffer("frame_table", frame_table.to(torch.int8))

    @staticmethod
    def _xor_update(state: torch.Tensor, source: torch.Tensor, rotation: int) -> torch.Tensor:
        if rotation:
            state = torch.roll(state, shifts=rotation, dims=-1)
        empty = state.eq(0)
        return torch.where(empty, source, state * source)

    def _step_frame(
        self,
        current: torch.Tensor,
        state: dict[str, torch.Tensor | int] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | int]]:
        batch = current.size(0)
        if state is None:
            previous = current
            xor_content = torch.zeros_like(current)
            last_edge = torch.zeros_like(current)
            xor_bound = torch.zeros_like(current)
            tape = torch.zeros(
                batch,
                DELAY_BUFFER,
                58,
                dtype=torch.int32,
                device=current.device,
            )
            pointer, filled = 0, 0
        else:
            previous = state["previous"]
            xor_content = state["xor_content"]
            last_edge = state["last_edge"]
            xor_bound = state["xor_bound"]
            tape = state["tape"]
            pointer = int(state["pointer"])
            filled = int(state["filled"])

        # The selected rule has base_write=1, so all three event banks update
        # every token. Delta and novelty were search coordinates but do not
        # change the active mask for XOR/last under this winning configuration.
        # The search implementation computes the edge source from the actual
        # current/previous comparison. On the first token previous=current, so
        # the first edge word is -current even though the write delta is active.
        edge_changed = current.ne(previous)
        edge = torch.where(edge_changed, current, -current)
        bound = current * torch.roll(previous, shifts=1, dims=-1)
        xor_content = self._xor_update(xor_content, current, rotation=7)
        last_edge = edge
        xor_bound = self._xor_update(xor_bound, bound, rotation=1)

        tape[:, pointer] = current
        delayed = (
            tape[:, (pointer - DELAY_STEPS) % DELAY_BUFFER]
            if filled >= DELAY_STEPS
            else torch.zeros_like(current)
        )
        # Bank 0 uses the selected bind read: bipolar multiply is XNOR sign bind.
        read_xor_content = xor_content * current
        features = torch.cat(
            (
                current.float(),
                read_xor_content.float(),
                last_edge.float(),
                xor_bound.float(),
                delayed.float(),
            ),
            dim=-1,
        )
        next_state = {
            "previous": current,
            "xor_content": xor_content,
            "last_edge": last_edge,
            "xor_bound": xor_bound,
            "tape": tape,
            "pointer": (pointer + 1) % DELAY_BUFFER,
            "filled": min(filled + 1, DELAY_BUFFER - 1),
        }
        return features, next_state

    @torch.no_grad()
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        frames = self.frame_table[ids].to(torch.int32)
        length = frames.size(1)
        state = None
        pieces = []
        for position in range(length):
            features, state = self._step_frame(frames[:, position], state)
            pieces.append(features)
        return torch.stack(pieces, dim=1)

    @torch.no_grad()
    def step(
        self,
        ids: torch.Tensor,
        state: dict[str, torch.Tensor | int] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | int]]:
        current = self.frame_table[ids].to(torch.int32)
        return self._step_frame(current, state)

    @torch.no_grad()
    def diagnostics(self, ids: torch.Tensor) -> dict[str, float]:
        features = self(ids)
        banks = [features[:, :, start : start + 58] for start in (58, 116, 174, 232)]
        motion = [
            float(torch.sign(bank[:, 1:]).ne(torch.sign(bank[:, :-1])).float().mean().item())
            for bank in banks
        ]

        state = None
        for position in range(ids.size(1)):
            _, state = self.step(ids[:1, position], state)
        repeated = ids[:1, -1]
        repeat_features = []
        for _ in range(32):
            item, state = self.step(repeated, state)
            repeat_features.append(torch.sign(item[:, 58:]))
        repeat_trace = torch.stack(repeat_features, dim=1)
        terminal_equal_run = 1
        for position in range(repeat_trace.size(1) - 1, 0, -1):
            if torch.equal(repeat_trace[:, position], repeat_trace[:, position - 1]):
                terminal_equal_run += 1
            else:
                break
        return {
            "xor_content_motion": motion[0],
            "last_edge_motion": motion[1],
            "xor_bound_motion": motion[2],
            "delay4_motion": motion[3],
            "delay4_nonzero": float(banks[3].ne(0).float().mean().item()),
            "repeat_terminal_equal_run": int(terminal_equal_run),
            "repeat_fixed_point_risk": bool(terminal_equal_run >= FIXED_POINT_RUN_GATE),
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


class GLIM3Model(nn.Module):
    def __init__(self, vocab_size: int, frame_table: torch.Tensor):
        super().__init__()
        self.temporal = GLIMBinaryTemporalCore(frame_table)
        self.input_proj = nn.Linear(58, HIDDEN)
        self.input_norm = nn.LayerNorm(HIDDEN)
        self.input_drop = nn.Dropout(DROPOUT)
        self.blocks = nn.ModuleList(SemanticBlock() for _ in range(N_LAYERS))
        self.head = nn.Linear(HIDDEN, vocab_size)

    def read_hidden(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.input_drop(self.input_norm(self.input_proj(features[:, :, :58])))
        for block in self.blocks:
            hidden = block(hidden, features)
        return hidden

    def forward(self, ids: torch.Tensor, memory_ablation: bool = False) -> torch.Tensor:
        features = self.temporal(ids)
        if memory_ablation:
            features = features.clone()
            features[:, :, 58:] = 0
        return self.head(self.read_hidden(features))

    def step_token(
        self,
        ids: torch.Tensor,
        state: dict[str, torch.Tensor | int] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | int]]:
        features, next_state = self.temporal.step(ids, state)
        features = features.unsqueeze(1)
        logits = self.head(self.read_hidden(features)).squeeze(1)
        return logits, next_state


def binarize_linears(model: nn.Module) -> tuple[int, int]:
    converted = 0
    binary_weights = 0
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
                binary_weights += child.weight.numel()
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
    fp32_error = float((full_fp32 - stepped_fp32).abs().max().item())
    fp32_scale = float(full_fp32.abs().max().item())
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
        amp_error = float((full_amp.float() - stepped_amp.float()).abs().max().item())
        amp_scale = float(full_amp.float().abs().max().item())
        amp_relative = amp_error / max(amp_scale, 1e-8)
        amp_mismatch = float(
            full_amp.argmax(dim=-1).ne(stepped_amp.argmax(dim=-1)).float().mean().item()
        )
    else:
        amp_error = fp32_error
        amp_relative = fp32_relative
        amp_mismatch = fp32_mismatch

    print(
        f"[VERIFY] core={core_error:.2e} | fp32={fp32_error:.2e} "
        f"rel={fp32_relative:.2e} mismatch={fp32_mismatch:.3%} | "
        f"AMP={amp_error:.2e} rel={amp_relative:.3%} mismatch={amp_mismatch:.3%}"
    )
    if core_error != 0 or fp32_relative > 1e-5 or fp32_mismatch != 0:
        raise AssertionError("binary core or FP32 training/generation algebra diverges")
    if amp_relative > 0.03 or amp_mismatch > 0.01:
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
        logits = model(ids)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), targets.reshape(-1))
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    if not math.isfinite(float(loss.item())) or not math.isfinite(float(gradient)):
        raise AssertionError("non-finite synthetic backward")
    diagnostics = model.temporal.diagnostics(ids[:1])
    if diagnostics["repeat_fixed_point_risk"]:
        raise AssertionError("selected event state reached the registered repeat fixed point")

    collapsed_suite = {
        "greedy": {prompt: prompt + "그" * GEN_TOKENS for prompt in PROMPTS}
    }
    diverse_pattern = "가나다라마바사아자차카타파하"
    diverse_suite = {
        "greedy": {
            prompt: prompt + (diverse_pattern * 9)[:GEN_TOKENS]
            for prompt in PROMPTS
        }
    }
    collapsed_metrics = greedy_collapse_metrics(collapsed_suite)
    diverse_metrics = greedy_collapse_metrics(diverse_suite)
    if not collapsed_metrics["collapse"] or diverse_metrics["collapse"]:
        raise AssertionError("500-step attractor gate counterexample failed")
    print(
        f"[SELF-TEST] loss={loss.item():.4f} grad={float(gradient):.4f} "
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
    train_starts = np.arange(0, val_start - SEQ_LEN - 1, TRAIN_STRIDE, dtype=np.int64)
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


def greedy_collapse_metrics(generation: dict) -> dict:
    continuations = [
        text[len(prompt) :]
        for prompt, text in generation["greedy"].items()
    ]
    mean_repeat = float(np.mean([repeat4(text) for text in continuations]))
    mean_dominant = float(np.mean([dominant_char_ratio(text) for text in continuations]))
    mean_unique = float(np.mean([unique_char_ratio(text) for text in continuations]))
    failed_lines = {
        "repeat4": mean_repeat >= EARLY_REPEAT4_LINE,
        "dominant": mean_dominant >= EARLY_DOMINANT_LINE,
        "unique": mean_unique <= EARLY_UNIQUE_LINE,
    }
    collapse = sum(bool(value) for value in failed_lines.values()) >= 2
    return {
        "repeat4": mean_repeat,
        "dominant_char_ratio": mean_dominant,
        "unique_char_ratio": mean_unique,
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
                print(f"[3-02-GEN/{step}/{mode}] {text}")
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
        min(EFFECTIVE_BATCH, cap_bytes // max(SEQ_LEN * vocab_size * bytes_per_logit, 1)),
    )
    accumulation = math.ceil(EFFECTIVE_BATCH / micro_batch)
    estimated_logits_gib = micro_batch * SEQ_LEN * vocab_size * bytes_per_logit / 1024**3
    print(
        f"[DEVICE] {DEVICE} AMP={USE_AMP} dtype={AMP_DTYPE} | "
        f"micro_batch={micro_batch} accumulation<={accumulation} "
        f"logits≈{estimated_logits_gib:.3f} GiB"
    )

    model = GLIM3Model(vocab_size, frame_table).to(DEVICE)
    converted, binary_weights = binarize_linears(model)
    total_params = sum(parameter.numel() for parameter in model.parameters())
    rwkv_binary_weights = rwkv_reference_binary_params(vocab_size)
    param_ratio = binary_weights / rwkv_binary_weights
    logical_state_bits = LOGICAL_STATE_BITS
    logical_state_bytes = math.ceil(logical_state_bits / 8)
    runtime_int32_bytes = (58 + 3 * 58 + DELAY_BUFFER * 58) * 4
    print(
        f"[MODEL] params={total_params:,} binary_linears={converted}/{binary_weights:,} "
        f"GLIM2-linear-ratio={param_ratio:.4f}"
    )
    print(
        f"[STATE] logical={logical_state_bits} bits ({logical_state_bytes} bytes)/stream | "
        f"current int32 simulator={runtime_int32_bytes:,} bytes/stream | "
        f"integer core ops={INTEGER_CORE_OPS}/tok | packed-XNOR executed=0"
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
        for offset in range(0, len(update_starts), micro_batch):
            part = update_starts[offset : offset + micro_batch]
            x, y = pack_batch(part, train_ids)
            fraction = len(part) / len(update_starts)
            with autocast_ctx():
                logits = model(x)
                loss = train_ce(logits, y)
            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"non-finite train loss at update {update}")
            update_raw += float(raw_ce(logits.detach().float(), y).item()) * fraction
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

        if update == 1 or update % LOG_EVERY == 0:
            print(
                f"[3-02-TRAIN] {update}/{TRAIN_STEPS} rawCE={update_raw:.4f} "
                f"BPC={update_raw / math.log(2):.4f} grad={gradient_value:.3f}"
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
            print(f"[3-02-MINI] step={update} CE={mini_ce:.4f} BPC={mini_bpc:.4f}")
            model.train()
        if update in GEN_STEPS:
            suite = generation_suite(
                model, update, char2idx, idx2char
            )
            generation_history[str(update)] = suite
            collapse_metrics = greedy_collapse_metrics(suite)
            generation_metrics_history[str(update)] = collapse_metrics
            print(
                f"[3-02-COLLAPSE/{update}] repeat4={collapse_metrics['repeat4']:.4f} "
                f"dominant={collapse_metrics['dominant_char_ratio']:.4f} "
                f"unique={collapse_metrics['unique_char_ratio']:.4f} "
                f"failed={collapse_metrics['failed_lines']} collapse={collapse_metrics['collapse']}"
            )
            if update == 500 and collapse_metrics["collapse"]:
                terminated_early = True
                early_stop_reason = "500-step greedy attractor matched at least two registered collapse lines"
                print(f"[3-02-EARLY-STOP] {early_stop_reason}")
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
    gradient_array = np.asarray(gradient_norms, dtype=np.float64)
    peak_gib = (
        torch.cuda.max_memory_allocated() / 1024**3 if DEVICE.type == "cuda" else 0.0
    )

    gates = {
        "bpc": final_bpc <= BPC_GATE,
        "memory_use": memory_bpc_gain >= MEMORY_BPC_GAIN_GATE,
        "repeat4": mean_repeat4 <= REPEAT4_GATE,
        "state_dynamics": not state_diagnostics["repeat_fixed_point_risk"],
        "beats_failed_01_bpc": final_bpc < FAILED_01_BPC,
        "beats_failed_01_repeat": mean_repeat4 < FAILED_01_REPEAT4,
        "no_early_attractor": not terminated_early,
        "parameter_match": param_ratio <= PARAM_RATIO_GATE,
        "finite_gradient": bool(np.isfinite(gradient_array).all()),
    }
    if terminated_early:
        verdict = "EARLY_ATTRACTOR_REJECT"
    elif all(gates.values()):
        verdict = "GLIM_EVENT_STATE_LANGUAGE_PASS"
    elif (
        final_bpc < FAILED_01_BPC
        and mean_repeat4 < FAILED_01_REPEAT4
        and memory_bpc_gain > 0
        and not state_diagnostics["repeat_fixed_point_risk"]
    ):
        verdict = "LANGUAGE_PARTIAL_BEATS_FAILED_01"
    else:
        verdict = "LANGUAGE_FAIL"

    result = {
        "experiment": "GLIM3_02_XOR_LAST_XOR_DELAY_EVENT_STATE",
        "operator_key": "c6465c1965c909af",
        "operator": {
            "banks": ["xor", "last", "xor", "delay"],
            "sources": ["content", "edge", "bound", "content"],
            "shifts": [2, 4, 6, 2],
            "rotations": [7, 0, 1, 7],
            "read_modes": ["bind", "raw", "raw", "raw"],
            "write": "1 + 1*bit_delta + 2*novelty, cap=3",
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
        "runtime_int32_state_bytes_per_stream": runtime_int32_bytes,
        "integer_core_ops_per_token": INTEGER_CORE_OPS,
        "executed_packed_xnor": 0,
        "equivalence_error": equivalence_error,
        "train_raw_ce_last": train_raw_ce[-1],
        "val_ce": final_ce,
        "bpc": final_bpc,
        "memory_off_bpc": ablated_bpc,
        "memory_bpc_gain": memory_bpc_gain,
        "greedy_repeat4": mean_repeat4,
        "greedy_dominant_char_ratio": mean_dominant,
        "greedy_unique_char_ratio": mean_unique,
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
            "A partial verdict does not authorize step extension or output-side repair."
        ),
    }

    results_path = args.save_dir / "glim3_02_results.json"
    checkpoint_path = args.save_dir / "glim3_02_checkpoint.pt"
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
    print("GLIM3 02 - XOR/LAST/XOR/DELAY EVENT-STATE LANGUAGE VERDICT")
    print("=" * 118)
    print(
        f"BPC={final_bpc:.4f} (gate {BPC_GATE:.4f}) | memory-off={ablated_bpc:.4f} "
        f"gain={memory_bpc_gain:+.4f} | greedy 4gram repeat={mean_repeat4:.4f} "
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
