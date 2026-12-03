#!/usr/bin/env python3
"""GLIM3 505 — GLIM60 바닐라 vs 선택적 이진 흑마법 + 반복수술 A/B.

한 번에 답할 질문은 하나다.

    GLIM60의 몸체를 버리지 않고 GLIM3에서 살아남은 재료를 보조기관으로
    붙이면, 같은 데이터/초기 몸체/배치/스텝에서 held-out BPC가 내려가는가?

A (vanilla60)
    58-bit GLIM input -> RWKV 6L H512, direct-w decay -> syllable softmax

B (black_magic)
    A와 같은 초기 몸체/직접 softmax
    + GLIM61 승자 log2(tau) decay
    + GLIM3_101식 4/16 XNOR relation + role-preserving assembly
    + GLIM3_503식 float-body sign seed transplant
    + direct syllable / cho-jung-jong dual output residual
    + rare-syllable factor boost (tokenization/BPC는 A와 완전히 동일)
    + t+2 MTP auxiliary loss
    + T256
    + repeated-context unlikelihood loss (처음부터 적용)
    + raw greedy와 repeat-guarded greedy를 동시에 생성해 눈속임 여부 분리

공정성 잠금
    - 같은 corpus split, vocabulary, batch starts, LR schedule, step 수
    - 공유 가능한 모든 backbone/head tensor는 A에서 B로 복사 후 exact assert
    - 각 step의 dropout seed도 A/B 동일
    - 매 100 step 같은 64개 고정 held-out 창의 BPC를 나란히 기록
    - 매 500 step 256창 정식 중간 BPC + 같은 prompt greedy 생성

주의
    - 이것은 50M scout다. 여기 숫자를 GLIM60 공식 2G BPC 2.91257과 비교하지 않는다.
    - B가 이겨도 어느 재료가 원인인지는 모른다. 승리 뒤 ablation한다.
    - 진짜 자소 토큰 낙하는 A와 tokenization/BPC 단위가 달라지므로 여기서는 쓰지
      않고, 동일 vocab 안에서 초중종 factor residual로 희귀 음절을 공유한다.

Colab:
    이 파일 전체를 셀 하나에 복붙해 실행한다. Drive mount 뒤 기본 설정으로
    즉시 학습한다.

빠른 점검:
    python GLIM3_505_REPEAT_SURGERY_COLAB.py self-test
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


EXPERIMENT = "GLIM3_505_BLACK_MAGIC_REPEAT_SURGERY_FROM_SCRATCH_V1"
COMPATIBLE_EXPERIMENTS = {EXPERIMENT}

# Scout defaults. CLI로 전부 덮어쓸 수 있다.
TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
MIN_FREQ = 5
SEQ_LEN = 256
BATCH_SIZE = 24
TOTAL_STEPS = 6_000
HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 64
LR = 8e-4
WEIGHT_DECAY = 0.01
LABEL_SMOOTH = 0.1
WARMUP_STEPS = 500
MIN_LR_RATIO = 0.1
MAX_GRAD_NORM = 1.0
SEED = 3504

BPC_EVERY = 100
LOG_EVERY = 50
STEP_PROBE_WINDOWS = 64
MILESTONE_WINDOWS = 256
GEN_EVERY = 500
GEN_NEW_CHARS = 96
GEN_PROMPTS = (
    "오늘 연구실에서 우리는",
    "인공지능이 긴 문맥을 기억하려면",
)

MTP_WEIGHT = 0.15
FACTOR_WEIGHT = 0.10
RARE_FREQ = 50
RARE_FACTOR_MULTIPLIER = 2.0
RELATION_HORIZONS = (4, 16)
REPEAT_WEIGHT = 0.10
REPEAT_CONTEXT = 4
REPEAT_HISTORY = 64
REPEAT_RAMP_STEPS = 500
DECODE_REPEAT_PENALTY = 1.12
NO_REPEAT_NGRAM = 8
UNK_ID = 0
STRUCT_DIM = 58

DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive/GLIM3_505")
DEFAULT_CORPUS = Path("/content/drive/MyDrive/korean_corpus.txt")


# -----------------------------------------------------------------------------
# GLIM58 codec
# -----------------------------------------------------------------------------

CHOSUNG_LIST = [
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]
JUNGSUNG_LIST = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ", "ㅙ",
    "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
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
    "ㅟ": "100111", "ㅠ": "10011001", "ㅡ": "10", "ㅢ": "1011",
    "ㅣ": "11",
}
_COMPOUND = {
    "ㄳ": ("ㄱ", "ㅅ"), "ㄵ": ("ㄴ", "ㅈ"), "ㄶ": ("ㄴ", "ㅎ"),
    "ㄺ": ("ㄹ", "ㄱ"), "ㄻ": ("ㄹ", "ㅁ"), "ㄼ": ("ㄹ", "ㅂ"),
    "ㄽ": ("ㄹ", "ㅅ"), "ㄾ": ("ㄹ", "ㅌ"), "ㄿ": ("ㄹ", "ㅍ"),
    "ㅀ": ("ㄹ", "ㅎ"), "ㅄ": ("ㅂ", "ㅅ"),
}
for _compound, (_left, _right) in _COMPOUND.items():
    CONSONANT_BITS[_compound] = CONSONANT_BITS[_left] + CONSONANT_BITS[_right]

CHO_LEN_BITS, CHO_SLOT = 5, 16
JUNG_LEN_BITS, JUNG_SLOT = 4, 10
JONG_LEN_BITS, JONG_SLOT = 5, 18
NONHANGUL_CP_BITS = 21


def split_hangul(char: str) -> tuple[int, int, int] | None:
    if len(char) != 1:
        return None
    code = ord(char) - 0xAC00
    if not 0 <= code <= 11171:
        return None
    return code // 588, (code % 588) // 28, code % 28


def bits58(char: str) -> list[float]:
    parts = split_hangul(char)
    if parts is None:
        if len(char) != 1:
            return [0.0] * STRUCT_DIM
        codepoint = min(ord(char), 0x10FFFF)
        encoded = (
            "0" * CHO_LEN_BITS
            + format(codepoint, f"0{NONHANGUL_CP_BITS}b")
            + "0" * (STRUCT_DIM - CHO_LEN_BITS - NONHANGUL_CP_BITS)
        )
        return [float(bit) for bit in encoded]

    cho_index, jung_index, jong_index = parts
    cho = CONSONANT_BITS[CHOSUNG_LIST[cho_index]]
    jung = VOWEL_BITS[JUNGSUNG_LIST[jung_index]]
    jong_char = JONGSUNG_LIST[jong_index]
    jong = CONSONANT_BITS[jong_char] if jong_char else ""
    encoded = (
        format(len(cho), f"0{CHO_LEN_BITS}b")
        + cho.ljust(CHO_SLOT, "0")
        + format(len(jung), f"0{JUNG_LEN_BITS}b")
        + jung.ljust(JUNG_SLOT, "0")
        + format(len(jong), f"0{JONG_LEN_BITS}b")
        + jong.ljust(JONG_SLOT, "0")
    )
    if len(encoded) != STRUCT_DIM:
        raise AssertionError(f"GLIM58 length mismatch: {len(encoded)}")
    return [float(bit) for bit in encoded]


def build_structure_table(chars: list[str]) -> torch.Tensor:
    return torch.tensor(
        [[0.0] * STRUCT_DIM] + [bits58(char) for char in chars],
        dtype=torch.float32,
    )


def build_factor_maps(
    chars: list[str], frequencies: np.ndarray, rare_frequency: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    vocab_size = len(chars) + 1
    cho = torch.full((vocab_size,), -1, dtype=torch.long)
    jung = torch.full((vocab_size,), -1, dtype=torch.long)
    jong = torch.full((vocab_size,), -1, dtype=torch.long)
    hangul = torch.zeros(vocab_size, dtype=torch.bool)
    rare_multiplier = torch.ones(vocab_size, dtype=torch.float32)
    for token_id, char in enumerate(chars, start=1):
        parts = split_hangul(char)
        if parts is None:
            continue
        cho[token_id], jung[token_id], jong[token_id] = parts
        hangul[token_id] = True
        if int(frequencies[token_id]) < rare_frequency:
            rare_multiplier[token_id] = RARE_FACTOR_MULTIPLIER
    return cho, jung, jong, hangul, rare_multiplier


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------


class GLIMProjection(nn.Module):
    def __init__(self, structure_table: torch.Tensor, hidden: int, dropout: float):
        super().__init__()
        self.register_buffer("struct_table", structure_table.detach().clone())
        self.net = nn.Sequential(
            nn.Linear(int(structure_table.shape[1]), hidden),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.net(self.struct_table[token_ids])


class RWKVTimeMixing(nn.Module):
    def __init__(
        self,
        hidden: int,
        decay_mode: str,
        seq_len: int,
        scan_chunk: int,
    ) -> None:
        super().__init__()
        if decay_mode not in {"w", "s"}:
            raise ValueError(decay_mode)
        self.hidden = hidden
        self.decay_mode = decay_mode
        self.seq_len = seq_len
        self.scan_chunk = max(1, int(scan_chunk))
        self.decay_w_max = -math.log(2.0) / float(seq_len)

        self.mu_r = nn.Parameter(torch.full((hidden,), 0.5))
        self.mu_k = nn.Parameter(torch.full((hidden,), 0.5))
        self.mu_v = nn.Parameter(torch.full((hidden,), 0.5))
        self.W_r = nn.Linear(hidden, hidden, bias=False)
        self.W_k = nn.Linear(hidden, hidden, bias=False)
        self.W_v = nn.Linear(hidden, hidden, bias=False)
        self.W_o = nn.Linear(hidden, hidden, bias=False)
        if decay_mode == "w":
            self.w = nn.Parameter(torch.full((hidden,), -0.5))
        else:
            self.s = nn.Parameter(
                torch.linspace(0.0, math.log2(float(seq_len)), hidden)
            )

    def effective_w(self) -> torch.Tensor:
        if self.decay_mode == "w":
            raw = self.w
        else:
            raw = -math.log(2.0) / torch.pow(2.0, self.s)
        return torch.clamp(raw, max=self.decay_w_max)

    @staticmethod
    def scan(
        state: torch.Tensor, updates: torch.Tensor, decay: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, length, hidden = updates.shape
        steps = torch.arange(length, device=updates.device, dtype=updates.dtype)
        decay_view = decay.view(1, 1, hidden)
        powers = torch.pow(decay_view, steps.view(1, length, 1))
        inverse = torch.pow(decay_view, -steps.view(1, length, 1))
        cumulative = torch.cumsum(updates * inverse, dim=1)
        shifted = torch.cat(
            [torch.zeros_like(cumulative[:, :1]), cumulative[:, :-1]], dim=1
        )
        before = state.unsqueeze(1) * powers + shifted * powers
        after = (
            state * torch.pow(decay, length).view(1, hidden)
            + cumulative[:, -1] * powers[:, -1]
        )
        return before, after

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, hidden = x.shape
        previous = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
        mix_r = torch.sigmoid(self.mu_r)
        mix_k = torch.sigmoid(self.mu_k)
        mix_v = torch.sigmoid(self.mu_v)
        r = torch.sigmoid(
            self.W_r(mix_r * x + (1.0 - mix_r) * previous)
        )
        k = self.W_k(mix_k * x + (1.0 - mix_k) * previous)
        v = self.W_v(mix_v * x + (1.0 - mix_v) * previous)

        work_dtype = (
            torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        )
        effective_w = self.effective_w().to(work_dtype)
        decay = torch.exp(effective_w)
        weight = torch.exp(
            torch.clamp(effective_w.view(1, 1, hidden) + k.to(work_dtype), max=30.0)
        )
        weighted_value = weight * v.to(work_dtype)

        numerator = torch.zeros(batch, hidden, device=x.device, dtype=work_dtype)
        denominator = torch.zeros_like(numerator)
        memory = torch.empty(
            batch, length, hidden, device=x.device, dtype=work_dtype
        )
        for left in range(0, length, self.scan_chunk):
            right = min(left + self.scan_chunk, length)
            value_chunk = weighted_value[:, left:right]
            weight_chunk = weight[:, left:right]
            numerator_before, numerator = self.scan(
                numerator, value_chunk, decay
            )
            denominator_before, denominator = self.scan(
                denominator, weight_chunk, decay
            )
            memory[:, left:right] = (
                numerator_before + value_chunk
            ) / (denominator_before + weight_chunk + 1e-8)
        return self.W_o((r.to(work_dtype) * memory).to(x.dtype))


class RWKVBlock(nn.Module):
    def __init__(
        self,
        hidden: int,
        dropout: float,
        decay_mode: str,
        seq_len: int,
        scan_chunk: int,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.tm = RWKVTimeMixing(hidden, decay_mode, seq_len, scan_chunk)
        self.cm = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.tm(self.ln1(x)))
        return x + self.drop(self.cm(self.ln2(x)))


class GLIMBackbone(nn.Module):
    def __init__(
        self,
        structure_table: torch.Tensor,
        hidden: int,
        layers: int,
        dropout: float,
        decay_mode: str,
        seq_len: int,
        scan_chunk: int,
    ) -> None:
        super().__init__()
        self.hidden = hidden
        self.seq_len = seq_len
        self.projection = GLIMProjection(structure_table, hidden, dropout)
        self.blocks = nn.ModuleList(
            [
                RWKVBlock(
                    hidden, dropout, decay_mode, seq_len, scan_chunk
                )
                for _ in range(layers)
            ]
        )
        self.head = nn.Linear(hidden, int(structure_table.shape[0]))

    def hidden_states(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.projection(token_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return hidden

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden_states(token_ids))


def hard_sign_ste(tensor: torch.Tensor) -> torch.Tensor:
    soft = torch.tanh(tensor)
    hard = torch.where(tensor >= 0, torch.ones_like(tensor), -torch.ones_like(tensor))
    return hard.detach() - soft.detach() + soft


class BinaryLinearSTE(nn.Module):
    """훈련은 float shadow, forward는 sign weight. 실제 packed 속도 주장은 안 한다."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = hard_sign_ste(self.weight) / math.sqrt(float(self.in_features))
        return F.linear(x, weight, self.bias)


class XNORRoleAssembly(nn.Module):
    """현재/기억 역할과 XNOR 관계를 압축 전 분리해 보존한다."""

    def __init__(self, hidden: int, horizons: tuple[int, ...]) -> None:
        super().__init__()
        if tuple(horizons) != (4, 16):
            raise ValueError("GLIM3_505 locks the registered 4/16 horizons")
        self.hidden = hidden
        self.horizons = tuple(horizons)
        # current | remembered4 | XNOR4 | remembered16 | XNOR16
        self.projection = BinaryLinearSTE(hidden * 5, hidden)

    @staticmethod
    def shifted(x: torch.Tensor, lag: int) -> torch.Tensor:
        if lag >= x.shape[1]:
            return torch.zeros_like(x)
        prefix = torch.zeros_like(x[:, :lag])
        return torch.cat([prefix, x[:, :-lag]], dim=1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        current = hard_sign_ste(hidden)
        remembered4 = self.shifted(current, 4)
        remembered16 = self.shifted(current, 16)
        features = torch.cat(
            [
                current,
                remembered4,
                current * remembered4,
                remembered16,
                current * remembered16,
            ],
            dim=-1,
        )
        return self.projection(features)


class HangulFactorHead(nn.Module):
    def __init__(
        self,
        hidden: int,
        cho_map: torch.Tensor,
        jung_map: torch.Tensor,
        jong_map: torch.Tensor,
        hangul_mask: torch.Tensor,
        rare_multiplier: torch.Tensor,
    ) -> None:
        super().__init__()
        self.cho_head = nn.Linear(hidden, 19)
        self.jung_head = nn.Linear(hidden, 21)
        self.jong_head = nn.Linear(hidden, 28)
        self.register_buffer("cho_map", cho_map.clone())
        self.register_buffer("jung_map", jung_map.clone())
        self.register_buffer("jong_map", jong_map.clone())
        self.register_buffer("hangul_mask", hangul_mask.clone())
        self.register_buffer("rare_multiplier", rare_multiplier.clone())

    def vocab_scores(self, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
        cho_logits = self.cho_head(hidden)
        jung_logits = self.jung_head(hidden)
        jong_logits = self.jong_head(hidden)
        cho_index = self.cho_map.clamp_min(0)
        jung_index = self.jung_map.clamp_min(0)
        jong_index = self.jong_map.clamp_min(0)
        scores = (
            cho_logits.index_select(-1, cho_index)
            + jung_logits.index_select(-1, jung_index)
            + jong_logits.index_select(-1, jong_index)
        )
        mask = self.hangul_mask.to(scores.dtype).view(1, 1, -1)
        multiplier = self.rare_multiplier.to(scores.dtype).view(1, 1, -1)
        scores = scores * mask * multiplier
        hangul_count = mask.sum().clamp_min(1.0)
        mean = scores.sum(dim=-1, keepdim=True) / hangul_count
        scores = (scores - mean) * mask
        return scores, cho_logits, jung_logits, jong_logits

    def component_loss(
        self,
        cho_logits: torch.Tensor,
        jung_logits: torch.Tensor,
        jong_logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        cho_target = self.cho_map[targets]
        jung_target = self.jung_map[targets]
        jong_target = self.jong_map[targets]
        valid = cho_target >= 0
        if not bool(valid.any()):
            return cho_logits.sum() * 0.0
        return (
            F.cross_entropy(cho_logits[valid], cho_target[valid])
            + F.cross_entropy(jung_logits[valid], jung_target[valid])
            + F.cross_entropy(jong_logits[valid], jong_target[valid])
        ) / 3.0


class BlackMagicGLIM(GLIMBackbone):
    def __init__(
        self,
        structure_table: torch.Tensor,
        factor_maps: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        hidden: int,
        layers: int,
        dropout: float,
        seq_len: int,
        scan_chunk: int,
    ) -> None:
        super().__init__(
            structure_table,
            hidden,
            layers,
            dropout,
            decay_mode="s",
            seq_len=seq_len,
            scan_chunk=scan_chunk,
        )
        self.relation = XNORRoleAssembly(hidden, RELATION_HORIZONS)
        self.factor = HangulFactorHead(hidden, *factor_maps)
        self.mtp2_head = nn.Linear(hidden, int(structure_table.shape[0]))
        # Exact zero: direct output starts unpolluted. Auxiliary losses train the organs.
        self.relation_gate = nn.Parameter(torch.tensor(0.0))
        self.factor_gate = nn.Parameter(torch.tensor(0.0))

    def forward(
        self, token_ids: torch.Tensor, return_aux: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        hidden = self.hidden_states(token_ids)
        relation = self.relation(hidden)
        assembled = hidden + torch.tanh(self.relation_gate) * relation
        direct_logits = self.head(assembled)
        factor_scores, cho, jung, jong = self.factor.vocab_scores(assembled)
        logits = direct_logits + torch.tanh(self.factor_gate) * factor_scores
        if not return_aux:
            return logits
        return {
            "logits": logits,
            "direct_logits": direct_logits,
            "factor_scores": factor_scores,
            "cho_logits": cho,
            "jung_logits": jung,
            "jong_logits": jong,
            "mtp2_logits": self.mtp2_head(assembled),
        }


def copy_shared_initialization(
    vanilla: GLIMBackbone, hybrid: BlackMagicGLIM
) -> dict[str, float | int]:
    source = vanilla.state_dict()
    target = hybrid.state_dict()
    copied = 0
    for key, value in source.items():
        if key in target and target[key].shape == value.shape:
            target[key] = value.detach().clone()
            copied += 1
    hybrid.load_state_dict(target, strict=True)

    # 503식 seed transplant: extra heads are seeded from the learned geometry of
    # the identical float body, not random binary scratch.
    with torch.no_grad():
        donor = vanilla.blocks[-1].tm.W_o.weight.detach()
        hybrid.relation.projection.weight.copy_(donor.repeat(1, 5))
        hybrid.relation.projection.bias.zero_()
        hybrid.mtp2_head.weight.copy_(vanilla.head.weight)
        hybrid.mtp2_head.bias.copy_(vanilla.head.bias)

        direct_weight = vanilla.head.weight.detach()
        direct_bias = vanilla.head.bias.detach()
        for component_head, component_map, component_count in (
            (hybrid.factor.cho_head, hybrid.factor.cho_map, 19),
            (hybrid.factor.jung_head, hybrid.factor.jung_map, 21),
            (hybrid.factor.jong_head, hybrid.factor.jong_map, 28),
        ):
            for component in range(component_count):
                members = component_map == component
                if bool(members.any()):
                    component_head.weight[component].copy_(
                        direct_weight[members].mean(dim=0)
                    )
                    component_head.bias[component].copy_(direct_bias[members].mean())

    max_abs = 0.0
    checked = 0
    hybrid_state = hybrid.state_dict()
    for key, value in source.items():
        if key.endswith(".tm.w"):
            continue
        if key in hybrid_state and hybrid_state[key].shape == value.shape:
            max_abs = max(
                max_abs,
                float((value - hybrid_state[key].cpu()).abs().max()),
            )
            checked += 1
    if max_abs != 0.0:
        raise AssertionError(f"shared initialization mismatch: {max_abs}")
    return {"copied_tensors": copied, "checked_tensors": checked, "max_abs": max_abs}


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class DataConfig:
    corpus: str
    train_chars: int
    val_chars: int
    min_freq: int


@dataclass
class DataBundle:
    train_ids: np.ndarray
    val_ids: np.ndarray
    chars: list[str]
    frequencies: np.ndarray
    corpus_prefix_sha256: str


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_exact_prefix(path: Path, character_count: int) -> str:
    pieces: list[str] = []
    collected = 0
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        while collected < character_count:
            piece = handle.read(min(8_000_000, character_count - collected))
            if not piece:
                break
            pieces.append(piece)
            collected += len(piece)
    text = "".join(pieces)
    if len(text) < character_count:
        raise RuntimeError(
            f"corpus too short: need={character_count:,}, got={len(text):,}"
        )
    return text


def load_or_build_data(args: argparse.Namespace) -> DataBundle:
    corpus_path = Path(args.corpus)
    if not corpus_path.is_file():
        raise FileNotFoundError(corpus_path)
    cache_path = Path(args.cache)
    config = DataConfig(
        corpus=str(corpus_path.resolve()),
        train_chars=args.train_chars,
        val_chars=args.val_chars,
        min_freq=args.min_freq,
    )
    config_json = json.dumps(asdict(config), ensure_ascii=False, sort_keys=True)
    if cache_path.is_file() and not args.rebuild_cache:
        cached = np.load(cache_path, allow_pickle=True)
        cached_config = str(cached["config"].item())
        if cached_config == config_json:
            print(f"[CACHE] hit {cache_path}")
            return DataBundle(
                train_ids=cached["train_ids"],
                val_ids=cached["val_ids"],
                chars=list(cached["chars"]),
                frequencies=cached["frequencies"],
                corpus_prefix_sha256=str(cached["corpus_prefix_sha256"].item()),
            )
        print("[CACHE] config mismatch; rebuilding")

    required = args.train_chars + args.val_chars + args.seq_len + 2
    print(f"[DATA] reading {required:,} chars from {corpus_path}")
    text = read_exact_prefix(corpus_path, required)
    train_text = text[: args.train_chars]
    val_text = text[args.train_chars : args.train_chars + args.val_chars + args.seq_len + 2]
    counts = collections.Counter(train_text)
    chars = sorted(char for char, count in counts.items() if count >= args.min_freq)
    char_to_id = {char: index for index, char in enumerate(chars, start=1)}
    train_ids = np.fromiter(
        (char_to_id.get(char, UNK_ID) for char in train_text),
        dtype=np.int32,
        count=len(train_text),
    )
    val_ids = np.fromiter(
        (char_to_id.get(char, UNK_ID) for char in val_text),
        dtype=np.int32,
        count=len(val_text),
    )
    frequencies = np.zeros(len(chars) + 1, dtype=np.int64)
    for token_id, char in enumerate(chars, start=1):
        frequencies[token_id] = counts[char]
    prefix_sha = sha256_text(text)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        config=np.asarray(config_json),
        train_ids=train_ids,
        val_ids=val_ids,
        chars=np.asarray(chars),
        frequencies=frequencies,
        corpus_prefix_sha256=np.asarray(prefix_sha),
    )
    print(
        f"[CACHE] wrote {cache_path} vocab={len(chars)+1:,} "
        f"train_unk={(train_ids == 0).mean():.7%} val_unk={(val_ids == 0).mean():.7%}"
    )
    return DataBundle(train_ids, val_ids, chars, frequencies, prefix_sha)


def make_training_schedule(
    train_length: int, seq_len: int, batch_size: int, steps: int, seed: int
) -> np.ndarray:
    starts = np.arange(0, train_length - seq_len - 2, seq_len, dtype=np.int64)
    if len(starts) == 0:
        raise ValueError("training corpus is shorter than one sequence")
    rng = np.random.default_rng(seed)
    needed = batch_size * steps
    pieces = []
    collected = 0
    while collected < needed:
        shuffled = rng.permutation(starts)
        pieces.append(shuffled)
        collected += len(shuffled)
    return np.concatenate(pieces)[:needed].reshape(steps, batch_size)


def fixed_validation_starts(
    val_length: int, seq_len: int, windows: int
) -> np.ndarray:
    maximum = val_length - seq_len - 2
    if maximum < 0:
        raise ValueError("validation corpus is too short")
    count = min(windows, maximum + 1)
    return np.linspace(0, maximum, num=count, dtype=np.int64)


def pack_batch(
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    offsets = np.arange(seq_len, dtype=np.int64)[None, :]
    index = starts[:, None] + offsets
    x = torch.from_numpy(ids[index].astype(np.int64, copy=False)).to(device)
    y1 = torch.from_numpy(ids[index + 1].astype(np.int64, copy=False)).to(device)
    y2 = torch.from_numpy(ids[index + 2].astype(np.int64, copy=False)).to(device)
    return x, y1, y2


# -----------------------------------------------------------------------------
# Training/evaluation
# -----------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_step_dropout_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_context(device: torch.device, amp_dtype: torch.dtype):
    if device.type != "cuda":
        return torch.autocast(device_type="cpu", enabled=False)
    return torch.autocast(device_type="cuda", dtype=amp_dtype)


def logits_from(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    output = model(x)
    if isinstance(output, dict):
        return output["logits"]
    return output


@torch.inference_mode()
def evaluate_bpc(
    model: nn.Module,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    eval_batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, float | int]:
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    correct = 0
    tokens = 0
    for left in range(0, len(starts), eval_batch_size):
        batch_starts = starts[left : left + eval_batch_size]
        x, y1, _ = pack_batch(ids, batch_starts, seq_len, device)
        with autocast_context(device, amp_dtype):
            logits = logits_from(model, x)
        loss_sum += float(
            F.cross_entropy(
                logits.float().transpose(1, 2), y1, reduction="sum"
            )
        )
        correct += int((logits.argmax(dim=-1) == y1).sum())
        tokens += int(y1.numel())
    if was_training:
        model.train()
    ce = loss_sum / max(tokens, 1)
    return {
        "windows": int(len(starts)),
        "tokens": tokens,
        "ce": ce,
        "bpc": ce / math.log(2.0),
        "accuracy": correct / max(tokens, 1),
    }


def component_auxiliary_loss(
    model: BlackMagicGLIM,
    outputs: dict[str, torch.Tensor],
    targets: torch.Tensor,
) -> torch.Tensor:
    return model.factor.component_loss(
        outputs["cho_logits"],
        outputs["jung_logits"],
        outputs["jong_logits"],
        targets,
    )


def repeated_context_unlikelihood_loss(
    logits: torch.Tensor,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    context_size: int,
    history: int,
) -> tuple[torch.Tensor, int]:
    """같은 문자문맥 뒤에 과거와 똑같은 오답을 또 내는 확률만 누른다.

    정답 token은 negative에서 제외하므로 일반 CE와 정면충돌하지 않는다.
    """
    if context_size <= 0 or history <= 0 or inputs.shape[1] <= context_size:
        return logits.sum() * 0.0, 0
    contexts = inputs.unfold(1, context_size, 1)
    context_count = int(contexts.shape[1])
    maximum_lag = min(int(history), context_count - 1)
    if maximum_lag < context_size:
        return logits.sum() * 0.0, 0

    probabilities = torch.softmax(logits.float(), dim=-1)
    loss_sum = logits.sum() * 0.0
    negative_count = 0
    for lag in range(context_size, maximum_lag + 1):
        pair_count = context_count - lag
        current_context = contexts[:, lag:]
        previous_context = contexts[:, :pair_count]
        matched = (current_context == previous_context).all(dim=-1)
        if not bool(matched.any()):
            continue

        first_position = context_size - 1 + lag
        last_position = first_position + pair_count
        # Previous context starting at i was followed by inputs[i + context_size].
        negative_token = inputs[:, context_size : context_size + pair_count]
        actual_token = targets[:, first_position:last_position]
        valid = matched & (negative_token != actual_token)
        count = int(valid.sum())
        if count == 0:
            continue
        negative_probability = probabilities[
            :, first_position:last_position
        ].gather(-1, negative_token.unsqueeze(-1)).squeeze(-1)
        penalty = -torch.log1p(-negative_probability.clamp(max=1.0 - 1e-6))
        loss_sum = loss_sum + penalty[valid].sum()
        negative_count += count
    if negative_count == 0:
        return logits.sum() * 0.0, 0
    return loss_sum / negative_count, negative_count


def train_vanilla_step(
    model: GLIMBackbone,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    x: torch.Tensor,
    y1: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with autocast_context(device, amp_dtype):
        logits = model(x)
        loss = F.cross_entropy(
            logits.transpose(1, 2), y1, label_smoothing=args.label_smoothing
        )
    metric_ce = F.cross_entropy(
        logits.detach().float().transpose(1, 2), y1
    )
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    return {
        "loss": float(loss.detach()),
        "train_bpc": float(metric_ce) / math.log(2.0),
        "grad_norm": float(grad_norm),
    }


def train_hybrid_step(
    model: BlackMagicGLIM,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    x: torch.Tensor,
    y1: torch.Tensor,
    y2: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype,
    effective_repeat_weight: float,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with autocast_context(device, amp_dtype):
        outputs = model(x, return_aux=True)
        primary = F.cross_entropy(
            outputs["logits"].transpose(1, 2),
            y1,
            label_smoothing=args.label_smoothing,
        )
        mtp = F.cross_entropy(outputs["mtp2_logits"].transpose(1, 2), y2)
        factor = component_auxiliary_loss(model, outputs, y1)
        repeat, repeat_negatives = repeated_context_unlikelihood_loss(
            outputs["logits"],
            x,
            y1,
            args.repeat_context,
            args.repeat_history,
        )
        loss = (
            primary
            + args.mtp_weight * mtp
            + args.factor_weight * factor
            + effective_repeat_weight * repeat
        )
    metric_ce = F.cross_entropy(
        outputs["logits"].detach().float().transpose(1, 2), y1
    )
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    return {
        "loss": float(loss.detach()),
        "primary_loss": float(primary.detach()),
        "mtp_loss": float(mtp.detach()),
        "factor_loss": float(factor.detach()),
        "repeat_loss": float(repeat.detach()),
        "repeat_negatives": float(repeat_negatives),
        "repeat_weight": float(effective_repeat_weight),
        "train_bpc": float(metric_ce) / math.log(2.0),
        "grad_norm": float(grad_norm),
        "relation_gate": float(torch.tanh(model.relation_gate.detach())),
        "factor_gate": float(torch.tanh(model.factor_gate.detach())),
    }


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    steps: int,
    warmup_steps: int,
    minimum_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return max(1, step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


@torch.inference_mode()
def generate_greedy(
    model: nn.Module,
    prompt: str,
    chars: list[str],
    seq_len: int,
    max_new: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    repeat_penalty: float = 1.0,
    no_repeat_ngram: int = 0,
    repeat_window: int = 64,
) -> str:
    was_training = model.training
    model.eval()
    char_to_id = {char: index for index, char in enumerate(chars, start=1)}
    id_to_char = {index: char for index, char in enumerate(chars, start=1)}
    token_ids = [char_to_id.get(char, UNK_ID) for char in prompt] or [UNK_ID]
    generated: list[str] = []
    for _ in range(max_new):
        context = token_ids[-seq_len:]
        x = torch.tensor([context], dtype=torch.long, device=device)
        with autocast_context(device, amp_dtype):
            logits = logits_from(model, x)
        scores = logits[0, -1].float().clone()
        if repeat_penalty > 1.0:
            for token_id in set(token_ids[-repeat_window:]):
                if scores[token_id] >= 0:
                    scores[token_id] /= repeat_penalty
                else:
                    scores[token_id] *= repeat_penalty
        if no_repeat_ngram > 1 and len(token_ids) >= no_repeat_ngram - 1:
            prefix = token_ids[-(no_repeat_ngram - 1) :]
            banned: set[int] = set()
            limit = len(token_ids) - no_repeat_ngram + 1
            for start in range(max(0, limit)):
                if token_ids[start : start + no_repeat_ngram - 1] == prefix:
                    banned.add(token_ids[start + no_repeat_ngram - 1])
            if banned and len(banned) < scores.numel():
                scores[list(banned)] = -torch.inf
        next_id = int(scores.argmax())
        token_ids.append(next_id)
        generated.append(id_to_char.get(next_id, "□"))
    if was_training:
        model.train()
    return prompt + "".join(generated)


def repetition_metrics(text: str) -> dict[str, float]:
    def rate(n: int) -> float:
        total = max(0, len(text) - n + 1)
        if total == 0:
            return 0.0
        grams = [text[index : index + n] for index in range(total)]
        return 1.0 - len(set(grams)) / total

    return {"repeat4": rate(4), "repeat8": rate(8)}


def decay_report(model: GLIMBackbone) -> dict[str, float]:
    half_lives = []
    for block in model.blocks:
        effective_w = block.tm.effective_w().detach().float().cpu()
        half_lives.append(-math.log(2.0) / effective_w)
    values = torch.cat(half_lives)
    return {
        "median": float(values.median()),
        "frac_lt2": float((values < 2.0).float().mean()),
        "frac_5_50": float(((values >= 5.0) & (values <= 50.0)).float().mean()),
        "maximum": float(values.max()),
    }


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def atomic_json_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def milestone(
    step: int,
    vanilla: GLIMBackbone,
    hybrid: BlackMagicGLIM,
    data: DataBundle,
    full_starts: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    vanilla_metrics = evaluate_bpc(
        vanilla,
        data.val_ids,
        full_starts,
        args.seq_len,
        args.eval_batch_size,
        device,
        amp_dtype,
    )
    hybrid_metrics = evaluate_bpc(
        hybrid,
        data.val_ids,
        full_starts,
        args.seq_len,
        args.eval_batch_size,
        device,
        amp_dtype,
    )
    generations = []
    for prompt in GEN_PROMPTS:
        vanilla_text = generate_greedy(
            vanilla,
            prompt,
            data.chars,
            args.seq_len,
            args.gen_new_chars,
            device,
            amp_dtype,
        )
        hybrid_raw_text = generate_greedy(
            hybrid,
            prompt,
            data.chars,
            args.seq_len,
            args.gen_new_chars,
            device,
            amp_dtype,
        )
        hybrid_fixed_text = generate_greedy(
            hybrid,
            prompt,
            data.chars,
            args.seq_len,
            args.gen_new_chars,
            device,
            amp_dtype,
            repeat_penalty=args.decode_repeat_penalty,
            no_repeat_ngram=args.no_repeat_ngram,
        )
        generations.append(
            {
                "prompt": prompt,
                "vanilla": vanilla_text,
                "black_magic_raw": hybrid_raw_text,
                "black_magic": hybrid_fixed_text,
                "repetition": {
                    "vanilla": repetition_metrics(vanilla_text),
                    "black_magic_raw": repetition_metrics(hybrid_raw_text),
                    "black_magic": repetition_metrics(hybrid_fixed_text),
                },
            }
        )
    repeat4_vanilla = float(
        np.mean([item["repetition"]["vanilla"]["repeat4"] for item in generations])
    )
    repeat4_hybrid_raw = float(
        np.mean(
            [
                item["repetition"]["black_magic_raw"]["repeat4"]
                for item in generations
            ]
        )
    )
    repeat4_hybrid_fixed = float(
        np.mean(
            [item["repetition"]["black_magic"]["repeat4"] for item in generations]
        )
    )
    record = {
        "step": step,
        "vanilla": vanilla_metrics,
        "black_magic": hybrid_metrics,
        "bpc_gain_black_magic": float(
            vanilla_metrics["bpc"] - hybrid_metrics["bpc"]
        ),
        "generations": generations,
        "repeat4": {
            "vanilla": repeat4_vanilla,
            "black_magic_raw": repeat4_hybrid_raw,
            "black_magic": repeat4_hybrid_fixed,
        },
        "decay": {
            "vanilla": decay_report(vanilla),
            "black_magic": decay_report(hybrid),
        },
        "gates": {
            "relation": float(torch.tanh(hybrid.relation_gate.detach()).cpu()),
            "factor": float(torch.tanh(hybrid.factor_gate.detach()).cpu()),
        },
    }
    print(
        f"\n[MILESTONE {step}] vanilla={vanilla_metrics['bpc']:.5f} "
        f"black_magic={hybrid_metrics['bpc']:.5f} "
        f"gain={record['bpc_gain_black_magic']:+.5f}"
    )
    for item in generations:
        print(f"[GEN/{step}/A] {item['vanilla']}")
        print(f"[GEN/{step}/B-RAW] {item['black_magic_raw']}")
        print(f"[GEN/{step}/B-FIX] {item['black_magic']}")
    print(
        f"[REPEAT4/{step}] A={repeat4_vanilla:.4f} "
        f"B-RAW={repeat4_hybrid_raw:.4f} B-FIX={repeat4_hybrid_fixed:.4f}"
    )
    return record


def mount_drive_if_needed(paths: Iterable[Path]) -> None:
    if not any(str(path).startswith("/content/drive/") for path in paths):
        return
    try:
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive")
    except ImportError:
        pass


def run_train(args: argparse.Namespace) -> None:
    if args.bpc_every <= 0 or args.log_every <= 0 or args.gen_every <= 0:
        raise ValueError("log/BPC/generation intervals must be positive")
    if args.repeat_context <= 0 or args.repeat_history < args.repeat_context:
        raise ValueError("repeat history must cover the repeated-context width")
    if args.repeat_weight < 0 or args.decode_repeat_penalty < 1.0:
        raise ValueError("invalid repetition surgery strength")
    paths = [
        Path(args.corpus),
        Path(args.cache),
        Path(args.latest),
        Path(args.output),
        Path(args.results),
    ]
    mount_drive_if_needed(paths)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("training requires CUDA; --allow-cpu is only for tiny debugging")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    seed_everything(args.seed)
    data = load_or_build_data(args)
    structure_table = build_structure_table(data.chars)
    factor_maps = build_factor_maps(
        data.chars, data.frequencies, args.rare_frequency
    )

    seed_everything(args.seed)
    vanilla = GLIMBackbone(
        structure_table,
        args.hidden,
        args.layers,
        args.dropout,
        decay_mode="w",
        seq_len=args.seq_len,
        scan_chunk=args.scan_chunk,
    )
    seed_everything(args.seed)
    hybrid = BlackMagicGLIM(
        structure_table,
        factor_maps,
        args.hidden,
        args.layers,
        args.dropout,
        args.seq_len,
        args.scan_chunk,
    )
    initialization_audit = copy_shared_initialization(vanilla, hybrid)
    vanilla.to(device)
    hybrid.to(device)

    vanilla_optimizer = torch.optim.AdamW(
        vanilla.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    hybrid_optimizer = torch.optim.AdamW(
        hybrid.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    vanilla_scheduler = make_scheduler(
        vanilla_optimizer, args.steps, args.warmup_steps, args.min_lr_ratio
    )
    hybrid_scheduler = make_scheduler(
        hybrid_optimizer, args.steps, args.warmup_steps, args.min_lr_ratio
    )
    scaler_enabled = device.type == "cuda" and amp_dtype == torch.float16
    vanilla_scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    hybrid_scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

    schedule = make_training_schedule(
        len(data.train_ids),
        args.seq_len,
        args.batch_size,
        args.steps,
        args.seed + 1,
    )
    probe_starts = fixed_validation_starts(
        len(data.val_ids), args.seq_len, args.step_probe_windows
    )
    full_starts = fixed_validation_starts(
        len(data.val_ids), args.seq_len, args.milestone_windows
    )

    latest_path = Path(args.latest)
    output_path = Path(args.output)
    results_path = Path(args.results)
    start_step = 0
    curve: list[dict[str, Any]] = []
    milestones: list[dict[str, Any]] = []
    elapsed_before = 0.0
    resumed_experiment: str | None = None
    surgery_start_step = 0

    if latest_path.is_file() and not args.fresh:
        payload = torch.load(latest_path, map_location=device, weights_only=False)
        resumed_experiment = str(payload.get("experiment"))
        if resumed_experiment not in COMPATIBLE_EXPERIMENTS:
            raise RuntimeError("latest checkpoint belongs to another experiment")
        if payload["config"]["corpus_prefix_sha256"] != data.corpus_prefix_sha256:
            raise RuntimeError("resume corpus prefix mismatch")
        vanilla.load_state_dict(payload["vanilla_model"])
        hybrid.load_state_dict(payload["hybrid_model"])
        vanilla_optimizer.load_state_dict(payload["vanilla_optimizer"])
        hybrid_optimizer.load_state_dict(payload["hybrid_optimizer"])
        vanilla_scheduler.load_state_dict(payload["vanilla_scheduler"])
        hybrid_scheduler.load_state_dict(payload["hybrid_scheduler"])
        vanilla_scaler.load_state_dict(payload["vanilla_scaler"])
        hybrid_scaler.load_state_dict(payload["hybrid_scaler"])
        start_step = int(payload["step"])
        curve = list(payload["curve"])
        milestones = list(payload["milestones"])
        elapsed_before = float(payload.get("elapsed_seconds", 0.0))
        surgery_start_step = int(
            payload.get(
                "surgery_start_step",
                start_step if resumed_experiment != EXPERIMENT else 0,
            )
        )
        print(
            f"[RESUME] step={start_step}/{args.steps} "
            f"from={resumed_experiment} surgery_start={surgery_start_step}"
        )

    config = {
        "experiment": EXPERIMENT,
        "corpus": str(Path(args.corpus)),
        "corpus_prefix_sha256": data.corpus_prefix_sha256,
        "train_chars": args.train_chars,
        "val_chars": args.val_chars,
        "vocab_size": len(data.chars) + 1,
        "min_freq": args.min_freq,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "hidden": args.hidden,
        "layers": args.layers,
        "dropout": args.dropout,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "mtp_weight": args.mtp_weight,
        "factor_weight": args.factor_weight,
        "repeat_weight": args.repeat_weight,
        "repeat_context": args.repeat_context,
        "repeat_history": args.repeat_history,
        "repeat_ramp_steps": args.repeat_ramp_steps,
        "decode_repeat_penalty": args.decode_repeat_penalty,
        "no_repeat_ngram": args.no_repeat_ngram,
        "surgery_start_step": surgery_start_step,
        "rare_frequency": args.rare_frequency,
        "seed": args.seed,
        "step_probe_windows": len(probe_starts),
        "bpc_every": args.bpc_every,
        "log_every": args.log_every,
        "milestone_windows": len(full_starts),
        "generation_every": args.gen_every,
        "parameters": {
            "vanilla": parameter_count(vanilla),
            "black_magic": parameter_count(hybrid),
        },
        "initialization_audit": initialization_audit,
        "claim_boundary": (
            "50M paired scout only; same tokenization and BPC unit; no packed-speed, "
            "2G, transformer-beating, or individual-component attribution claim"
        ),
    }
    print("[CONFIG] " + json.dumps(config, ensure_ascii=False))

    if not milestones:
        milestones.append(
            milestone(
                0, vanilla, hybrid, data, full_starts, args, device, amp_dtype
            )
        )

    started = time.time()
    for zero_step in range(start_step, args.steps):
        step = zero_step + 1
        starts = schedule[zero_step]
        x, y1, y2 = pack_batch(data.train_ids, starts, args.seq_len, device)

        shared_dropout_seed = args.seed * 1_000_003 + step
        set_step_dropout_seed(shared_dropout_seed)
        vanilla_train = train_vanilla_step(
            vanilla,
            vanilla_optimizer,
            vanilla_scaler,
            x,
            y1,
            args,
            device,
            amp_dtype,
        )
        set_step_dropout_seed(shared_dropout_seed)
        repeat_progress = min(
            1.0,
            max(0.0, (step - surgery_start_step) / max(1, args.repeat_ramp_steps)),
        )
        effective_repeat_weight = args.repeat_weight * repeat_progress
        hybrid_train = train_hybrid_step(
            hybrid,
            hybrid_optimizer,
            hybrid_scaler,
            x,
            y1,
            y2,
            args,
            device,
            amp_dtype,
            effective_repeat_weight,
        )
        vanilla_scheduler.step()
        hybrid_scheduler.step()
        del x, y1, y2

        should_measure_bpc = step % args.bpc_every == 0 or step == args.steps
        if should_measure_bpc:
            vanilla_probe = evaluate_bpc(
                vanilla,
                data.val_ids,
                probe_starts,
                args.seq_len,
                args.eval_batch_size,
                device,
                amp_dtype,
            )
            hybrid_probe = evaluate_bpc(
                hybrid,
                data.val_ids,
                probe_starts,
                args.seq_len,
                args.eval_batch_size,
                device,
                amp_dtype,
            )
            record = {
                "step": step,
                "train_bpc_vanilla": vanilla_train["train_bpc"],
                "train_bpc_black_magic": hybrid_train["train_bpc"],
                "probe_bpc_vanilla": vanilla_probe["bpc"],
                "probe_bpc_black_magic": hybrid_probe["bpc"],
                "probe_gain_black_magic": float(
                    vanilla_probe["bpc"] - hybrid_probe["bpc"]
                ),
                "hybrid_mtp_loss": hybrid_train["mtp_loss"],
                "hybrid_factor_loss": hybrid_train["factor_loss"],
                "hybrid_repeat_loss": hybrid_train["repeat_loss"],
                "hybrid_repeat_negatives": hybrid_train["repeat_negatives"],
                "hybrid_repeat_weight": hybrid_train["repeat_weight"],
                "relation_gate": hybrid_train["relation_gate"],
                "factor_gate": hybrid_train["factor_gate"],
                "lr": vanilla_scheduler.get_last_lr()[0],
            }
            curve.append(record)
            print(
                f"[BPC {step:5d}] train A={record['train_bpc_vanilla']:.4f} "
                f"B={record['train_bpc_black_magic']:.4f} | "
                f"heldout A={record['probe_bpc_vanilla']:.4f} "
                f"B={record['probe_bpc_black_magic']:.4f} "
                f"gain={record['probe_gain_black_magic']:+.4f}",
                flush=True,
            )
        elif step % args.log_every == 0:
            print(f"[RUN] step={step:,}/{args.steps:,}", flush=True)

        if step % args.gen_every == 0 or step == args.steps:
            milestones.append(
                milestone(
                    step,
                    vanilla,
                    hybrid,
                    data,
                    full_starts,
                    args,
                    device,
                    amp_dtype,
                )
            )
            elapsed = elapsed_before + time.time() - started
            checkpoint = {
                "experiment": EXPERIMENT,
                "step": step,
                "config": config,
                "vanilla_model": vanilla.state_dict(),
                "hybrid_model": hybrid.state_dict(),
                "vanilla_optimizer": vanilla_optimizer.state_dict(),
                "hybrid_optimizer": hybrid_optimizer.state_dict(),
                "vanilla_scheduler": vanilla_scheduler.state_dict(),
                "hybrid_scheduler": hybrid_scheduler.state_dict(),
                "vanilla_scaler": vanilla_scaler.state_dict(),
                "hybrid_scaler": hybrid_scaler.state_dict(),
                "curve": curve,
                "milestones": milestones,
                "elapsed_seconds": elapsed,
                "surgery_start_step": surgery_start_step,
                "vocab_chars": "".join(data.chars),
            }
            atomic_torch_save(checkpoint, latest_path)
            partial_results = {
                "experiment": EXPERIMENT,
                "completed": False,
                "step": step,
                "config": config,
                "curve": curve,
                "milestones": milestones,
                "elapsed_seconds": elapsed,
            }
            atomic_json_save(partial_results, results_path)
            print(f"[SAVE] {latest_path} step={step}")

    elapsed = elapsed_before + time.time() - started
    final = milestones[-1]
    recent = [item["bpc_gain_black_magic"] for item in milestones[-3:]]
    bpc_pass = final["bpc_gain_black_magic"] >= 0.020 and all(
        gain > 0 for gain in recent
    )
    final_repeat = final.get("repeat4", {})
    repeat_pass = (
        bool(final_repeat)
        and final_repeat["black_magic"] <= final_repeat["vanilla"] + 0.020
    )
    if bpc_pass and repeat_pass:
        verdict = "BLACK_MAGIC_REPEAT_SURGERY_PASS"
    elif bpc_pass:
        verdict = "BLACK_MAGIC_BPC_PASS_REPEAT_REMAINS"
    else:
        verdict = "BLACK_MAGIC_NO_PROMOTION"
    final_payload = {
        "experiment": EXPERIMENT,
        "completed": True,
        "step": args.steps,
        "config": config,
        "vanilla_model": vanilla.state_dict(),
        "hybrid_model": hybrid.state_dict(),
        "vocab_chars": "".join(data.chars),
        "curve": curve,
        "milestones": milestones,
        "elapsed_seconds": elapsed,
        "surgery_start_step": surgery_start_step,
        "verdict": verdict,
        "gates": {"bpc_pass": bpc_pass, "repeat_pass": repeat_pass},
    }
    atomic_torch_save(final_payload, output_path)
    results = {
        "experiment": EXPERIMENT,
        "completed": True,
        "config": config,
        "curve": curve,
        "milestones": milestones,
        "final": final,
        "verdict": verdict,
        "gates": {"bpc_pass": bpc_pass, "repeat_pass": repeat_pass},
        "elapsed_seconds": elapsed,
        "artifacts": {
            "checkpoint": str(output_path),
            "results": str(results_path),
        },
    }
    atomic_json_save(results, results_path)
    if latest_path.exists():
        latest_path.unlink()
    print(
        f"\n[FINAL] {verdict} | A={final['vanilla']['bpc']:.5f} "
        f"B={final['black_magic']['bpc']:.5f} "
        f"gain={final['bpc_gain_black_magic']:+.5f} "
        f"repeat_pass={repeat_pass}"
    )
    print(f"[SAVE] {output_path}")
    print(f"[SAVE] {results_path}")


def self_test() -> None:
    seed_everything(7)
    chars = ["가", "각", "나", "다", " ", ".", "A"]
    frequencies = np.asarray([0, 100, 4, 90, 80, 1_000, 1_000, 3], dtype=np.int64)
    structure = build_structure_table(chars)
    maps = build_factor_maps(chars, frequencies, rare_frequency=5)
    vanilla = GLIMBackbone(
        structure, 32, 2, 0.0, "w", seq_len=32, scan_chunk=8
    )
    hybrid = BlackMagicGLIM(
        structure, maps, 32, 2, 0.0, seq_len=32, scan_chunk=8
    )
    audit = copy_shared_initialization(vanilla, hybrid)
    assert audit["max_abs"] == 0.0
    x = torch.randint(0, len(chars) + 1, (2, 20))
    y1 = torch.randint(0, len(chars) + 1, (2, 20))
    y2 = torch.randint(0, len(chars) + 1, (2, 20))
    vanilla_logits = vanilla(x)
    outputs = hybrid(x, return_aux=True)
    assert vanilla_logits.shape == outputs["logits"].shape == (2, 20, len(chars) + 1)
    assert outputs["mtp2_logits"].shape == vanilla_logits.shape
    loss = (
        F.cross_entropy(outputs["logits"].transpose(1, 2), y1)
        + 0.15 * F.cross_entropy(outputs["mtp2_logits"].transpose(1, 2), y2)
        + 0.10 * component_auxiliary_loss(hybrid, outputs, y1)
    )
    loss.backward()
    assert torch.isfinite(loss)
    repeated_x = torch.tensor(
        [[1, 2, 3, 4, 5, 1, 2, 3, 4, 6, 1, 2, 3, 4, 7]],
        dtype=torch.long,
    )
    repeated_targets = torch.cat(
        [repeated_x[:, 1:], repeated_x[:, -1:]], dim=1
    )
    repeated_logits = torch.randn(1, repeated_x.shape[1], len(chars) + 1)
    repeat_loss, repeat_count = repeated_context_unlikelihood_loss(
        repeated_logits, repeated_x, repeated_targets, 4, 12
    )
    assert torch.isfinite(repeat_loss)
    assert repeat_count > 0
    assert repetition_metrics("그 결과 그 결과 그 결과")["repeat4"] > 0
    assert float(torch.tanh(hybrid.relation_gate)) == 0.0
    assert float(torch.tanh(hybrid.factor_gate)) == 0.0
    print("[SELF-TEST] PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    train = subparsers.add_parser("train")
    train.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    train.add_argument(
        "--cache", default=str(DEFAULT_DRIVE_ROOT / "glim3_505_cache_50m.npz")
    )
    train.add_argument(
        "--latest", default=str(DEFAULT_DRIVE_ROOT / "glim3_505_latest.pt")
    )
    train.add_argument(
        "--output", default=str(DEFAULT_DRIVE_ROOT / "glim3_505_final.pt")
    )
    train.add_argument(
        "--results", default=str(DEFAULT_DRIVE_ROOT / "glim3_505_results.json")
    )
    train.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    train.add_argument("--val-chars", type=int, default=VAL_CHARS)
    train.add_argument("--min-freq", type=int, default=MIN_FREQ)
    train.add_argument("--seq-len", type=int, default=SEQ_LEN)
    train.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    train.add_argument("--steps", type=int, default=TOTAL_STEPS)
    train.add_argument("--hidden", type=int, default=HIDDEN)
    train.add_argument("--layers", type=int, default=N_LAYERS)
    train.add_argument("--dropout", type=float, default=DROPOUT)
    train.add_argument("--scan-chunk", type=int, default=SCAN_CHUNK)
    train.add_argument("--lr", type=float, default=LR)
    train.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    train.add_argument("--label-smoothing", type=float, default=LABEL_SMOOTH)
    train.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    train.add_argument("--min-lr-ratio", type=float, default=MIN_LR_RATIO)
    train.add_argument("--max-grad-norm", type=float, default=MAX_GRAD_NORM)
    train.add_argument("--mtp-weight", type=float, default=MTP_WEIGHT)
    train.add_argument("--factor-weight", type=float, default=FACTOR_WEIGHT)
    train.add_argument("--repeat-weight", type=float, default=REPEAT_WEIGHT)
    train.add_argument("--repeat-context", type=int, default=REPEAT_CONTEXT)
    train.add_argument("--repeat-history", type=int, default=REPEAT_HISTORY)
    train.add_argument("--repeat-ramp-steps", type=int, default=REPEAT_RAMP_STEPS)
    train.add_argument(
        "--decode-repeat-penalty", type=float, default=DECODE_REPEAT_PENALTY
    )
    train.add_argument("--no-repeat-ngram", type=int, default=NO_REPEAT_NGRAM)
    train.add_argument("--rare-frequency", type=int, default=RARE_FREQ)
    train.add_argument("--bpc-every", type=int, default=BPC_EVERY)
    train.add_argument("--log-every", type=int, default=LOG_EVERY)
    train.add_argument("--step-probe-windows", type=int, default=STEP_PROBE_WINDOWS)
    train.add_argument("--milestone-windows", type=int, default=MILESTONE_WINDOWS)
    train.add_argument("--eval-batch-size", type=int, default=16)
    train.add_argument("--gen-every", type=int, default=GEN_EVERY)
    train.add_argument("--gen-new-chars", type=int, default=GEN_NEW_CHARS)
    train.add_argument("--seed", type=int, default=SEED)
    train.add_argument("--fresh", action="store_true")
    train.add_argument("--rebuild-cache", action="store_true")
    train.add_argument("--allow-cpu", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "self-test":
        self_test()
    else:
        run_train(args)


if __name__ == "__main__":
    if "ipykernel" in sys.modules:
        # Colab/Jupyter 한 셀 전체 복붙: kernel argv를 읽지 않고 즉시 기본 실행.
        run_train(build_parser().parse_args(["train", "--fresh"]))
    else:
        main()
