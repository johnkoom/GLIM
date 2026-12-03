#!/usr/bin/env python3
"""GLIM_J_00: 2026 AI말평 한국어 글쓰기 채점용 GLIM1 기준선.

연구 질문
---------
GLIM1 v41 체크포인트의 결정론적 58비트 입력과 RWKV 백본이 한국어 논증문에서
content / organization / expression 세 점수를 끝까지 학습할 수 있는가?

고정 사항
---------
- 한글 음절 및 비한글 문자를 58비트 GLIM 프레임으로 직접 변환한다.
- ``glim41_sharp_2.0_ep2.pt``와 호환되는 512차원 투사, 단방향 RWKV 6층 구조를 기본값으로 쓴다.
- 입력 원문은 ``주제:\n...\n본문:\n...`` 형태로 그대로 넣는다.
- 근거문은 자유 생성하지 않고 실제 본문의 부분문자열만 인용해 조립한다.

J00에서 바꾸는 것
-----------------
- LM vocab head를 제거하고 last+masked-mean pooling 뒤에 3개 회귀 헤드를 붙인다.
- 내부 연속점수를 학습하고 검증셋 threshold로 1~5 정수화한다.
- 기본은 동결 백본 probe이며 ``--tune-backbone``으로 전체 미세조정을 켤 수 있다.

주장 경계
---------
이 파일의 통과는 GLIM 채점 파이프라인의 성립만 뜻한다. GLIM-native 이진 채점
셀, 실제 packed-XNOR 실행, GLIM 구조 우위는 별도 대조실험 없이는 주장하지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


CODE_VERSION = "GLIM_J_00"
DOMAINS = ("content", "organization", "expression")
STRUCT_DIM = 58

DEFAULT_SEED = 42
DEFAULT_HIDDEN = 512
DEFAULT_LAYERS = 6
DEFAULT_DROPOUT = 0.1
DEFAULT_SCAN_CHUNK = 8
DEFAULT_MAX_CHARS = 1792
DECAY_W_MAX = -0.001
DECAY_HL_MIN = 0.3
DECAY_HL_MAX = 256.0
DECAY_HL_POWER = 2.0


# ---------------------------------------------------------------------------
# 58-bit GLIM frame (GLIM1 checkpoint-family compatible)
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
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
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

CHO_LEN_B, CHO_SLOT = 5, 16
JUNG_LEN_B, JUNG_SLOT = 4, 10
JONG_LEN_B, JONG_SLOT = 5, 18
NONHANGUL_CODEPOINT_BITS = 21


def _int2b(value: int, width: int) -> str:
    return format(value, f"0{width}b")


def _pad(bits: str, width: int) -> str:
    return bits.ljust(width, "0")


def _consonant_bits(jamo: str) -> str:
    return CONSONANT_BITS.get(jamo, COMPOUND_JONG_BITS.get(jamo, ""))


def encode_syllable_58bit(char: str) -> Optional[List[float]]:
    if len(char) != 1:
        return None
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho_i = code // (21 * 28)
    jung_i = (code % (21 * 28)) // 28
    jong_i = code % 28
    cho = CHOSUNG_LIST[cho_i]
    jung = JUNGSUNG_LIST[jung_i]
    jong = JONGSUNG_LIST[jong_i]
    cho_bits = CONSONANT_BITS[cho]
    jung_bits = VOWEL_BITS[jung]
    jong_bits = _consonant_bits(jong) if jong else ""
    frame = (
        _int2b(len(cho_bits), CHO_LEN_B)
        + _pad(cho_bits, CHO_SLOT)
        + _int2b(len(jung_bits), JUNG_LEN_B)
        + _pad(jung_bits, JUNG_SLOT)
        + _int2b(len(jong_bits), JONG_LEN_B)
        + _pad(jong_bits, JONG_SLOT)
    )
    if len(frame) != STRUCT_DIM:
        raise AssertionError(f"invalid GLIM frame length: {len(frame)}")
    return [float(bit) for bit in frame]


def encode_nonhangul_58bit(char: str) -> Optional[List[float]]:
    if len(char) != 1:
        return None
    codepoint = ord(char)
    if codepoint > 0x10FFFF:
        return None
    frame = (
        "0" * CHO_LEN_B
        + _int2b(codepoint, NONHANGUL_CODEPOINT_BITS)
        + "0" * (STRUCT_DIM - CHO_LEN_B - NONHANGUL_CODEPOINT_BITS)
    )
    return [float(bit) for bit in frame]


def encode_char_58bit(char: str) -> List[float]:
    encoded = encode_syllable_58bit(char)
    if encoded is None:
        encoded = encode_nonhangul_58bit(char)
    if encoded is None:
        raise ValueError(f"cannot encode character: {char!r}")
    return encoded


_REVERSE_CONSONANT = {value: key for key, value in CONSONANT_BITS.items()}
_REVERSE_COMPOUND = {value: key for key, value in COMPOUND_JONG_BITS.items()}
_REVERSE_VOWEL = {value: key for key, value in VOWEL_BITS.items()}


def decode_frame_58bit(frame: Sequence[float]) -> str:
    if len(frame) != STRUCT_DIM:
        raise ValueError(f"expected 58 bits, got {len(frame)}")
    bits = "".join("1" if float(value) >= 0.5 else "0" for value in frame)
    cho_len = int(bits[:CHO_LEN_B], 2)
    if cho_len == 0:
        start = CHO_LEN_B
        codepoint = int(bits[start : start + NONHANGUL_CODEPOINT_BITS], 2)
        return chr(codepoint)

    offset = CHO_LEN_B
    cho_bits = bits[offset : offset + CHO_SLOT][:cho_len]
    offset += CHO_SLOT
    jung_len = int(bits[offset : offset + JUNG_LEN_B], 2)
    offset += JUNG_LEN_B
    jung_bits = bits[offset : offset + JUNG_SLOT][:jung_len]
    offset += JUNG_SLOT
    jong_len = int(bits[offset : offset + JONG_LEN_B], 2)
    offset += JONG_LEN_B
    jong_bits = bits[offset : offset + JONG_SLOT][:jong_len]

    cho = _REVERSE_CONSONANT.get(cho_bits)
    jung = _REVERSE_VOWEL.get(jung_bits)
    jong = "" if jong_len == 0 else _REVERSE_CONSONANT.get(jong_bits, _REVERSE_COMPOUND.get(jong_bits))
    if cho not in CHOSUNG_LIST or jung not in JUNGSUNG_LIST or jong not in JONGSUNG_LIST:
        raise ValueError("frame is not a valid reversible GLIM character")
    codepoint = 0xAC00 + (
        CHOSUNG_LIST.index(cho) * 21 * 28
        + JUNGSUNG_LIST.index(jung) * 28
        + JONGSUNG_LIST.index(jong)
    )
    return chr(codepoint)


class GLIM58Encoder:
    """문자별 58비트 프레임을 캐시하는 결정론적 인코더."""

    def __init__(self) -> None:
        self._cache: Dict[str, np.ndarray] = {}

    def encode_text(self, text: str) -> np.ndarray:
        if not text:
            text = " "
        rows = []
        for char in text:
            if char not in self._cache:
                self._cache[char] = np.asarray(encode_char_58bit(char), dtype=np.float32)
            rows.append(self._cache[char])
        return np.stack(rows, axis=0)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class EssayExample:
    essay_id: str
    prompt: str
    essay: str
    prompt_group: str
    scores: Optional[Tuple[float, float, float]] = None


def _normalize_example(row: dict, line_number: int) -> EssayExample:
    essay_id = row.get("essay_id", row.get("id"))
    prompt = row.get("prompt_text", row.get("prompt"))
    essay = row.get("essay_text", row.get("essay"))
    prompt_group = str(row.get("prompt_num", prompt))
    if essay_id is None or prompt is None or essay is None:
        raise ValueError(f"line {line_number}: missing id/prompt/essay fields")

    score_object = row.get("human_score", row.get("score"))
    scores = None
    if isinstance(score_object, dict) and all(domain in score_object for domain in DOMAINS):
        scores = tuple(float(score_object[domain]) for domain in DOMAINS)
    return EssayExample(
        essay_id=str(essay_id),
        prompt=str(prompt),
        essay=str(essay),
        prompt_group=prompt_group,
        scores=scores,
    )


def load_jsonl(path: str | Path, require_scores: bool = False) -> List[EssayExample]:
    examples: List[EssayExample] = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            example = _normalize_example(json.loads(line), line_number)
            if require_scores and example.scores is None:
                raise ValueError(f"{path}:{line_number}: score labels are required")
            examples.append(example)
    if not examples:
        raise ValueError(f"no examples found in {path}")
    return examples


def stratified_split(
    examples: Sequence[EssayExample], validation_ratio: float, seed: int
) -> Tuple[List[EssayExample], List[EssayExample]]:
    grouped: Dict[str, List[EssayExample]] = collections.defaultdict(list)
    for example in examples:
        grouped[example.prompt_group].append(example)
    rng = random.Random(seed)
    train: List[EssayExample] = []
    validation: List[EssayExample] = []
    for group in sorted(grouped):
        members = list(grouped[group])
        rng.shuffle(members)
        validation_count = max(1, int(round(len(members) * validation_ratio)))
        validation_count = min(validation_count, max(1, len(members) - 1))
        validation.extend(members[:validation_count])
        train.extend(members[validation_count:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def compose_input(prompt: str, essay: str, max_chars: int) -> str:
    prefix = f"주제:\n{prompt}\n본문:\n"
    if len(prefix) + len(essay) <= max_chars:
        return prefix + essay
    available = max_chars - len(prefix) - 3
    if available < 32:
        raise ValueError("max_chars is too small for the prompt")
    head = max(16, int(available * 0.6))
    tail = available - head
    return prefix + essay[:head] + "\n…\n" + essay[-tail:]


class EssayDataset(Dataset):
    def __init__(self, examples: Sequence[EssayExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> EssayExample:
        return self.examples[index]


class GLIMBatchCollator:
    def __init__(self, encoder: GLIM58Encoder, max_chars: int) -> None:
        self.encoder = encoder
        self.max_chars = max_chars

    def __call__(self, examples: Sequence[EssayExample]) -> dict:
        texts = [compose_input(item.prompt, item.essay, self.max_chars) for item in examples]
        arrays = [self.encoder.encode_text(text) for text in texts]
        max_length = max(array.shape[0] for array in arrays)
        frames = torch.zeros(len(arrays), max_length, STRUCT_DIM, dtype=torch.float32)
        mask = torch.zeros(len(arrays), max_length, dtype=torch.bool)
        for index, array in enumerate(arrays):
            length = array.shape[0]
            frames[index, :length] = torch.from_numpy(array)
            mask[index, :length] = True
        labels = None
        if all(item.scores is not None for item in examples):
            labels = torch.tensor([item.scores for item in examples], dtype=torch.float32)
        return {
            "frames": frames,
            "mask": mask,
            "labels": labels,
            "examples": list(examples),
        }


# ---------------------------------------------------------------------------
# GLIM1 checkpoint-family compatible backbone and judge head
# ---------------------------------------------------------------------------


class GLIMFeatureProjection(nn.Module):
    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames)


class RWKVTimeMixing(nn.Module):
    def __init__(
        self,
        dim: int,
        scan_chunk: int,
        decay_w_max: float | None = None,
    ) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)
        self.chunk_size = max(1, int(scan_chunk))
        self.decay_w_max = float(
            DECAY_W_MAX if decay_w_max is None else decay_w_max
        )

    @staticmethod
    def _parallel_decay_scan(
        state: torch.Tensor, updates: torch.Tensor, decay: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, chunk_length, dim = updates.shape
        if chunk_length == 0:
            return updates, state
        steps = torch.arange(chunk_length, device=updates.device, dtype=updates.dtype)
        decay_view = decay.view(1, 1, dim)
        step_delta = steps.view(chunk_length, 1) - steps.view(1, chunk_length) - 1
        valid = (step_delta >= 0).unsqueeze(-1)
        local_kernel = torch.pow(
            decay_view, step_delta.clamp_min(0).to(updates.dtype).unsqueeze(-1)
        )
        local_kernel = torch.where(valid, local_kernel, torch.zeros_like(local_kernel))
        local_previous = torch.einsum("bid,jid->bjd", updates, local_kernel)
        state_scale = torch.pow(decay_view, steps.view(1, chunk_length, 1))
        state_before = state.unsqueeze(1) * state_scale + local_previous
        tail_scale = torch.pow(
            decay_view, (chunk_length - 1 - steps).view(1, chunk_length, 1)
        )
        state_end = (
            state * torch.pow(decay, chunk_length).view(1, dim)
            + torch.sum(updates * tail_scale, dim=1)
        )
        return state_before, state_end

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        mix_r = torch.sigmoid(self.mu_r)
        mix_k = torch.sigmoid(self.mu_k)
        mix_v = torch.sigmoid(self.mu_v)
        receptance = torch.sigmoid(self.W_r(mix_r * x + (1 - mix_r) * previous))
        key = self.W_k(mix_k * x + (1 - mix_k) * previous)
        value = self.W_v(mix_v * x + (1 - mix_v) * previous)

        work_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        decay = torch.exp(
            torch.clamp(self.w, max=self.decay_w_max)
        ).to(dtype=work_dtype)
        weight = torch.exp(
            torch.clamp(
                self.w.to(dtype=work_dtype).view(1, 1, dim) + key.to(dtype=work_dtype),
                max=30.0,
            )
        )
        weighted_value = weight * value.to(dtype=work_dtype)
        numerator = torch.zeros(batch, dim, device=x.device, dtype=work_dtype)
        denominator = torch.zeros(batch, dim, device=x.device, dtype=work_dtype)
        output = torch.empty(batch, length, dim, device=x.device, dtype=work_dtype)
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            value_chunk = weighted_value[:, start:end]
            weight_chunk = weight[:, start:end]
            numerator_before, numerator = self._parallel_decay_scan(
                numerator, value_chunk, decay
            )
            denominator_before, denominator = self._parallel_decay_scan(
                denominator, weight_chunk, decay
            )
            output[:, start:end] = (
                numerator_before + value_chunk
            ) / (denominator_before + weight_chunk + 1e-8)
        return self.W_o((receptance.to(work_dtype) * output).to(x.dtype))


class RWKVBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        dropout: float,
        scan_chunk: int,
        decay_w_max: float | None = None,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim, scan_chunk, decay_w_max)
        self.cm = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.tm(self.ln1(x)))
        x = x + self.drop(self.cm(self.ln2(x)))
        return x


def apply_decay_spread(blocks: Iterable[RWKVBlock]) -> None:
    with torch.no_grad():
        for block in blocks:
            width = block.tm.w.shape[0]
            ratio = torch.arange(width, dtype=torch.float32, device=block.tm.w.device)
            ratio = ratio / max(1, width - 1)
            half_life = DECAY_HL_MIN * (
                DECAY_HL_MAX / DECAY_HL_MIN
            ) ** (ratio ** DECAY_HL_POWER)
            block.tm.w.copy_(-math.log(2.0) / half_life)


class ScoreHead(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        inner = max(32, hidden // 2)
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner, 1),
        )

    def forward(self, representation: torch.Tensor) -> torch.Tensor:
        return 1.0 + 4.0 * torch.sigmoid(self.net(representation).squeeze(-1))


class GLIMJudgeModel(nn.Module):
    def __init__(
        self,
        hidden: int = DEFAULT_HIDDEN,
        layers: int = DEFAULT_LAYERS,
        dropout: float = DEFAULT_DROPOUT,
        scan_chunk: int = DEFAULT_SCAN_CHUNK,
        pooling: str = "last_mean",
        decay_w_max: float | None = None,
    ) -> None:
        super().__init__()
        if pooling not in {"last", "mean", "last_mean"}:
            raise ValueError(f"unsupported pooling: {pooling}")
        self.hidden = int(hidden)
        self.layer_count = int(layers)
        self.dropout = float(dropout)
        self.scan_chunk = int(scan_chunk)
        self.pooling = pooling
        self.decay_w_max = float(
            DECAY_W_MAX if decay_w_max is None else decay_w_max
        )
        self.glim_emb = GLIMFeatureProjection(hidden, dropout)
        self.blocks = nn.ModuleList(
            [
                RWKVBlock(
                    hidden,
                    dropout,
                    scan_chunk,
                    self.decay_w_max,
                )
                for _ in range(layers)
            ]
        )
        apply_decay_spread(self.blocks)
        pooled_dim = hidden * 2 if pooling == "last_mean" else hidden
        self.score_heads = nn.ModuleDict(
            {domain: ScoreHead(pooled_dim, hidden, dropout) for domain in DOMAINS}
        )

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        hidden = self.glim_emb(frames)
        for block in self.blocks:
            hidden = block(hidden)
        return hidden

    def pool(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lengths = mask.sum(dim=1).clamp_min(1)
        last_index = (lengths - 1).long()
        last = hidden[torch.arange(hidden.size(0), device=hidden.device), last_index]
        masked = hidden * mask.unsqueeze(-1).to(hidden.dtype)
        mean = masked.sum(dim=1) / lengths.unsqueeze(-1).to(hidden.dtype)
        if self.pooling == "last":
            return last
        if self.pooling == "mean":
            return mean
        return torch.cat([last, mean], dim=-1)

    def forward(self, frames: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        representation = self.pool(self.encode(frames), mask)
        return torch.stack(
            [self.score_heads[domain](representation) for domain in DOMAINS], dim=-1
        )

    def config(self) -> dict:
        return {
            "hidden": self.hidden,
            "layers": self.layer_count,
            "dropout": self.dropout,
            "scan_chunk": self.scan_chunk,
            "pooling": self.pooling,
            "decay_w_max": self.decay_w_max,
        }


def load_glim1_backbone(model: GLIMJudgeModel, checkpoint_path: str) -> dict:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = payload.get("model_state", payload)
    target = model.state_dict()
    allowed_prefixes = ("glim_emb.net.", "blocks.")
    loadable = {
        key: value
        for key, value in source.items()
        if key.startswith(allowed_prefixes)
        and key in target
        and tuple(value.shape) == tuple(target[key].shape)
    }
    expected = [key for key in target if key.startswith(allowed_prefixes)]
    missing = sorted(set(expected) - set(loadable))
    if missing:
        preview = ", ".join(missing[:8])
        raise RuntimeError(
            f"GLIM1 checkpoint is incompatible: {len(missing)} backbone tensors missing ({preview})"
        )
    result = model.load_state_dict(loadable, strict=False)
    if result.unexpected_keys:
        raise RuntimeError(f"unexpected checkpoint keys: {result.unexpected_keys}")
    return {
        "checkpoint": str(checkpoint_path),
        "loaded_tensors": len(loadable),
        "source_experiment": payload.get("experiment_name", "unknown"),
        "source_val_ppl": payload.get("val_ppl"),
    }


def configure_trainable(
    model: GLIMJudgeModel,
    tune_backbone: bool,
    tune_last_blocks: int = 0,
) -> dict:
    if tune_backbone and tune_last_blocks:
        raise ValueError("--tune-backbone and --tune-last-blocks are mutually exclusive")
    if tune_last_blocks < 0 or tune_last_blocks > model.layer_count:
        raise ValueError(
            f"tune_last_blocks must be between 0 and {model.layer_count}"
        )
    for parameter in model.parameters():
        parameter.requires_grad = False
    if tune_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = True
    elif tune_last_blocks:
        for block in model.blocks[-tune_last_blocks:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
    for parameter in model.score_heads.parameters():
        parameter.requires_grad = True
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    return {
        "trainable_parameters": trainable,
        "total_parameters": total,
        "tune_backbone": bool(tune_backbone),
        "tune_last_blocks": int(tune_last_blocks),
    }


# ---------------------------------------------------------------------------
# Loss, metrics and integer calibration
# ---------------------------------------------------------------------------


def pairwise_rank_loss(
    predictions: torch.Tensor, targets: torch.Tensor, minimum_gap: float
) -> torch.Tensor:
    losses = []
    for domain_index in range(len(DOMAINS)):
        target = targets[:, domain_index]
        prediction = predictions[:, domain_index]
        target_difference = target[:, None] - target[None, :]
        prediction_difference = prediction[:, None] - prediction[None, :]
        upper = torch.triu(
            torch.ones_like(target_difference, dtype=torch.bool), diagonal=1
        )
        selected = upper & (target_difference.abs() >= minimum_gap)
        if selected.any():
            direction = target_difference[selected].sign()
            losses.append(F.softplus(-direction * prediction_difference[selected]).mean())
    if not losses:
        return predictions.sum() * 0.0
    return torch.stack(losses).mean()


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def spearman(left: np.ndarray, right: np.ndarray) -> float:
    left_rank = _rankdata(np.asarray(left))
    right_rank = _rankdata(np.asarray(right))
    if left_rank.std() == 0 or right_rank.std() == 0:
        return 0.0
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def compute_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict:
    predictions = np.clip(predictions, 1.0, 5.0)
    rmse = np.sqrt(np.mean((targets - predictions) ** 2, axis=0))
    rho = np.asarray(
        [spearman(targets[:, index], predictions[:, index]) for index in range(3)]
    )
    return {
        "domains": {
            domain: {"rmse": float(rmse[index]), "spearman": float(rho[index])}
            for index, domain in enumerate(DOMAINS)
        },
        "mean_rmse": float(rmse.mean()),
        "mean_spearman": float(rho.mean()),
        "joint_proxy": float(rmse.mean() - rho.mean()),
    }


DEFAULT_THRESHOLDS = np.asarray([[1.5, 2.5, 3.5, 4.5]] * 3, dtype=np.float64)


def apply_thresholds(predictions: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    result = np.empty_like(predictions, dtype=np.int64)
    for domain_index in range(3):
        result[:, domain_index] = np.digitize(
            predictions[:, domain_index], thresholds[domain_index], right=False
        ) + 1
    return result


def fit_thresholds(targets: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """작은 내부 검증셋용 좌표탐색. 최종판은 OOF calibration으로 교체한다."""
    thresholds = DEFAULT_THRESHOLDS.copy()
    candidates = np.arange(1.05, 4.96, 0.05)
    for domain_index in range(3):
        domain_thresholds = thresholds[domain_index].copy()
        for _ in range(3):
            for boundary in range(4):
                lower = 1.0 if boundary == 0 else domain_thresholds[boundary - 1] + 0.05
                upper = 5.0 if boundary == 3 else domain_thresholds[boundary + 1] - 0.05
                best_value = domain_thresholds[boundary]
                best_objective = float("inf")
                for candidate in candidates[(candidates >= lower) & (candidates <= upper)]:
                    trial = domain_thresholds.copy()
                    trial[boundary] = candidate
                    integer = np.digitize(predictions[:, domain_index], trial) + 1
                    rmse = float(
                        np.sqrt(np.mean((targets[:, domain_index] - integer) ** 2))
                    )
                    rho = spearman(targets[:, domain_index], integer)
                    objective = rmse - rho
                    if objective < best_objective:
                        best_objective = objective
                        best_value = candidate
                domain_thresholds[boundary] = best_value
        thresholds[domain_index] = domain_thresholds
    return thresholds


# ---------------------------------------------------------------------------
# Deterministic grounded rationale
# ---------------------------------------------------------------------------


SENTENCE_PATTERN = re.compile(r"[^.!?。！？\n]+[.!?。！？]?", re.MULTILINE)
STANCE_MARKERS = ("찬성", "반대", "해야", "필요", "허용", "금지", "생각", "주장")


def sentence_spans(text: str) -> List[str]:
    spans = [match.group(0).strip() for match in SENTENCE_PATTERN.finditer(text)]
    return [span for span in spans if span]


def short_quote(span: str, limit: int = 72) -> str:
    span = " ".join(span.split())
    if len(span) <= limit:
        return span
    return span[: limit - 1].rstrip() + "…"


def choose_content_evidence(essay: str) -> str:
    spans = sentence_spans(essay)
    if not spans:
        return short_quote(essay)
    marked = [span for span in spans if any(marker in span for marker in STANCE_MARKERS)]
    return short_quote(marked[0] if marked else max(spans, key=len))


def choose_organization_evidence(essay: str) -> Tuple[str, int]:
    paragraphs = [part.strip() for part in re.split(r"\n+", essay) if part.strip()]
    if not paragraphs:
        return short_quote(essay), 0
    return short_quote(paragraphs[-1]), len(paragraphs)


def choose_expression_evidence(essay: str) -> str:
    spans = sentence_spans(essay)
    if not spans:
        return short_quote(essay)
    return short_quote(max(spans, key=len))


def build_rationale(domain: str, score: int, essay: str) -> str:
    if domain == "content":
        quote = choose_content_evidence(essay)
        if score >= 4:
            return f"글은 ‘{quote}’를 중심으로 입장을 제시하고 관련 논거를 이어가 내용 기준을 잘 충족해 {score}점으로 판단했다."
        if score <= 2:
            return f"글은 ‘{quote}’와 같은 입장을 제시하지만 이를 뒷받침하는 구체적 논거가 제한적이어서 {score}점으로 판단했다."
        return f"글은 ‘{quote}’를 중심 주장으로 제시하지만 논거의 구체성과 연결에는 강점과 약점이 함께 있어 {score}점으로 판단했다."

    if domain == "organization":
        quote, paragraph_count = choose_organization_evidence(essay)
        if paragraph_count <= 1:
            return f"글 전체가 한 문단으로 이어지고 ‘{quote}’까지 구조 경계가 뚜렷이 드러나지 않아 {score}점으로 판단했다."
        if score >= 4:
            return f"글이 {paragraph_count}개 문단으로 나뉘며 마지막의 ‘{quote}’까지 전개 단계를 구분해 {score}점으로 판단했다."
        return f"글이 {paragraph_count}개 문단으로 구성되고 ‘{quote}’로 이어지지만 문단 간 전개의 일관성은 부분적으로만 드러나 {score}점으로 판단했다."

    quote = choose_expression_evidence(essay)
    if score >= 4:
        return f"‘{quote}’처럼 문장이 비교적 완결된 형태로 쓰이고 의미 전달이 자연스러워 표현 영역을 {score}점으로 판단했다."
    if score <= 2:
        return f"‘{quote}’처럼 긴 문장 안에서 연결 관계가 불분명해질 수 있는 구간이 있어 표현 영역을 {score}점으로 판단했다."
    return f"‘{quote}’에서 기본적인 의미는 전달되지만 문장 연결과 표현의 명료성에 다듬을 부분이 있어 {score}점으로 판단했다."


def prediction_record(example: EssayExample, integer_scores: Sequence[int]) -> dict:
    judge = {}
    for domain, score in zip(DOMAINS, integer_scores):
        numeric_score = int(score)
        judge[domain] = {
            "score": numeric_score,
            "rationale": build_rationale(domain, numeric_score, example.essay),
        }
    return {"essay_id": example.essay_id, "judge": judge}


def validate_prediction_record(record: dict, essay: str) -> None:
    if set(record) != {"essay_id", "judge"}:
        raise AssertionError("prediction record schema mismatch")
    if set(record["judge"]) != set(DOMAINS):
        raise AssertionError("judge domains are incomplete")
    for domain in DOMAINS:
        item = record["judge"][domain]
        if not isinstance(item.get("score"), int) or not 1 <= item["score"] <= 5:
            raise AssertionError(f"invalid {domain} score")
        rationale = item.get("rationale", "")
        if not isinstance(rationale, str) or not rationale:
            raise AssertionError(f"missing {domain} rationale")
        quoted = re.findall(r"‘([^’]+)’", rationale)
        for quote in quoted:
            if quote.endswith("…"):
                quote = quote[:-1]
            if quote and quote not in " ".join(essay.split()):
                raise AssertionError(f"{domain} rationale quote is not grounded: {quote!r}")


# ---------------------------------------------------------------------------
# Training and inference
# ---------------------------------------------------------------------------


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def move_batch(batch: dict, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        batch["frames"].to(device, non_blocking=True),
        batch["mask"].to(device, non_blocking=True),
    )


@torch.no_grad()
def collect_predictions(
    model: GLIMJudgeModel, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, Optional[np.ndarray], List[EssayExample]]:
    model.eval()
    predictions = []
    targets = []
    examples: List[EssayExample] = []
    for batch in loader:
        frames, mask = move_batch(batch, device)
        output = model(frames, mask)
        predictions.append(output.float().cpu().numpy())
        if batch["labels"] is not None:
            targets.append(batch["labels"].numpy())
        examples.extend(batch["examples"])
    prediction_array = np.concatenate(predictions, axis=0)
    target_array = np.concatenate(targets, axis=0) if targets else None
    return prediction_array, target_array, examples


def save_checkpoint(
    path: str | Path,
    model: GLIMJudgeModel,
    thresholds: np.ndarray,
    metadata: dict,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "code_version": CODE_VERSION,
            "model_config": model.config(),
            "model_state": model.state_dict(),
            "thresholds": thresholds.tolist(),
            "metadata": metadata,
        },
        path,
    )


def load_judge_checkpoint(
    path: str | Path, device: torch.device
) -> Tuple[GLIMJudgeModel, np.ndarray, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != CODE_VERSION:
        raise RuntimeError(f"unsupported checkpoint version: {payload.get('code_version')}")
    model = GLIMJudgeModel(**payload["model_config"])
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device)
    thresholds = np.asarray(payload.get("thresholds", DEFAULT_THRESHOLDS), dtype=np.float64)
    return model, thresholds, payload.get("metadata", {})


def train_command(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)
    examples = load_jsonl(args.train_data, require_scores=True)
    if args.limit_train:
        examples = examples[: args.limit_train]
    if args.validation_data:
        train_examples = examples
        validation_examples = load_jsonl(args.validation_data, require_scores=True)
        if args.limit_validation:
            validation_examples = validation_examples[: args.limit_validation]
        validation_source = "external_jsonl"
    else:
        train_examples, validation_examples = stratified_split(
            examples, args.validation_ratio, args.seed
        )
        if args.limit_validation:
            validation_examples = validation_examples[: args.limit_validation]
        validation_source = "prompt_stratified_train_split"
    encoder = GLIM58Encoder()
    collator = GLIMBatchCollator(encoder, args.max_chars)
    train_loader = DataLoader(
        EssayDataset(train_examples),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        EssayDataset(validation_examples),
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )

    model = GLIMJudgeModel(
        hidden=args.hidden,
        layers=args.layers,
        dropout=args.dropout,
        scan_chunk=args.scan_chunk,
        pooling=args.pooling,
        decay_w_max=args.decay_w_max,
    )
    source_info = None
    if args.pretrained:
        source_info = load_glim1_backbone(model, args.pretrained)
    elif not args.allow_random_init:
        raise RuntimeError(
            "GLIM1 checkpoint is required. Pass a compatible checkpoint with --pretrained "
            "or explicitly use --allow-random-init for a wiring-only run."
        )
    tune_all = args.tune_backbone or not args.pretrained
    trainable_info = configure_trainable(
        model,
        tune_all,
        0 if tune_all else args.tune_last_blocks,
    )
    model.to(device)

    head_parameters = list(model.score_heads.parameters())
    backbone_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("score_heads.") and parameter.requires_grad
    ]
    groups = [{"params": head_parameters, "lr": args.head_lr}]
    if backbone_parameters:
        groups.append({"params": backbone_parameters, "lr": args.backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    use_amp = device.type == "cuda" and args.amp
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)

    best_proxy = float("inf")
    best_epoch = -1
    patience = 0
    log_records = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.pretrained and not args.tune_backbone:
            model.glim_emb.eval()
            if args.tune_last_blocks:
                for block in model.blocks[: -args.tune_last_blocks]:
                    block.eval()
                for block in model.blocks[-args.tune_last_blocks:]:
                    block.train()
            else:
                model.blocks.eval()
            model.score_heads.train()
        loss_total = 0.0
        score_total = 0.0
        rank_total = 0.0
        steps = 0
        for batch in train_loader:
            frames, mask = move_batch(batch, device)
            labels = batch["labels"].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                predictions = model(frames, mask)
                if args.loss == "huber":
                    score_loss = F.huber_loss(predictions, labels, delta=args.huber_delta)
                else:
                    score_loss = F.mse_loss(predictions, labels)
                rank_loss = pairwise_rank_loss(
                    predictions, labels, minimum_gap=args.rank_minimum_gap
                )
                loss = score_loss + args.rank_lambda * rank_loss
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    args.max_grad_norm,
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [parameter for parameter in model.parameters() if parameter.requires_grad],
                    args.max_grad_norm,
                )
                optimizer.step()
            loss_total += float(loss.item())
            score_total += float(score_loss.item())
            rank_total += float(rank_loss.item())
            steps += 1

        validation_predictions, validation_targets, _ = collect_predictions(
            model, validation_loader, device
        )
        assert validation_targets is not None
        continuous_metrics = compute_metrics(validation_targets, validation_predictions)
        thresholds = fit_thresholds(validation_targets, validation_predictions)
        integer_predictions = apply_thresholds(validation_predictions, thresholds)
        integer_metrics = compute_metrics(validation_targets, integer_predictions)
        record = {
            "epoch": epoch,
            "train_loss": loss_total / max(steps, 1),
            "train_score_loss": score_total / max(steps, 1),
            "train_rank_loss": rank_total / max(steps, 1),
            "continuous": continuous_metrics,
            "integer": integer_metrics,
            "thresholds": thresholds.tolist(),
            "selection_metric": args.selection_metric,
        }
        log_records.append(record)
        print(json.dumps(record, ensure_ascii=False))

        selected_metrics = (
            integer_metrics
            if args.selection_metric == "integer"
            else continuous_metrics
        )
        selection_proxy = selected_metrics["joint_proxy"]
        if selection_proxy < best_proxy:
            best_proxy = selection_proxy
            best_epoch = epoch
            patience = 0
            metadata = {
                "source": source_info,
                "trainable": trainable_info,
                "train_examples": len(train_examples),
                "validation_examples": len(validation_examples),
                "validation_source": validation_source,
                "seed": args.seed,
                "best_epoch": best_epoch,
                "selection_metric": args.selection_metric,
                "selection_proxy": selection_proxy,
                "continuous_metrics": continuous_metrics,
                "integer_metrics": integer_metrics,
                "elapsed_seconds": time.time() - started,
                "claim_boundary": "GLIM_J_00 pipeline baseline; not a GLIM-native binary-compute claim",
            }
            save_checkpoint(args.output, model, thresholds, metadata)
        else:
            patience += 1
            if patience >= args.patience:
                print(f"[EARLY-STOP] epoch={epoch} best_epoch={best_epoch}")
                break

    log_path = Path(args.output).with_suffix(".train.json")
    with open(log_path, "w", encoding="utf-8") as handle:
        json.dump(log_records, handle, ensure_ascii=False, indent=2)
    print(f"[SAVE] checkpoint={args.output} log={log_path}")

    best_model, best_thresholds, _ = load_judge_checkpoint(args.output, device)
    demo_loader = DataLoader(
        EssayDataset(validation_examples[: min(3, len(validation_examples))]),
        batch_size=min(3, len(validation_examples)),
        shuffle=False,
        collate_fn=collator,
    )
    demo_predictions, _, demo_examples = collect_predictions(best_model, demo_loader, device)
    demo_integer = apply_thresholds(demo_predictions, best_thresholds)
    demo_records = [
        prediction_record(example, scores)
        for example, scores in zip(demo_examples, demo_integer)
    ]
    for record, example in zip(demo_records, demo_examples):
        validate_prediction_record(record, example.essay)
    print("[GLIM-JUDGE-DEMO]")
    print(json.dumps(demo_records, ensure_ascii=False, indent=2))


def evaluate_command(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)
    model, thresholds, metadata = load_judge_checkpoint(args.checkpoint, device)
    examples = load_jsonl(args.data, require_scores=True)
    loader = DataLoader(
        EssayDataset(examples),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=GLIMBatchCollator(GLIM58Encoder(), args.max_chars),
    )
    predictions, targets, _ = collect_predictions(model, loader, device)
    assert targets is not None
    result = {
        "checkpoint_metadata": metadata,
        "continuous": compute_metrics(targets, predictions),
        "integer": compute_metrics(targets, apply_thresholds(predictions, thresholds)),
        "thresholds": thresholds.tolist(),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def predict_command(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)
    model, thresholds, _ = load_judge_checkpoint(args.checkpoint, device)
    examples = load_jsonl(args.data, require_scores=False)
    loader = DataLoader(
        EssayDataset(examples),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=GLIMBatchCollator(GLIM58Encoder(), args.max_chars),
    )
    predictions, _, ordered_examples = collect_predictions(model, loader, device)
    integer = apply_thresholds(predictions, thresholds)
    records = [
        prediction_record(example, scores)
        for example, scores in zip(ordered_examples, integer)
    ]
    for record, example in zip(records, ordered_examples):
        validate_prediction_record(record, example.essay)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)
    print(f"[SAVE] predictions={output} examples={len(records)} schema=PASS")


def inspect_command(args: argparse.Namespace) -> None:
    examples = load_jsonl(args.data, require_scores=False)
    lengths = np.asarray([len(example.essay) for example in examples])
    combined = np.asarray(
        [len(compose_input(example.prompt, example.essay, args.max_chars)) for example in examples]
    )
    groups = collections.Counter(example.prompt_group for example in examples)
    result = {
        "examples": len(examples),
        "prompt_groups": dict(sorted(groups.items())),
        "essay_chars": {
            "min": int(lengths.min()),
            "median": float(np.median(lengths)),
            "max": int(lengths.max()),
            "mean": float(lengths.mean()),
        },
        "glim_sequence_chars": {
            "min": int(combined.min()),
            "median": float(np.median(combined)),
            "max": int(combined.max()),
            "truncated": int((combined >= args.max_chars).sum()),
        },
        "labels_present": sum(example.scores is not None for example in examples),
    }
    if all(example.scores is not None for example in examples):
        labels = np.asarray([example.scores for example in examples])
        result["score_mean"] = {
            domain: float(labels[:, index].mean())
            for index, domain in enumerate(DOMAINS)
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))


def self_test_command(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    for codepoint in range(0xAC00, 0xD7A4):
        char = chr(codepoint)
        restored = decode_frame_58bit(encode_char_58bit(char))
        if restored != char:
            raise AssertionError(f"Hangul roundtrip failed: {char} -> {restored}")
    for char in (" ", "\n", ".", ",", "A", "1", "🙂"):
        if decode_frame_58bit(encode_char_58bit(char)) != char:
            raise AssertionError(f"non-Hangul roundtrip failed: {char!r}")

    examples = [
        EssayExample(
            essay_id="short",
            prompt="환경 보호에 대한 의견을 쓰시오.",
            essay="환경을 보호해야 한다. 첫째 자원을 절약할 수 있다. 따라서 모두가 실천해야 한다.",
            prompt_group="a",
            scores=(4.0, 3.75, 4.0),
        ),
        EssayExample(
            essay_id="long",
            prompt="인공지능 활용에 대한 의견을 쓰시오.",
            essay=("인공지능은 사회에 도움을 줄 수 있다. 그러나 책임 있는 활용이 필요하다.\n" * 40),
            prompt_group="b",
            scores=(3.5, 4.0, 3.75),
        ),
    ]
    collator = GLIMBatchCollator(GLIM58Encoder(), max_chars=1400)
    batch = collator(examples)
    model = GLIMJudgeModel(hidden=32, layers=2, dropout=0.0, scan_chunk=8)
    model.eval()
    with torch.no_grad():
        first = model(batch["frames"], batch["mask"])
        second = model(batch["frames"], batch["mask"])
    if not torch.equal(first, second):
        raise AssertionError("deterministic inference failed")
    if not bool(((first >= 1.0) & (first <= 5.0)).all()):
        raise AssertionError("score range failed")

    short_decay_model = GLIMJudgeModel(
        hidden=32,
        layers=1,
        dropout=0.0,
        scan_chunk=8,
        pooling="mean",
        decay_w_max=-0.001,
    )
    long_decay_ceiling = -math.log(2.0) / 1792.0
    long_decay_model = GLIMJudgeModel(
        hidden=32,
        layers=1,
        dropout=0.0,
        scan_chunk=8,
        pooling="mean",
        decay_w_max=long_decay_ceiling,
    )
    long_decay_model.load_state_dict(short_decay_model.state_dict(), strict=True)
    with torch.no_grad():
        for candidate in (short_decay_model, long_decay_model):
            candidate.blocks[0].tm.w.fill_(0.0)
        short_decay_output = short_decay_model(batch["frames"], batch["mask"])
        long_decay_output = long_decay_model(batch["frames"], batch["mask"])
    if torch.equal(short_decay_output, long_decay_output):
        raise AssertionError("per-checkpoint decay ceiling has no forward effect")
    restored_config = GLIMJudgeModel(**long_decay_model.config()).config()
    if not math.isclose(
        restored_config["decay_w_max"],
        long_decay_ceiling,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise AssertionError("decay ceiling is not checkpoint-config persistent")

    partial_model = GLIMJudgeModel(
        hidden=32,
        layers=4,
        dropout=0.0,
        scan_chunk=8,
        pooling="mean",
    )
    partial_info = configure_trainable(
        partial_model, tune_backbone=False, tune_last_blocks=2
    )
    if any(
        parameter.requires_grad
        for parameter in partial_model.glim_emb.parameters()
    ):
        raise AssertionError("partial tuning unexpectedly enabled the embedding")
    if any(
        parameter.requires_grad
        for block in partial_model.blocks[:2]
        for parameter in block.parameters()
    ):
        raise AssertionError("partial tuning enabled an early RWKV block")
    if not all(
        parameter.requires_grad
        for block in partial_model.blocks[2:]
        for parameter in block.parameters()
    ):
        raise AssertionError("partial tuning did not enable the last RWKV blocks")
    if not all(
        parameter.requires_grad
        for parameter in partial_model.score_heads.parameters()
    ):
        raise AssertionError("partial tuning did not enable score heads")
    if not (
        0
        < partial_info["trainable_parameters"]
        < partial_info["total_parameters"]
    ):
        raise AssertionError("partial tuning parameter count is invalid")

    integer = apply_thresholds(first.numpy(), DEFAULT_THRESHOLDS)
    for example, scores in zip(examples, integer):
        record = prediction_record(example, scores)
        validate_prediction_record(record, example.essay)
        json.dumps(record, ensure_ascii=False)
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "hangul_roundtrip": 11172,
                "nonhangul_roundtrip": 7,
                "long_input_chars": len(examples[1].essay),
                "deterministic": True,
                "decay_ceiling_forward_effect": "PASS",
                "decay_ceiling_config_persistence": "PASS",
                "last_block_supervised_tuning": "PASS",
                "score_range": "PASS",
                "json_schema": "PASS",
                "grounded_quote": "PASS",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="inspect a competition JSONL")
    inspect_parser.add_argument("--data", required=True)
    inspect_parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    inspect_parser.set_defaults(function=inspect_command)

    train_parser = subparsers.add_parser("train", help="train GLIM Judge J00")
    train_parser.add_argument("--train-data", required=True)
    train_parser.add_argument("--validation-data", default=None)
    train_parser.add_argument("--pretrained", default=None)
    train_parser.add_argument("--allow-random-init", action="store_true")
    train_parser.add_argument("--tune-backbone", action="store_true")
    train_parser.add_argument(
        "--tune-last-blocks",
        type=int,
        default=0,
        help="supervised-tune only the last N RWKV blocks plus score heads",
    )
    train_parser.add_argument("--output", default="output/glim_j_00_best.pt")
    train_parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train_parser.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    train_parser.add_argument("--layers", type=int, default=DEFAULT_LAYERS)
    train_parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    train_parser.add_argument("--scan-chunk", type=int, default=DEFAULT_SCAN_CHUNK)
    train_parser.add_argument("--decay-w-max", type=float, default=DECAY_W_MAX)
    train_parser.add_argument("--pooling", choices=("last", "mean", "last_mean"), default="last_mean")
    train_parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--eval-batch-size", type=int, default=8)
    train_parser.add_argument("--epochs", type=int, default=12)
    train_parser.add_argument("--patience", type=int, default=3)
    train_parser.add_argument("--validation-ratio", type=float, default=0.2)
    train_parser.add_argument("--limit-train", type=int, default=0)
    train_parser.add_argument("--limit-validation", type=int, default=0)
    train_parser.add_argument("--head-lr", type=float, default=1e-3)
    train_parser.add_argument("--backbone-lr", type=float, default=2e-5)
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--max-grad-norm", type=float, default=1.0)
    train_parser.add_argument("--loss", choices=("mse", "huber"), default="mse")
    train_parser.add_argument("--huber-delta", type=float, default=0.5)
    train_parser.add_argument("--rank-lambda", type=float, default=0.0)
    train_parser.add_argument("--rank-minimum-gap", type=float, default=0.5)
    train_parser.add_argument(
        "--selection-metric",
        choices=("continuous", "integer"),
        default="continuous",
        help="metric family used for best-checkpoint selection and early stopping",
    )
    train_parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    train_parser.set_defaults(function=train_command)

    evaluate_parser = subparsers.add_parser("evaluate", help="evaluate a labelled JSONL")
    evaluate_parser.add_argument("--checkpoint", required=True)
    evaluate_parser.add_argument("--data", required=True)
    evaluate_parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    evaluate_parser.add_argument("--batch-size", type=int, default=8)
    evaluate_parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    evaluate_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    evaluate_parser.set_defaults(function=evaluate_command)

    predict_parser = subparsers.add_parser("predict", help="write official JSON predictions")
    predict_parser.add_argument("--checkpoint", required=True)
    predict_parser.add_argument("--data", required=True)
    predict_parser.add_argument("--output", default="output/glim_j_00_predictions.json")
    predict_parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    predict_parser.add_argument("--batch-size", type=int, default=8)
    predict_parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    predict_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    predict_parser.set_defaults(function=predict_command)

    self_test_parser = subparsers.add_parser("self-test", help="run CPU wiring tests")
    self_test_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    self_test_parser.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
