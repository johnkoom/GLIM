#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 619: GLIM60 vs legal tensor lift vs shuffled-lift control.

Paste this whole file into one Colab cell and run it.  The default run is a
strict 1,000-step scout.  Only a large effect survives:

    B-A >= 0.30 BPC and B-C >= 0.10 BPC

A: canonical flat GLIM58 -> Linear(58, H) -> GLIM60 RWKV body
B: A + deterministic cho x jung x jong Boolean tensor lift
C: A + the same lift rows shuffled inside matched frequency bins

All three arms use the same corpus, batches, dropout seeds, body, joint
softmax, optimizer schedule, and copied shared initialization.  B and C have
identical trainable parameter counts.  Step 0 is exactly identical.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


EXPERIMENT = "GLIM3_619_GLIM58_LEGAL_TENSOR_LIFT_3ARM_V1"

TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
MIN_FREQ = 5
SEQ_LEN = 256
BATCH_SIZE = 12
TOTAL_STEPS = 1_000
HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 64
LR = 8e-4
WEIGHT_DECAY = 0.01
LABEL_SMOOTH = 0.1
WARMUP_STEPS = 200
MIN_LR_RATIO = 0.1
MAX_GRAD_NORM = 1.0
SEED = 619_101
LIFT_SEED = 619_001

BPC_EVERY = 100
LOG_EVERY = 50
STEP_PROBE_WINDOWS = 64
MILESTONE_EVERY = 500
MILESTONE_WINDOWS = 256
GEN_EVERY = 1_000
GEN_NEW_CHARS = 96
GEN_PROMPTS = (
    "오늘 연구실에서 우리는",
    "인공지능이 긴 문맥을 기억하려면",
    "사랑이란",
)

JACKPOT_GAIN_VS_A = 0.30
JACKPOT_GAIN_VS_C = 0.10
UNK_ID = 0
STRUCT_DIM = 58

DEFAULT_ROOT = Path("/content/drive/MyDrive/GLIM3_619")
DEFAULT_CORPUS = Path("/content/drive/MyDrive/korean_corpus.txt")


# ---------------------------------------------------------------------------
# Canonical GLIM58 codec
# ---------------------------------------------------------------------------

X = "10"
Y = "11"
O = "0"
DIR_UP = "00"
DIR_DOWN = "01"
DIR_LEFT = "10"
DIR_RIGHT = "11"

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
    "ㄱ": X + Y,
    "ㄲ": X + Y + X + Y,
    "ㄴ": Y + X,
    "ㄷ": X + Y + X,
    "ㄸ": X + Y + X + X + Y + X,
    "ㄹ": X + Y + X + Y + X,
    "ㅁ": Y + X + Y + X,
    "ㅂ": Y + Y + X + X,
    "ㅃ": Y + Y + X + X + Y + Y + X + X,
    "ㅅ": Y + Y,
    "ㅆ": Y + Y + Y + Y,
    "ㅇ": O,
    "ㅈ": X + Y + Y,
    "ㅉ": X + Y + Y + X + Y + Y,
    "ㅊ": Y + X + Y + Y,
    "ㅋ": X + X + Y,
    "ㅌ": X + Y + X + X,
    "ㅍ": X + Y + Y + X,
    "ㅎ": Y + X + O,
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

VOWEL_BITS = {
    "ㅏ": Y + DIR_RIGHT,
    "ㅐ": Y + DIR_RIGHT + Y,
    "ㅑ": Y + DIR_RIGHT + Y + DIR_RIGHT,
    "ㅒ": Y + DIR_RIGHT + Y + DIR_RIGHT + Y,
    "ㅓ": Y + DIR_LEFT,
    "ㅔ": Y + DIR_LEFT + Y,
    "ㅕ": Y + DIR_LEFT + Y + DIR_LEFT,
    "ㅖ": Y + DIR_LEFT + Y + DIR_LEFT + Y,
    "ㅗ": X + DIR_UP,
    "ㅘ": X + DIR_UP + Y + DIR_RIGHT,
    "ㅙ": X + DIR_UP + Y + DIR_RIGHT + Y,
    "ㅚ": X + DIR_UP + Y,
    "ㅛ": X + DIR_UP + X + DIR_UP,
    "ㅜ": X + DIR_DOWN,
    "ㅝ": X + DIR_DOWN + Y + DIR_LEFT,
    "ㅞ": X + DIR_DOWN + Y + DIR_LEFT + Y,
    "ㅟ": X + DIR_DOWN + Y,
    "ㅠ": X + DIR_DOWN + X + DIR_DOWN,
    "ㅡ": X,
    "ㅢ": X + Y,
    "ㅣ": Y,
}

CHO_LEN_BITS, CHO_SLOT = 5, 16
JUNG_LEN_BITS, JUNG_SLOT = 4, 10
JONG_LEN_BITS, JONG_SLOT = 5, 18
NONHANGUL_CP_BITS = 21


def consonant_bits(jamo: str) -> str:
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    return COMPOUND_JONG_BITS[jamo]


def split_hangul(char: str) -> tuple[int, int, int] | None:
    if len(char) != 1:
        return None
    value = ord(char) - 0xAC00
    if not 0 <= value <= 11_171:
        return None
    return value // 588, (value % 588) // 28, value % 28


def bits58(char: str) -> list[float]:
    parts = split_hangul(char)
    if parts is None:
        codepoint = min(ord(char), 0x10FFFF) if len(char) == 1 else 0
        encoded = (
            "0" * CHO_LEN_BITS
            + format(codepoint, f"0{NONHANGUL_CP_BITS}b")
            + "0" * (STRUCT_DIM - CHO_LEN_BITS - NONHANGUL_CP_BITS)
        )
        return [float(bit) for bit in encoded]

    cho_index, jung_index, jong_index = parts
    cho = consonant_bits(CHOSUNG_LIST[cho_index])
    jung = VOWEL_BITS[JUNGSUNG_LIST[jung_index]]
    jong_jamo = JONGSUNG_LIST[jong_index]
    jong = consonant_bits(jong_jamo) if jong_jamo else ""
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


# ---------------------------------------------------------------------------
# Legal Boolean tensor lift
# ---------------------------------------------------------------------------


def axis_rows(
    jamos: Sequence[str], kind: str, length_bits: int, slot_bits: int
) -> np.ndarray:
    rows = []
    for jamo in jamos:
        if kind == "consonant":
            payload = consonant_bits(jamo) if jamo else ""
        elif kind == "vowel":
            payload = VOWEL_BITS[jamo]
        else:
            raise ValueError(kind)
        encoded = format(len(payload), f"0{length_bits}b") + payload.ljust(
            slot_bits, "0"
        )
        rows.append([int(bit) for bit in encoded])
    return np.asarray(rows, dtype=np.int8)


def full_rank_boolean_basis(
    table: np.ndarray, max_degree: int
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    columns = [np.ones(len(table), dtype=np.int8)]
    names: list[tuple[int, ...]] = [()]
    seen = {columns[0].tobytes()}
    for degree in range(1, max_degree + 1):
        for indices in itertools.combinations(range(table.shape[1]), degree):
            column = np.prod(table[:, indices], axis=1, dtype=np.int8)
            key = column.tobytes()
            if not np.any(column) or key in seen:
                continue
            seen.add(key)
            columns.append(column)
            names.append(indices)

    candidates = np.stack(columns, axis=1)
    selected: list[int] = []
    current = np.empty((len(table), 0), dtype=np.float64)
    rank = 0
    for index in range(candidates.shape[1]):
        trial = np.column_stack((current, candidates[:, index]))
        trial_rank = int(np.linalg.matrix_rank(trial, tol=1e-9))
        if trial_rank > rank:
            selected.append(index)
            current = trial
            rank = trial_rank
            if rank == len(table):
                break
    if rank != len(table):
        raise RuntimeError(f"axis rank failure: {rank}/{len(table)}")
    return candidates[:, selected].astype(np.int8), [names[i] for i in selected]


def build_all_hangul_lift(hidden: int, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    cho_raw = axis_rows(CHOSUNG_LIST, "consonant", CHO_LEN_BITS, CHO_SLOT)
    jung_raw = axis_rows(JUNGSUNG_LIST, "vowel", JUNG_LEN_BITS, JUNG_SLOT)
    jong_raw = axis_rows(JONGSUNG_LIST, "consonant", JONG_LEN_BITS, JONG_SLOT)
    cho, cho_names = full_rank_boolean_basis(cho_raw, 2)
    jung, jung_names = full_rank_boolean_basis(jung_raw, 3)
    jong, jong_names = full_rank_boolean_basis(jong_raw, 2)
    if cho.shape[1] != 19 or jung.shape[1] != 21 or jong.shape[1] != 28:
        raise AssertionError("unexpected legal basis width")

    width = 19 * 21 * 28
    rng = np.random.default_rng(seed)
    buckets = rng.integers(0, hidden, size=width, dtype=np.int32)
    signs = rng.choice(np.asarray([-1, 1], dtype=np.int16), size=width)
    lifted = np.zeros((11_172, hidden), dtype=np.int16)
    row = 0
    for c in range(19):
        c_active = np.flatnonzero(cho[c])
        for v in range(21):
            v_active = np.flatnonzero(jung[v])
            for f in range(28):
                f_active = np.flatnonzero(jong[f])
                feature_ids = (
                    ((c_active[:, None, None] * 21) + v_active[None, :, None])
                    * 28
                    + f_active[None, None, :]
                ).reshape(-1)
                np.add.at(lifted[row], buckets[feature_ids], signs[feature_ids])
                row += 1

    work = lifted.astype(np.float32)
    norm = np.sqrt(np.mean(work * work, axis=1, keepdims=True)).clip(1e-6)
    normalized = work / norm
    gram = normalized.astype(np.float64).T @ normalized.astype(np.float64)
    eigenvalues = np.linalg.eigvalsh(gram)
    rank = int(np.count_nonzero(eigenvalues > eigenvalues[-1] * 1e-10))
    unique = int(np.unique(lifted, axis=0).shape[0])
    audit = {
        "raw_rank": 38,
        "axis_ranks": [19, 21, 28],
        "axis_degrees": [2, 3, 2],
        "exact_tensor_rank": 11_172,
        "sketch_dimension": hidden,
        "sketch_rank": rank,
        "unique_rows": unique,
        "collision_count": 11_172 - unique,
        "max_abs_before_normalization": int(np.abs(lifted).max()),
        "selected_monomials": {
            "cho": [list(item) for item in cho_names],
            "jung": [list(item) for item in jung_names],
            "jong": [list(item) for item in jong_names],
        },
    }
    if rank != min(hidden, 11_172) or unique != 11_172:
        raise RuntimeError(f"lift audit failed: {audit}")
    return normalized, audit


def build_model_tables(
    chars: list[str], frequencies: np.ndarray, hidden: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    raw = torch.tensor(
        [[0.0] * STRUCT_DIM] + [bits58(char) for char in chars],
        dtype=torch.float32,
    )
    all_hangul, lift_audit = build_all_hangul_lift(hidden, seed)
    true_lift = np.zeros((len(chars) + 1, hidden), dtype=np.float32)
    groups: dict[tuple[bool, int], list[int]] = {}
    for token_id, char in enumerate(chars, start=1):
        parts = split_hangul(char)
        if parts is not None:
            syllable_index = ord(char) - 0xAC00
            true_lift[token_id] = all_hangul[syllable_index]
        frequency_bin = int(math.floor(math.log2(int(frequencies[token_id]) + 1)))
        groups.setdefault((parts is not None, frequency_bin), []).append(token_id)

    shuffled = true_lift.copy()
    rng = np.random.default_rng(seed + 99)
    moved = 0
    eligible = 0
    for (is_hangul, _frequency_bin), indices in groups.items():
        if not is_hangul or len(indices) < 2:
            continue
        order = np.asarray(indices, dtype=np.int64)
        rng.shuffle(order)
        source = order
        destination = np.roll(order, 1)
        shuffled[source] = true_lift[destination]
        moved += int(np.count_nonzero(source != destination))
        eligible += len(indices)

    hangul_ids = [
        token_id
        for token_id, char in enumerate(chars, start=1)
        if split_hangul(char) is not None
    ]
    different = int(
        np.count_nonzero(
            np.any(true_lift[hangul_ids] != shuffled[hangul_ids], axis=1)
        )
    )
    table_audit = lift_audit | {
        "vocab_size": len(chars) + 1,
        "vocab_hangul_rows": len(hangul_ids),
        "shuffled_eligible_rows": eligible,
        "shuffled_moved_rows": moved,
        "true_control_different_rows": different,
        "true_control_difference_rate": different / max(1, len(hangul_ids)),
        "true_lift_sha256": hashlib.sha256(true_lift.tobytes()).hexdigest(),
        "shuffled_lift_sha256": hashlib.sha256(shuffled.tobytes()).hexdigest(),
    }
    return raw, torch.from_numpy(true_lift), torch.from_numpy(shuffled), table_audit


# ---------------------------------------------------------------------------
# GLIM60 body
# ---------------------------------------------------------------------------


class RawProjection(nn.Module):
    def __init__(self, raw_table: torch.Tensor, hidden: int, dropout: float):
        super().__init__()
        self.register_buffer("struct_table", raw_table.detach().clone())
        self.linear = nn.Linear(STRUCT_DIM, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.drop(self.norm(self.linear(self.struct_table[token_ids])))


class LiftProjection(RawProjection):
    def __init__(
        self,
        raw_table: torch.Tensor,
        lift_table: torch.Tensor,
        hidden: int,
        dropout: float,
    ):
        super().__init__(raw_table, hidden, dropout)
        if lift_table.shape != (raw_table.shape[0], hidden):
            raise ValueError("lift table shape mismatch")
        self.register_buffer("lift_table", lift_table.detach().clone())
        self.lift_linear = nn.Linear(hidden, hidden, bias=False)
        self.lift_norm = nn.LayerNorm(hidden)
        self.lift_gate = nn.Parameter(torch.zeros(()))

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        base = self.norm(self.linear(self.struct_table[token_ids]))
        lifted = self.lift_norm(self.lift_linear(self.lift_table[token_ids]))
        merged = base + torch.tanh(self.lift_gate) * lifted
        return self.drop(merged)


class RWKVTimeMixing(nn.Module):
    def __init__(self, hidden: int, seq_len: int, scan_chunk: int):
        super().__init__()
        self.hidden = hidden
        self.scan_chunk = max(1, int(scan_chunk))
        self.decay_w_max = -math.log(2.0) / float(seq_len)
        self.mu_r = nn.Parameter(torch.full((hidden,), 0.5))
        self.mu_k = nn.Parameter(torch.full((hidden,), 0.5))
        self.mu_v = nn.Parameter(torch.full((hidden,), 0.5))
        self.W_r = nn.Linear(hidden, hidden, bias=False)
        self.W_k = nn.Linear(hidden, hidden, bias=False)
        self.W_v = nn.Linear(hidden, hidden, bias=False)
        self.W_o = nn.Linear(hidden, hidden, bias=False)
        self.w = nn.Parameter(torch.full((hidden,), -0.5))

    def effective_w(self) -> torch.Tensor:
        return torch.clamp(self.w, max=self.decay_w_max)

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
        r = torch.sigmoid(self.W_r(mix_r * x + (1.0 - mix_r) * previous))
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
        memory = torch.empty(batch, length, hidden, device=x.device, dtype=work_dtype)
        for left in range(0, length, self.scan_chunk):
            right = min(left + self.scan_chunk, length)
            value_chunk = weighted_value[:, left:right]
            weight_chunk = weight[:, left:right]
            numerator_before, numerator = self.scan(numerator, value_chunk, decay)
            denominator_before, denominator = self.scan(denominator, weight_chunk, decay)
            memory[:, left:right] = (
                numerator_before + value_chunk
            ) / (denominator_before + weight_chunk + 1e-8)
        return self.W_o((r.to(work_dtype) * memory).to(x.dtype))


class RWKVBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float, seq_len: int, scan_chunk: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.tm = RWKVTimeMixing(hidden, seq_len, scan_chunk)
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


class GLIMLanguageModel(nn.Module):
    def __init__(
        self,
        raw_table: torch.Tensor,
        hidden: int,
        layers: int,
        dropout: float,
        seq_len: int,
        scan_chunk: int,
        lift_table: torch.Tensor | None = None,
    ):
        super().__init__()
        if lift_table is None:
            self.projection = RawProjection(raw_table, hidden, dropout)
        else:
            self.projection = LiftProjection(raw_table, lift_table, hidden, dropout)
        self.blocks = nn.ModuleList(
            [RWKVBlock(hidden, dropout, seq_len, scan_chunk) for _ in range(layers)]
        )
        self.head = nn.Linear(hidden, int(raw_table.shape[0]))

    def hidden_states(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.projection(token_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return hidden

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden_states(token_ids))


def copy_shared_initialization(
    source: nn.Module, targets: Iterable[nn.Module]
) -> dict[str, Any]:
    source_state = source.state_dict()
    copied_by_target = []
    for target in targets:
        target_state = target.state_dict()
        copied = 0
        with torch.no_grad():
            for name, value in source_state.items():
                if name in target_state and target_state[name].shape == value.shape:
                    target_state[name].copy_(value)
                    copied += 1
        target.load_state_dict(target_state, strict=True)
        copied_by_target.append(copied)

    max_abs = 0.0
    checked = 0
    for target in targets:
        target_state = target.state_dict()
        for name, value in source_state.items():
            if name in target_state and target_state[name].shape == value.shape:
                max_abs = max(max_abs, float((value - target_state[name]).abs().max()))
                checked += 1
    if max_abs != 0.0:
        raise AssertionError(f"shared initialization mismatch: {max_abs}")
    return {
        "copied_tensors_per_target": copied_by_target,
        "checked_tensors": checked,
        "max_abs": max_abs,
    }


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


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
    corpus = Path(args.corpus)
    if not corpus.is_file():
        fallback = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")
        if fallback.is_file():
            corpus = fallback
            args.corpus = str(fallback)
        else:
            raise FileNotFoundError(corpus)
    cache = Path(args.cache)
    config = DataConfig(
        corpus=str(corpus.resolve()),
        train_chars=args.train_chars,
        val_chars=args.val_chars,
        min_freq=args.min_freq,
    )
    config_json = json.dumps(asdict(config), ensure_ascii=False, sort_keys=True)
    if cache.is_file() and not args.rebuild_cache:
        payload = np.load(cache, allow_pickle=True)
        if {"train", "val", "chars"}.issubset(payload.files):
            if (
                args.train_chars == 50_000_000
                and args.val_chars == 2_000_000
                and args.min_freq == 5
                and len(payload["train"]) == args.train_chars
                and len(payload["val"]) >= args.val_chars
            ):
                train_ids = payload["train"].astype(np.int32, copy=False)
                val_ids = payload["val"].astype(np.int32, copy=False)
                chars = list(payload["chars"])
                frequencies = np.bincount(
                    train_ids.astype(np.int64), minlength=len(chars) + 1
                ).astype(np.int64)
                digest = hashlib.sha256()
                digest.update(train_ids[:1_000_000].tobytes())
                digest.update("".join(chars).encode("utf-8"))
                print(f"[619-CACHE] compatible legacy hit {cache}")
                return DataBundle(
                    train_ids, val_ids, chars, frequencies, digest.hexdigest()
                )
        if "config" in payload.files and str(payload["config"].item()) == config_json:
            print(f"[619-CACHE] hit {cache}")
            return DataBundle(
                payload["train_ids"],
                payload["val_ids"],
                list(payload["chars"]),
                payload["frequencies"],
                str(payload["corpus_prefix_sha256"].item()),
            )

    required = args.train_chars + args.val_chars + args.seq_len + 2
    print(f"[619-DATA] reading {required:,} chars from {corpus}")
    text = read_exact_prefix(corpus, required)
    train_text = text[: args.train_chars]
    val_text = text[
        args.train_chars : args.train_chars + args.val_chars + args.seq_len + 2
    ]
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
    prefix_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache,
        config=np.asarray(config_json),
        train_ids=train_ids,
        val_ids=val_ids,
        chars=np.asarray(chars),
        frequencies=frequencies,
        corpus_prefix_sha256=np.asarray(prefix_sha),
    )
    print(
        f"[619-CACHE] wrote {cache} vocab={len(chars)+1:,} "
        f"trainUNK={(train_ids == 0).mean():.6%} valUNK={(val_ids == 0).mean():.6%}"
    )
    return DataBundle(train_ids, val_ids, chars, frequencies, prefix_sha)


def make_schedule(
    train_length: int, seq_len: int, batch_size: int, steps: int, seed: int
) -> np.ndarray:
    starts = np.arange(0, train_length - seq_len - 2, seq_len, dtype=np.int64)
    if not len(starts):
        raise ValueError("training corpus is too short")
    rng = np.random.default_rng(seed)
    needed = batch_size * steps
    pieces = []
    count = 0
    while count < needed:
        piece = rng.permutation(starts)
        pieces.append(piece)
        count += len(piece)
    return np.concatenate(pieces)[:needed].reshape(steps, batch_size)


def validation_starts(val_length: int, seq_len: int, windows: int) -> np.ndarray:
    maximum = val_length - seq_len - 2
    count = min(windows, maximum + 1)
    return np.linspace(0, maximum, num=count, dtype=np.int64)


def pack_batch(
    ids: np.ndarray, starts: np.ndarray, seq_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(seq_len, dtype=np.int64)[None, :]
    index = starts[:, None] + offsets
    x = torch.from_numpy(ids[index].astype(np.int64, copy=False)).to(device)
    y = torch.from_numpy(ids[index + 1].astype(np.int64, copy=False)).to(device)
    return x, y


# ---------------------------------------------------------------------------
# Train, evaluate, generate
# ---------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_step_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_context(device: torch.device, dtype: torch.dtype):
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda")


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    x: torch.Tensor,
    y: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with autocast_context(device, amp_dtype):
        logits = model(x)
        loss = F.cross_entropy(
            logits.transpose(1, 2), y, label_smoothing=args.label_smoothing
        )
    metric_ce = F.cross_entropy(logits.float().transpose(1, 2), y).detach()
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


@torch.inference_mode()
def evaluate_bpc(
    model: nn.Module,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, float | int]:
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    correct = 0
    tokens = 0
    for left in range(0, len(starts), batch_size):
        x, y = pack_batch(ids, starts[left : left + batch_size], seq_len, device)
        with autocast_context(device, amp_dtype):
            logits = model(x)
        loss_sum += float(
            F.cross_entropy(logits.float().transpose(1, 2), y, reduction="sum")
        )
        correct += int((logits.argmax(dim=-1) == y).sum())
        tokens += int(y.numel())
    if was_training:
        model.train()
    ce = loss_sum / max(1, tokens)
    return {
        "windows": int(len(starts)),
        "tokens": tokens,
        "bpc": ce / math.log(2.0),
        "accuracy": correct / max(1, tokens),
    }


def make_scheduler(
    optimizer: torch.optim.Optimizer, steps: int, warmup: int, minimum: float
) -> torch.optim.lr_scheduler.LambdaLR:
    def multiplier(step: int) -> float:
        if step < warmup:
            return max(1, step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, steps - warmup)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return minimum + (1.0 - minimum) * cosine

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
) -> str:
    was_training = model.training
    model.eval()
    char_to_id = {char: index for index, char in enumerate(chars, start=1)}
    id_to_char = {index: char for index, char in enumerate(chars, start=1)}
    token_ids = [char_to_id.get(char, UNK_ID) for char in prompt] or [UNK_ID]
    generated = []
    for _ in range(max_new):
        x = torch.tensor([token_ids[-seq_len:]], dtype=torch.long, device=device)
        with autocast_context(device, amp_dtype):
            logits = model(x)
        next_id = int(logits[0, -1].float().argmax())
        token_ids.append(next_id)
        generated.append(id_to_char.get(next_id, "□"))
    if was_training:
        model.train()
    return prompt + "".join(generated)


def repeat4(text: str) -> float:
    total = max(0, len(text) - 3)
    if total == 0:
        return 0.0
    grams = [text[index : index + 4] for index in range(total)]
    return 1.0 - len(set(grams)) / total


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def atomic_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def gate_value(model: GLIMLanguageModel) -> float:
    projection = model.projection
    if isinstance(projection, LiftProjection):
        return float(torch.tanh(projection.lift_gate.detach()).cpu())
    return 0.0


def milestone(
    step: int,
    models: dict[str, GLIMLanguageModel],
    data: DataBundle,
    starts: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    amp_dtype: torch.dtype,
    generate: bool,
) -> dict[str, Any]:
    metrics = {
        name: evaluate_bpc(
            model,
            data.val_ids,
            starts,
            args.seq_len,
            args.eval_batch_size,
            device,
            amp_dtype,
        )
        for name, model in models.items()
    }
    gain_ba = float(metrics["A"]["bpc"] - metrics["B"]["bpc"])
    gain_bc = float(metrics["C"]["bpc"] - metrics["B"]["bpc"])
    record: dict[str, Any] = {
        "step": step,
        "arms": metrics,
        "gain_B_vs_A": gain_ba,
        "gain_B_vs_C": gain_bc,
        "lift_gate_B": gate_value(models["B"]),
        "lift_gate_C": gate_value(models["C"]),
        "generations": [],
    }
    print(
        f"[MILESTONE {step}] A={metrics['A']['bpc']:.5f} "
        f"B={metrics['B']['bpc']:.5f} C={metrics['C']['bpc']:.5f} | "
        f"B-A={gain_ba:+.5f} B-C={gain_bc:+.5f} "
        f"gate={record['lift_gate_B']:+.4f}/{record['lift_gate_C']:+.4f}",
        flush=True,
    )
    if generate:
        for prompt in GEN_PROMPTS:
            row = {"prompt": prompt}
            for name, model in models.items():
                text = generate_greedy(
                    model,
                    prompt,
                    data.chars,
                    args.seq_len,
                    args.gen_new_chars,
                    device,
                    amp_dtype,
                )
                row[name] = text
                row[f"repeat4_{name}"] = repeat4(text)
                print(f"[GEN/{step}/{name}] {text}")
            record["generations"].append(row)
    return record


def mount_drive_if_needed(paths: Iterable[Path]) -> None:
    if not any(str(path).startswith("/content/drive/") for path in paths):
        return
    try:
        from google.colab import drive  # type: ignore

        drive.mount("/content/drive")
    except ImportError:
        pass


def run(args: argparse.Namespace) -> dict[str, Any]:
    paths = [Path(args.corpus), Path(args.cache), Path(args.results), Path(args.output)]
    mount_drive_if_needed(paths)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA required; use --allow-cpu only for tiny debugging")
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
    print(
        f"[619-DEVICE] {device} AMP={device.type == 'cuda'} dtype={amp_dtype} "
        f"arms=A_raw/B_true/C_shuffled"
    )

    seed_everything(args.seed)
    data = load_or_build_data(args)
    raw, true_lift, shuffled_lift, lift_audit = build_model_tables(
        data.chars, data.frequencies, args.hidden, args.lift_seed
    )
    print(
        f"[619-LIFT] raw_rank={lift_audit['raw_rank']} "
        f"tensor_rank={lift_audit['exact_tensor_rank']} "
        f"sketch_rank={lift_audit['sketch_rank']} collisions={lift_audit['collision_count']} "
        f"control_diff={lift_audit['true_control_difference_rate']:.3%}"
    )

    def make(lift: torch.Tensor | None) -> GLIMLanguageModel:
        return GLIMLanguageModel(
            raw,
            args.hidden,
            args.layers,
            args.dropout,
            args.seq_len,
            args.scan_chunk,
            lift,
        )

    seed_everything(args.seed)
    model_a = make(None)
    seed_everything(args.seed)
    model_b = make(true_lift)
    seed_everything(args.seed)
    model_c = make(shuffled_lift)
    init_audit = copy_shared_initialization(model_a, (model_b, model_c))
    extra_max_abs = 0.0
    for left, right in (
        (model_b.projection.lift_linear.weight, model_c.projection.lift_linear.weight),
        (model_b.projection.lift_norm.weight, model_c.projection.lift_norm.weight),
        (model_b.projection.lift_norm.bias, model_c.projection.lift_norm.bias),
        (model_b.projection.lift_gate, model_c.projection.lift_gate),
    ):
        extra_max_abs = max(extra_max_abs, float((left - right).abs().max()))
    if extra_max_abs != 0.0:
        raise AssertionError("B/C trainable lift initialization differs")

    models = {"A": model_a.to(device), "B": model_b.to(device), "C": model_c.to(device)}
    with torch.inference_mode():
        probe = torch.arange(min(128, len(data.chars) + 1), device=device).view(1, -1)
        for model in models.values():
            model.eval()
        logits_a = model_a(probe).float()
        logits_b = model_b(probe).float()
        logits_c = model_c(probe).float()
        step0_max_abs = max(
            float((logits_a - logits_b).abs().max()),
            float((logits_a - logits_c).abs().max()),
        )
        step0_argmax_mismatch = max(
            float((logits_a.argmax(-1) != logits_b.argmax(-1)).float().mean()),
            float((logits_a.argmax(-1) != logits_c.argmax(-1)).float().mean()),
        )
    if step0_max_abs != 0.0 or step0_argmax_mismatch != 0.0:
        raise AssertionError("step-0 identity failed")

    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        for name, model in models.items()
    }
    schedulers = {
        name: make_scheduler(opt, args.steps, args.warmup_steps, args.min_lr_ratio)
        for name, opt in optimizers.items()
    }
    scaler_enabled = device.type == "cuda" and amp_dtype == torch.float16
    scalers = {
        name: torch.amp.GradScaler("cuda", enabled=scaler_enabled) for name in models
    }
    schedule = make_schedule(
        len(data.train_ids), args.seq_len, args.batch_size, args.steps, args.seed + 1
    )
    probe_starts = validation_starts(
        len(data.val_ids), args.seq_len, args.step_probe_windows
    )
    milestone_starts = validation_starts(
        len(data.val_ids), args.seq_len, args.milestone_windows
    )

    config = {
        "experiment": EXPERIMENT,
        "corpus": str(args.corpus),
        "corpus_prefix_sha256": data.corpus_prefix_sha256,
        "train_chars": args.train_chars,
        "val_chars": args.val_chars,
        "vocab_size": len(data.chars) + 1,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "hidden": args.hidden,
        "layers": args.layers,
        "dropout": args.dropout,
        "lr": args.lr,
        "seed": args.seed,
        "lift_seed": args.lift_seed,
        "parameters": {name: parameter_count(model) for name, model in models.items()},
        "jackpot_thresholds": {
            "gain_B_vs_A": JACKPOT_GAIN_VS_A,
            "gain_B_vs_C": JACKPOT_GAIN_VS_C,
        },
        "step0_identity": {
            "max_abs": step0_max_abs,
            "argmax_mismatch": step0_argmax_mismatch,
        },
        "initialization": init_audit | {"B_C_extra_max_abs": extra_max_abs},
        "lift_audit": lift_audit,
        "claim_boundary": (
            "1k-step same-batch rank-lift scout. No 2G, BPC-1.5, transformer, "
            "packed-speed, or GLIM-ownership claim unless both jackpot gates pass."
        ),
    }
    print("[619-CONFIG] " + json.dumps(config, ensure_ascii=False))

    curve: list[dict[str, Any]] = []
    milestones: list[dict[str, Any]] = []
    started = time.time()
    last_train: dict[str, dict[str, float]] = {}
    for zero_step in range(args.steps):
        step = zero_step + 1
        x, y = pack_batch(data.train_ids, schedule[zero_step], args.seq_len, device)
        shared_seed = (args.seed * 1_000_003 + step) % (2**63 - 1)
        for name in ("A", "B", "C"):
            set_step_seed(shared_seed)
            last_train[name] = train_step(
                models[name],
                optimizers[name],
                scalers[name],
                x,
                y,
                args,
                device,
                amp_dtype,
            )
            schedulers[name].step()
        del x, y

        if step % args.bpc_every == 0 or step == args.steps:
            scores = {
                name: evaluate_bpc(
                    model,
                    data.val_ids,
                    probe_starts,
                    args.seq_len,
                    args.eval_batch_size,
                    device,
                    amp_dtype,
                )
                for name, model in models.items()
            }
            row = {
                "step": step,
                "train_bpc": {name: last_train[name]["train_bpc"] for name in models},
                "heldout_bpc": {name: float(scores[name]["bpc"]) for name in models},
                "gain_B_vs_A": float(scores["A"]["bpc"] - scores["B"]["bpc"]),
                "gain_B_vs_C": float(scores["C"]["bpc"] - scores["B"]["bpc"]),
                "lift_gate_B": gate_value(model_b),
                "lift_gate_C": gate_value(model_c),
                "lr": schedulers["A"].get_last_lr()[0],
            }
            curve.append(row)
            print(
                f"[BPC {step:4d}] train A={row['train_bpc']['A']:.4f} "
                f"B={row['train_bpc']['B']:.4f} C={row['train_bpc']['C']:.4f} | "
                f"heldout A={row['heldout_bpc']['A']:.4f} "
                f"B={row['heldout_bpc']['B']:.4f} C={row['heldout_bpc']['C']:.4f} | "
                f"B-A={row['gain_B_vs_A']:+.4f} B-C={row['gain_B_vs_C']:+.4f}",
                flush=True,
            )
        elif step % args.log_every == 0:
            elapsed = time.time() - started
            eta = elapsed / step * (args.steps - step)
            print(f"[RUN] step={step:,}/{args.steps:,} ETA={eta/60:.1f}m", flush=True)

        if step % args.milestone_every == 0 or step == args.steps:
            record = milestone(
                step,
                models,
                data,
                milestone_starts,
                args,
                device,
                amp_dtype,
                generate=(step % args.gen_every == 0 or step == args.steps),
            )
            milestones.append(record)
            atomic_json(
                {
                    "experiment": EXPERIMENT,
                    "completed": False,
                    "step": step,
                    "config": config,
                    "curve": curve,
                    "milestones": milestones,
                    "elapsed_seconds": time.time() - started,
                },
                Path(args.results),
            )
            print(f"[SAVE] {args.results} step={step} (JSON only)")

    final = milestones[-1]
    jackpot_a = final["gain_B_vs_A"] >= JACKPOT_GAIN_VS_A
    jackpot_c = final["gain_B_vs_C"] >= JACKPOT_GAIN_VS_C
    verdict = (
        "GLIM3_619_JACKPOT_PROMOTE"
        if jackpot_a and jackpot_c
        else "GLIM3_619_KILL_NOT_JACKPOT"
    )
    elapsed = time.time() - started
    result = {
        "experiment": EXPERIMENT,
        "completed": True,
        "config": config,
        "curve": curve,
        "milestones": milestones,
        "final": final,
        "gates": {
            "gain_B_vs_A_ge_030": jackpot_a,
            "gain_B_vs_C_ge_010": jackpot_c,
        },
        "verdict": verdict,
        "elapsed_seconds": elapsed,
        "saved_model": None,
    }
    if verdict == "GLIM3_619_JACKPOT_PROMOTE":
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        torch.save(
            {
                "experiment": EXPERIMENT,
                "config": config,
                "model_B": model_b.state_dict(),
                "vocab_chars": "".join(data.chars),
                "final": final,
            },
            temporary,
        )
        os.replace(temporary, output)
        result["saved_model"] = str(output)
    atomic_json(result, Path(args.results))
    print(
        f"[FINAL] {verdict} | A={final['arms']['A']['bpc']:.5f} "
        f"B={final['arms']['B']['bpc']:.5f} C={final['arms']['C']['bpc']:.5f} | "
        f"B-A={final['gain_B_vs_A']:+.5f} B-C={final['gain_B_vs_C']:+.5f}"
    )
    print(f"[SAVE] {args.results}")
    if result["saved_model"]:
        print(f"[JACKPOT-SAVE] {result['saved_model']}")
    else:
        print("[NO MODEL SAVE] non-jackpot arms discarded")
    return result


def self_test() -> None:
    seed_everything(619)
    chars = ["가", "각", "나", "힣", " ", ".", "A"]
    frequencies = np.asarray([0, 100, 90, 80, 70, 1_000, 500, 10], dtype=np.int64)
    test_hidden = 256
    raw, true_lift, shuffled, audit = build_model_tables(
        chars, frequencies, test_hidden, 619
    )
    assert audit["exact_tensor_rank"] == 11_172
    assert audit["unique_rows"] == 11_172
    a = GLIMLanguageModel(raw, test_hidden, 1, 0.0, 32, 8, None)
    seed_everything(619)
    b = GLIMLanguageModel(raw, test_hidden, 1, 0.0, 32, 8, true_lift)
    seed_everything(619)
    c = GLIMLanguageModel(raw, test_hidden, 1, 0.0, 32, 8, shuffled)
    copy_shared_initialization(a, (b, c))
    x = torch.randint(0, len(chars) + 1, (2, 20))
    a.eval(); b.eval(); c.eval()
    la, lb, lc = a(x), b(x), c(x)
    assert torch.equal(la, lb) and torch.equal(la, lc)
    loss = F.cross_entropy(lb.transpose(1, 2), torch.randint(0, len(chars) + 1, (2, 20)))
    loss.backward()
    assert b.projection.lift_gate.grad is not None
    assert torch.isfinite(b.projection.lift_gate.grad)
    print("[619-SELF-TEST] PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--cache", default=str(DEFAULT_ROOT / "glim3_619_cache_50m.npz"))
    parser.add_argument("--results", default=str(DEFAULT_ROOT / "glim3_619_results.json"))
    parser.add_argument("--output", default=str(DEFAULT_ROOT / "glim3_619_JACKPOT.pt"))
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--val-chars", type=int, default=VAL_CHARS)
    parser.add_argument("--min-freq", type=int, default=MIN_FREQ)
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--hidden", type=int, default=HIDDEN)
    parser.add_argument("--layers", type=int, default=N_LAYERS)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--scan-chunk", type=int, default=SCAN_CHUNK)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--label-smoothing", type=float, default=LABEL_SMOOTH)
    parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    parser.add_argument("--min-lr-ratio", type=float, default=MIN_LR_RATIO)
    parser.add_argument("--max-grad-norm", type=float, default=MAX_GRAD_NORM)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lift-seed", type=int, default=LIFT_SEED)
    parser.add_argument("--bpc-every", type=int, default=BPC_EVERY)
    parser.add_argument("--log-every", type=int, default=LOG_EVERY)
    parser.add_argument("--step-probe-windows", type=int, default=STEP_PROBE_WINDOWS)
    parser.add_argument("--milestone-every", type=int, default=MILESTONE_EVERY)
    parser.add_argument("--milestone-windows", type=int, default=MILESTONE_WINDOWS)
    parser.add_argument("--gen-every", type=int, default=GEN_EVERY)
    parser.add_argument("--gen-new-chars", type=int, default=GEN_NEW_CHARS)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[619-ARGS] ignoring notebook arguments: {unknown}")
    if args.self_test:
        self_test()
    else:
        run(args)


if __name__ == "__main__":
    main()
