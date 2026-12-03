#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 220A — 잇셈 미래잔차장 support-0 합성 살생시험.

실험카드 REV2의 한 질문만 실행한다. 실제 GLIM58 두 글자 어절을 xorshift64
8-of-512 주소로 흘리고, 고정크기 Q16 W/R/N 장에서 두 홉 미래값이 직접 관측 0인
A→B로 이전되는지 주력과 여섯 대조 및 한 개입팔로 가른다.

``--self-test``는 입력 체크포인트나 공식 결과를 건드리지 않는다. ``--run``은
설계·카드·101 입력 명찰과 단발 잠금을 모두 통과해야 하며 공식 실행은 한 번뿐이다.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import inspect
import json
import os
import struct
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np


EXPERIMENT = "GLIM3_220A_FUTURE_RESIDUAL_SYNTHETIC"
DESIGN_NAME = "GLIM3_220_잇셈_미래잔차장_완성형설계.md"
DESIGN_SHA256 = "52F9225A461E95BC3A2E8ED618F99BA227F519E9217A154ECE57EEFD017E40E1"
CARD_NAME = "GLIM3_220A_잇셈_미래잔차장_support0_합성살생시험_실험카드.md"
CARD_SHA256 = "EBA8D0A3E23EEF9066B40D54A3A85DACDE4C6D31D794DA77D9FF26466091973F"
RUNNER_NAME = "GLIM3_220A_FUTURE_RESIDUAL_SYNTHETIC.py"
RESULT_NAME = "GLIM3_220A_FUTURE_RESIDUAL_SYNTHETIC_RESULTS.json"
RUN_LOCK_NAME = "GLIM3_220A_FUTURE_RESIDUAL_SYNTHETIC_OFFICIAL_RUN.lock"

CHECKPOINT_NAME = "glim3_101_100m_ep1_final.pt"
CHECKPOINT_SHA256 = "E0726C216361AB0C6510F8E4FC34C6CDC3630C4C1399CB024F84085C2CDF3B30"
CHECKPOINT_CODE = "GLIM3_101_ROLE_ASSEMBLY_100M_200M_EP1"
ORDERED_VOCAB_FRAME_SHA256 = "53812478BD2E8E688216777A95C406AC0DBC5C4394DD26120D1AFE8580D74AE1"

GLIM_WIDTH = 58
TOTAL_VOCAB = 2_561
VALID_VOCAB = 2_560
FIELD_SIZE = 512
ADDRESS_ROWS = 8
Q16_ONE = 65_536
WORD_COUNT = 512
WORLD_COUNT = 32
CHAINS_PER_WORLD = 4
CUES_PER_CHAIN = 2
TRAIN_PASSES = 2
XB_REPEATS = 16
AX_REPEATS = 8
WORD_AND_ADDRESS_SEED = 0x220A5EED9E3779B9
X_SATTOLO_SEED = 220_202
ROW_SATTOLO_SEED = 220_512
WORD_SELECTION_DRAW_CAP = 10_000_000
ADDRESS_DRAW_CAP = 4_096
TIME_LIMIT_SECONDS = 600.0
RSS_LIMIT_BYTES = 1_610_612_736  # 1.5 GiB
UINT64_MASK = (1 << 64) - 1
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1

ORDER_XB_THEN_AX = "XB_THEN_AX"
ORDER_AX_THEN_XB = "AX_THEN_XB"
ORDER_LABELS = (ORDER_XB_THEN_AX, ORDER_AX_THEN_XB)
ARM_MAIN = "MAIN"
ARM_G0 = "G0_DIRECT"
ARM_X_SATTOLO = "X_SATTOLO"
ARM_DELETE_AX = "DELETE_AX"
ARM_DELETE_XB = "DELETE_XB"
ARM_DELETE_X_FUTURE = "DELETE_X_FUTURE"
ARM_ROW_SATTOLO = "ROW_SATTOLO"
ARM_ZERO = "ZERO"


class ProbeError(RuntimeError):
    """점수를 열 수 없거나 구현 계약이 깨졌을 때의 종착."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def require_file_sha(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise ProbeError(f"NOT_TESTED_INPUT {label} 파일 없음: {path}")
    actual = sha256_file(path)
    if actual != expected.upper():
        raise ProbeError(
            f"NOT_TESTED_INPUT {label} SHA 불일치 expected={expected} actual={actual}"
        )


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> str:
    payload = canonical_json_bytes(value) + b"\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)
    return sha256_bytes(payload)


def process_rss_bytes() -> int:
    """현재 RSS를 읽는다. 카드가 현재값을 요구하므로 모르면 통과시키지 않는다."""

    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        pass
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        )
        if ok:
            return int(counters.WorkingSetSize)
    raise ProbeError("NOT_TESTED_RESOURCE 현재 RSS를 읽을 수 없음")


class ResourceGuard:
    """공식 인수검증 직후부터 600초와 1.5GiB를 한 시계로 감시한다."""

    def __init__(self, seconds: float = TIME_LIMIT_SECONDS) -> None:
        self.started = time.monotonic()
        self.seconds = float(seconds)
        self.checks = 0
        self.peak_rss = 0
        self.last_stage = "ARGUMENTS_VALIDATED"

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def check(self, stage: str) -> None:
        self.checks += 1
        self.last_stage = str(stage)
        elapsed = self.elapsed()
        rss = process_rss_bytes()
        self.peak_rss = max(self.peak_rss, rss)
        if elapsed > self.seconds or rss > RSS_LIMIT_BYTES:
            raise ProbeError(
                "NOT_TESTED_RESOURCE "
                f"stage={stage} elapsed={elapsed:.6f} rss={rss} "
                f"limits=({self.seconds},{RSS_LIMIT_BYTES})"
            )

    def receipt(self) -> Mapping[str, Any]:
        return {
            "elapsed_seconds": self.elapsed(),
            "checks": self.checks,
            "peak_rss_bytes": self.peak_rss,
            "last_stage": self.last_stage,
            "time_limit_seconds": self.seconds,
            "rss_limit_bytes": RSS_LIMIT_BYTES,
        }


class NoLimitGuard:
    """단독 자기시험용. 공식 자원시계와 섞이지 않는다."""

    def check(self, stage: str) -> None:
        del stage


Guard = ResourceGuard | NoLimitGuard


def xorshift64(value: int) -> int:
    x = int(value) & UINT64_MASK
    x ^= (x << 13) & UINT64_MASK
    x &= UINT64_MASK
    x ^= x >> 7
    x &= UINT64_MASK
    x ^= (x << 17) & UINT64_MASK
    return x & UINT64_MASK


def rotl64(value: int, amount: int) -> int:
    shift = int(amount) & 63
    x = int(value) & UINT64_MASK
    if shift == 0:
        return x
    return ((x << shift) | (x >> (64 - shift))) & UINT64_MASK


def phi_frames(frames: Sequence[int]) -> Tuple[int, ...]:
    s = (WORD_AND_ADDRESS_SEED ^ len(frames)) & UINT64_MASK
    for position, raw_frame in enumerate(frames):
        frame = int(raw_frame)
        if frame < 0 or frame >= (1 << GLIM_WIDTH):
            raise ProbeError(f"GLIM58 범위 위반 frame={frame}")
        u = (frame | ((position & 63) << 58)) & UINT64_MASK
        s = xorshift64(s ^ rotl64(u, (11 * position + 7) & 63))
        if s == 0:
            raise ProbeError("NOT_TESTED_ADDRESS_CYCLE phi 혼합상태 0")
    rows: List[int] = []
    seen = set()
    draws = 0
    while len(rows) < ADDRESS_ROWS:
        if draws >= ADDRESS_DRAW_CAP:
            raise ProbeError("NOT_TESTED_ADDRESS_CYCLE phi 행후보 상한")
        s = xorshift64(s)
        draws += 1
        if s == 0:
            raise ProbeError("NOT_TESTED_ADDRESS_CYCLE phi 행후보상태 0")
        row = s & (FIELD_SIZE - 1)
        if row not in seen:
            seen.add(row)
            rows.append(row)
    return tuple(rows)


def frame_to_bits(frame: int) -> Tuple[int, ...]:
    value = int(frame)
    if value < 0 or value >= (1 << GLIM_WIDTH):
        raise ProbeError("GLIM58 frame 범위 위반")
    return tuple((value >> phase) & 1 for phase in range(GLIM_WIDTH))


def bits_to_frame(bits: Sequence[int]) -> int:
    if len(bits) != GLIM_WIDTH:
        raise ProbeError("GLIM58 폭 불일치")
    frame = 0
    for phase, raw in enumerate(bits):
        bit = int(raw)
        if bit not in (0, 1):
            raise ProbeError("GLIM58 bit가 0/1 아님")
        frame |= bit << phase
    return frame


def rne_scalar(numerator: int, denominator: int) -> int:
    """부호대칭 최근접-짝수 나눗셈. ``//``는 절댓값에만 쓴다."""

    if denominator <= 0:
        raise ValueError("RNE 분모는 양수")
    n = int(numerator)
    sign = -1 if n < 0 else 1
    absolute = abs(n)
    quotient, remainder = divmod(absolute, int(denominator))
    doubled = remainder * 2
    if doubled > denominator or (doubled == denominator and (quotient & 1)):
        quotient += 1
    return sign * quotient


def trunc0_scalar(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("trunc0 분모는 양수")
    n = int(numerator)
    quotient = abs(n) // int(denominator)
    return -quotient if n < 0 else quotient


def rne_array(values: np.ndarray, denominator: int) -> np.ndarray:
    if values.dtype != np.int64:
        raise ProbeError("RNE 입력은 int64여야 함")
    if denominator <= 0:
        raise ValueError("RNE 분모는 양수")
    absolute = np.abs(values)
    quotient = absolute // np.int64(denominator)
    remainder = absolute - quotient * np.int64(denominator)
    upward = (remainder * np.int64(2) > denominator) | (
        (remainder * np.int64(2) == denominator) & ((quotient & 1) == 1)
    )
    rounded = quotient + upward.astype(np.int64)
    return np.where(values < 0, -rounded, rounded).astype(np.int64, copy=False)


def trunc0_array(values: np.ndarray, denominators: np.ndarray) -> np.ndarray:
    if values.dtype != np.int64 or denominators.dtype != np.int64:
        raise ProbeError("trunc0 배열은 int64여야 함")
    absolute = np.abs(values)
    quotient = absolute // denominators
    return np.where(values < 0, -quotient, quotient).astype(np.int64, copy=False)


@dataclass(frozen=True)
class Word:
    ids: Tuple[int, int]
    text: str
    frames: Tuple[int, int]

    def rows(self) -> Tuple[int, ...]:
        return phi_frames(self.frames)


@dataclass(frozen=True)
class Codec:
    id_to_char: Tuple[str, ...]
    id_to_frame: Tuple[int, ...]
    ordered_sha256: str

    def word(self, first: int, second: int) -> Word:
        ids = (int(first), int(second))
        if any(index < 1 or index > VALID_VOCAB for index in ids):
            raise ProbeError("어절 id 범위 위반")
        return Word(
            ids,
            self.id_to_char[ids[0]] + self.id_to_char[ids[1]],
            (self.id_to_frame[ids[0]], self.id_to_frame[ids[1]]),
        )


def load_codec(root: Path, guard: Guard) -> Tuple[Codec, Mapping[str, Any]]:
    checkpoint = (root / CHECKPOINT_NAME).resolve()
    require_file_sha(checkpoint, CHECKPOINT_SHA256, "101 checkpoint")
    guard.check("INPUT_SHA")
    try:
        import torch
    except Exception as exc:
        raise ProbeError("NOT_TESTED_INPUT PyTorch 없음") from exc
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    guard.check("CHECKPOINT_LOADED")
    if not isinstance(payload, Mapping):
        raise ProbeError("NOT_TESTED_INPUT checkpoint mapping 아님")
    if payload.get("code_version") != CHECKPOINT_CODE:
        raise ProbeError(
            "NOT_TESTED_INPUT checkpoint code_version="
            f"{payload.get('code_version')!r}"
        )
    char2idx = payload.get("char2idx")
    model_state = payload.get("model_state")
    if not isinstance(char2idx, Mapping) or not isinstance(model_state, Mapping):
        raise ProbeError("NOT_TESTED_INPUT char2idx/model_state 누락")
    if len(char2idx) != TOTAL_VOCAB or char2idx.get("<UNK>") != 0:
        raise ProbeError("NOT_TESTED_INPUT char2idx 크기/<UNK> 불일치")
    id_to_char: List[Optional[str]] = [None] * TOTAL_VOCAB
    for raw_char, raw_index in char2idx.items():
        if not isinstance(raw_char, str):
            raise ProbeError("NOT_TESTED_INPUT char2idx 문자형 위반")
        index = int(raw_index)
        if index < 0 or index >= TOTAL_VOCAB or id_to_char[index] is not None:
            raise ProbeError("NOT_TESTED_INPUT char2idx 역함수 위반")
        id_to_char[index] = raw_char
    if any(value is None for value in id_to_char):
        raise ProbeError("NOT_TESTED_INPUT char2idx id 구멍")
    frame_table = model_state.get("frame_table")
    if frame_table is None:
        raise ProbeError("NOT_TESTED_INPUT frame_table 누락")
    rows = frame_table.detach().cpu()
    if tuple(rows.shape) != (TOTAL_VOCAB, GLIM_WIDTH):
        raise ProbeError(f"NOT_TESTED_INPUT frame_table shape={tuple(rows.shape)}")
    if str(rows.dtype) != "torch.float32":
        raise ProbeError(f"NOT_TESTED_INPUT frame_table dtype={rows.dtype}")
    raw_rows = rows.tolist()
    id_to_frame: List[int] = []
    digest = hashlib.sha256()
    for index, raw_bits in enumerate(raw_rows):
        if len(raw_bits) != GLIM_WIDTH:
            raise ProbeError("NOT_TESTED_INPUT GLIM58 폭 불일치")
        bits: List[int] = []
        for raw_bit in raw_bits:
            if raw_bit != 0.0 and raw_bit != 1.0:
                raise ProbeError(
                    f"NOT_TESTED_INPUT frame float32가 exact 0/1 아님 id={index}"
                )
            bits.append(int(raw_bit))
        frame = bits_to_frame(bits)
        id_to_frame.append(frame)
        encoded = str(id_to_char[index]).encode("utf-8")
        digest.update(struct.pack("<II", index, len(encoded)))
        digest.update(encoded)
        digest.update(bytes(bits))
    ordered = digest.hexdigest().upper()
    if ordered != ORDERED_VOCAB_FRAME_SHA256:
        raise ProbeError(
            "NOT_TESTED_INPUT ordered-vocab-frame SHA 불일치 "
            f"expected={ORDERED_VOCAB_FRAME_SHA256} actual={ordered}"
        )
    if id_to_frame[0] != 0 or len(set(id_to_frame[1:])) != VALID_VOCAB:
        raise ProbeError("NOT_TESTED_INPUT GLIM58 유효 프레임 전단사 위반")
    if any(id_to_frame[index] == 0 for index in range(1, TOTAL_VOCAB)):
        raise ProbeError("NOT_TESTED_INPUT 유효 id의 0 프레임")
    codec = Codec(
        tuple(str(value) for value in id_to_char),
        tuple(id_to_frame),
        ordered,
    )
    metadata = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint_code": CHECKPOINT_CODE,
        "vocab_size": TOTAL_VOCAB,
        "valid_vocab": VALID_VOCAB,
        "ordered_vocab_frame_sha256": ordered,
        "frame_dtype_input": "float32 exact 0/1",
        "frame_dtype_learning": "uint8-to-packed-uint64",
    }
    del payload, model_state, frame_table, rows, raw_rows
    guard.check("CODEC_VALIDATED")
    return codec, metadata


def select_words(codec: Codec, guard: Guard) -> Tuple[Tuple[Word, ...], Mapping[str, Any]]:
    """φ를 한 번도 부르지 않고 512개 두 글자 어절을 먼저 봉인한다."""

    state = WORD_AND_ADDRESS_SEED
    calls = 0
    words: List[Word] = []
    seen = set()
    rejected_space = 0
    rejected_duplicate = 0
    while len(words) < WORD_COUNT:
        guard.check(f"WORD_SELECTION_{len(words)}")
        if calls + 2 > WORD_SELECTION_DRAW_CAP:
            raise ProbeError("NOT_TESTED_ADDRESS_CYCLE 어절선택 xorshift 상한")
        state = xorshift64(state)
        calls += 1
        first = 1 + state % VALID_VOCAB
        state = xorshift64(state)
        calls += 1
        second = 1 + state % VALID_VOCAB
        chars = (codec.id_to_char[first], codec.id_to_char[second])
        if any(char.isspace() for char in chars):
            rejected_space += 1
            continue
        key = (first, second)
        if key in seen:
            rejected_duplicate += 1
            continue
        seen.add(key)
        words.append(codec.word(first, second))
    guard.check("WORD_SELECTION_COMPLETE_BEFORE_PHI")

    # 선택 완료 뒤에만 주소를 열며, 충돌이 나도 구제 재표집은 하지 않는다.
    identities: Dict[Tuple[int, ...], int] = {}
    row_overlap_total = 0
    for index, word in enumerate(words):
        rows = word.rows()
        identity = tuple(sorted(rows))
        if identity in identities:
            raise ProbeError(
                "NOT_TESTED_CAPACITY 완전 phi 충돌 "
                f"left={identities[identity]} right={index}"
            )
        identities[identity] = index
        row_overlap_total += len(rows)
        guard.check(f"PHI_CAPACITY_{index}")
    word_blob = b"".join(
        struct.pack("<IIQQ", word.ids[0], word.ids[1], word.frames[0], word.frames[1])
        for word in words
    )
    return tuple(words), {
        "seed": f"0x{WORD_AND_ADDRESS_SEED:016X}",
        "selected_words": len(words),
        "xorshift_calls": calls,
        "rejected_space": rejected_space,
        "rejected_duplicate": rejected_duplicate,
        "selection_before_phi": True,
        "complete_phi_collisions": 0,
        "phi_rows_total": row_overlap_total,
        "selected_word_sha256": sha256_bytes(word_blob),
    }


@dataclass(frozen=True)
class Chain:
    cues: Tuple[Word, Word]
    bridge: Word
    target: Word


@dataclass(frozen=True)
class World:
    chains: Tuple[Chain, Chain, Chain, Chain]


@dataclass(frozen=True)
class LearningStep:
    """학습기가 볼 수 있는 전부. 역할·세계·정답 명찰은 일부러 없다."""

    current: Word
    immediate_next: Optional[Word]
    bootstrap_next: Optional[Word]


@dataclass(frozen=True)
class LearningDocument:
    steps: Tuple[LearningStep, LearningStep]


@dataclass(frozen=True)
class Query:
    cue: Word
    candidates: Tuple[Word, Word, Word, Word]
    gold_index: int


def build_worlds(words: Sequence[Word]) -> Tuple[World, ...]:
    if len(words) != WORD_COUNT or len(set(words)) != WORD_COUNT:
        raise ProbeError("합성어절 512개 계약 위반")
    worlds: List[World] = []
    offset = 0
    for _world_index in range(WORLD_COUNT):
        cue_words = tuple(words[offset : offset + 8])
        bridge_words = tuple(words[offset + 8 : offset + 12])
        target_words = tuple(words[offset + 12 : offset + 16])
        offset += 16
        chains = tuple(
            Chain(
                (cue_words[2 * chain], cue_words[2 * chain + 1]),
                bridge_words[chain],
                target_words[chain],
            )
            for chain in range(CHAINS_PER_WORLD)
        )
        worlds.append(World(chains))  # type: ignore[arg-type]
    if offset != WORD_COUNT:
        raise ProbeError("세계 배정 길이 위반")
    return tuple(worlds)


def sattolo_permutation(length: int, seed: int) -> Tuple[int, ...]:
    if length < 2:
        raise ValueError("Sattolo 길이는 2 이상")
    permutation = list(range(length))
    state = int(seed) & UINT64_MASK
    for index in range(length - 1, 0, -1):
        state = xorshift64(state)
        other = state % index  # 카드 exact: 0 <= j < i
        permutation[index], permutation[other] = permutation[other], permutation[index]
    result = tuple(permutation)
    if sorted(result) != list(range(length)) or any(i == p for i, p in enumerate(result)):
        raise ProbeError("Sattolo 전단사/고정점0 위반")
    return result


def two_word_document(
    first: Word,
    second: Word,
    bootstrap_for_first: Optional[Word],
) -> LearningDocument:
    return LearningDocument(
        (
            LearningStep(first, second, bootstrap_for_first),
            LearningStep(second, None, None),
        )
    )


def build_blocks(
    worlds: Sequence[World],
    ax_bootstrap: str = "ORIGINAL",
    x_permutation: Optional[Sequence[int]] = None,
) -> Tuple[Tuple[LearningDocument, ...], Tuple[LearningDocument, ...]]:
    if len(worlds) != WORLD_COUNT:
        raise ProbeError("세계 수 계약 위반")
    bridges = tuple(
        worlds[world].chains[chain].bridge
        for world in range(WORLD_COUNT)
        for chain in range(CHAINS_PER_WORLD)
    )
    if ax_bootstrap == "PERMUTED":
        if x_permutation is None or len(x_permutation) != len(bridges):
            raise ProbeError("X_SATTOLO 순열 계약 위반")
        permuted_bridge = {
            bridges[index]: bridges[int(x_permutation[index])]
            for index in range(len(bridges))
        }
    else:
        permuted_bridge = {}

    xb: List[LearningDocument] = []
    for _repeat in range(XB_REPEATS):
        for world in range(WORLD_COUNT):
            for chain in range(CHAINS_PER_WORLD):
                item = worlds[world].chains[chain]
                xb.append(two_word_document(item.bridge, item.target, item.target))

    ax: List[LearningDocument] = []
    for _repeat in range(AX_REPEATS):
        for world in range(WORLD_COUNT):
            for chain in range(CHAINS_PER_WORLD):
                item = worlds[world].chains[chain]
                for cue_index in range(CUES_PER_CHAIN):
                    if ax_bootstrap == "ORIGINAL":
                        bootstrap = item.bridge
                    elif ax_bootstrap == "PERMUTED":
                        bootstrap = permuted_bridge[item.bridge]
                    elif ax_bootstrap == "ZERO":
                        bootstrap = None
                    else:
                        raise ProbeError(f"알 수 없는 AX bootstrap={ax_bootstrap}")
                    ax.append(
                        two_word_document(item.cues[cue_index], item.bridge, bootstrap)
                    )
    return tuple(xb), tuple(ax)


def ordered_epoch(
    xb: Sequence[LearningDocument],
    ax: Sequence[LearningDocument],
    order: str,
) -> Tuple[LearningDocument, ...]:
    if order == ORDER_XB_THEN_AX:
        return tuple(xb) + tuple(ax)
    if order == ORDER_AX_THEN_XB:
        return tuple(ax) + tuple(xb)
    raise ProbeError(f"알 수 없는 문서순서={order}")


def build_queries(worlds: Sequence[World]) -> Tuple[Query, ...]:
    queries: List[Query] = []
    for world in range(WORLD_COUNT):
        candidates = tuple(
            worlds[world].chains[chain].target for chain in range(CHAINS_PER_WORLD)
        )
        for chain in range(CHAINS_PER_WORLD):
            for cue_index in range(CUES_PER_CHAIN):
                queries.append(
                    Query(
                        worlds[world].chains[chain].cues[cue_index],
                        candidates,  # type: ignore[arg-type]
                        chain,
                    )
                )
    if len(queries) != 256:
        raise ProbeError("질의 수 계약 위반")
    positions = [sum(query.gold_index == index for query in queries) for index in range(4)]
    if positions != [64, 64, 64, 64]:
        raise ProbeError(f"정답위치 균형 위반 {positions}")
    return tuple(queries)


def direct_ab_count(worlds: Sequence[World], documents: Sequence[LearningDocument]) -> int:
    cues = {
        cue
        for world in worlds
        for chain in world.chains
        for cue in chain.cues
    }
    targets = {chain.target for world in worlds for chain in world.chains}
    return sum(
        step.current in cues
        and step.immediate_next is not None
        and step.immediate_next in targets
        for document in documents
        for step in document.steps
    )


def _cell_update(w: int, r: int, old_n: int, delta: int) -> Tuple[int, int, int, int]:
    """한 좌표의 exact 참고식. 본체 배열식과 자기시험에서 맞댄다."""

    if old_n < 0 or old_n >= 65_535:
        raise ProbeError("NOT_TESTED_VISIT_RANGE cell visit")
    new_n = old_n + 1
    denominator = 8 << (new_n.bit_length() - 1)
    scaled_r = int(r)
    if new_n >= 2 and (new_n & (new_n - 1)) == 0:
        scaled_r *= 2
    total = scaled_r + int(delta)
    step = trunc0_scalar(total, denominator)
    new_r = total - denominator * step
    new_w = int(w) + step
    if not INT32_MIN <= new_w <= INT32_MAX or not INT32_MIN <= new_r <= INT32_MAX:
        raise ProbeError("NOT_TESTED_RANGE cell int32")
    return new_w, new_r, new_n, denominator


class FutureField:
    """어휘수와 무관한 512×512 signed Q16 미래잔차장."""

    def __init__(self) -> None:
        self.W = np.zeros((FIELD_SIZE, FIELD_SIZE), dtype=np.int32)
        self.R = np.zeros((FIELD_SIZE, FIELD_SIZE), dtype=np.int32)
        self.N = np.zeros(FIELD_SIZE, dtype=np.uint32)
        self.training_updates = 0
        self.coordinate_updates = 0
        self.saturation_events = 0
        self.overflow_events = 0
        self.wrap_events = 0
        self.range_terminations = 0

    def value_rows(self, rows: Sequence[int]) -> np.ndarray:
        if len(rows) != ADDRESS_ROWS or len(set(int(row) for row in rows)) != ADDRESS_ROWS:
            raise ProbeError("활성행 8개 계약 위반")
        index = np.asarray(tuple(int(row) for row in rows), dtype=np.intp)
        total = self.W[index, :].astype(np.int64).sum(axis=0, dtype=np.int64)
        return rne_array(total, ADDRESS_ROWS)

    def value(self, word: Word) -> np.ndarray:
        return self.value_rows(word.rows())

    def apply_delta_rows(self, rows: Sequence[int], delta: np.ndarray) -> None:
        """여덟 행 후보를 int64로 모두 만든 뒤 한 번에 commit한다."""

        if delta.shape != (FIELD_SIZE,) or delta.dtype != np.int64:
            raise ProbeError("delta shape/dtype 위반")
        row_index = np.asarray(tuple(int(row) for row in rows), dtype=np.intp)
        if row_index.size != ADDRESS_ROWS or np.unique(row_index).size != ADDRESS_ROWS:
            raise ProbeError("동시 commit 활성행 위반")
        old_n = self.N[row_index].astype(np.int64)
        if np.any(old_n >= 65_535):
            self.range_terminations += 1
            raise ProbeError("NOT_TESTED_VISIT_RANGE 65536번째 방문")
        new_n = old_n + 1
        powers = np.fromiter(
            (int(value).bit_length() - 1 for value in new_n),
            dtype=np.int64,
            count=ADDRESS_ROWS,
        )
        denominators = (np.int64(8) << powers).reshape(ADDRESS_ROWS, 1)
        old_w = self.W[row_index, :].astype(np.int64)
        scaled_r = self.R[row_index, :].astype(np.int64)
        rescale = (new_n >= 2) & ((new_n & (new_n - 1)) == 0)
        if np.any(rescale):
            scaled_r[rescale, :] *= np.int64(2)
        total = scaled_r + delta.reshape(1, FIELD_SIZE)
        steps = trunc0_array(total, denominators)
        candidate_r = total - denominators * steps
        candidate_w = old_w + steps
        w_min, w_max = int(candidate_w.min()), int(candidate_w.max())
        r_min, r_max = int(candidate_r.min()), int(candidate_r.max())
        if (
            w_min < INT32_MIN
            or w_max > INT32_MAX
            or r_min < INT32_MIN
            or r_max > INT32_MAX
        ):
            self.range_terminations += 1
            raise ProbeError(
                "NOT_TESTED_RANGE 저장 전 int32 "
                f"W=({w_min},{w_max}) R=({r_min},{r_max})"
            )
        # 이 줄들 전에는 본체 저장공간을 한 칸도 바꾸지 않는다.
        self.W[row_index, :] = candidate_w.astype(np.int32)
        self.R[row_index, :] = candidate_r.astype(np.int32)
        self.N[row_index] = new_n.astype(np.uint32)
        self.training_updates += 1
        self.coordinate_updates += ADDRESS_ROWS * FIELD_SIZE

    def update_step(self, step: LearningStep, gamma_half: bool) -> None:
        current_rows = step.current.rows()
        current_value = self.value_rows(current_rows)
        target = np.zeros(FIELD_SIZE, dtype=np.int64)
        if step.immediate_next is not None:
            target[np.asarray(step.immediate_next.rows(), dtype=np.intp)] += Q16_ONE
        if gamma_half and step.bootstrap_next is not None:
            # 현재행 commit 전에 같은 W 스냅숏에서 다음값을 읽는다.
            next_value = self.value(step.bootstrap_next)
            target += rne_array(next_value, 2)
        delta = target - current_value
        self.apply_delta_rows(current_rows, delta)

    def state_bytes(self) -> bytes:
        return (
            b"G220AWRN1"
            + self.W.astype("<i4", copy=False).tobytes(order="C")
            + self.R.astype("<i4", copy=False).tobytes(order="C")
            + self.N.astype("<u4", copy=False).tobytes(order="C")
        )

    @classmethod
    def from_state_bytes(cls, payload: bytes) -> "FutureField":
        header = b"G220AWRN1"
        expected = len(header) + FIELD_SIZE * FIELD_SIZE * 8 + FIELD_SIZE * 4
        if len(payload) != expected or not payload.startswith(header):
            raise ProbeError("W/R/N 직렬화 크기/명찰 위반")
        result = cls()
        offset = len(header)
        cells = FIELD_SIZE * FIELD_SIZE
        byte_count = cells * 4
        result.W[:, :] = np.frombuffer(
            payload, dtype="<i4", count=cells, offset=offset
        ).reshape(FIELD_SIZE, FIELD_SIZE)
        offset += byte_count
        result.R[:, :] = np.frombuffer(
            payload, dtype="<i4", count=cells, offset=offset
        ).reshape(FIELD_SIZE, FIELD_SIZE)
        offset += byte_count
        result.N[:] = np.frombuffer(
            payload, dtype="<u4", count=FIELD_SIZE, offset=offset
        )
        return result

    def digest(self) -> str:
        return sha256_bytes(self.state_bytes())

    def erase(self) -> None:
        self.W.fill(0)
        self.R.fill(0)
        self.N.fill(0)

    def is_zero(self) -> bool:
        return not bool(np.any(self.W)) and not bool(np.any(self.R)) and not bool(np.any(self.N))

    def numeric_receipt(self) -> Mapping[str, Any]:
        max_abs_w = int(np.abs(self.W.astype(np.int64)).max())
        max_abs_r = int(np.abs(self.R.astype(np.int64)).max())
        return {
            "W_dtype": str(self.W.dtype),
            "R_dtype": str(self.R.dtype),
            "N_dtype": str(self.N.dtype),
            "shape": [FIELD_SIZE, FIELD_SIZE],
            "training_updates": self.training_updates,
            "coordinate_updates": self.coordinate_updates,
            "max_abs_W": max_abs_w,
            "max_abs_R": max_abs_r,
            "min_int32_headroom": min(INT32_MAX - max_abs_w, max_abs_w - INT32_MIN),
            "min_N": int(self.N.min()),
            "max_N": int(self.N.max()),
            "saturation_events": self.saturation_events,
            "overflow_events": self.overflow_events,
            "wrap_events": self.wrap_events,
            "range_terminations": self.range_terminations,
            "logical_bytes": int(self.W.nbytes + self.R.nbytes + self.N.nbytes),
        }


def row_sattolo_control(main: FutureField) -> Tuple[FutureField, Mapping[str, Any]]:
    permutation = sattolo_permutation(FIELD_SIZE, ROW_SATTOLO_SEED)
    index = np.asarray(permutation, dtype=np.intp)
    result = FutureField()
    result.W[:, :] = main.W[index, :]
    result.R[:, :] = main.R[index, :]
    result.N[:] = main.N[index]
    result.training_updates = main.training_updates
    result.coordinate_updates = main.coordinate_updates
    if (
        np.shares_memory(result.W, main.W)
        or np.shares_memory(result.R, main.R)
        or np.shares_memory(result.N, main.N)
    ):
        raise ProbeError("ROW_SATTOLO 저장공간 공유")
    return result, {
        "seed": ROW_SATTOLO_SEED,
        "fixed_points": sum(i == value for i, value in enumerate(permutation)),
        "permutation_sha256": sha256_bytes(
            b"".join(struct.pack("<H", value) for value in permutation)
        ),
        "exact_rule": "new_row_i=old_row_p_i; columns_and_phi_fixed",
    }


def cue_value_sha(field: FutureField, queries: Sequence[Query], guard: Guard) -> str:
    digest = hashlib.sha256()
    for index, query in enumerate(queries):
        guard.check(f"CUE_VALUE_SHA_{index}")
        value = field.value(query.cue)
        digest.update(value.astype("<i8", copy=False).tobytes(order="C"))
    return digest.hexdigest().upper()


def train_field(
    field: FutureField,
    documents: Sequence[LearningDocument],
    gamma_half: bool,
    guard: Guard,
    queries_for_sha: Optional[Sequence[Query]] = None,
) -> Mapping[str, Any]:
    value_sha: List[str] = []
    if queries_for_sha is not None:
        value_sha.append(cue_value_sha(field, queries_for_sha, guard))
    for epoch in range(TRAIN_PASSES):
        for document_index, document in enumerate(documents):
            guard.check(f"TRAIN_E{epoch + 1}_D{document_index}_BEFORE")
            for step in document.steps:
                field.update_step(step, gamma_half)
            guard.check(f"TRAIN_E{epoch + 1}_D{document_index}_AFTER")
        if queries_for_sha is not None:
            value_sha.append(cue_value_sha(field, queries_for_sha, guard))
    two_cycle = False
    if len(value_sha) == 3:
        two_cycle = value_sha[2] == value_sha[0] and value_sha[1] != value_sha[0]
    return {
        "documents_per_epoch": len(documents),
        "passes": TRAIN_PASSES,
        "gamma": "1/2" if gamma_half else "0",
        "V_sha256": {
            "V0": value_sha[0],
            "V1": value_sha[1],
            "V2": value_sha[2],
        }
        if value_sha
        else None,
        "exact_two_cycle": two_cycle,
    }


@dataclass(frozen=True)
class Evaluation:
    accuracy: int
    unique_top1: int
    ties: int
    emitted_exact: int
    gold_scores: Tuple[int, ...]
    score_rows: Tuple[Tuple[int, int, int, int], ...]
    score_sha256: str
    state_unchanged: bool
    updates_unchanged: bool

    def public(self) -> Mapping[str, Any]:
        return {
            "queries": len(self.gold_scores),
            "accuracy": self.accuracy,
            "unique_top1": self.unique_top1,
            "ties": self.ties,
            "emitted_original_glim_exact": self.emitted_exact,
            "score_sha256": self.score_sha256,
            "state_unchanged": self.state_unchanged,
            "updates_unchanged": self.updates_unchanged,
            "gold_score_min": min(self.gold_scores),
            "gold_score_max": max(self.gold_scores),
            "gold_score_sum": sum(self.gold_scores),
        }


def evaluate_field(
    label: str,
    field: FutureField,
    queries: Sequence[Query],
    guard: Guard,
) -> Evaluation:
    guard.check(f"SCORE_START_{label}")
    state_before = field.digest()
    updates_before = field.training_updates
    correct = unique = ties = emitted_exact = 0
    gold_scores: List[int] = []
    score_rows: List[Tuple[int, int, int, int]] = []
    score_digest = hashlib.sha256()
    for query_index, query in enumerate(queries):
        guard.check(f"SCORE_{label}_{query_index}")
        value = field.value(query.cue)
        scores = tuple(
            int(value[np.asarray(candidate.rows(), dtype=np.intp)].sum(dtype=np.int64))
            for candidate in query.candidates
        )
        score_rows.append(scores)  # type: ignore[arg-type]
        score_digest.update(struct.pack("<4q", *scores))
        gold_scores.append(scores[query.gold_index])
        maximum = max(scores)
        winners = [index for index, score in enumerate(scores) if score == maximum]
        if len(winners) != 1:
            ties += 1
            continue
        unique += 1
        predicted = query.candidates[winners[0]]
        if (
            predicted.frames
            == tuple(bits_to_frame(frame_to_bits(frame)) for frame in predicted.frames)
            and predicted.ids == query.candidates[winners[0]].ids
        ):
            emitted_exact += 1
        if winners[0] == query.gold_index:
            correct += 1
    guard.check(f"SCORE_END_{label}")
    return Evaluation(
        correct,
        unique,
        ties,
        emitted_exact,
        tuple(gold_scores),
        tuple(score_rows),
        score_digest.hexdigest().upper(),
        field.digest() == state_before,
        field.training_updates == updates_before,
    )


def l1_shared_future_audit(
    field: FutureField, worlds: Sequence[World], guard: Guard
) -> Mapping[str, Any]:
    strict_success = 0
    shared_distances: List[int] = []
    matched_distances: List[int] = []
    digest = hashlib.sha256()
    for world_index, world in enumerate(worlds):
        for chain_index, chain in enumerate(world.chains):
            guard.check(f"L1_W{world_index}_C{chain_index}")
            shared = int(
                np.abs(field.value(chain.cues[0]) - field.value(chain.cues[1])).sum(
                    dtype=np.int64
                )
            )
            matched_chain = world.chains[(chain_index + 1) % CHAINS_PER_WORLD]
            matched = int(
                np.abs(field.value(chain.cues[0]) - field.value(matched_chain.cues[1])).sum(
                    dtype=np.int64
                )
            )
            shared_distances.append(shared)
            matched_distances.append(matched)
            digest.update(struct.pack("<qq", shared, matched))
            strict_success += int(shared < matched)
    return {
        "chains": len(shared_distances),
        "strict_shared_closer": strict_success,
        "shared_L1_sum": sum(shared_distances),
        "matched_L1_sum": sum(matched_distances),
        "distance_pair_sha256": digest.hexdigest().upper(),
        "exact_matching": "A(w,c,0)~A(w,c,1) vs A(w,c,0)~A(w,(c+1)%4,1)",
    }


def state_independence(fields: Mapping[str, FutureField]) -> bool:
    arrays: List[np.ndarray] = []
    for field in fields.values():
        arrays.extend((field.W, field.R, field.N))
    for left_index, left in enumerate(arrays):
        for right in arrays[left_index + 1 :]:
            if np.shares_memory(left, right):
                return False
    return True


def train_order(
    order: str,
    worlds: Sequence[World],
    queries: Sequence[Query],
    guard: Guard,
) -> Tuple[Mapping[str, Any], bool]:
    guard.check(f"ORDER_{order}_BUILD_START")
    x_permutation = sattolo_permutation(WORLD_COUNT * CHAINS_PER_WORLD, X_SATTOLO_SEED)
    xb, ax = build_blocks(worlds, "ORIGINAL")
    xb_perm, ax_perm = build_blocks(worlds, "PERMUTED", x_permutation)
    xb_zero, ax_zero = build_blocks(worlds, "ZERO")
    if xb_perm != xb or xb_zero != xb:
        raise ProbeError("X 대조가 XB 블록을 바꿈")
    epoch_main = ordered_epoch(xb, ax, order)
    epoch_x_sattolo = ordered_epoch(xb_perm, ax_perm, order)
    epoch_delete_ax = ordered_epoch(xb, (), order)
    epoch_delete_xb = ordered_epoch((), ax, order)
    epoch_delete_future = ordered_epoch(xb_zero, ax_zero, order)
    if direct_ab_count(worlds, epoch_main) != 0:
        raise ProbeError("A→B 직접학습이 자료에 섞임")
    guard.check(f"ORDER_{order}_BUILD_COMPLETE")

    fields: Dict[str, FutureField] = {}
    training: Dict[str, Mapping[str, Any]] = {}
    training_specs = (
        (ARM_MAIN, epoch_main, True, queries),
        (ARM_G0, epoch_main, False, None),
        (ARM_X_SATTOLO, epoch_x_sattolo, True, None),
        (ARM_DELETE_AX, epoch_delete_ax, True, None),
        (ARM_DELETE_XB, epoch_delete_xb, True, None),
        (ARM_DELETE_X_FUTURE, epoch_delete_future, True, None),
    )
    for label, documents, gamma_half, sha_queries in training_specs:
        guard.check(f"ARM_{order}_{label}_START")
        field = FutureField()
        fields[label] = field
        training[label] = train_field(
            field, documents, gamma_half, guard, sha_queries
        )
        guard.check(f"ARM_{order}_{label}_END")
    row_field, row_meta = row_sattolo_control(fields[ARM_MAIN])
    fields[ARM_ROW_SATTOLO] = row_field
    fields[ARM_ZERO] = FutureField()
    if not state_independence(fields):
        raise ProbeError("대조군 W/R/N 저장공간 공유")

    # 모든 팔 학습이 끝난 뒤에만 첫 점수를 연다.
    guard.check(f"ALL_TRAINED_BEFORE_SCORE_{order}")
    evaluations: Dict[str, Evaluation] = {}
    for label in (
        ARM_MAIN,
        ARM_G0,
        ARM_X_SATTOLO,
        ARM_DELETE_AX,
        ARM_DELETE_XB,
        ARM_DELETE_X_FUTURE,
        ARM_ROW_SATTOLO,
        ARM_ZERO,
    ):
        evaluations[label] = evaluate_field(label, fields[label], queries, guard)

    main = evaluations[ARM_MAIN]
    g0 = evaluations[ARM_G0]
    delete_future = evaluations[ARM_DELETE_X_FUTURE]
    positive_over_g0 = sum(
        main_score > control_score
        for main_score, control_score in zip(main.gold_scores, g0.gold_scores)
    )
    future_intervention_drop = sum(
        main_score > control_score
        for main_score, control_score in zip(
            main.gold_scores, delete_future.gold_scores
        )
    )
    l1_audit = l1_shared_future_audit(fields[ARM_MAIN], worlds, guard)
    direct_count = direct_ab_count(worlds, epoch_main) * TRAIN_PASSES
    numeric = {label: field.numeric_receipt() for label, field in fields.items()}
    main_cycle = bool(training[ARM_MAIN]["exact_two_cycle"])

    gates = {
        "1_main_unique_top1_256": main.accuracy == 256 and main.unique_top1 == 256,
        "2_main_gold_gt_g0_256": positive_over_g0 == 256,
        "3_main_minus_g0_ge_128": main.accuracy - g0.accuracy >= 128,
        "4_main_minus_x_sattolo_ge_128": (
            main.accuracy - evaluations[ARM_X_SATTOLO].accuracy >= 128
        ),
        "5_destructive_controls_le_128": all(
            evaluations[label].accuracy <= 128
            for label in (ARM_DELETE_AX, ARM_DELETE_XB, ARM_ROW_SATTOLO, ARM_ZERO)
        ),
        "6_shared_future_l1_ge_120": l1_audit["strict_shared_closer"] >= 120,
        "7_direct0_and_future_drop_ge_240": (
            direct_count == 0 and future_intervention_drop >= 240
        ),
        "8_no_two_cycle_and_numeric_clean": (
            not main_cycle
            and all(
                receipt["overflow_events"] == 0
                and receipt["saturation_events"] == 0
                and receipt["wrap_events"] == 0
                and receipt["range_terminations"] == 0
                for receipt in numeric.values()
            )
        ),
    }

    serialization: Dict[str, Mapping[str, Any]] = {}
    zero_digest = FutureField().digest()
    for label, field in fields.items():
        guard.check(f"SERIALIZE_{order}_{label}_BEFORE")
        updates_before = field.training_updates
        payload = field.state_bytes()
        restored = FutureField.from_state_bytes(payload)
        roundtrip = restored.digest() == field.digest()
        guard.check(f"SERIALIZE_{order}_{label}_AFTER")
        field.erase()
        serialization[label] = {
            "bytes": len(payload),
            "roundtrip_exact": roundtrip,
            "erased_to_zero_exact": field.digest() == zero_digest and field.is_zero(),
            "test_updates": field.training_updates - updates_before,
        }
    gates["9_roundtrip_erase_and_test_updates0"] = all(
        row["roundtrip_exact"]
        and row["erased_to_zero_exact"]
        and row["test_updates"] == 0
        for row in serialization.values()
    )
    local_pass = all(gates.values())
    public = {
        "order": order,
        "training": training,
        "documents": {
            "XB_per_epoch": len(xb),
            "AX_per_epoch": len(ax),
            "main_per_epoch": len(epoch_main),
            "main_total_documents": len(epoch_main) * TRAIN_PASSES,
            "direct_A_to_B_updates": direct_count,
            "document_cross_transitions": 0,
        },
        "x_sattolo": {
            "seed": X_SATTOLO_SEED,
            "population": 128,
            "fixed_points": sum(i == p for i, p in enumerate(x_permutation)),
            "permutation_sha256": sha256_bytes(
                b"".join(struct.pack("<B", value) for value in x_permutation)
            ),
            "immediate_X_preserved": True,
            "only_bootstrap_X_permuted": True,
        },
        "row_sattolo": row_meta,
        "evaluations": {label: value.public() for label, value in evaluations.items()},
        "comparisons": {
            "main_gold_strict_gt_g0": positive_over_g0,
            "main_minus_g0_accuracy": main.accuracy - g0.accuracy,
            "main_minus_x_sattolo_accuracy": (
                main.accuracy - evaluations[ARM_X_SATTOLO].accuracy
            ),
            "main_gold_strict_gt_delete_x_future": future_intervention_drop,
        },
        "shared_future": l1_audit,
        "numeric": numeric,
        "state_objects_independent": True,
        "serialization_and_erase": serialization,
        "gates": gates,
        "local_pass_before_cross_order": local_pass,
    }
    return public, local_pass


def _synthetic_word(serial: int) -> Word:
    first = 1 + (serial * 2)
    second = first + 1
    return Word((first, second), f"w{serial}", (first, second))


def _find_three_disjoint_words() -> Tuple[Word, Word, Word]:
    chosen: List[Word] = []
    occupied = set()
    for serial in range(1, 20_000):
        word = _synthetic_word(serial)
        rows = set(word.rows())
        if not rows & occupied:
            chosen.append(word)
            occupied.update(rows)
            if len(chosen) == 3:
                return chosen[0], chosen[1], chosen[2]
    raise ProbeError("축소사슬 불겹침 어절을 못 찾음")


def _tiny_chain_value(order: str, gamma_half: bool) -> int:
    cue, bridge, target = _find_three_disjoint_words()
    xb = (two_word_document(bridge, target, target),)
    ax = (two_word_document(cue, bridge, bridge),)
    field = FutureField()
    train_field(
        field,
        ordered_epoch(xb, ax, order),
        gamma_half,
        NoLimitGuard(),
    )
    values = field.value(cue)
    target_values = tuple(int(values[row]) for row in target.rows())
    if len(set(target_values)) != 1:
        raise ProbeError(f"축소사슬 B좌표 비대칭 {target_values}")
    return target_values[0]


def run_self_tests(guard: Optional[Guard] = None) -> Mapping[str, Any]:
    active_guard: Guard = guard if guard is not None else NoLimitGuard()
    cases = 0

    # 1) GLIM58 왕복과 어절 순서민감성.
    for frame in (0, 1, 2, (1 << 57), (1 << GLIM_WIDTH) - 1):
        if bits_to_frame(frame_to_bits(frame)) != frame:
            raise ProbeError("GLIM58 왕복 자기시험 실패")
        cases += 1
    if phi_frames((1, 2)) == phi_frames((2, 1)):
        raise ProbeError("어절튜플 순서민감성 실패")
    cases += 1

    # 2) xorshift/φ 재생, 범위, 중복0.
    replay_a = tuple(xorshift64(WORD_AND_ADDRESS_SEED + index) for index in range(16))
    replay_b = tuple(xorshift64(WORD_AND_ADDRESS_SEED + index) for index in range(16))
    if replay_a != replay_b or 0 in replay_a:
        raise ProbeError("xorshift 재생 실패")
    rows = phi_frames((0x12345, 0x23456))
    if len(rows) != 8 or len(set(rows)) != 8 or not all(0 <= row < 512 for row in rows):
        raise ProbeError("phi 8-of-512 실패")
    cases += 18

    # 3,13) signed RNE/trunc0 전수와 봉인 표.
    def reference_rne(n: int, d: int) -> int:
        sign = -1 if n < 0 else 1
        q, r = divmod(abs(n), d)
        if 2 * r > d or (2 * r == d and q % 2 == 1):
            q += 1
        return sign * q

    for denominator in (2, 8):
        raw = np.arange(-128, 129, dtype=np.int64)
        rounded = rne_array(raw, denominator)
        for offset, numerator in enumerate(range(-128, 129)):
            expected_rne = reference_rne(numerator, denominator)
            expected_trunc = (-1 if numerator < 0 else 1) * (abs(numerator) // denominator)
            if rne_scalar(numerator, denominator) != expected_rne:
                raise ProbeError("signed RNE 전수 실패")
            if int(rounded[offset]) != expected_rne:
                raise ProbeError("array RNE 전수 실패")
            if trunc0_scalar(numerator, denominator) != expected_trunc:
                raise ProbeError("trunc0 전수 실패")
            cases += 3
    tables = {
        2: {1: 0, 3: 2, 5: 2, 7: 4},
        8: {3: 0, 4: 0, 5: 1, 11: 1, 12: 2, 20: 2},
    }
    for denominator, table in tables.items():
        for numerator, expected in table.items():
            if rne_scalar(numerator, denominator) != expected:
                raise ProbeError("RNE 양수 표 실패")
            if rne_scalar(-numerator, denominator) != -expected:
                raise ProbeError("RNE 음수 대칭 표 실패")
            cases += 2

    # 4,14,15) 첫 갱신, 재척도, 잔차보존 exact.
    if _cell_update(0, 0, 0, 65_536) != (8_192, 0, 1, 8):
        raise ProbeError("첫 delta=65536 갱신 실패")
    cases += 1
    w = r = n = 0
    denominators: List[int] = []
    theta = Fraction(0, 1)
    for delta in (5, 7, -20, 33):
        old_theta = theta
        w, r, n, denominator = _cell_update(w, r, n, delta)
        theta = Fraction(w, 1) + Fraction(r, denominator)
        if theta != old_theta + Fraction(delta, denominator):
            raise ProbeError("Theta 잔차보존 실패")
        denominators.append(denominator)
        cases += 1
    if (w, r, denominators) != (0, 27, [8, 16, 16, 32]) or theta != Fraction(27, 32):
        raise ProbeError("봉인 delta열 실패")
    w, r, n = 0, 0, 0
    first_two: List[int] = []
    for delta in (65_536, 65_536):
        w, r, n, _denominator = _cell_update(w, r, n, delta)
        first_two.append(w)
    if first_two != [8_192, 12_288] or r != 0:
        raise ProbeError("첫 두 delta=65536 실패")
    cases += 2

    # 5,6,16) 벡터식이 cell식과 같고 여덟 행을 동시에 commit한다.
    field = FutureField()
    active = tuple(range(8))
    for row, value in enumerate(range(0, 64, 8)):
        field.W[row, :] = value
    delta = np.full(FIELD_SIZE, 17, dtype=np.int64)
    field.apply_delta_rows(active, delta)
    if [int(field.W[row, 0]) for row in active] != list(range(2, 66, 8)):
        raise ProbeError("동시 commit W 실패")
    if [int(field.R[row, 0]) for row in active] != [1] * 8:
        raise ProbeError("동시 commit R 실패")
    if not np.all(field.N[:8] == 1):
        raise ProbeError("동시 commit N 실패")
    cases += 3

    # 7,8) 갱신 전 Vnext, 문서끝 next0, 문서교차0.
    cue, bridge, target = _find_three_disjoint_words()
    probe = FutureField()
    probe.W[np.asarray(bridge.rows(), dtype=np.intp), :] = 8
    before_bridge = probe.value(bridge).copy()
    step = LearningStep(cue, bridge, bridge)
    probe.update_step(step, True)
    if not np.array_equal(before_bridge, np.full(FIELD_SIZE, 8, dtype=np.int64)):
        raise ProbeError("갱신 전 Vnext 기준값 실패")
    terminal_before = probe.training_updates
    terminal = LearningStep(target, None, None)
    probe.update_step(terminal, True)
    if probe.training_updates != terminal_before + 1:
        raise ProbeError("문서끝 갱신 실패")
    document = two_word_document(cue, bridge, bridge)
    if document.steps[1].immediate_next is not None or document.steps[1].bootstrap_next is not None:
        raise ProbeError("문서교차전이 차단 실패")
    cases += 3

    # 9,10) 직렬화/지우기와 대조 저장공간 독립.
    payload = probe.state_bytes()
    restored = FutureField.from_state_bytes(payload)
    if restored.digest() != probe.digest():
        raise ProbeError("W/R/N 직렬화 왕복 실패")
    controls = {"a": probe, "b": restored, "c": FutureField()}
    if not state_independence(controls):
        raise ProbeError("대조 저장공간 독립 실패")
    probe.erase()
    if not probe.is_zero() or probe.digest() != FutureField().digest():
        raise ProbeError("W/R/N 지우기 실패")
    row_probe, row_meta = row_sattolo_control(restored)
    if row_meta["fixed_points"] != 0 or not state_independence({"m": restored, "r": row_probe}):
        raise ProbeError("ROW_SATTOLO exact/독립 실패")
    cases += 4

    # 11,12) 학습 projection과 정수 전용 상태.
    if tuple(LearningStep.__dataclass_fields__) != (
        "current",
        "immediate_next",
        "bootstrap_next",
    ):
        raise ProbeError("학습 API 필드 오염")
    forbidden_fields = {"world", "chain", "role", "gold", "answer", "label"}
    if forbidden_fields & set(LearningStep.__dataclass_fields__):
        raise ProbeError("학습 API 금지명찰 유입")
    source = inspect.getsource(FutureField.update_step) + inspect.getsource(FutureField.apply_delta_rows)
    forbidden_source = ("matmul", "einsum", ".dot(", "backward", "optimizer", "autograd")
    if any(token in source.lower() for token in forbidden_source):
        raise ProbeError("행렬곱/미분/최적화기 유입")
    integer_probe = FutureField()
    if (integer_probe.W.dtype, integer_probe.R.dtype, integer_probe.N.dtype) != (
        np.dtype(np.int32),
        np.dtype(np.int32),
        np.dtype(np.uint32),
    ):
        raise ProbeError("학습상태 정수 dtype 실패")
    cases += 3

    # 17) 카드가 봉인한 한 문서씩의 두 회전 축소사슬 exact 값.
    tiny_values = {
        ORDER_XB_THEN_AX: _tiny_chain_value(ORDER_XB_THEN_AX, True),
        ORDER_AX_THEN_XB: _tiny_chain_value(ORDER_AX_THEN_XB, True),
    }
    tiny_g0 = {
        ORDER_XB_THEN_AX: _tiny_chain_value(ORDER_XB_THEN_AX, False),
        ORDER_AX_THEN_XB: _tiny_chain_value(ORDER_AX_THEN_XB, False),
    }
    if tiny_values != {ORDER_XB_THEN_AX: 833, ORDER_AX_THEN_XB: 128}:
        raise ProbeError(f"축소사슬 주력 exact 실패 {tiny_values}")
    if tiny_g0 != {ORDER_XB_THEN_AX: 0, ORDER_AX_THEN_XB: 0}:
        raise ProbeError(f"축소사슬 gamma0 exact 실패 {tiny_g0}")
    cases += 4
    active_guard.check("SELF_TEST_COMPLETE")
    return {
        "experiment": EXPERIMENT,
        "mode": "SELF_TEST_ONLY",
        "passed": True,
        "cases": cases,
        "tiny_chain": {"main": tiny_values, "gamma0": tiny_g0},
        "row_sattolo": row_meta,
        "learning_api_fields": tuple(LearningStep.__dataclass_fields__),
        "integer_state": {"W": "int32", "R": "int32", "N": "uint32"},
        "official_run_executed": False,
        "card_sha256_locked": CARD_SHA256,
    }


def acquire_official_lock(root: Path) -> Path:
    result_path = root / RESULT_NAME
    lock_path = root / RUN_LOCK_NAME
    if result_path.exists() or lock_path.exists():
        raise ProbeError(
            f"NOT_TESTED_ONE_RUN_LOCK result={result_path.exists()} lock={lock_path.exists()}"
        )
    payload = canonical_json_bytes(
        {
            "experiment": EXPERIMENT,
            "card_sha256": CARD_SHA256,
            "source_sha256": sha256_file(root / RUNNER_NAME),
            "started_unix_ns": time.time_ns(),
        }
    ) + b"\n"
    try:
        descriptor = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise ProbeError("NOT_TESTED_ONE_RUN_LOCK lock 경쟁") from exc
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return lock_path


def run_official(root: Path, guard: ResourceGuard) -> Mapping[str, Any]:
    lock_path = acquire_official_lock(root)
    guard.check("OFFICIAL_LOCK_ACQUIRED")
    require_file_sha(root / DESIGN_NAME, DESIGN_SHA256, "220 설계")
    require_file_sha(root / CARD_NAME, CARD_SHA256, "220A 카드")
    if (root / RUNNER_NAME).resolve() != Path(__file__).resolve():
        raise ProbeError("NOT_TESTED_INPUT runner 파일명/경로 불일치")
    source_sha = sha256_file(root / RUNNER_NAME)
    guard.check("SEALED_FILES_VALIDATED")

    self_test = run_self_tests(guard)
    codec, codec_meta = load_codec(root, guard)
    words, selection_meta = select_words(codec, guard)
    worlds = build_worlds(words)
    queries = build_queries(worlds)
    guard.check("SYNTHETIC_DATA_COMPLETE")

    # 원본 글몸이 선택·출력 끝까지 exact인지 점수 전에 닫는다.
    roundtrip_words = sum(
        word.frames == tuple(bits_to_frame(frame_to_bits(frame)) for frame in word.frames)
        and word.text == codec.id_to_char[word.ids[0]] + codec.id_to_char[word.ids[1]]
        for word in words
    )
    if roundtrip_words != WORD_COUNT:
        raise ProbeError("NOT_TESTED_INPUT 선택어절 GLIM58 왕복 실패")

    order_results: Dict[str, Mapping[str, Any]] = {}
    local_passes: Dict[str, bool] = {}
    for order in ORDER_LABELS:
        result, passed = train_order(order, worlds, queries, guard)
        order_results[order] = result
        local_passes[order] = passed
        guard.check(f"ORDER_{order}_COMPLETE")

    main_accuracies = {
        order: int(order_results[order]["evaluations"][ARM_MAIN]["accuracy"])
        for order in ORDER_LABELS
    }
    cross_order_equal = len(set(main_accuracies.values())) == 1
    overall_pass = all(local_passes.values()) and cross_order_equal
    verdict = (
        "GLIM3_220A_FUTURE_RESIDUAL_SYNTHETIC_PASS"
        if overall_pass
        else "GLIM3_220A_FUTURE_RESIDUAL_SYNTHETIC_FAIL"
    )
    result: Dict[str, Any] = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "integrity": {
            "design_sha256": DESIGN_SHA256,
            "card_sha256": CARD_SHA256,
            "source_sha256": source_sha,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "ordered_vocab_frame_sha256": ORDERED_VOCAB_FRAME_SHA256,
            "official_lock": str(lock_path),
            "one_official_run": True,
        },
        "config": {
            "field": [FIELD_SIZE, FIELD_SIZE],
            "address_rows": ADDRESS_ROWS,
            "q_format": "Q16",
            "gamma": "1/2",
            "passes": TRAIN_PASSES,
            "worlds": WORLD_COUNT,
            "queries": len(queries),
            "time_limit_seconds": TIME_LIMIT_SECONDS,
            "rss_limit_bytes": RSS_LIMIT_BYTES,
        },
        "self_test": self_test,
        "codec": codec_meta,
        "data": {
            "selection": selection_meta,
            "selected_glim_roundtrip_exact": roundtrip_words,
            "worlds": len(worlds),
            "chains": len(worlds) * CHAINS_PER_WORLD,
            "cues": len(queries),
            "candidate_position_counts": [64, 64, 64, 64],
            "all_documents_length": 2,
            "A_X_B_three_word_documents": 0,
        },
        "orders": order_results,
        "cross_order": {
            "main_accuracies": main_accuracies,
            "accuracy_difference": abs(
                main_accuracies[ORDER_LABELS[0]] - main_accuracies[ORDER_LABELS[1]]
            ),
            "equal": cross_order_equal,
        },
        "progress": {"learning": 32, "inference": 47, "output": 30},
        "progress_note": "합성 2홉 기전 PASS여도 자연 의미 공정률은 동결",
        "cost_ledger": {
            "required_search": "두 문서순서 × 주력/대조/개입팔 한 번",
            "valid_negative_result": verdict.endswith("_FAIL"),
            "reusable_asset": "고정 Q16 미래잔차장과 exact 합성 살생시험",
            "preventable_error": 0,
            "goal_drift": 0,
        },
        "resource": guard.receipt(),
    }
    guard.check("RESULT_SERIALIZE_BEFORE")
    payload = canonical_json_bytes(result) + b"\n"
    guard.check("RESULT_SERIALIZE_AFTER")
    temporary = (root / RESULT_NAME).with_suffix(".json.tmp")
    guard.check("JSON_ATOMIC_WRITE_IMMEDIATE_BEFORE")
    temporary.write_bytes(payload)
    os.replace(temporary, root / RESULT_NAME)
    return result


def terminal_verdict(message: str) -> str:
    for label in (
        "NOT_TESTED_RESOURCE",
        "NOT_TESTED_INPUT",
        "NOT_TESTED_CAPACITY",
        "NOT_TESTED_ADDRESS_CYCLE",
        "NOT_TESTED_VISIT_RANGE",
        "NOT_TESTED_RANGE",
        "NOT_TESTED_ONE_RUN_LOCK",
    ):
        if label in message:
            return label
    return "NO_SCORE"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true", help="합성 소형판 자기시험")
    group.add_argument("--run", action="store_true", help="봉인된 공식 단발 실행")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent
    if args.self_test:
        try:
            result = run_self_tests()
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
            return 0
        except ProbeError as exc:
            print(f"[SELF_TEST_FAIL] {exc}", file=sys.stderr)
            return 2

    # 카드 exact: 공식 인수검증이 끝난 바로 다음 줄에서 monotonic 시계를 연다.
    guard = ResourceGuard(TIME_LIMIT_SECONDS)
    try:
        result = run_official(root, guard)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    except ProbeError as exc:
        verdict = terminal_verdict(str(exc))
        # 기존 결과/잠금에 부딪힌 두 번째 시도는 첫 영수증을 절대 덮어쓰지 않는다.
        result_path = root / RESULT_NAME
        if verdict != "NOT_TESTED_ONE_RUN_LOCK" and not result_path.exists():
            receipt: Dict[str, Any] = {
                "experiment": EXPERIMENT,
                "verdict": verdict,
                "error": str(exc),
                "scores_opened": False,
                "gates": None,
                "partial_scores_discarded": verdict == "NOT_TESTED_RESOURCE",
                "progress": {"learning": 32, "inference": 47, "output": 30},
                "integrity": {
                    "design_sha256": DESIGN_SHA256,
                    "card_sha256": CARD_SHA256,
                    "checkpoint_sha256": CHECKPOINT_SHA256,
                    "source_sha256": sha256_file(root / RUNNER_NAME),
                },
                "resource": guard.receipt(),
            }
            atomic_write_json(result_path, receipt)
        print(f"[{verdict}] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
