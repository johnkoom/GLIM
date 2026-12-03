#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 221A — 잇셈 다중차선 2홉 support-0 합성 살생시험.

계보
----
114D : 코퍼스 공기 통계가 관계 선택 신호임을 확인했다.
220A : 미래항은 support-0 정답을 올렸지만 양의 충돌장이 선택을 망쳤다.
221  : D를 완전히 동결한 뒤 H를 쓰는 여덟 독립차선 2홉 합성을 설계했다.
221P : 실제 GLIM 키 64씨앗에서 signed/unsigned 모두 256/256, 부호기여0.
221A : 무부호 D동결→H합성을 다리·직접장·행·코드 대조군과 공식 한 번 맞댄다.

이 파일은 합성 2홉 기전 밖의 자연 의미 성능을 주장하지 않는다. --self-test는 공식 잠금과 결과를
건드리지 않고, --run만 카드·설계 SHA와 공식 1회 잠금을 요구한다.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


EXPERIMENT = "GLIM3_221A_MULTILANE_TWOHOP_SYNTHETIC"
DESIGN_NAME = "GLIM3_221_잇셈_부호쌍_연결흐름_완성형설계.md"
DESIGN_SHA256 = "3377C079286BEB07A2CD342DAF14C75E20F92CC227598DEB633CF4C1B8BBBE0B"
CARD_NAME = "GLIM3_221A_잇셈_다중차선2홉_support0_합성살생시험_실험카드.md"
CARD_SHA256 = "23B3DA31F457ACF1F3E923758377A88C5959726E36A2D5AE0891E17ACA31417A"
RUNNER_NAME = "GLIM3_221A_MULTILANE_TWOHOP_SYNTHETIC.py"
RESULT_NAME = "GLIM3_221A_MULTILANE_TWOHOP_SYNTHETIC_RESULTS.json"
LOCK_NAME = "GLIM3_221A_MULTILANE_TWOHOP_SYNTHETIC_OFFICIAL_RUN.lock"
PREFLIGHT_RESULT_NAME = "GLIM3_221P_MULTILANE_TWOHOP_CAPACITY_RESULTS.json"
PREFLIGHT_RESULT_SHA256 = "8BFEECF58EDCBC78E0A75D51AB177AC0755378A61E87140F45E9033EDF0937BE"
SELECTED_WORD_SHA256 = "FF8459F93DEF2007BE6AA25136F899A9B111FDF1E1B4C13192718A4543E09AC1"

CHECKPOINT_NAME = "glim3_101_100m_ep1_final.pt"
CHECKPOINT_SHA256 = "E0726C216361AB0C6510F8E4FC34C6CDC3630C4C1399CB024F84085C2CDF3B30"
CHECKPOINT_CODE = "GLIM3_101_ROLE_ASSEMBLY_100M_200M_EP1"
ORDERED_VOCAB_FRAME_SHA256 = "53812478BD2E8E688216777A95C406AC0DBC5C4394DD26120D1AFE8580D74AE1"

GLIM_WIDTH = 58
TOTAL_VOCAB = 2_561
VALID_VOCAB = 2_560
WORD_COUNT = 512
WORLD_COUNT = 32
CHAINS_PER_WORLD = 4
CUES_PER_CHAIN = 2
K = 8
M = 512
AX_COUNT = 8
XB_COUNT = 16
EDGE_OCCURRENCES = 4_096
MAX_D_ABS = EDGE_OCCURRENCES
MAX_H_ABS = EDGE_OCCURRENCES * EDGE_OCCURRENCES
MAX_SCORE_ABS = K * MAX_H_ABS
WORD_SELECTION_SEED = 0x220A5EED9E3779B9
UINT64_MASK = (1 << 64) - 1
TIME_LIMIT_SECONDS = 600.0
RSS_LIMIT_BYTES = 1_610_612_736
ORDER_XB_THEN_AX = "XB_THEN_AX"
ORDER_AX_THEN_XB = "AX_THEN_XB"
ORDER_LABELS = (ORDER_XB_THEN_AX, ORDER_AX_THEN_XB)


class ProbeError(RuntimeError):
    """실행계약이 깨졌을 때 점수 없이 끝내는 오류."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest().upper()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def require_sha(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise ProbeError(f"NOT_TESTED_INPUT {label} 없음: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ProbeError(
            f"NOT_TESTED_INPUT {label} SHA 불일치 expected={expected} actual={actual}"
        )


def process_rss_bytes() -> int:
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
    raise ProbeError("NOT_TESTED_RESOURCE RSS 측정 실패")


class ResourceGuard:
    def __init__(self) -> None:
        self.started = time.monotonic()
        self.peak_rss = 0
        self.checks = 0
        self.last_stage = "START"

    def check(self, stage: str) -> None:
        self.last_stage = str(stage)
        self.checks += 1
        elapsed = time.monotonic() - self.started
        rss = process_rss_bytes()
        self.peak_rss = max(self.peak_rss, rss)
        if elapsed > TIME_LIMIT_SECONDS or rss > RSS_LIMIT_BYTES:
            raise ProbeError(
                f"NOT_TESTED_RESOURCE stage={stage} seconds={elapsed:.6f} rss={rss}"
            )

    def receipt(self) -> Mapping[str, Any]:
        self.check("RECEIPT")
        return self.snapshot()

    def snapshot(self) -> Mapping[str, Any]:
        """한도 초과 뒤에도 실패 영수증을 만들 수 있는 무검사 스냅숏."""
        return {
            "elapsed_seconds": time.monotonic() - self.started,
            "peak_rss_bytes": self.peak_rss,
            "checks": self.checks,
            "last_stage": self.last_stage,
            "time_limit_seconds": TIME_LIMIT_SECONDS,
            "rss_limit_bytes": RSS_LIMIT_BYTES,
        }


def atomic_write_result(path: Path, value: Mapping[str, Any]) -> None:
    payload = canonical_json_bytes(value) + b"\n"
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def xorshift64(value: int) -> int:
    x = int(value) & UINT64_MASK
    x ^= (x << 13) & UINT64_MASK
    x ^= x >> 7
    x ^= (x << 17) & UINT64_MASK
    return x & UINT64_MASK


def bits_to_frame(bits: Sequence[int]) -> int:
    if len(bits) != GLIM_WIDTH:
        raise ProbeError("GLIM58 폭 불일치")
    value = 0
    for index, raw in enumerate(bits):
        bit = int(raw)
        if bit not in (0, 1):
            raise ProbeError("GLIM58 bit가 exact 0/1 아님")
        value |= bit << index
    return value


@dataclass(frozen=True)
class Word:
    ids: Tuple[int, int]
    text: str
    frames: Tuple[int, int]

    def key128(self) -> int:
        # uint7_le(2) || frame0[58] || frame1[58] || zero-pad[5]
        key = 2 | (int(self.frames[0]) << 7) | (int(self.frames[1]) << 65)
        if key < 0 or key >= (1 << 123):
            raise ProbeError("GLIM canonical 128키 범위 위반")
        return key


@dataclass(frozen=True)
class Codec:
    chars: Tuple[str, ...]
    frames: Tuple[int, ...]

    def word(self, left: int, right: int) -> Word:
        return Word(
            (left, right),
            self.chars[left] + self.chars[right],
            (self.frames[left], self.frames[right]),
        )


def load_codec(root: Path, guard: ResourceGuard) -> Tuple[Codec, Mapping[str, Any]]:
    path = root / CHECKPOINT_NAME
    require_sha(path, CHECKPOINT_SHA256, "101 체크포인트")
    try:
        import torch
    except Exception as exc:
        raise ProbeError("NOT_TESTED_INPUT PyTorch 없음") from exc
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    guard.check("CHECKPOINT_LOADED")
    if not isinstance(payload, Mapping) or payload.get("code_version") != CHECKPOINT_CODE:
        raise ProbeError("NOT_TESTED_INPUT 체크포인트 명찰 불일치")
    char2idx = payload.get("char2idx")
    model_state = payload.get("model_state")
    if not isinstance(char2idx, Mapping) or not isinstance(model_state, Mapping):
        raise ProbeError("NOT_TESTED_INPUT char2idx/model_state 누락")
    if len(char2idx) != TOTAL_VOCAB or char2idx.get("<UNK>") != 0:
        raise ProbeError("NOT_TESTED_INPUT 어휘 계약 위반")
    chars: List[Optional[str]] = [None] * TOTAL_VOCAB
    for char, raw_index in char2idx.items():
        index = int(raw_index)
        if not isinstance(char, str) or not (0 <= index < TOTAL_VOCAB):
            raise ProbeError("NOT_TESTED_INPUT char2idx 항목 위반")
        if chars[index] is not None:
            raise ProbeError("NOT_TESTED_INPUT char2idx 역함수 중복")
        chars[index] = char
    if any(char is None for char in chars):
        raise ProbeError("NOT_TESTED_INPUT char2idx 구멍")
    table = model_state.get("frame_table")
    if table is None:
        raise ProbeError("NOT_TESTED_INPUT frame_table 누락")
    rows = table.detach().cpu()
    if tuple(rows.shape) != (TOTAL_VOCAB, GLIM_WIDTH):
        raise ProbeError(f"NOT_TESTED_INPUT frame_table shape={tuple(rows.shape)}")
    if str(rows.dtype) != "torch.float32":
        raise ProbeError(f"NOT_TESTED_INPUT frame dtype={rows.dtype}")
    digest = hashlib.sha256()
    frames: List[int] = []
    for index, row in enumerate(rows.tolist()):
        bits = []
        for raw in row:
            if raw not in (0.0, 1.0):
                raise ProbeError("NOT_TESTED_INPUT frame float가 exact 0/1 아님")
            bits.append(int(raw))
        frame = bits_to_frame(bits)
        frames.append(frame)
        encoded = str(chars[index]).encode("utf-8")
        digest.update(struct.pack("<II", index, len(encoded)))
        digest.update(encoded)
        digest.update(bytes(bits))
    ordered = digest.hexdigest().upper()
    if ordered != ORDERED_VOCAB_FRAME_SHA256:
        raise ProbeError("NOT_TESTED_INPUT ordered vocab/frame SHA 불일치")
    if frames[0] != 0 or len(set(frames[1:])) != VALID_VOCAB:
        raise ProbeError("NOT_TESTED_INPUT GLIM58 전단사 위반")
    codec = Codec(tuple(str(x) for x in chars), tuple(frames))
    del payload, model_state, table, rows
    guard.check("CODEC_VALIDATED")
    return codec, {
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint_code": CHECKPOINT_CODE,
        "ordered_vocab_frame_sha256": ordered,
    }


def select_words(codec: Codec, guard: ResourceGuard) -> Tuple[Tuple[Word, ...], Mapping[str, Any]]:
    state = WORD_SELECTION_SEED
    words: List[Word] = []
    seen = set()
    calls = 0
    rejected_space = 0
    while len(words) < WORD_COUNT:
        state = xorshift64(state)
        left = 1 + state % VALID_VOCAB
        state = xorshift64(state)
        right = 1 + state % VALID_VOCAB
        calls += 2
        key = (left, right)
        if any(char.isspace() for char in (codec.chars[left], codec.chars[right])):
            rejected_space += 1
            continue
        if key in seen:
            continue
        seen.add(key)
        words.append(codec.word(left, right))
    keys = tuple(word.key128() for word in words)
    if len(set(keys)) != WORD_COUNT:
        raise ProbeError("NOT_TESTED_INPUT 선택 GLIM canonical 키 충돌")
    blob = b"".join(
        struct.pack("<IIQQ", word.ids[0], word.ids[1], word.frames[0], word.frames[1])
        for word in words
    )
    key_blob = b"".join(key.to_bytes(16, "little") for key in keys)
    guard.check("WORDS_SELECTED_BEFORE_HASH")
    return tuple(words), {
        "seed": f"0x{WORD_SELECTION_SEED:016X}",
        "xorshift_calls": calls,
        "rejected_space": rejected_space,
        "selected_word_sha256": sha256_bytes(blob),
        "canonical_key_sha256": sha256_bytes(key_blob),
        "canonical_key_injective": True,
        "selection_before_hash": True,
    }


@dataclass(frozen=True)
class ToeplitzSpec:
    n: int
    m: int
    diagonal: int
    bias: int
    row_masks: Tuple[int, ...]

    def apply(self, key: int) -> int:
        if key < 0 or key >= (1 << self.n):
            raise ProbeError("Toeplitz 입력폭 위반")
        value = 0
        for i, mask in enumerate(self.row_masks):
            bit = ((key & mask).bit_count() & 1) ^ ((self.bias >> i) & 1)
            value |= bit << i
        return value


def make_spec_from_parts(n: int, m: int, diagonal: int, bias: int) -> ToeplitzSpec:
    if diagonal < 0 or diagonal >= (1 << (n + m - 1)):
        raise ProbeError("Toeplitz 대각선 폭 위반")
    if bias < 0 or bias >= (1 << m):
        raise ProbeError("Toeplitz bias 폭 위반")
    masks: List[int] = []
    for i in range(m):
        mask = 0
        for j in range(n):
            if (diagonal >> ((n - 1) + i - j)) & 1:
                mask |= 1 << j
        masks.append(mask)
    return ToeplitzSpec(n, m, diagonal, bias, tuple(masks))


def make_spec(domain: str, n: int, m: int) -> ToeplitzSpec:
    needed = (n + m - 1) + m
    raw = int.from_bytes(
        hashlib.shake_256(domain.encode("utf-8")).digest((needed + 7) // 8),
        "little",
    )
    diagonal = raw & ((1 << (n + m - 1)) - 1)
    bias = (raw >> (n + m - 1)) & ((1 << m) - 1)
    return make_spec_from_parts(n, m, diagonal, bias)


def explicit_toeplitz(key: int, spec: ToeplitzSpec) -> int:
    out = 0
    for i in range(spec.m):
        bit = (spec.bias >> i) & 1
        for j in range(spec.n):
            bit ^= ((spec.diagonal >> ((spec.n - 1) + i - j)) & 1) & (
                (key >> j) & 1
            )
        out |= bit << i
    return out


def run_self_tests() -> Mapping[str, Any]:
    fast_spec = make_spec("GLIM3_221P|SELFTEST|8x3", 8, 3)
    fast_equal = sum(
        fast_spec.apply(key) == explicit_toeplitz(key, fast_spec)
        for key in range(256)
    )
    if fast_equal != 256:
        raise ProbeError("NOT_TESTED_SELFTEST Toeplitz 빠른/명시 불일치")

    family_rows = []
    for difference in range(1, 16):
        total = collision = same = different = 0
        for bucket_diag in range(1 << 5):
            for bucket_bias in range(1 << 2):
                bucket = make_spec_from_parts(4, 2, bucket_diag, bucket_bias)
                bucket_collision = bucket.apply(0) == bucket.apply(difference)
                for sign_diag in range(1 << 4):
                    for sign_bias in range(2):
                        sign = make_spec_from_parts(4, 1, sign_diag, sign_bias)
                        sign_same = sign.apply(0) == sign.apply(difference)
                        total += 1
                        if bucket_collision:
                            collision += 1
                            if sign_same:
                                same += 1
                            else:
                                different += 1
        if (total, collision, same, different) != (4096, 1024, 512, 512):
            raise ProbeError("NOT_TESTED_SELFTEST Toeplitz family 확률 위반")
        family_rows.append((difference, total, collision, same, different))

    # 가중간선 1개가 occurrence 반복과 exact 같은지 작은 정수장으로 확인한다.
    weighted = np.zeros((4, 4), dtype=np.int64)
    repeated = np.zeros((4, 4), dtype=np.int64)
    weighted[1, 2] += np.int64(7 * -1)
    for _ in range(7):
        repeated[1, 2] += np.int64(-1)
    if not np.array_equal(weighted, repeated):
        raise ProbeError("NOT_TESTED_SELFTEST 가중/발생 누산 불일치")
    path = run_path_self_test()
    return {
        "fast_vs_explicit": f"{fast_equal}/256",
        "family_nonzero_differences": len(family_rows),
        "family_each": "4096 total / 1024 collision / 512 same / 512 different",
        "weighted_equals_occurrence": True,
        "seven_arm_path": path,
    }


@dataclass(frozen=True)
class Edge:
    source: int
    target: int
    count: int
    layer: str


@dataclass(frozen=True)
class Query:
    cue: int
    candidates: Tuple[int, int, int, int]
    gold: int


def build_graph() -> Tuple[Tuple[Edge, ...], Tuple[Query, ...], Tuple[int, ...]]:
    edges: List[Edge] = []
    queries: List[Query] = []
    bridges: List[int] = []
    for world in range(WORLD_COUNT):
        base = 16 * world
        targets = tuple(base + 12 + chain for chain in range(CHAINS_PER_WORLD))
        for chain in range(CHAINS_PER_WORLD):
            x = base + 8 + chain
            b = base + 12 + chain
            bridges.append(x)
            edges.append(Edge(x, b, XB_COUNT, "XB"))
            for cue_offset in range(CUES_PER_CHAIN):
                a = base + 2 * chain + cue_offset
                edges.append(Edge(a, x, AX_COUNT, "AX"))
                queries.append(Query(a, targets, chain))
    if len(edges) != 384 or sum(edge.count for edge in edges) != EDGE_OCCURRENCES:
        raise ProbeError("합성 방향쌍 수 위반")
    if len(queries) != 256 or len(bridges) != 128:
        raise ProbeError("합성 질의/중간어 수 위반")
    positions = [sum(query.gold == i for query in queries) for i in range(4)]
    if positions != [64, 64, 64, 64]:
        raise ProbeError("정답위치 균형 위반")
    cue_set = {query.cue for query in queries}
    target_set = {b for query in queries for b in query.candidates}
    direct = sum(
        edge.count for edge in edges
        if edge.source in cue_set and edge.target in target_set
    )
    if direct != 0:
        raise ProbeError("support-0 위반")
    return tuple(edges), tuple(queries), tuple(bridges)


def sattolo(length: int, seed: int) -> Tuple[int, ...]:
    if length < 2:
        raise ProbeError("Sattolo 길이 위반")
    state = int(seed) & UINT64_MASK
    if state == 0:
        state = 0x9E3779B97F4A7C15
    values = list(range(length))
    for i in range(length - 1, 0, -1):
        state = xorshift64(state)
        j = state % i
        values[i], values[j] = values[j], values[i]
    result = tuple(values)
    if sorted(result) != list(range(length)) or any(i == x for i, x in enumerate(result)):
        raise ProbeError("Sattolo 전단사/고정점0 위반")
    return result


@dataclass(frozen=True)
class Codes:
    h: np.ndarray
    p: np.ndarray
    q: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray
    sha256: str


@dataclass(frozen=True)
class OfficialSpecs:
    bucket: Mapping[str, Tuple[ToeplitzSpec, ...]]
    sign: Mapping[str, Tuple[ToeplitzSpec, ...]]
    sha256: str


def build_official_specs() -> OfficialSpecs:
    bucket: Dict[str, Tuple[ToeplitzSpec, ...]] = {}
    sign: Dict[str, Tuple[ToeplitzSpec, ...]] = {}
    digest = hashlib.sha256()
    for role in ("h", "p", "q"):
        bucket[role] = tuple(
            make_spec(
                f"GLIM3_221A|role={role}|lane={lane}|kind=bucket", 128, 9
            )
            for lane in range(K)
        )
        sign[role] = tuple(
            make_spec(
                f"GLIM3_221A|role={role}|lane={lane}|kind=sign", 128, 1
            )
            for lane in range(K)
        )
        for spec in bucket[role] + sign[role]:
            digest.update(spec.diagonal.to_bytes((spec.n + spec.m - 1 + 7) // 8, "little"))
            digest.update(spec.bias.to_bytes((spec.m + 7) // 8, "little"))
    return OfficialSpecs(bucket, sign, digest.hexdigest().upper())


def build_codes(keys: Sequence[int], specs: OfficialSpecs) -> Codes:
    buckets: Dict[str, np.ndarray] = {
        role: np.empty((K, WORD_COUNT), dtype=np.int16) for role in ("h", "p", "q")
    }
    signs: Dict[str, np.ndarray] = {
        role: np.empty((K, WORD_COUNT), dtype=np.int8) for role in ("h", "p", "q")
    }
    for role in ("h", "p", "q"):
        for lane in range(K):
            bucket_spec = specs.bucket[role][lane]
            sign_spec = specs.sign[role][lane]
            for word, key in enumerate(keys):
                buckets[role][lane, word] = bucket_spec.apply(int(key))
                signs[role][lane, word] = 1 if sign_spec.apply(int(key)) == 0 else -1
    blob = b"".join(
        np.ascontiguousarray(array).tobytes(order="C")
        for array in (
            buckets["h"], buckets["p"], buckets["q"],
            signs["h"], signs["p"], signs["q"],
        )
    )
    return Codes(
        buckets["h"], buckets["p"], buckets["q"],
        signs["h"], signs["p"], signs["q"], sha256_bytes(blob)
    )


def array_sha(array: np.ndarray) -> str:
    little = np.ascontiguousarray(array.astype("<i8", copy=False))
    return sha256_bytes(little.tobytes(order="C"))


def train_pair(
    codes: Codes,
    edges: Sequence[Edge],
    bridges: Sequence[int],
    permutation: Sequence[int],
    signed: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Mapping[str, Any]]:
    if signed:
        alpha, beta, gamma = codes.alpha, codes.beta, codes.gamma
    else:
        alpha = beta = gamma = np.ones((K, WORD_COUNT), dtype=np.int8)

    d = np.zeros((K, M, M), dtype=np.int64)
    for edge in edges:
        for lane in range(K):
            row = int(codes.p[lane, edge.source])
            column = int(codes.q[lane, edge.target])
            delta = edge.count * int(beta[lane, edge.source]) * int(gamma[lane, edge.target])
            d[lane, row, column] += np.int64(delta)

    bridge_to_index = {word: index for index, word in enumerate(bridges)}
    h_main = np.zeros((K, M, M), dtype=np.int64)
    h_bridge = np.zeros((K, M, M), dtype=np.int64)
    for edge in edges:
        for lane in range(K):
            out_row = int(codes.h[lane, edge.source])
            main_v = edge.target
            main_packet = (
                int(beta[lane, main_v])
                * d[lane, int(codes.p[lane, main_v]), :]
            )
            h_main[lane, out_row, :] += (
                np.int64(edge.count * int(alpha[lane, edge.source])) * main_packet
            )

            bridge_v = main_v
            if edge.layer == "AX":
                source_index = bridge_to_index[main_v]
                bridge_v = bridges[int(permutation[source_index])]
            bridge_packet = (
                int(beta[lane, bridge_v])
                * d[lane, int(codes.p[lane, bridge_v]), :]
            )
            h_bridge[lane, out_row, :] += (
                np.int64(edge.count * int(alpha[lane, edge.source])) * bridge_packet
            )

    maxima = {
        "D_max_abs": int(np.abs(d).max(initial=0)),
        "H_main_max_abs": int(np.abs(h_main).max(initial=0)),
        "H_bridge_max_abs": int(np.abs(h_bridge).max(initial=0)),
        "D_sha256": array_sha(d),
        "H_main_sha256": array_sha(h_main),
        "H_bridge_sha256": array_sha(h_bridge),
    }
    if maxima["D_max_abs"] > MAX_D_ABS:
        raise ProbeError(f"NOT_TESTED_RANGE D={maxima['D_max_abs']} > {MAX_D_ABS}")
    if max(maxima["H_main_max_abs"], maxima["H_bridge_max_abs"]) > MAX_H_ABS:
        raise ProbeError(
            "NOT_TESTED_RANGE H="
            f"{max(maxima['H_main_max_abs'], maxima['H_bridge_max_abs'])} > {MAX_H_ABS}"
        )
    return d, h_main, h_bridge, maxima


def evaluate(
    hfield: np.ndarray,
    codes: Codes,
    queries: Sequence[Query],
    signed: bool,
) -> Tuple[Mapping[str, Any], np.ndarray]:
    if signed:
        alpha, gamma = codes.alpha, codes.gamma
    else:
        alpha = gamma = np.ones((K, WORD_COUNT), dtype=np.int8)
    scores = np.zeros((len(queries), 4), dtype=np.int64)
    correct = 0
    ties = 0
    for qi, query in enumerate(queries):
        for ci, candidate in enumerate(query.candidates):
            total = 0
            for lane in range(K):
                total += (
                    int(alpha[lane, query.cue])
                    * int(gamma[lane, candidate])
                    * int(
                        hfield[
                            lane,
                            int(codes.h[lane, query.cue]),
                            int(codes.q[lane, candidate]),
                        ]
                    )
                )
            scores[qi, ci] = np.int64(total)
        maximum = int(scores[qi].max())
        winners = np.flatnonzero(scores[qi] == maximum)
        if len(winners) != 1:
            ties += 1
        elif int(winners[0]) == query.gold:
            correct += 1
    score_max_abs = int(np.abs(scores).max(initial=0))
    if score_max_abs > MAX_SCORE_ABS:
        raise ProbeError(
            f"NOT_TESTED_RANGE score={score_max_abs} > {MAX_SCORE_ABS}"
        )
    return {
        "accuracy": correct,
        "ties": ties,
        "score_min": int(scores.min()),
        "score_max": int(scores.max()),
        "score_max_abs": score_max_abs,
        "score_sha256": array_sha(scores),
    }, scores


def seed64(domain: str) -> int:
    return int.from_bytes(hashlib.sha256(domain.encode("utf-8")).digest()[:8], "little")


def permutation_sha(permutation: Sequence[int]) -> str:
    return sha256_bytes(np.asarray(permutation, dtype="<u2").tobytes(order="C"))


def ordered_edges(edges: Sequence[Edge], order: str) -> Tuple[Edge, ...]:
    ax = tuple(edge for edge in edges if edge.layer == "AX")
    xb = tuple(edge for edge in edges if edge.layer == "XB")
    if order == ORDER_XB_THEN_AX:
        return xb + ax
    if order == ORDER_AX_THEN_XB:
        return ax + xb
    raise ProbeError(f"알 수 없는 문서순서={order}")


def edge_stream_sha(edges: Sequence[Edge]) -> str:
    payload = b"".join(
        struct.pack("<HHHB", edge.source, edge.target, edge.count, 0 if edge.layer == "AX" else 1)
        for edge in edges
    )
    return sha256_bytes(payload)


def metrics_from_scores(scores: np.ndarray, queries: Sequence[Query]) -> Mapping[str, Any]:
    if scores.shape != (256, 4) or scores.dtype != np.int64:
        raise ProbeError("점수배열 계약 위반")
    correct = ties = 0
    margins = np.empty(256, dtype=np.int64)
    for index, query in enumerate(queries):
        row = scores[index]
        maximum = int(row.max())
        winners = np.flatnonzero(row == maximum)
        if len(winners) != 1:
            ties += 1
        elif int(winners[0]) == query.gold:
            correct += 1
        wrong = np.delete(row, query.gold)
        margins[index] = np.int64(int(row[query.gold]) - int(wrong.max()))
    maximum_abs = int(np.abs(scores).max(initial=0))
    if maximum_abs > MAX_SCORE_ABS:
        raise ProbeError(f"NOT_TESTED_RANGE score={maximum_abs} > {MAX_SCORE_ABS}")
    return {
        "accuracy": correct,
        "ties": ties,
        "score_min": int(scores.min()),
        "score_max": int(scores.max()),
        "score_max_abs": maximum_abs,
        "score_sha256": array_sha(scores),
        "margin_sum": int(margins.sum(dtype=np.int64)),
        "margin_min": int(margins.min()),
        "margin_max": int(margins.max()),
        "margin_sha256": array_sha(margins),
    }


def direct_scores(d: np.ndarray, codes: Codes, queries: Sequence[Query]) -> np.ndarray:
    scores = np.zeros((256, 4), dtype=np.int64)
    for qi, query in enumerate(queries):
        for ci, candidate in enumerate(query.candidates):
            total = 0
            for lane in range(K):
                total += int(
                    d[lane, int(codes.p[lane, query.cue]), int(codes.q[lane, candidate])]
                )
            scores[qi, ci] = np.int64(total)
    return scores


def bridge_packet_audit(
    d: np.ndarray,
    codes: Codes,
    bridges: Sequence[int],
    permutation: Sequence[int],
) -> Mapping[str, Any]:
    before: List[bytes] = []
    after: List[bytes] = []
    for lane in range(K):
        for index, word in enumerate(bridges):
            original = d[lane, int(codes.p[lane, word]), :]
            moved_word = bridges[int(permutation[index])]
            moved = d[lane, int(codes.p[lane, moved_word]), :]
            before.append(np.ascontiguousarray(original.astype("<i8", copy=False)).tobytes())
            after.append(np.ascontiguousarray(moved.astype("<i8", copy=False)).tobytes())
    before.sort()
    after.sort()
    before_sha = sha256_bytes(b"".join(before))
    after_sha = sha256_bytes(b"".join(after))
    exact = before_sha == after_sha
    if not exact:
        raise ProbeError("BRIDGE packet 다중집합 불일치")
    return {
        "packet_multiset_before_sha256": before_sha,
        "packet_multiset_after_sha256": after_sha,
        "packet_multiset_exact": exact,
        "AX_count_each": AX_COUNT,
        "packet_reads_each_arm": K * 256,
        "frequency_and_operation_count_exact": True,
    }


def row_sattolo_field(
    hfield: np.ndarray, domain_prefix: str = "GLIM3_221A"
) -> Tuple[np.ndarray, Mapping[str, Any]]:
    moved = np.empty_like(hfield)
    shas = []
    for lane in range(K):
        permutation = sattolo(
            M, seed64(f"{domain_prefix}|ROW_SATTOLO|lane={lane}")
        )
        for source in range(M):
            moved[lane, permutation[source], :] = hfield[lane, source, :]
        shas.append(permutation_sha(permutation))
    return moved, {"lane_permutation_sha256": shas, "fixed_points": 0}


def role_indices(role: str) -> Tuple[int, ...]:
    values: List[int] = []
    for world in range(WORLD_COUNT):
        base = 16 * world
        if role == "A":
            values.extend(range(base, base + 8))
        elif role == "X":
            values.extend(range(base + 8, base + 12))
        elif role == "B":
            values.extend(range(base + 12, base + 16))
        else:
            raise ProbeError(f"알 수 없는 역할층={role}")
    return tuple(values)


def bundle_multiset_sha(codes: Codes, indices: Sequence[int]) -> str:
    rows = []
    arrays = (codes.h, codes.p, codes.q, codes.alpha, codes.beta, codes.gamma)
    for word in indices:
        rows.append(b"".join(np.ascontiguousarray(array[:, word]).tobytes() for array in arrays))
    rows.sort()
    return sha256_bytes(b"".join(rows))


def permute_codes(
    codes: Codes, domain_prefix: str = "GLIM3_221A"
) -> Tuple[Codes, Mapping[str, Any]]:
    arrays = [array.copy() for array in (codes.h, codes.p, codes.q, codes.alpha, codes.beta, codes.gamma)]
    before = {}
    after = {}
    permutation_meta = {}
    for role in ("A", "X", "B"):
        indices = role_indices(role)
        before[role] = bundle_multiset_sha(codes, indices)
        permutation = sattolo(
            len(indices), seed64(f"{domain_prefix}|GLIM_CODE_SATTOLO|role={role}")
        )
        for destination_position, destination_word in enumerate(indices):
            source_word = indices[permutation[destination_position]]
            for output, original in zip(arrays, (codes.h, codes.p, codes.q, codes.alpha, codes.beta, codes.gamma)):
                output[:, destination_word] = original[:, source_word]
        permutation_meta[role] = {
            "length": len(indices),
            "sha256": permutation_sha(permutation),
            "fixed_points": 0,
        }
    blob = b"".join(np.ascontiguousarray(array).tobytes(order="C") for array in arrays)
    permuted = Codes(*arrays, sha256_bytes(blob))
    for role in ("A", "X", "B"):
        after[role] = bundle_multiset_sha(permuted, role_indices(role))
        if before[role] != after[role]:
            raise ProbeError("GLIM_CODE 역할층 묶음 다중집합 불일치")
    return permuted, {
        "permutations": permutation_meta,
        "bundle_multiset_before": before,
        "bundle_multiset_after": after,
        "bundle_multiset_exact": True,
    }


def serialize_restore_erase(array: np.ndarray) -> Mapping[str, Any]:
    before_sha = array_sha(array)
    payload = np.ascontiguousarray(array.astype("<i8", copy=False)).tobytes(order="C")
    restored = np.frombuffer(payload, dtype="<i8").copy().reshape(array.shape)
    exact = np.array_equal(array, restored) and array_sha(restored) == before_sha
    nonshared = not np.shares_memory(array, restored)
    array.fill(0)
    restored.fill(0)
    erased = not np.any(array) and not np.any(restored)
    if not (exact and nonshared and erased):
        raise ProbeError("직렬화/복원/지우기 계약 위반")
    return {
        "sha256": before_sha,
        "bytes": len(payload),
        "restore_exact": exact,
        "nonshared": nonshared,
        "erase_exact": erased,
    }


def run_order(
    order: str,
    codes: Codes,
    code_control: Codes,
    edges: Sequence[Edge],
    queries: Sequence[Query],
    bridges: Sequence[int],
    bridge_permutation: Sequence[int],
    words: Sequence[Word],
    guard: ResourceGuard,
    control_domain: str = "GLIM3_221A",
) -> Mapping[str, Any]:
    stream = ordered_edges(edges, order)
    d, h_main, h_bridge, state = train_pair(
        codes, stream, bridges, bridge_permutation, signed=False
    )
    bridge_audit = bridge_packet_audit(
        d, codes, bridges, bridge_permutation
    )
    before_score_sha = {
        "D": array_sha(d), "H_main": array_sha(h_main), "H_bridge": array_sha(h_bridge)
    }
    _, main_scores = evaluate(h_main, codes, queries, signed=False)
    _, bridge_scores = evaluate(h_bridge, codes, queries, signed=False)
    main = metrics_from_scores(main_scores, queries)
    bridge = metrics_from_scores(bridge_scores, queries)
    d_only_scores = direct_scores(d, codes, queries)
    d_only = metrics_from_scores(d_only_scores, queries)
    h_row, row_meta = row_sattolo_field(h_main, control_domain)
    _, row_scores = evaluate(h_row, codes, queries, signed=False)
    row = metrics_from_scores(row_scores, queries)
    zero_scores = np.zeros((256, 4), dtype=np.int64)
    zero = metrics_from_scores(zero_scores, queries)
    oracle_scores = np.zeros((256, 4), dtype=np.int64)
    for index, query in enumerate(queries):
        oracle_scores[index, query.gold] = np.int64(128)
    oracle = metrics_from_scores(oracle_scores, queries)
    after_score_sha = {
        "D": array_sha(d), "H_main": array_sha(h_main), "H_bridge": array_sha(h_bridge)
    }
    if before_score_sha != after_score_sha:
        raise ProbeError("채점 중 D/H 갱신")
    strict_gold = sum(
        int(main_scores[i, query.gold]) > int(bridge_scores[i, query.gold])
        for i, query in enumerate(queries)
    )
    selected_output_unique = 0
    selected_output_exact = 0
    for index, query in enumerate(queries):
        winners = np.flatnonzero(main_scores[index] == main_scores[index].max())
        if len(winners) != 1:
            continue
        selected_output_unique += 1
        selected = words[query.candidates[int(winners[0])]]
        rebuilt = tuple(
            bits_to_frame(tuple((frame >> bit) & 1 for bit in range(GLIM_WIDTH)))
            for frame in selected.frames
        )
        if rebuilt == selected.frames:
            selected_output_exact += 1
    if selected_output_exact != selected_output_unique:
        raise ProbeError("선택 출력 GLIM58 exact 복원 실패")

    # 코드배정 귀속팔은 0부터 별도 학습한다.
    code_d, code_h, code_bridge_unused, code_state = train_pair(
        code_control, stream, bridges, bridge_permutation, signed=False
    )
    _, code_scores = evaluate(code_h, code_control, queries, signed=False)
    code_eval = metrics_from_scores(code_scores, queries)
    main_margins = np.asarray(
        [
            int(main_scores[i, query.gold])
            - max(int(main_scores[i, j]) for j in range(4) if j != query.gold)
            for i, query in enumerate(queries)
        ], dtype=np.int64
    )
    code_margins = np.asarray(
        [
            int(code_scores[i, query.gold])
            - max(int(code_scores[i, j]) for j in range(4) if j != query.gold)
            for i, query in enumerate(queries)
        ], dtype=np.int64
    )
    margin_compare = {
        "main_gt_code": int(np.sum(main_margins > code_margins)),
        "main_lt_code": int(np.sum(main_margins < code_margins)),
        "ties": int(np.sum(main_margins == code_margins)),
        "main_sum": int(main_margins.sum(dtype=np.int64)),
        "code_sum": int(code_margins.sum(dtype=np.int64)),
    }

    branch_pass = (
        main["accuracy"] == 256
        and main["accuracy"] - bridge["accuracy"] >= 128
        and strict_gold >= 240
        and d_only["accuracy"] <= 128
        and row["accuracy"] <= 128
        and zero["accuracy"] <= 128
        and oracle["accuracy"] == 256
        and selected_output_unique == 256
        and selected_output_exact == 256
    )
    serialization = {
        "D": serialize_restore_erase(d),
        "H_main": serialize_restore_erase(h_main),
        "H_bridge": serialize_restore_erase(h_bridge),
        "H_row": serialize_restore_erase(h_row),
        "CODE_D": serialize_restore_erase(code_d),
        "CODE_H": serialize_restore_erase(code_h),
        "CODE_H_bridge_unused": serialize_restore_erase(code_bridge_unused),
    }
    guard.check(f"ORDER_{order}_COMPLETE")
    return {
        "order": order,
        "input_stream_sha256": edge_stream_sha(stream),
        "main": main,
        "matched_bridge": bridge,
        "D_only": d_only,
        "row_sattolo": row,
        "zero": zero,
        "exact_oracle": oracle,
        "main_minus_bridge_accuracy": main["accuracy"] - bridge["accuracy"],
        "main_gold_strict_over_bridge": strict_gold,
        "selected_output_unique": selected_output_unique,
        "selected_output_glim58_exact": selected_output_exact,
        "branch_pass": branch_pass,
        "state": state,
        "bridge_packet_audit": bridge_audit,
        "row_control": row_meta,
        "code_control": {
            "evaluation": code_eval,
            "state": code_state,
            "margin_compare": margin_compare,
        },
        "scoring_state_unchanged": before_score_sha == after_score_sha,
        "serialization": serialization,
    }


def run_path_self_test() -> Mapping[str, Any]:
    """공식씨앗과 입력을 쓰지 않는 같은 자료형·같은 7팔 전구간 자기시험."""

    base = np.arange(WORD_COUNT, dtype=np.int16)
    bucket_arrays = []
    for offset in (17, 31, 47):
        array = np.empty((K, WORD_COUNT), dtype=np.int16)
        for lane in range(K):
            array[lane, :] = (base + np.int16(offset * lane)) % np.int16(M)
        bucket_arrays.append(array)
    signs = [np.ones((K, WORD_COUNT), dtype=np.int8) for _ in range(3)]
    blob = b"".join(
        np.ascontiguousarray(array).tobytes(order="C")
        for array in (*bucket_arrays, *signs)
    )
    codes = Codes(
        bucket_arrays[0], bucket_arrays[1], bucket_arrays[2],
        signs[0], signs[1], signs[2], sha256_bytes(blob)
    )
    code_control, _ = permute_codes(codes, "GLIM3_221A|SELFTEST")
    edges, queries, bridges = build_graph()
    words = tuple(
        Word((1, 1), f"SELFTEST-{index}", (index + 1, index + 2))
        for index in range(WORD_COUNT)
    )
    bridge = sattolo(
        len(bridges), seed64("GLIM3_221A|SELFTEST|BRIDGE_PACKET_SATTOLO")
    )
    guard = ResourceGuard()
    results = {
        order: run_order(
            order, codes, code_control, edges, queries, bridges, bridge,
            words, guard, "GLIM3_221A|SELFTEST"
        )
        for order in ORDER_LABELS
    }
    left = results[ORDER_XB_THEN_AX]
    right = results[ORDER_AX_THEN_XB]
    checks = {
        "orders_pass": all(row["branch_pass"] for row in results.values()),
        "input_streams_different": (
            left["input_stream_sha256"] != right["input_stream_sha256"]
        ),
        "D_equal": left["state"]["D_sha256"] == right["state"]["D_sha256"],
        "H_main_equal": (
            left["state"]["H_main_sha256"] == right["state"]["H_main_sha256"]
        ),
        "H_bridge_equal": (
            left["state"]["H_bridge_sha256"] == right["state"]["H_bridge_sha256"]
        ),
        "main_score_equal": (
            left["main"]["score_sha256"] == right["main"]["score_sha256"]
        ),
        "code_score_equal": (
            left["code_control"]["evaluation"]["score_sha256"]
            == right["code_control"]["evaluation"]["score_sha256"]
        ),
    }
    if not all(checks.values()):
        raise ProbeError(f"NOT_TESTED_SELFTEST 7팔 전구간 실패 {checks}")
    return {
        **checks,
        "main_accuracy": left["main"]["accuracy"],
        "bridge_accuracy": left["matched_bridge"]["accuracy"],
        "D_only_accuracy": left["D_only"]["accuracy"],
        "row_accuracy": left["row_sattolo"]["accuracy"],
        "zero_accuracy": left["zero"]["accuracy"],
        "oracle_accuracy": left["exact_oracle"]["accuracy"],
        "serialization_and_erase": True,
        "domain": "GLIM3_221A|SELFTEST",
    }


def acquire_lock(root: Path) -> Path:
    result = root / RESULT_NAME
    lock = root / LOCK_NAME
    if result.exists() or lock.exists():
        raise ProbeError(
            f"NOT_TESTED_ONE_RUN_LOCK result={result.exists()} lock={lock.exists()}"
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
        descriptor = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise ProbeError("NOT_TESTED_ONE_RUN_LOCK 경쟁") from exc
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return lock


def run_official(root: Path) -> Mapping[str, Any]:
    guard = ResourceGuard()
    # 공식 주소와 점수 전의 복구 가능한 검증.
    require_sha(root / DESIGN_NAME, DESIGN_SHA256, "221 설계")
    require_sha(root / CARD_NAME, CARD_SHA256, "221A 카드")
    require_sha(root / PREFLIGHT_RESULT_NAME, PREFLIGHT_RESULT_SHA256, "221P 결과")
    if (root / RUNNER_NAME).resolve() != Path(__file__).resolve():
        raise ProbeError("NOT_TESTED_INPUT runner 경로 불일치")
    source_sha = sha256_file(root / RUNNER_NAME)
    self_test = run_self_tests()
    guard.check("SELFTEST")

    # 씨앗은 입력과 후보를 읽기 전에 한 번만 생성한다.
    official_specs = build_official_specs()
    guard.check("OFFICIAL_SPECS_BEFORE_INPUT")
    preflight = json.loads((root / PREFLIGHT_RESULT_NAME).read_text(encoding="utf-8"))
    if (
        preflight.get("verdict") != "GLIM3_221P_CAPACITY_GO"
        or preflight.get("selected_for_221A") != "UNSIGNED_TWO_PASS"
    ):
        raise ProbeError("NOT_TESTED_INPUT 221P 승격명찰 불일치")
    codec, codec_meta = load_codec(root, guard)
    words, selection_meta = select_words(codec, guard)
    if selection_meta["selected_word_sha256"] != SELECTED_WORD_SHA256:
        raise ProbeError("NOT_TESTED_INPUT 선택어절 SHA 불일치")
    keys = tuple(word.key128() for word in words)
    edges, queries, bridges = build_graph()
    roundtrip_words = sum(
        bits_to_frame(tuple((frame >> bit) & 1 for bit in range(GLIM_WIDTH))) == frame
        for word in words for frame in word.frames
    )
    if roundtrip_words != 2 * WORD_COUNT:
        raise ProbeError("NOT_TESTED_INPUT GLIM58 왕복 실패")
    guard.check("RECOVERABLE_PREFLIGHT_COMPLETE")

    # 여기부터 공식 주소와 점수를 연다.
    lock = acquire_lock(root)
    order_results: Dict[str, Mapping[str, Any]] = {}
    try:
        guard.check("OFFICIAL_LOCK_ACQUIRED")
        codes = build_codes(keys, official_specs)
        code_control, code_control_meta = permute_codes(codes)
        bridge_permutation = sattolo(
            len(bridges), seed64("GLIM3_221A|BRIDGE_PACKET_SATTOLO")
        )
        bridge_meta = {
            "length": len(bridge_permutation),
            "fixed_points": 0,
            "sha256": permutation_sha(bridge_permutation),
        }
        for order in ORDER_LABELS:
            order_results[order] = run_order(
                order, codes, code_control, edges, queries, bridges,
                bridge_permutation, words, guard
            )

        left = order_results[ORDER_XB_THEN_AX]
        right = order_results[ORDER_AX_THEN_XB]
        cross_order = {
            "input_stream_sha_different": (
                left["input_stream_sha256"] != right["input_stream_sha256"]
            ),
            "D_sha_equal": left["state"]["D_sha256"] == right["state"]["D_sha256"],
            "H_main_sha_equal": (
                left["state"]["H_main_sha256"] == right["state"]["H_main_sha256"]
            ),
            "H_bridge_sha_equal": (
                left["state"]["H_bridge_sha256"] == right["state"]["H_bridge_sha256"]
            ),
            "main_score_sha_equal": (
                left["main"]["score_sha256"] == right["main"]["score_sha256"]
            ),
            "code_score_sha_equal": (
                left["code_control"]["evaluation"]["score_sha256"]
                == right["code_control"]["evaluation"]["score_sha256"]
            ),
        }
        # C층 코드귀속은 A층 generic 판정을 뒤집지 않는다.
        cross_pass = all(
            cross_order[key]
            for key in (
                "input_stream_sha_different",
                "D_sha_equal",
                "H_main_sha_equal",
                "H_bridge_sha_equal",
                "main_score_sha_equal",
            )
        )
        overall_pass = all(result["branch_pass"] for result in order_results.values()) and cross_pass
        verdict = (
            "GLIM3_221A_UNSIGNED_TWO_PASS_PASS"
            if overall_pass
            else "GLIM3_221A_UNSIGNED_TWO_PASS_FAIL"
        )
        code_accuracy_differences = [
            result["main"]["accuracy"]
            - result["code_control"]["evaluation"]["accuracy"]
            for result in order_results.values()
        ]
        if not cross_order["code_score_sha_equal"]:
            structure_verdict = "GLIM_STRUCTURE_NOT_TESTED_ORDER_DEPENDENCE"
        elif all(value == 0 for value in code_accuracy_differences):
            structure_verdict = "GLIM_STRUCTURE_ACCURACY_CONTRIBUTION_0"
        elif all(value > 0 for value in code_accuracy_differences):
            structure_verdict = "GLIM_CODE_ASSIGNMENT_POSITIVE_CANDIDATE"
        elif all(value < 0 for value in code_accuracy_differences):
            structure_verdict = "GLIM_CODE_ASSIGNMENT_NEGATIVE_CANDIDATE"
        else:
            structure_verdict = "GLIM_CODE_ASSIGNMENT_MIXED_CANDIDATE"
        resource = guard.receipt()
        output: Dict[str, Any] = {
            "experiment": EXPERIMENT,
            "verdict": verdict,
            "selected_winner": "UNSIGNED_TWO_PASS" if overall_pass else None,
            "sign_verdict": "SIGN_NECESSITY_NOT_SHOWN",
            "structure_verdict": structure_verdict,
            "integrity": {
                "design_sha256": DESIGN_SHA256,
                "card_sha256": CARD_SHA256,
                "source_sha256": source_sha,
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "preflight_result_sha256": PREFLIGHT_RESULT_SHA256,
                "official_lock": str(lock),
                "one_official_run": True,
            },
            "self_test": self_test,
            "codec": codec_meta,
            "selection": selection_meta,
            "official_specs_sha256": official_specs.sha256,
            "codes_sha256": codes.sha256,
            "code_control_codes_sha256": code_control.sha256,
            "code_control_permutation": code_control_meta,
            "bridge_permutation": bridge_meta,
            "config": {
                "lanes": K,
                "width": M,
                "words": WORD_COUNT,
                "weighted_unique_edges": len(edges),
                "edge_occurrences": sum(edge.count for edge in edges),
                "queries": len(queries),
                "direct_A_to_B": 0,
                "candidate_position_counts": [64, 64, 64, 64],
                "logical_state_bytes_per_arm": 2 * K * M * M * 8,
                "selected_glim_frame_roundtrips": roundtrip_words,
                "posthoc_retunes": 0,
            },
            "orders": order_results,
            "cross_order": cross_order,
            "progress": {
                "before": {"learning": 32, "inference": 47, "output": 30},
                "delta": {"learning": 0, "inference": 0, "output": 0},
                "after": {"learning": 32, "inference": 47, "output": 30},
                "reason": "합성 2홉 기전은 자연 의미 성능판이 아님",
            },
            "resource": resource,
        }
        atomic_write_result(root / RESULT_NAME, output)
        return output
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        if "NOT_TESTED_RESOURCE" in message:
            failure_verdict = "GLIM3_221A_NOT_TESTED_RESOURCE"
        elif "NOT_TESTED_RANGE" in message:
            failure_verdict = "GLIM3_221A_NOT_TESTED_RANGE"
        else:
            failure_verdict = "GLIM3_221A_NOT_TESTED_RUNTIME"
        failure = {
            "experiment": EXPERIMENT,
            "verdict": failure_verdict,
            "error": message,
            "completed_orders": list(order_results),
            "integrity": {
                "design_sha256": DESIGN_SHA256,
                "card_sha256": CARD_SHA256,
                "source_sha256": source_sha,
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "preflight_result_sha256": PREFLIGHT_RESULT_SHA256,
                "official_lock": str(lock),
                "one_official_run": True,
            },
            "resource": guard.snapshot(),
            "progress": {
                "before": {"learning": 32, "inference": 47, "output": 30},
                "delta": {"learning": 0, "inference": 0, "output": 0},
                "after": {"learning": 32, "inference": 47, "output": 30},
            },
        }
        atomic_write_result(root / RESULT_NAME, failure)
        if isinstance(exc, ProbeError):
            raise
        raise ProbeError(message) from exc


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent
    try:
        if args.self_test:
            print(json.dumps(run_self_tests(), ensure_ascii=False, sort_keys=True))
            return 0
        result = run_official(root)
        print(
            json.dumps(
                {
                    "verdict": result["verdict"],
                    "selected_winner": result["selected_winner"],
                    "sign_verdict": result["sign_verdict"],
                    "structure_verdict": result["structure_verdict"],
                    "orders": {
                        order: {
                            "main": row["main"]["accuracy"],
                            "bridge": row["matched_bridge"]["accuracy"],
                            "D_only": row["D_only"]["accuracy"],
                            "row": row["row_sattolo"]["accuracy"],
                            "code": row["code_control"]["evaluation"]["accuracy"],
                            "pass": row["branch_pass"],
                        }
                        for order, row in result["orders"].items()
                    },
                    "cross_order": result["cross_order"],
                    "resource": result["resource"],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 0 if result["verdict"].endswith("_PASS") else 2
    except ProbeError as exc:
        print(str(exc), file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
