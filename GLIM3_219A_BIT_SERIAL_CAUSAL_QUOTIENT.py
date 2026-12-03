#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 219A — 잇셈 이진인과몫기 직접발동 실행기.

이 파일은 단어·형태소·공백 경계를 학습 입력으로 쓰지 않는다. GLIM58 한 글몸을
58개의 ``(구조위치, 0/1)`` 미세기호로 흘리고, 미래분포가 다른 들어오는 전이만
독립 상태로 가른다. 발견 D가 상태를 제안하고, 독립 E가 모형비와 네 대조군을
통과시킨 뒤에만 A의 미본 상태-글몸 읽기와 같은 상태기의 2,560글몸 출력을 연다.

현재 실험카드 SHA가 PLACEHOLDER이므로 공식 실행은 의도적으로 잠겨 있다.
``--self-test``만 입력자료를 건드리지 않고 실행할 수 있다.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import struct
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union


EXPERIMENT = "GLIM3_219A_BIT_SERIAL_CAUSAL_QUOTIENT"
DESIGN_NAME = "GLIM3_219_잇셈_이진인과몫기_완성형설계.md"
DESIGN_SHA256 = "297E17BFB56F7C6F22C6E9EF7954D4E41689A7E8F33AD306BFDFA67F09601C96"
CARD_NAME = "GLIM3_219A_잇셈_이진인과몫기_1퍼센트_직접발동_실험카드.md"
CARD_SHA256 = "19487E63AF6CB21C949E2EAF43CACEFDB7280407BA656F2FCDC8E80DE0CE3F0F"
RUNNER_NAME = "GLIM3_219A_BIT_SERIAL_CAUSAL_QUOTIENT.py"
RESULT_NAME = "GLIM3_219A_BIT_SERIAL_CAUSAL_QUOTIENT_RESULTS.json"
COUNT_RESULT_NAME = "GLIM3_219A_COUNT_ONLY_BASE_RATE_RESULTS.json"
COUNT_RESULT_SHA256 = "885354707983A96E7C08FA2A953335F00E31F38BF61BC339A55B868594DA2AC8"

DB_PATH = Path(r"D:\GLIM_CORPUS_J25\working\lm_records.sqlite3")
DB_SHA256_INHERITED = "5BD48FD281F9B8353C598B500A31A4D778C28E8865A769624D78222FD55C4724"
DB_SIZE_BYTES = 4_262_883_328
CHECKPOINT_PATH = Path("glim3_101_100m_ep1_final.pt")
CHECKPOINT_SHA256 = "E0726C216361AB0C6510F8E4FC34C6CDC3630C4C1399CB024F84085C2CDF3B30"
CHECKPOINT_CODE = "GLIM3_101_ROLE_ASSEMBLY_100M_200M_EP1"
MANIFEST_NAME = "glim3_216d_itsem_inner_manifest.json"
MANIFEST_FILE_SHA256 = "3AAA9E649ECAF1A58D2C842E86257744DF58B8CFAAED3391B5B3828D4AD147BF"
MANIFEST_CONTENT_SHA256 = "CBFB6AC6417B4BE9B12EE230578D4B4E581B4C3E6111E271169B3EC9ACE4A107"
DONOR_BINDING_SHA256 = "26AC758425E35E1E9B6D8B0B332452E0978BDEB5A0A9FE31E26ECD06525D5471"
ENDPOINTS = ("context", "logic", "summary")
SEMANTIC_SAMPLE_DENOMINATOR = 100
SEMANTIC_MAX_PREFIX = 8
DONOR_SEED = 21_501

GLIM_WIDTH = 58
FRAME_MASK = (1 << GLIM_WIDTH) - 1
TOTAL_VOCAB = 2_561
VALID_VOCAB = 2_560
VALID_IDS = tuple(range(1, TOTAL_VOCAB))
INPUTS_PER_STATE = GLIM_WIDTH * 2
ALLOWED_SOURCES = ("newspaper", "online_dialogue", "online_posting")
FORBIDDEN_SOURCES = {
    "context_inference",
    "logic_relation",
    "argumentative_summary",
    "dialogue_summary",
}
SPLIT_RANGES = {
    "D": (0x00, 0x7F),
    "E": (0x80, 0xBF),
    "C": (0xC0, 0xDF),
    "A": (0xE0, 0xEF),
    "B": (0xF0, 0xFF),
}

# 모든 값은 원천 하나당 글몸 수다. 세 원천은 정확히 동수다.
D_TOPOLOGY_FRAMES_PER_SOURCE = 2_048
D_FRAMES_PER_SOURCE = 65_536
E_FRAMES_PER_SOURCE = 32_768
A_FRAMES_PER_SOURCE = 65_536
A_READ_PER_SOURCE = 24
A_OUTPUT_POSITIONS = 96
FUTURE_HORIZON = GLIM_WIDTH
MAX_STATES = 8
MIN_EDGE_FUTURE_SUPPORT = 8
MIN_SPLIT_ARRIVALS_D = 128
MIN_STATE_VISITS_D = 128
MIN_STATE_VISITS_E = 64
MIN_TARGET_SUPPORT = 4
TIME_BUDGET_SECONDS = 600.0
SEED = 219_001
DERANGE_SEED = 219_202
PERMUTATION_SEED = 219_505
QUERY_SALT = "GLIM3_219A|QUERY"
DISTRACTOR_SALT = "GLIM3_219A|DISTRACTOR"
EXPECTED_QUERY_MANIFEST_SHA256 = "47D9060042F54A7F8D1010E81516A6EB36203F375DC8308D915DBBE177776492"


class ProbeError(RuntimeError):
    pass


class Deadline:
    def __init__(self, seconds: float) -> None:
        self.started = time.perf_counter()
        self.seconds = float(seconds)

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def check(self, stage: str) -> None:
        if self.elapsed() > self.seconds:
            raise ProbeError(f"TIME_BUDGET_EXCEEDED stage={stage} elapsed={self.elapsed():.6f}")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_integer(value: int) -> str:
    if value < 0:
        raise ValueError("음수 정수 SHA 미지원")
    width = max(1, (int(value).bit_length() + 7) // 8)
    return sha256_bytes(int(value).to_bytes(width, "big"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def require_file_sha(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise ProbeError(f"{label} 파일 없음: {path}")
    actual = sha256_file(path)
    if actual != expected.upper():
        raise ProbeError(f"{label} SHA 불일치 expected={expected} actual={actual}")


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> str:
    payload = canonical_json_bytes(value) + b"\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)
    return sha256_bytes(payload)


def process_rss_bytes() -> Optional[int]:
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None


def split_for_hash(text_hash: str) -> str:
    if len(text_hash) != 64:
        raise ProbeError("text_hash 길이 불일치")
    first = int(text_hash[:2], 16)
    for name, (low, high) in SPLIT_RANGES.items():
        if low <= first <= high:
            return name
    raise AssertionError("split coverage")


def elias_delta_bits(value: int) -> int:
    if value < 1:
        raise ValueError("Elias-delta는 양의 정수만 받는다")
    n_log = value.bit_length() - 1
    return n_log + 2 * ((n_log + 1).bit_length() - 1) + 1


def gamma_bits(value: int) -> int:
    if value < 1:
        raise ValueError("gamma는 양의 정수만 받는다")
    return 2 * (value.bit_length() - 1) + 1


def ceil_log2_ratio(numerator: int, denominator: int) -> int:
    """양의 ``numerator / denominator >= 1``의 log2 올림을 exact로 센다."""

    if numerator < 1 or denominator < 1:
        raise ValueError("ratio는 양수여야 한다")
    if numerator < denominator:
        raise ValueError("이 함수는 ratio>=1 계약이다")
    if numerator == denominator:
        return 0
    shift = max(0, numerator.bit_length() - denominator.bit_length())
    while (denominator << shift) < numerator:
        shift += 1
    while shift > 0 and (denominator << (shift - 1)) >= numerator:
        shift -= 1
    return shift


def fraction_nll_bits(probability: Fraction) -> int:
    if probability <= 0 or probability > 1:
        raise ValueError("확률 범위 위반")
    return ceil_log2_ratio(probability.denominator, probability.numerator)


@dataclass(frozen=True)
class FrameCodec:
    char_to_id: Mapping[str, int]
    id_to_char: Mapping[int, str]
    id_to_frame: Tuple[int, ...]

    @property
    def valid_frames(self) -> Tuple[int, ...]:
        return tuple(self.id_to_frame[index] for index in VALID_IDS)

    def encode_nonspace(self, text: str) -> Tuple[int, ...]:
        frames: List[int] = []
        for character in text:
            if character.isspace():
                continue
            token = int(self.char_to_id.get(character, 0))
            if token == 0:
                raise ProbeError(f"NO_SCORE OOV U+{ord(character):04X}")
            frames.append(int(self.id_to_frame[token]))
        return tuple(frames)


def load_codec(root: Path) -> Tuple[FrameCodec, Mapping[str, Any]]:
    checkpoint = (root / CHECKPOINT_PATH).resolve()
    require_file_sha(checkpoint, CHECKPOINT_SHA256, "101 checkpoint")
    try:
        import torch
    except ImportError as exc:
        raise ProbeError("PyTorch가 없어 checkpoint codec을 못 읽어") from exc
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ProbeError("checkpoint mapping 아님")
    if payload.get("code_version") != CHECKPOINT_CODE or int(payload.get("data_m", -1)) != 100:
        raise ProbeError("checkpoint 명찰 불일치")
    char_to_id = payload.get("char2idx")
    model_state = payload.get("model_state")
    if not isinstance(char_to_id, Mapping) or not isinstance(model_state, Mapping):
        raise ProbeError("checkpoint codec 필드 누락")
    frame_table = model_state.get("frame_table")
    if frame_table is None:
        raise ProbeError("frame_table 누락")
    rows = frame_table.detach().cpu().tolist()
    if len(char_to_id) != TOTAL_VOCAB or len(rows) != TOTAL_VOCAB:
        raise ProbeError("vocab 행수 불일치")
    if char_to_id.get("<UNK>") != 0:
        raise ProbeError("id0은 <UNK>가 아님")
    if sorted(int(x) for x in char_to_id.values()) != list(range(TOTAL_VOCAB)):
        raise ProbeError("token id 전단사 불일치")
    frames: List[int] = []
    for token_id, row in enumerate(rows):
        if len(row) != GLIM_WIDTH:
            raise ProbeError("GLIM58 폭 불일치")
        frame = 0
        for phase, raw in enumerate(row):
            bit = int(raw)
            if float(bit) != float(raw) or bit not in (0, 1):
                raise ProbeError(f"frame bit 아님 token={token_id} phase={phase}")
            frame |= bit << phase
        frames.append(frame)
    if frames[0] != 0 or 0 in frames[1:] or len(set(frames[1:])) != VALID_VOCAB:
        raise ProbeError("valid GLIM58 전단사 불일치")
    codec = FrameCodec(
        char_to_id=dict(char_to_id),
        id_to_char={int(v): str(k) for k, v in char_to_id.items()},
        id_to_frame=tuple(frames),
    )
    metadata = {
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "vocab_rows": len(frames),
        "vocab_frame_sha256": sha256_bytes(b"".join(struct.pack("<Q", x) for x in frames)),
    }
    del payload, model_state, frame_table, rows
    gc.collect()
    return codec, metadata


@dataclass(frozen=True)
class Document:
    split: str
    source: str
    text_hash: str
    record_id: str
    ordinal: int
    raw_text: str
    frames: Tuple[int, ...]
    middle_of_eojeol: bool = False


def raw_prefix_for_nonspace_count(text: str, count: int) -> str:
    if count < 1:
        return ""
    seen = 0
    end = 0
    for end, character in enumerate(text, start=1):
        if not character.isspace():
            seen += 1
            if seen == count:
                return text[:end]
    if seen != count:
        raise ProbeError(f"비공백 prefix 부족 seen={seen} expected={count}")
    return text[:end]


def prefix_with_nonspace_budget(text: str, budget: int) -> Tuple[str, bool]:
    if budget <= 0:
        return "", False
    seen = 0
    for index, character in enumerate(text):
        if character.isspace():
            continue
        seen += 1
        if seen != budget:
            continue
        end = index + 1
        while end < len(text) and text[end].isspace():
            end += 1
        middle = end < len(text) and not text[end].isspace()
        return text[:end], middle
    return text, False


def collect_balanced_documents(
    codec: FrameCodec,
    split: str,
    frames_per_source: int,
    deadline: Optional[Deadline] = None,
) -> Tuple[Tuple[Document, ...], Mapping[str, Any]]:
    if split not in SPLIT_RANGES:
        raise ProbeError(f"알 수 없는 split {split}")
    if not DB_PATH.is_file():
        raise ProbeError(f"J25 DB 없음: {DB_PATH}")
    if DB_PATH.stat().st_size != DB_SIZE_BYTES:
        raise ProbeError("J25 DB 크기 불일치; 계승 SHA를 재사용할 수 없음")
    uri = f"file:{DB_PATH.as_posix()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    connection.execute("PRAGMA query_only=ON")
    documents: List[Document] = []
    source_meta: Dict[str, Any] = {}
    query = """
        SELECT s.ordinal,s.text_hash,s.source,s.record_id,r.text
        FROM selected AS s JOIN lm_records AS r USING(text_hash)
        WHERE s.source=?
        ORDER BY s.ordinal ASC,s.text_hash ASC
    """
    try:
        for source in ALLOWED_SOURCES:
            used = 0
            raw_documents = 0
            for ordinal, text_hash, actual_source, record_id, text in connection.execute(query, (source,)):
                if deadline is not None and raw_documents % 256 == 0:
                    deadline.check(f"INPUT_{split}_{source}")
                if str(actual_source) in FORBIDDEN_SOURCES or str(actual_source) != source:
                    raise ProbeError(f"금지원천/원천불일치: {actual_source}")
                if split_for_hash(str(text_hash)) != split:
                    continue
                encoded = codec.encode_nonspace(str(text))
                if not encoded:
                    continue
                remaining = int(frames_per_source) - used
                take = min(remaining, len(encoded))
                if take <= 0:
                    break
                piece = tuple(encoded[:take])
                if take == len(encoded):
                    raw_piece = str(text)
                    middle = False
                else:
                    raw_piece, middle = prefix_with_nonspace_budget(str(text), take)
                documents.append(
                    Document(
                        split,
                        source,
                        str(text_hash),
                        str(record_id),
                        int(ordinal),
                        raw_piece,
                        piece,
                        middle,
                    )
                )
                used += len(piece)
                raw_documents += 1
                if used == int(frames_per_source):
                    break
            if used != int(frames_per_source):
                raise ProbeError(
                    f"{split}/{source} 비공백 글몸={used}, expected={frames_per_source}"
                )
            source_meta[source] = {"frames": used, "documents": raw_documents}
    finally:
        connection.close()
    if len({document.text_hash for document in documents}) != len(documents):
        raise ProbeError(f"{split} 문서 SHA 중복")
    frame_bytes = b"".join(
        struct.pack("<Q", frame) for document in documents for frame in document.frames
    )
    metadata = {
        "split": split,
        "frames_per_source": int(frames_per_source),
        "frames_total": sum(len(document.frames) for document in documents),
        "documents": len(documents),
        "sources": source_meta,
        "text_hashes_sha256": sha256_bytes(
            canonical_json_bytes(
                [
                    (
                        d.source,
                        d.text_hash,
                        d.record_id,
                        d.ordinal,
                        sha256_text(d.raw_text),
                        len(d.frames),
                    )
                    for d in documents
                ]
            )
        ),
        "frames_sha256": sha256_bytes(frame_bytes),
        "whitespace_visible_to_model": False,
    }
    return tuple(documents), metadata


def select_topology_documents(
    documents_d: Sequence[Document],
    frames_per_source: int = D_TOPOLOGY_FRAMES_PER_SOURCE,
) -> Tuple[Tuple[Document, ...], Mapping[str, Any]]:
    selected: List[Document] = []
    metadata: Dict[str, Any] = {}
    for source in ALLOWED_SOURCES:
        candidates = sorted(
            (document for document in documents_d if document.source == source),
            key=lambda document: (
                sha256_text(
                    f"219A|D_TOPOLOGY|{source}|{document.text_hash}|{document.record_id}"
                ),
                document.ordinal,
            ),
        )
        used = 0
        source_documents = 0
        for document in candidates:
            remaining = int(frames_per_source) - used
            if remaining <= 0:
                break
            take = min(remaining, len(document.frames))
            if take <= 0:
                continue
            selected.append(
                Document(
                    document.split,
                    document.source,
                    document.text_hash,
                    document.record_id,
                    document.ordinal,
                    raw_prefix_for_nonspace_count(document.raw_text, take),
                    tuple(document.frames[:take]),
                    take < len(document.frames) or document.middle_of_eojeol,
                )
            )
            used += take
            source_documents += 1
        if used != int(frames_per_source):
            raise ProbeError(
                f"D_topology/{source}={used}, expected={frames_per_source}"
            )
        metadata[source] = {"frames": used, "documents": source_documents}
    selected.sort(
        key=lambda document: (
            ALLOWED_SOURCES.index(document.source),
            sha256_text(
                f"219A|D_TOPOLOGY|{document.source}|{document.text_hash}|{document.record_id}"
            ),
        )
    )
    return tuple(selected), {
        "frames_per_source": int(frames_per_source),
        "frames_total": sum(len(document.frames) for document in selected),
        "sources": metadata,
        "selection_sha256": sha256_bytes(
            canonical_json_bytes(
                [
                    (document.source, document.text_hash, document.record_id, len(document.frames))
                    for document in selected
                ]
            )
        ),
    }


def transition_index(state: int, phase: int, bit: int) -> int:
    return (int(state) * GLIM_WIDTH + int(phase)) * 2 + int(bit)


@dataclass(frozen=True)
class Machine:
    delta: Tuple[int, ...]

    @property
    def states(self) -> int:
        if len(self.delta) % INPUTS_PER_STATE:
            raise ProbeError("delta 폭 불일치")
        return len(self.delta) // INPUTS_PER_STATE

    def step(self, state: int, phase: int, bit: int) -> int:
        return int(self.delta[transition_index(state, phase, bit)])


def root_machine() -> Machine:
    return Machine((0,) * INPUTS_PER_STATE)


def validate_machine(machine: Machine) -> None:
    states = machine.states
    if not 1 <= states <= MAX_STATES:
        raise ProbeError(f"state 수 위반 {states}")
    if any(destination < 0 or destination >= states for destination in machine.delta):
        raise ProbeError("delta 목적지 범위 위반")


def reachable_states(machine: Machine) -> Tuple[int, ...]:
    validate_machine(machine)
    seen = {0}
    order: List[int] = []
    queue: deque[int] = deque([0])
    while queue:
        state = queue.popleft()
        order.append(state)
        for phase in range(GLIM_WIDTH):
            for bit in (0, 1):
                destination = machine.step(state, phase, bit)
                if destination not in seen:
                    seen.add(destination)
                    queue.append(destination)
    return tuple(order)


def canonicalize_machine(machine: Machine) -> Machine:
    order = reachable_states(machine)
    mapping = {old: new for new, old in enumerate(order)}
    delta: List[int] = []
    for old in order:
        for phase in range(GLIM_WIDTH):
            for bit in (0, 1):
                delta.append(mapping[machine.step(old, phase, bit)])
    canonical = Machine(tuple(delta))
    validate_machine(canonical)
    if reachable_states(canonical) != tuple(range(canonical.states)):
        raise ProbeError("BFS 정준화 실패")
    return canonical


def machine_sha256(machine: Machine) -> str:
    return sha256_bytes(canonical_json_bytes({"states": machine.states, "delta": machine.delta}))


Counts = Tuple[Tuple[Tuple[int, int], ...], ...]


@dataclass(frozen=True)
class Fit:
    counts: Counts
    visits: Tuple[int, ...]
    arrivals: Tuple[int, ...]
    micro_symbols: int


def freeze_counts(raw: Sequence[Sequence[Sequence[int]]]) -> Counts:
    return tuple(
        tuple((int(pair[0]), int(pair[1])) for pair in state_rows) for state_rows in raw
    )


def empty_counts(states: int) -> List[List[List[int]]]:
    return [[[0, 0] for _ in range(GLIM_WIDTH)] for _ in range(states)]


def fit_machine(
    machine: Machine,
    documents: Sequence[Document],
    *,
    frame_reset: bool = False,
    frame_map: Optional[Mapping[int, int]] = None,
) -> Fit:
    validate_machine(machine)
    counts = empty_counts(machine.states)
    visits = [0] * machine.states
    arrivals = [0] * machine.states
    micro_symbols = 0
    for document in documents:
        state = 0
        for original_frame in document.frames:
            frame = (
                int(frame_map[original_frame])
                if frame_map is not None
                else int(original_frame)
            )
            if frame_reset:
                state = 0
            for phase in range(GLIM_WIDTH):
                bit = (frame >> phase) & 1
                counts[state][phase][bit] += 1
                visits[state] += 1
                state = machine.step(state, phase, bit)
                arrivals[state] += 1
                micro_symbols += 1
    return Fit(freeze_counts(counts), tuple(visits), tuple(arrivals), micro_symbols)


def beta_unit_denominator(counts: Counts) -> int:
    """Beta(1,1) 적분확률의 exact 단위분모를 반환한다."""

    denominator = 1
    for state_rows in counts:
        for zero, one in state_rows:
            total = int(zero) + int(one)
            denominator *= (total + 1) * math.comb(total, int(zero))
    return denominator


def model_bits(machine: Machine) -> int:
    states = machine.states
    destination_width = (states - 1).bit_length()
    return gamma_bits(states) + states * INPUTS_PER_STATE * destination_width


def topology_cost_denominator(machine: Machine, counts: Counts) -> int:
    """카드의 exact ``CostDen_T = 2^Bdelta * Den(D_topology)``."""
    return beta_unit_denominator(counts) << model_bits(machine)


def add_counts(left: Counts, right: Counts) -> Counts:
    if len(left) != len(right):
        raise ProbeError("counts 상태수 불일치")
    return tuple(
        tuple(
            (left_pair[0] + right_pair[0], left_pair[1] + right_pair[1])
            for left_pair, right_pair in zip(left_rows, right_rows)
        )
        for left_rows, right_rows in zip(left, right)
    )


def beta_posterior_score(train: Counts, observed: Counts) -> Fraction:
    """카드 계약 ``Den(D)/Den(D+E)``를 exact로 반환한다."""

    denominator_d = beta_unit_denominator(train)
    denominator_joint = beta_unit_denominator(add_counts(train, observed))
    if denominator_joint < denominator_d:
        raise ProbeError("Beta 사후예측 분모 역전")
    return Fraction(denominator_d, denominator_joint)


def exact_one_percent_better(main_score: Fraction, control_score: Fraction) -> bool:
    if not (0 < main_score <= 1 and 0 < control_score <= 1):
        raise ProbeError("E score 확률범위 위반")
    if main_score <= control_score:
        return False
    return (
        pow(main_score.numerator, 100)
        * pow(control_score.denominator, 99)
        > pow(main_score.denominator, 100)
        * pow(control_score.numerator, 99)
    )


@dataclass(frozen=True)
class FutureProfiles:
    support: Tuple[int, ...]
    arrivals: Tuple[int, ...]
    ones: Tuple[Tuple[int, ...], ...]


def collect_future_profiles(
    machine: Machine,
    documents: Sequence[Document],
    horizon: int,
    deadline: Optional[Deadline] = None,
) -> FutureProfiles:
    keys = machine.states * INPUTS_PER_STATE
    support = [0] * keys
    arrivals = [0] * keys
    ones = [[0] * horizon for _ in range(keys)]
    for document_index, document in enumerate(documents):
        if deadline is not None and document_index % 32 == 0:
            deadline.check("D_FUTURE_PROFILE_INNER")
        symbols: List[Tuple[int, int]] = []
        for frame in document.frames:
            symbols.extend((phase, (frame >> phase) & 1) for phase in range(GLIM_WIDTH))
        state = 0
        transition_keys: List[int] = []
        bits = [bit for _, bit in symbols]
        for phase, bit in symbols:
            key = transition_index(state, phase, bit)
            transition_keys.append(key)
            arrivals[key] += 1
            state = machine.delta[key]
        usable = max(0, len(symbols) - horizon)
        for index in range(usable):
            key = transition_keys[index]
            support[key] += 1
            row = ones[key]
            future_start = index + 1
            for offset in range(horizon):
                row[offset] += bits[future_start + offset]
    return FutureProfiles(
        tuple(support), tuple(arrivals), tuple(tuple(row) for row in ones)
    )


@dataclass(frozen=True)
class SplitProposal:
    state: int
    pivot_zero: int
    pivot_one: int
    pivot_distance_numerator: int
    pivot_distance_denominator: int
    redirected_keys: Tuple[int, ...]
    group_zero_arrivals: int
    group_one_arrivals: int
    candidate: Machine
    candidate_costden_t: int
    candidate_cost_bits: int
    revert_exact: bool


def future_distance(
    left: int,
    right: int,
    profiles: FutureProfiles,
    horizon: int,
) -> Fraction:
    left_support = profiles.support[left]
    right_support = profiles.support[right]
    distance = Fraction(0, 1)
    for offset in range(horizon):
        left_probability = Fraction(
            profiles.ones[left][offset] + 1,
            left_support + 2,
        )
        right_probability = Fraction(
            profiles.ones[right][offset] + 1,
            right_support + 2,
        )
        distance += abs(left_probability - right_probability)
    return distance


def propose_split_for_state(
    machine: Machine,
    documents: Sequence[Document],
    profiles: FutureProfiles,
    destination_state: int,
    horizon: int,
    minimum_edge_support: int,
    minimum_group_arrivals: int,
) -> Optional[SplitProposal]:
    if machine.states >= MAX_STATES:
        return None
    eligible = [
        key
        for key in range(len(machine.delta))
        if machine.delta[key] == destination_state
        and profiles.support[key] >= minimum_edge_support
    ]
    if len(eligible) < 2:
        return None
    best_pair: Optional[Tuple[int, int]] = None
    best_distance = Fraction(-1, 1)
    for left_index, left in enumerate(eligible):
        for right in eligible[left_index + 1 :]:
            distance = future_distance(left, right, profiles, horizon)
            pair = (left, right)
            if distance > best_distance or (
                distance == best_distance and (best_pair is None or pair < best_pair)
            ):
                best_distance = distance
                best_pair = pair
    if best_pair is None or best_distance <= 0:
        return None
    pivot_zero, pivot_one = best_pair
    group_one: List[int] = []
    group_zero: List[int] = []
    for key in eligible:
        distance_zero = future_distance(key, pivot_zero, profiles, horizon)
        distance_one = future_distance(key, pivot_one, profiles, horizon)
        if distance_one < distance_zero:
            group_one.append(key)
        else:
            group_zero.append(key)
    zero_arrivals = sum(profiles.arrivals[key] for key in group_zero)
    one_arrivals = sum(profiles.arrivals[key] for key in group_one)
    if min(zero_arrivals, one_arrivals) < minimum_group_arrivals:
        return None
    new_state = machine.states
    raw_delta = list(machine.delta)
    for phase in range(GLIM_WIDTH):
        for bit in (0, 1):
            raw_delta.append(machine.step(destination_state, phase, bit))
    for key in group_one:
        raw_delta[key] = new_state
    undo = list(raw_delta[: len(machine.delta)])
    for key in group_one:
        undo[key] = destination_state
    undo_machine = Machine(tuple(undo))
    before_fit = fit_machine(machine, documents)
    undo_fit = fit_machine(undo_machine, documents)
    revert_exact = (
        undo_machine.delta == machine.delta
        and undo_fit.counts == before_fit.counts
        and topology_cost_denominator(undo_machine, undo_fit.counts)
        == topology_cost_denominator(machine, before_fit.counts)
    )
    raw_candidate = Machine(tuple(raw_delta))
    candidate = canonicalize_machine(raw_candidate)
    if candidate.states != machine.states + 1:
        return None
    fit = fit_machine(candidate, documents)
    return SplitProposal(
        destination_state,
        pivot_zero,
        pivot_one,
        best_distance.numerator,
        best_distance.denominator,
        tuple(group_one),
        zero_arrivals,
        one_arrivals,
        candidate,
        topology_cost_denominator(candidate, fit.counts),
        fraction_nll_bits(Fraction(1, topology_cost_denominator(candidate, fit.counts))),
        revert_exact,
    )


@dataclass(frozen=True)
class LearnResult:
    machine: Machine
    fit: Fit
    history: Tuple[Mapping[str, Any], ...]
    cap_hit: bool


@dataclass(frozen=True)
class MergeProposal:
    left: int
    right: int
    closure_blocks: Tuple[Tuple[int, ...], ...]
    candidate: Machine
    candidate_costden_t: int
    revert_exact: bool


class DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        root = int(value)
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            parent = self.parent[value]
            self.parent[value] = root
            value = parent
        return root

    def union(self, left: int, right: int) -> bool:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return False
        if left_root > right_root:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        return True


def congruence_merge(machine: Machine, left: int, right: int) -> Tuple[Machine, Tuple[Tuple[int, ...], ...]]:
    if not (0 <= left < right < machine.states):
        raise ValueError("merge pair 범위 위반")
    sets = DisjointSet(machine.states)
    sets.union(left, right)
    changed = True
    while changed:
        changed = False
        groups: Dict[int, List[int]] = defaultdict(list)
        for state in range(machine.states):
            groups[sets.find(state)].append(state)
        for members in groups.values():
            for first_index, first in enumerate(members):
                for second in members[first_index + 1 :]:
                    for phase in range(GLIM_WIDTH):
                        for bit in (0, 1):
                            if sets.union(
                                machine.step(first, phase, bit),
                                machine.step(second, phase, bit),
                            ):
                                changed = True
    blocks_by_root: Dict[int, List[int]] = defaultdict(list)
    for state in range(machine.states):
        blocks_by_root[sets.find(state)].append(state)
    blocks = tuple(
        tuple(sorted(members))
        for _, members in sorted(
            blocks_by_root.items(), key=lambda item: min(item[1])
        )
    )
    block_of = {
        state: block_index
        for block_index, members in enumerate(blocks)
        for state in members
    }
    delta: List[int] = []
    for members in blocks:
        representative = min(members)
        for phase in range(GLIM_WIDTH):
            for bit in (0, 1):
                destinations = {
                    block_of[machine.step(state, phase, bit)] for state in members
                }
                if len(destinations) != 1:
                    raise ProbeError("합동폐쇄 뒤 몫전이 비결정")
                delta.append(next(iter(destinations)))
    quotient = canonicalize_machine(Machine(tuple(delta)))
    return quotient, blocks


def propose_merges(machine: Machine, documents: Sequence[Document]) -> Tuple[MergeProposal, ...]:
    proposals: List[MergeProposal] = []
    if machine.states < 2:
        return tuple()
    before_fit = fit_machine(machine, documents)
    snapshot = canonical_json_bytes(
        {
            "delta": machine.delta,
            "counts": before_fit.counts,
            "objective_sha256": sha256_integer(
                topology_cost_denominator(machine, before_fit.counts)
            ),
        }
    )
    for left in range(machine.states):
        for right in range(left + 1, machine.states):
            candidate, blocks = congruence_merge(machine, left, right)
            if candidate.states >= machine.states:
                continue
            fit = fit_machine(candidate, documents)
            restored = json.loads(snapshot.decode("utf-8"))
            revert_exact = (
                tuple(restored["delta"]) == machine.delta
                and tuple(
                    tuple(tuple(int(x) for x in pair) for pair in rows)
                    for rows in restored["counts"]
                )
                == before_fit.counts
                and str(restored["objective_sha256"])
                == sha256_integer(topology_cost_denominator(machine, before_fit.counts))
            )
            proposals.append(
                MergeProposal(
                    left,
                    right,
                    blocks,
                    candidate,
                    topology_cost_denominator(candidate, fit.counts),
                    revert_exact,
                )
            )
    return tuple(proposals)


def learn_machine(
    documents: Sequence[Document],
    deadline: Deadline,
    *,
    max_states: int = MAX_STATES,
    horizon: int = FUTURE_HORIZON,
    minimum_edge_support: int = MIN_EDGE_FUTURE_SUPPORT,
    minimum_group_arrivals: int = MIN_SPLIT_ARRIVALS_D,
) -> LearnResult:
    if not 2 <= max_states <= MAX_STATES:
        raise ValueError("max_states 범위 위반")
    machine = root_machine()
    current_fit = fit_machine(machine, documents)
    current_objective = topology_cost_denominator(machine, current_fit.counts)
    history: List[Mapping[str, Any]] = []
    split_candidates_examined = 0
    merge_candidates_examined = 0
    while machine.states < max_states:
        deadline.check("D_FUTURE_PROFILE")
        profiles = collect_future_profiles(machine, documents, horizon, deadline)
        split_proposals: List[SplitProposal] = []
        for state in range(machine.states):
            deadline.check("D_SPLIT_PROPOSAL")
            proposal = propose_split_for_state(
                machine,
                documents,
                profiles,
                state,
                horizon,
                minimum_edge_support,
                minimum_group_arrivals,
            )
            if proposal is not None:
                split_proposals.append(proposal)
        merge_proposals = list(propose_merges(machine, documents))
        split_candidates_examined += len(split_proposals)
        merge_candidates_examined += len(merge_proposals)
        candidates: List[Tuple[str, int, Machine, Union[SplitProposal, MergeProposal]]] = []
        for proposal in split_proposals:
            if proposal.revert_exact and proposal.candidate_costden_t < current_objective:
                candidates.append(
                    ("split", proposal.candidate_costden_t, proposal.candidate, proposal)
                )
        for proposal in merge_proposals:
            if proposal.revert_exact and proposal.candidate_costden_t < current_objective:
                candidates.append(
                    ("merge", proposal.candidate_costden_t, proposal.candidate, proposal)
                )
        if not candidates:
            break
        kind, _, winner_machine, winner = min(
            candidates,
            key=lambda item: (
                item[1],
                item[2].states,
                item[2].delta,
            ),
        )
        before = current_objective
        before_journal = canonical_json_bytes(
            {
                "delta": machine.delta,
                "counts": current_fit.counts,
                "objective_sha256": sha256_integer(current_objective),
            }
        )
        before_snapshot = sha256_bytes(before_journal)
        machine = winner_machine
        current_fit = fit_machine(machine, documents)
        current_objective = topology_cost_denominator(machine, current_fit.counts)
        restored = json.loads(before_journal.decode("utf-8"))
        restored_machine = Machine(tuple(int(value) for value in restored["delta"]))
        restored_counts = freeze_counts(restored["counts"])
        journal_revert_exact = (
            sha256_bytes(before_journal) == before_snapshot
            and sha256_integer(
                topology_cost_denominator(restored_machine, restored_counts)
            )
            == str(restored["objective_sha256"])
        )
        record: Dict[str, Any] = {
            "surgery": kind,
            "states": machine.states,
            "objective_before_bits": ceil_log2_ratio(before, 1),
            "objective_after_bits": ceil_log2_ratio(current_objective, 1),
            "strict_improvement": current_objective < before,
            "revert_exact": bool(winner.revert_exact and journal_revert_exact),
            "undo_journal_replay_exact": journal_revert_exact,
            "before_snapshot_sha256": before_snapshot,
            "machine_sha256": machine_sha256(machine),
        }
        if isinstance(winner, SplitProposal):
            record.update(
                {
                    "split_state": winner.state,
                    "pivot_zero": winner.pivot_zero,
                    "pivot_one": winner.pivot_one,
                    "pivot_distance_numerator": winner.pivot_distance_numerator,
                    "pivot_distance_denominator": winner.pivot_distance_denominator,
                    "redirected_keys": len(winner.redirected_keys),
                    "group_zero_arrivals": winner.group_zero_arrivals,
                    "group_one_arrivals": winner.group_one_arrivals,
                }
            )
        else:
            record.update(
                {
                    "merge_left": winner.left,
                    "merge_right": winner.right,
                    "closure_blocks": winner.closure_blocks,
                }
            )
        history.append(record)
    history.append(
        {
            "search_receipt": True,
            "split_candidates_examined": split_candidates_examined,
            "merge_candidates_examined": merge_candidates_examined,
        }
    )
    return LearnResult(
        machine,
        current_fit,
        tuple(history),
        machine.states == max_states,
    )


def state_sequence(
    machine: Machine,
    documents: Sequence[Document],
    *,
    frame_reset: bool = False,
    frame_map: Optional[Mapping[int, int]] = None,
) -> Tuple[int, ...]:
    output: List[int] = []
    for document in documents:
        state = 0
        for original_frame in document.frames:
            frame = (
                int(frame_map[original_frame])
                if frame_map is not None
                else int(original_frame)
            )
            if frame_reset:
                state = 0
            for phase in range(GLIM_WIDTH):
                output.append(state)
                bit = (frame >> phase) & 1
                state = machine.step(state, phase, bit)
    return tuple(output)


def sattolo_permutation(length: int, seed: int) -> Tuple[int, ...]:
    if length < 2:
        return tuple(range(length))
    values = list(range(length))
    rng = random.Random(seed)
    for index in range(length - 1, 0, -1):
        other = rng.randrange(index)
        values[index], values[other] = values[other], values[index]
    if any(index == value for index, value in enumerate(values)):
        raise ProbeError("Sattolo 고정점 발생")
    return tuple(values)


def sha_sattolo_permutation(length: int, salt: str) -> Tuple[int, ...]:
    if length < 2:
        return tuple(range(length))
    values = list(range(length))
    for index in range(length - 1, 0, -1):
        digest = hashlib.sha256(f"{salt}|{index}".encode("utf-8")).digest()
        other = int.from_bytes(digest, "big") % index
        values[index], values[other] = values[other], values[index]
    if any(index == value for index, value in enumerate(values)):
        raise ProbeError("SHA-Sattolo 고정점 발생")
    return tuple(values)


@dataclass(frozen=True)
class DerangedControl:
    machine: Machine
    changed_destinations: int
    seed: int
    destination_multiset_preserved: bool


def build_deranged_control(machine: Machine, seed: int = DERANGE_SEED) -> DerangedControl:
    if machine.states < 2:
        raise ProbeError("NOT_TESTED_CONTROL C2 K=1 목적지뒤섞기 구성불능")
    original = tuple(machine.delta)
    permutation = sattolo_permutation(machine.states, seed)
    values = tuple(permutation[destination] for destination in original)
    candidate = Machine(values)
    validate_machine(candidate)
    changed = sum(a != b for a, b in zip(original, values))
    if changed != len(original):
        raise ProbeError("NOT_TESTED_CONTROL C2 Sattolo 고정점")
    original_multiset = Counter(original)
    changed_multiset = Counter(values)
    multiset_preserved = all(
        changed_multiset[permutation[state]] == original_multiset[state]
        for state in range(machine.states)
    )
    if not multiset_preserved:
        raise ProbeError("NOT_TESTED_CONTROL C2 목적지 다중집합 불일치")
    return DerangedControl(
        candidate,
        changed,
        seed,
        multiset_preserved,
    )


def ppm_storage_bits(order: int) -> int:
    if order < 0:
        raise ValueError("PPM order 음수")
    return gamma_bits(order + 1)


def select_ppm_order(
    topology_documents: Sequence[Document],
) -> Tuple[int, PPMFit, Tuple[Mapping[str, Any], ...]]:
    candidates: List[Tuple[int, int, PPMFit]] = []
    receipt: List[Mapping[str, Any]] = []
    for order in range(4):
        fit = fit_ppm(topology_documents, order)
        objective = beta_unit_denominator(fit.counts) << gamma_bits(order + 1)
        candidates.append((objective, order, fit))
        receipt.append(
            {
                "order": order,
                "states": 1 << order if order else 1,
                "gamma_bits": gamma_bits(order + 1),
                "objective_bit_length": objective.bit_length(),
            }
        )
    _, order, fit = min(candidates, key=lambda item: (item[0], item[1]))
    return order, fit, tuple(receipt)


@dataclass(frozen=True)
class PPMFit:
    order: int
    counts: Counts
    visits: Tuple[int, ...]
    micro_symbols: int


def fit_ppm(documents: Sequence[Document], order: int) -> PPMFit:
    states = 1 << order if order else 1
    mask = states - 1
    counts = empty_counts(states)
    visits = [0] * states
    micro_symbols = 0
    for document in documents:
        context = 0
        for frame in document.frames:
            for phase in range(GLIM_WIDTH):
                bit = (frame >> phase) & 1
                counts[context][phase][bit] += 1
                visits[context] += 1
                if order:
                    context = ((context << 1) | bit) & mask
                micro_symbols += 1
    return PPMFit(order, freeze_counts(counts), tuple(visits), micro_symbols)


@dataclass(frozen=True)
class MachinePredictor:
    label: str
    machine: Machine
    train_counts: Counts
    charged_model_bits: int
    frame_reset: bool = False
    frame_map: Optional[Mapping[int, int]] = None


@dataclass(frozen=True)
class PPMPredictor:
    label: str
    order: int
    train_counts: Counts
    charged_model_bits: int


Predictor = Union[MachinePredictor, PPMPredictor]


def predictor_observed_counts(predictor: Predictor, documents: Sequence[Document]) -> Counts:
    if isinstance(predictor, MachinePredictor):
        return fit_machine(
            predictor.machine,
            documents,
            frame_reset=predictor.frame_reset,
            frame_map=predictor.frame_map,
        ).counts
    return fit_ppm(documents, predictor.order).counts


def predictor_code(
    predictor: Predictor,
    documents: Sequence[Document],
    probability: Optional[Fraction] = None,
) -> Mapping[str, Any]:
    if probability is None:
        observed = predictor_observed_counts(predictor, documents)
        probability = beta_posterior_score(predictor.train_counts, observed)
    nll = fraction_nll_bits(probability)
    return {
        "label": predictor.label,
        "nll_bits": nll,
        "D_model_bits_already_paid": int(predictor.charged_model_bits),
        "structure_recharged_on_E": False,
        "total_bits": nll,
        "probability_sha256": sha256_text(
            f"{probability.numerator}/{probability.denominator}"
        ),
        "score_numerator_bit_length": probability.numerator.bit_length(),
        "score_denominator_bit_length": probability.denominator.bit_length(),
    }


def predictor_score_fraction(
    predictor: Predictor, documents: Sequence[Document]
) -> Fraction:
    return beta_posterior_score(
        predictor.train_counts,
        predictor_observed_counts(predictor, documents),
    )


def remap_documents(
    documents: Sequence[Document], frame_map: Mapping[int, int]
) -> Tuple[Document, ...]:
    return tuple(
        Document(
            document.split,
            document.source,
            document.text_hash,
            document.record_id,
            document.ordinal,
            document.raw_text,
            tuple(int(frame_map[frame]) for frame in document.frames),
            document.middle_of_eojeol,
        )
        for document in documents
    )


def build_c4_frame_map(vocab_frames: Sequence[int]) -> Tuple[Mapping[int, int], Mapping[str, Any]]:
    frames = tuple(int(frame) for frame in vocab_frames)
    if len(frames) != VALID_VOCAB or len(set(frames)) != VALID_VOCAB:
        raise ProbeError("C4 vocab frame 계약 위반")
    permutation = sha_sattolo_permutation(
        len(frames), "GLIM3_219A|C4_FRAME_REASSIGNMENT"
    )
    mapping = {frames[index]: frames[permutation[index]] for index in range(len(frames))}
    fixed_points = sum(mapping[frame] == frame for frame in frames)
    if fixed_points != 0:
        raise ProbeError("C4 글몸재배치 고정점")
    hamming_weight_changed = sum(
        frame.bit_count() != mapping[frame].bit_count() for frame in frames
    )
    if hamming_weight_changed == 0:
        raise ProbeError("C4가 문자재배치가 아니라 좌표 공액일 가능성")
    return mapping, {
        "fixed_points": fixed_points,
        "hamming_weight_changed": hamming_weight_changed,
        "not_coordinate_conjugacy_witness": True,
        "permutation_sha256": sha256_bytes(canonical_json_bytes(permutation)),
        "mapping_sha256": sha256_bytes(
            b"".join(struct.pack("<QQ", frame, mapping[frame]) for frame in sorted(mapping))
        ),
    }


@dataclass(frozen=True)
class PredictorBundle:
    predictors: Mapping[str, Predictor]
    c2: DerangedControl
    c3_order: int
    c3_selection: Tuple[Mapping[str, Any], ...]
    c4_learned: LearnResult
    c4_mapping_meta: Mapping[str, Any]


def build_predictors(
    learned: LearnResult,
    topology_documents: Sequence[Document],
    documents_d: Sequence[Document],
    vocab_frames: Sequence[int],
    deadline: Deadline,
) -> PredictorBundle:
    """각 팔의 δ를 D_topology에서 고르고 전체 D에서 C_D를 따로 센다."""

    main_machine = learned.machine
    main_bits = model_bits(main_machine)
    main_d_fit = fit_machine(main_machine, documents_d)
    root = root_machine()
    root_fit = fit_machine(root, documents_d)
    reset_fit = fit_machine(main_machine, documents_d, frame_reset=True)
    deranged = build_deranged_control(main_machine)
    deranged_fit = fit_machine(deranged.machine, documents_d)

    order, _topology_ppm_fit, ppm_selection = select_ppm_order(topology_documents)
    ppm_fit = fit_ppm(documents_d, order)

    c4_map, c4_meta = build_c4_frame_map(vocab_frames)
    c4_topology = remap_documents(topology_documents, c4_map)
    c4_learned = learn_machine(c4_topology, deadline)
    c4_d_fit = fit_machine(c4_learned.machine, documents_d, frame_map=c4_map)

    predictors: Dict[str, Predictor] = {
        "MAIN": MachinePredictor(
            "MAIN", main_machine, main_d_fit.counts, main_bits, False, None
        ),
        "C0_phase_only": MachinePredictor(
            "C0_phase_only", root, root_fit.counts, model_bits(root), False, None
        ),
        "C1_frame_reset": MachinePredictor(
            "C1_frame_reset", main_machine, reset_fit.counts, main_bits, True, None
        ),
        "C2_destination_sattolo": MachinePredictor(
            "C2_destination_sattolo",
            deranged.machine,
            deranged_fit.counts,
            main_bits,
            False,
            None,
        ),
        "C3_binary_ppm": PPMPredictor(
            "C3_binary_ppm", order, ppm_fit.counts, gamma_bits(order + 1)
        ),
        "C4_frame_reassignment": MachinePredictor(
            "C4_frame_reassignment",
            c4_learned.machine,
            c4_d_fit.counts,
            model_bits(c4_learned.machine),
            False,
            c4_map,
        ),
    }
    return PredictorBundle(
        predictors,
        deranged,
        order,
        ppm_selection,
        c4_learned,
        c4_meta,
    )


def recount_final_predictors(
    predictors_d: Mapping[str, Predictor],
    documents_d: Sequence[Document],
    documents_e: Sequence[Document],
    deadline: Optional[Deadline] = None,
    observed_e_counts: Optional[Mapping[str, Counts]] = None,
) -> Tuple[Mapping[str, Predictor], Mapping[str, Any]]:
    combined = tuple(documents_d) + tuple(documents_e)
    final: Dict[str, Predictor] = {}
    receipt: Dict[str, Any] = {}
    for label, predictor in predictors_d.items():
        counts_e = (
            observed_e_counts[label]
            if observed_e_counts is not None
            else predictor_observed_counts(predictor, documents_e)
        )
        expected_final = add_counts(predictor.train_counts, counts_e)
        if isinstance(predictor, MachinePredictor):
            before_delta = machine_sha256(predictor.machine)
            fit = fit_machine(
                predictor.machine,
                combined,
                frame_reset=predictor.frame_reset,
                frame_map=predictor.frame_map,
            )
            rebuilt: Predictor = MachinePredictor(
                label,
                predictor.machine,
                fit.counts,
                predictor.charged_model_bits,
                predictor.frame_reset,
                predictor.frame_map,
            )
            after_delta = machine_sha256(rebuilt.machine)
            if before_delta != after_delta:
                raise ProbeError("C_final 재계수 중 δ 변경")
            if rebuilt.train_counts != expected_final:
                raise ProbeError(f"{label} C_final != C_D+C_E")
            receipt[label] = {
                "delta_sha256_before": before_delta,
                "delta_sha256_after": after_delta,
                "micro_symbols": fit.micro_symbols,
                "states": predictor.machine.states,
                "C_final_exact_sum": True,
            }
        else:
            fit = fit_ppm(combined, predictor.order)
            rebuilt = PPMPredictor(
                label,
                predictor.order,
                fit.counts,
                predictor.charged_model_bits,
            )
            if rebuilt.train_counts != expected_final:
                raise ProbeError(f"{label} C_final != C_D+C_E")
            receipt[label] = {
                "order_before": predictor.order,
                "order_after": rebuilt.order,
                "micro_symbols": fit.micro_symbols,
                "states": 1 << predictor.order if predictor.order else 1,
                "C_final_exact_sum": True,
            }
        final[label] = rebuilt
        if deadline is not None:
            deadline.check(f"C_FINAL_{label}")
    return final, {
        "arms": receipt,
        "topology_updates": 0,
        "arm_reselection": 0,
        "A_updates": 0,
    }


def predictor_start_states(
    predictor: Predictor,
    documents: Sequence[Document],
    deadline: Optional[Deadline] = None,
) -> Mapping[str, int]:
    output: Dict[str, int] = {}
    if isinstance(predictor, MachinePredictor):
        for document_index, document in enumerate(documents):
            if deadline is not None and document_index % 128 == 0:
                deadline.check(f"START_STATES_{predictor.label}")
            state = 0
            for offset, original_frame in enumerate(document.frames):
                frame = (
                    int(predictor.frame_map[original_frame])
                    if predictor.frame_map is not None
                    else int(original_frame)
                )
                if predictor.frame_reset:
                    state = 0
                key = position_key(document, offset)
                output[key] = state
                for phase in range(GLIM_WIDTH):
                    bit = (frame >> phase) & 1
                    state = predictor.machine.step(state, phase, bit)
    else:
        mask = (1 << predictor.order) - 1 if predictor.order else 0
        for document_index, document in enumerate(documents):
            if deadline is not None and document_index % 128 == 0:
                deadline.check(f"START_STATES_{predictor.label}")
            context = 0
            for offset, frame in enumerate(document.frames):
                output[position_key(document, offset)] = context
                for phase in range(GLIM_WIDTH):
                    bit = (frame >> phase) & 1
                    if predictor.order:
                        context = ((context << 1) | bit) & mask
    return output


def frame_weight(predictor: Predictor, start_state: int, frame: int) -> Tuple[Fraction, int]:
    probability = Fraction(1, 1)
    if isinstance(predictor, MachinePredictor):
        if predictor.frame_map is not None:
            frame = int(predictor.frame_map[int(frame)])
        state = 0 if predictor.frame_reset else int(start_state)
        for phase in range(GLIM_WIDTH):
            bit = (frame >> phase) & 1
            zero, one = predictor.train_counts[state][phase]
            probability *= Fraction((zero, one)[bit] + 1, zero + one + 2)
            state = predictor.machine.step(state, phase, bit)
        return probability, state
    context = int(start_state)
    mask = (1 << predictor.order) - 1 if predictor.order else 0
    for phase in range(GLIM_WIDTH):
        bit = (frame >> phase) & 1
        zero, one = predictor.train_counts[context][phase]
        probability *= Fraction((zero, one)[bit] + 1, zero + one + 2)
        if predictor.order:
            context = ((context << 1) | bit) & mask
    return probability, context


@dataclass(frozen=True)
class Distribution:
    weights: Tuple[Fraction, ...]
    normalizer: Fraction
    argmax: int


class DistributionCache:
    def __init__(self, vocab_frames: Sequence[int]) -> None:
        self.vocab_frames = tuple(int(frame) for frame in vocab_frames)
        self.cache: Dict[Tuple[str, int], Distribution] = {}

    def get(self, predictor: Predictor, start_state: int) -> Distribution:
        key = (predictor.label, int(start_state))
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        weights = tuple(
            frame_weight(predictor, start_state, frame)[0] for frame in self.vocab_frames
        )
        normalizer = sum(weights, Fraction(0, 1))
        if normalizer <= 0:
            raise ProbeError("vocab normalizer 0")
        argmax = max(range(len(weights)), key=lambda index: (weights[index], -index))
        result = Distribution(weights, normalizer, argmax)
        self.cache[key] = result
        return result


def distributions_equal(left: Distribution, right: Distribution) -> bool:
    if len(left.weights) != len(right.weights):
        return False
    return all(
        l_weight * right.normalizer == r_weight * left.normalizer
        for l_weight, r_weight in zip(left.weights, right.weights)
    )


def position_key(document: Document, offset: int) -> str:
    return f"{document.source}|{document.text_hash}|{document.record_id}|{offset}"


@dataclass(frozen=True)
class PositionRow:
    key: str
    source: str
    text_hash: str
    offset: int
    previous_frame: Optional[int]
    target_frame: int
    main_state: int
    item_hash: str


def main_position_rows(machine: Machine, documents: Sequence[Document]) -> Tuple[PositionRow, ...]:
    rows: List[PositionRow] = []
    for document in documents:
        state = 0
        previous: Optional[int] = None
        for offset, frame in enumerate(document.frames):
            key = position_key(document, offset)
            item_hash = sha256_text(
                f"{document.source}|{document.text_hash}|{document.record_id}|{offset}"
            )
            rows.append(
                PositionRow(
                    key,
                    document.source,
                    document.text_hash,
                    offset,
                    previous,
                    frame,
                    state,
                    item_hash,
                )
            )
            for phase in range(GLIM_WIDTH):
                bit = (frame >> phase) & 1
                state = machine.step(state, phase, bit)
            previous = frame
    return tuple(rows)


def pair_and_frame_support(
    machine: Machine,
    documents: Sequence[Document],
) -> Tuple[Counter[Tuple[int, int]], Counter[int]]:
    pair_support: Counter[Tuple[int, int]] = Counter()
    frame_support: Counter[int] = Counter()
    for row in main_position_rows(machine, documents):
        pair_support[(row.main_state, row.target_frame)] += 1
        frame_support[row.target_frame] += 1
    return pair_support, frame_support


def frequency_bucket(value: int) -> int:
    return max(0, int(value).bit_length() - 1)


def recency_bucket(distance: Optional[int]) -> int:
    if distance is None:
        return -1
    return max(0, int(distance).bit_length() - 1)


def hamming_bucket(left: int, right: int) -> int:
    return int((left ^ right).bit_count() // 4)


@dataclass(frozen=True)
class ReadQuery:
    row: PositionRow
    candidates: Tuple[int, ...]
    answer_index: int
    recency_distances: Tuple[Optional[int], ...]
    fifo_recent: Tuple[int, ...]


def build_read_queries(
    machine: Machine,
    documents_a: Sequence[Document],
    pair_support: Mapping[Tuple[int, int], int],
    frame_support: Mapping[int, int],
    per_source: int,
) -> Tuple[Tuple[ReadQuery, ...], Mapping[str, Any]]:
    eligible_frames = tuple(
        sorted(frame for frame, count in frame_support.items() if count >= MIN_TARGET_SUPPORT)
    )
    rows = main_position_rows(machine, documents_a)
    last_seen: Dict[str, Dict[int, int]] = {source: {} for source in ALLOWED_SOURCES}
    fifo: Dict[str, deque[int]] = {source: deque(maxlen=4) for source in ALLOWED_SOURCES}
    source_clock: Counter[str] = Counter()
    possible: Dict[str, List[ReadQuery]] = {source: [] for source in ALLOWED_SOURCES}
    for row in rows:
        source = row.source
        clock = source_clock[source]
        target = row.target_frame
        target_last = last_seen[source].get(target)
        target_distance = None if target_last is None else clock - target_last
        if (
            row.previous_frame is not None
            and frame_support.get(target, 0) >= MIN_TARGET_SUPPORT
            and pair_support.get((row.main_state, target), 0) == 0
        ):
            target_frequency_bucket = frequency_bucket(frame_support[target])
            target_recency_bucket = recency_bucket(target_distance)
            target_hamming_bucket = hamming_bucket(row.previous_frame, target)
            distractors: List[Tuple[str, int, Optional[int]]] = []
            for candidate in eligible_frames:
                if candidate == target or pair_support.get((row.main_state, candidate), 0) != 0:
                    continue
                candidate_last = last_seen[source].get(candidate)
                candidate_distance = None if candidate_last is None else clock - candidate_last
                if frequency_bucket(frame_support[candidate]) != target_frequency_bucket:
                    continue
                if recency_bucket(candidate_distance) != target_recency_bucket:
                    continue
                if hamming_bucket(row.previous_frame, candidate) != target_hamming_bucket:
                    continue
                tie = sha256_text(f"{row.item_hash}|distractor|{candidate}")
                distractors.append((tie, candidate, candidate_distance))
            distractors.sort()
            if len(distractors) >= 3:
                chosen = distractors[:3]
                raw = [(target, target_distance)] + [(item[1], item[2]) for item in chosen]
                rng = random.Random(int(row.item_hash[:16], 16) ^ SEED)
                order = list(range(4))
                rng.shuffle(order)
                candidates = tuple(raw[index][0] for index in order)
                distances = tuple(raw[index][1] for index in order)
                answer = order.index(0)
                possible[source].append(
                    ReadQuery(row, candidates, answer, distances, tuple(reversed(fifo[source])))
                )
        last_seen[source][target] = clock
        fifo[source].append(target)
        source_clock[source] += 1
    selected: List[ReadQuery] = []
    available: Dict[str, int] = {}
    for source in ALLOWED_SOURCES:
        ordered = sorted(possible[source], key=lambda query: query.row.item_hash)
        available[source] = len(ordered)
        if len(ordered) < per_source:
            raise ProbeError(
                f"NOT_TESTED_BASE_RATE read {source}={len(ordered)} expected>={per_source}"
            )
        selected.extend(ordered[:per_source])
    selected.sort(key=lambda query: query.row.item_hash)
    return tuple(selected), {
        "available_by_source": available,
        "selected": len(selected),
        "queries_sha256": sha256_bytes(
            canonical_json_bytes(
                [
                    (query.row.item_hash, query.candidates, query.answer_index)
                    for query in selected
                ]
            )
        ),
    }


def sealed_argmax(
    values: Sequence[Union[int, Fraction]],
    query_hash: str,
    label: str,
    candidates: Sequence[int],
) -> int:
    best_value = max(values)
    tied = [index for index, value in enumerate(values) if value == best_value]
    return min(
        tied,
        key=lambda index: sha256_text(
            f"{query_hash}|{label}|{int(candidates[index])}"
        ),
    )


def one_sided_binomial_pass(wins: int, losses: int) -> Tuple[bool, int, int]:
    trials = int(wins) + int(losses)
    if trials <= 0:
        return False, 1, 1
    numerator = sum(math.comb(trials, count) for count in range(int(wins), trials + 1))
    denominator = 1 << trials
    return 20 * numerator <= denominator, numerator, denominator


def evaluate_read(
    queries: Sequence[ReadQuery],
    predictors: Mapping[str, Predictor],
    documents_a: Sequence[Document],
    frame_support: Mapping[int, int],
) -> Mapping[str, Any]:
    start_states = {
        label: predictor_start_states(predictor, documents_a)
        for label, predictor in predictors.items()
    }
    labels = list(predictors)
    cheap_labels = ["frequency", "recency", "FIFO4", "XNOR"]
    correct: Counter[str] = Counter()
    correct_by_source: Dict[str, Counter[str]] = {
        source: Counter() for source in ALLOWED_SOURCES
    }
    per_query_correct: Dict[str, List[bool]] = {label: [] for label in labels + cheap_labels}
    intervention_different = 0
    intervention_main_better = 0
    for query in queries:
        answer = query.answer_index
        candidate_scores: Dict[str, List[Fraction]] = {}
        for label, predictor in predictors.items():
            state = start_states[label][query.row.key]
            scores = [frame_weight(predictor, state, frame)[0] for frame in query.candidates]
            candidate_scores[label] = scores
            choice = sealed_argmax(scores, query.row.item_hash, label, query.candidates)
            hit = choice == answer
            per_query_correct[label].append(hit)
            if hit:
                correct[label] += 1
                correct_by_source[query.row.source][label] += 1
        frequency_values = [int(frame_support[frame]) for frame in query.candidates]
        recency_values = [
            -10**12 if distance is None else -int(distance)
            for distance in query.recency_distances
        ]
        fifo_values = []
        for frame in query.candidates:
            try:
                fifo_values.append(4 - query.fifo_recent.index(frame))
            except ValueError:
                fifo_values.append(0)
        if query.row.previous_frame is None:
            raise ProbeError("read query previous frame 누락")
        xnor_values = [
            GLIM_WIDTH - (query.row.previous_frame ^ frame).bit_count()
            for frame in query.candidates
        ]
        for label, values in (
            ("frequency", frequency_values),
            ("recency", recency_values),
            ("FIFO4", fifo_values),
            ("XNOR", xnor_values),
        ):
            choice = sealed_argmax(values, query.row.item_hash, label, query.candidates)
            hit = choice == answer
            per_query_correct[label].append(hit)
            if hit:
                correct[label] += 1
                correct_by_source[query.row.source][label] += 1
        main_weights = candidate_scores["MAIN"]
        donor_weights = candidate_scores["C2_destination_sattolo"]
        main_true = main_weights[answer] / sum(main_weights, Fraction(0, 1))
        donor_true = donor_weights[answer] / sum(donor_weights, Fraction(0, 1))
        if main_true != donor_true:
            intervention_different += 1
        if main_true > donor_true:
            intervention_main_better += 1
    controls = [label for label in labels + cheap_labels if label != "MAIN"]
    strongest = max(controls, key=lambda label: (correct[label], label))
    main_flags = per_query_correct["MAIN"]
    control_flags = per_query_correct[strongest]
    wins = sum(main and not control for main, control in zip(main_flags, control_flags))
    losses = sum(control and not main for main, control in zip(main_flags, control_flags))
    paired_pass, p_num, p_den = one_sided_binomial_pass(wins, losses)
    source_strongest = {
        source: max(
            controls,
            key=lambda label: (correct_by_source[source][label], label),
        )
        for source in ALLOWED_SOURCES
    }
    source_differences = {
        source: correct_by_source[source]["MAIN"]
        - correct_by_source[source][source_strongest[source]]
        for source in ALLOWED_SOURCES
    }
    passed = (
        len(queries) == A_READ_PER_SOURCE * len(ALLOWED_SOURCES)
        and correct["MAIN"] >= 24
        and correct["MAIN"] - correct[strongest] >= 4
        and all(value >= 1 for value in source_differences.values())
        and paired_pass
        and intervention_different >= 16
        and intervention_main_better >= 12
    )
    return {
        "queries": len(queries),
        "correct": dict(sorted(correct.items())),
        "accuracy": {
            label: correct[label] / len(queries) for label in sorted(correct)
        },
        "strongest_control": strongest,
        "main_minus_control_correct": correct["MAIN"] - correct[strongest],
        "source_strongest_controls": source_strongest,
        "source_differences": source_differences,
        "paired": {
            "wins": wins,
            "losses": losses,
            "p_numerator": p_num,
            "p_denominator": p_den,
            "one_sided_p_le_005": paired_pass,
        },
        "state_intervention": {
            "different": intervention_different,
            "main_better": intervention_main_better,
        },
        "passed": passed,
    }


@dataclass(frozen=True)
class WordOccurrence:
    word: str
    start: int
    end: int
    document_key: str
    source: str
    text_hash: str
    micro_start: int


def audit_words(document: Document) -> Tuple[WordOccurrence, ...]:
    output: List[WordOccurrence] = []
    document_key = f"{document.source}|{document.text_hash}|{document.record_id}"
    nonspace_prefix = [0] * (len(document.raw_text) + 1)
    for index, character in enumerate(document.raw_text):
        nonspace_prefix[index + 1] = nonspace_prefix[index] + int(not character.isspace())
    matches = list(re.finditer(r"\S+", document.raw_text))
    for match_index, match in enumerate(matches):
        if (
            document.middle_of_eojeol
            and match_index == len(matches) - 1
            and match.end() == len(document.raw_text)
        ):
            continue
        raw = match.group(0)
        left = 0
        right = len(raw)
        while left < right and not raw[left].isalnum():
            left += 1
        while right > left and not raw[right - 1].isalnum():
            right -= 1
        if left >= right:
            continue
        word = raw[left:right]
        output.append(
            WordOccurrence(
                word,
                match.start() + left,
                match.start() + right,
                document_key,
                document.source,
                document.text_hash,
                nonspace_prefix[match.start() + left] * GLIM_WIDTH,
            )
        )
    return tuple(output)


def word_document_statistics(
    documents: Sequence[Document],
) -> Tuple[Counter[str], Counter[Tuple[str, str]], Mapping[str, Tuple[WordOccurrence, ...]]]:
    word_documents: Counter[str] = Counter()
    pair_documents: Counter[Tuple[str, str]] = Counter()
    occurrences: Dict[str, Tuple[WordOccurrence, ...]] = {}
    for document in documents:
        key = f"{document.source}|{document.text_hash}|{document.record_id}"
        words = audit_words(document)
        occurrences[key] = words
        word_documents.update(set(item.word for item in words))
        pair_documents.update(
            set((words[index].word, words[index + 1].word) for index in range(len(words) - 1))
        )
    return word_documents, pair_documents, occurrences


@dataclass(frozen=True)
class WordQuery:
    source: str
    document_key: str
    text_hash: str
    char_offset: int
    query_word: str
    candidates: Tuple[str, ...]
    candidate_documents: Tuple[str, ...]
    answer_index: int
    recency_distances: Tuple[Optional[int], ...]
    fifo_recent: Tuple[str, ...]
    item_hash: str


@dataclass(frozen=True)
class WordOpportunity:
    source: str
    document_key: str
    text_hash: str
    char_offset: int
    query_word: str
    target_word: str
    target_distance: Optional[int]
    distractors: Tuple[Tuple[str, str, Optional[int]], ...]
    fifo_recent: Tuple[str, ...]
    item_hash: str


def build_word_read_queries(
    codec: FrameCodec,
    documents_de: Sequence[Document],
    documents_a: Sequence[Document],
    per_source: int,
) -> Tuple[Tuple[WordQuery, ...], Mapping[str, Any], Counter[str]]:
    word_support, pair_support, _ = word_document_statistics(documents_de)
    a_words = {
        f"{document.source}|{document.text_hash}|{document.record_id}": audit_words(document)
        for document in documents_a
    }
    target_pool: Dict[str, List[WordOccurrence]] = defaultdict(list)
    for words in a_words.values():
        for index in range(len(words) - 1):
            target = words[index + 1]
            if word_support.get(target.word, 0) >= MIN_TARGET_SUPPORT:
                target_pool[target.word].append(target)
    pool_words = tuple(sorted(target_pool))
    opportunities: Dict[str, List[WordOpportunity]] = {
        source: [] for source in ALLOWED_SOURCES
    }
    last_seen: Dict[str, Dict[str, int]] = {source: {} for source in ALLOWED_SOURCES}
    seen_pairs: Dict[str, set[Tuple[str, str]]] = {
        source: set() for source in ALLOWED_SOURCES
    }
    fifo: Dict[str, deque[str]] = {source: deque(maxlen=4) for source in ALLOWED_SOURCES}
    clocks: Counter[str] = Counter()
    ordered_documents = sorted(
        documents_a,
        key=lambda document: (
            ALLOWED_SOURCES.index(document.source),
            document.ordinal,
            document.text_hash,
        ),
    )
    for document in ordered_documents:
        source = document.source
        document_key = f"{source}|{document.text_hash}|{document.record_id}"
        words = a_words[document_key]
        for index, query in enumerate(words):
            clock = clocks[source]
            last_seen[source][query.word] = clock
            fifo[source].append(query.word)
            if index + 1 < len(words):
                target = words[index + 1]
                target_pair = (query.word, target.word)
                target_last = last_seen[source].get(target.word)
                target_distance = None if target_last is None else clock - target_last
                if (
                    word_support.get(query.word, 0) >= MIN_TARGET_SUPPORT
                    and word_support.get(target.word, 0) >= MIN_TARGET_SUPPORT
                    and pair_support.get(target_pair, 0) == 0
                    and target_pair not in seen_pairs[source]
                ):
                    query_frames = codec.encode_nonspace(query.word)
                    target_frames = codec.encode_nonspace(target.word)
                    if query_frames and target_frames:
                        length = len(target.word)
                        freq_bucket = frequency_bucket(word_support[target.word])
                        recent_bucket = recency_bucket(target_distance)
                        xnor_bucket = hamming_bucket(query_frames[-1], target_frames[0])
                        candidates: List[Tuple[str, str, Optional[int], str]] = []
                        for candidate_word in pool_words:
                            if candidate_word in (query.word, target.word):
                                continue
                            if len(candidate_word) != length:
                                continue
                            if frequency_bucket(word_support[candidate_word]) != freq_bucket:
                                continue
                            candidate_last = last_seen[source].get(candidate_word)
                            candidate_distance = (
                                None if candidate_last is None else clock - candidate_last
                            )
                            if recency_bucket(candidate_distance) != recent_bucket:
                                continue
                            if pair_support.get((query.word, candidate_word), 0) != 0:
                                continue
                            if (query.word, candidate_word) in seen_pairs[source]:
                                continue
                            candidate_frames = codec.encode_nonspace(candidate_word)
                            if not candidate_frames:
                                continue
                            if hamming_bucket(query_frames[-1], candidate_frames[0]) != xnor_bucket:
                                continue
                            origins = sorted(
                                (
                                    item
                                    for item in target_pool[candidate_word]
                                    if item.document_key != document_key
                                ),
                                key=lambda item: (
                                    sha256_text(
                                        f"219A|WORD_ORIGIN|{item.document_key}|{item.start}|{candidate_word}"
                                    ),
                                    item.start,
                                ),
                            )
                            if not origins:
                                continue
                            origin = origins[0]
                            rank = sha256_text(
                                f"219A_WORD_DECK|{document.text_hash}|{query.start}|{candidate_word}"
                            )
                            candidates.append(
                                (rank, candidate_word, candidate_distance, origin.document_key)
                            )
                        candidates.sort()
                        chosen: List[Tuple[str, str, Optional[int]]] = []
                        used_origin_docs: set[str] = set()
                        used_candidate_words: set[str] = set()
                        for _, candidate_word, candidate_distance, origin_document in candidates:
                            if (
                                origin_document in used_origin_docs
                                or candidate_word in used_candidate_words
                            ):
                                continue
                            chosen.append(
                                (candidate_word, origin_document, candidate_distance)
                            )
                            used_origin_docs.add(origin_document)
                            used_candidate_words.add(candidate_word)
                            if len(chosen) == 3:
                                break
                        if len(chosen) == 3:
                            item_hash = sha256_text(
                                f"219A_WORD_QUERY|{document.text_hash}|{query.start}"
                            )
                            opportunities[source].append(
                                WordOpportunity(
                                    source,
                                    document_key,
                                    document.text_hash,
                                    query.start,
                                    query.word,
                                    target.word,
                                    target_distance,
                                    tuple(chosen),
                                    tuple(reversed(fifo[source])),
                                    item_hash,
                                )
                            )
                seen_pairs[source].add(target_pair)
            clocks[source] += 1
    selected: List[WordQuery] = []
    used_documents: set[str] = set()
    used_words: set[str] = set()
    available: Dict[str, int] = {}
    answer_positions: Counter[int] = Counter()
    for source in ALLOWED_SOURCES:
        ordered = sorted(opportunities[source], key=lambda item: item.item_hash)
        available[source] = len(ordered)
        source_selected = 0
        for opportunity in ordered:
            candidate_words = [item[0] for item in opportunity.distractors]
            candidate_documents = [item[1] for item in opportunity.distractors]
            all_documents = {opportunity.document_key, *candidate_documents}
            all_words = {opportunity.query_word, opportunity.target_word, *candidate_words}
            if len(all_documents) != 4 or len(all_words) != 5:
                continue
            if all_documents & used_documents or all_words & used_words:
                continue
            answer_index = source_selected % 4
            words = list(candidate_words)
            distances = [item[2] for item in opportunity.distractors]
            documents = list(candidate_documents)
            words.insert(answer_index, opportunity.target_word)
            distances.insert(answer_index, opportunity.target_distance)
            documents.insert(answer_index, opportunity.document_key)
            selected.append(
                WordQuery(
                    source,
                    opportunity.document_key,
                    opportunity.text_hash,
                    opportunity.char_offset,
                    opportunity.query_word,
                    tuple(words),
                    tuple(documents),
                    answer_index,
                    tuple(distances),
                    opportunity.fifo_recent,
                    opportunity.item_hash,
                )
            )
            used_documents.update(all_documents)
            used_words.update(all_words)
            answer_positions[answer_index] += 1
            source_selected += 1
            if source_selected == per_source:
                break
        if source_selected != per_source:
            raise ProbeError(
                f"NOT_TESTED_BASE_RATE word read {source}={source_selected}/{per_source} "
                f"available={available[source]}"
            )
    if answer_positions != Counter({0: 18, 1: 18, 2: 18, 3: 18}):
        raise ProbeError(f"정답위치 균형 실패 {answer_positions}")
    selected.sort(key=lambda query: query.item_hash)
    return tuple(selected), {
        "available_by_source": available,
        "selected": len(selected),
        "answer_positions": dict(sorted(answer_positions.items())),
        "component_documents": len(used_documents),
        "component_words": len(used_words),
        "deck_sha256": sha256_bytes(
            canonical_json_bytes(
                [
                    (
                        query.item_hash,
                        query.query_word,
                        query.candidates,
                        query.answer_index,
                    )
                    for query in selected
                ]
            )
        ),
    }, word_support


@dataclass(frozen=True)
class CountExactQuery:
    query_key: bytes
    source: str
    text_hash: str
    character_offset: int
    cue: str
    gold: str
    distractors: Tuple[str, str, str]
    recency_by_word: Mapping[str, Optional[int]]
    fifo_recent: Tuple[str, ...]

    def evidence_row(self) -> Mapping[str, Any]:
        return {
            "query_key": self.query_key.hex().upper(),
            "source": self.source,
            "text_hash": self.text_hash,
            "character_offset": self.character_offset,
            "cue": self.cue,
            "gold": self.gold,
            "distractors": list(self.distractors),
        }


def build_word_read_queries_count_exact(
    codec: FrameCodec,
    documents_de: Sequence[Document],
    documents_a: Sequence[Document],
    deadline: Optional[Deadline] = None,
) -> Tuple[Tuple[WordQuery, ...], Mapping[str, Any], Counter[str]]:
    """count-only 감사기의 추출·매칭·격리 순서를 byte-exact 재현한다."""

    de_documents = [
        (document, audit_words(document))
        for document in documents_de
        if len(audit_words(document)) >= 2
    ]
    a_documents = [
        (document, audit_words(document))
        for document in documents_a
        if len(audit_words(document)) >= 2
    ]
    if len({document.text_hash for document, _ in de_documents}) != len(de_documents):
        raise ProbeError("D+E 외부감사 문서 SHA 중복")
    if len({document.text_hash for document, _ in a_documents}) != len(a_documents):
        raise ProbeError("A 외부감사 문서 SHA 중복")
    document_frequency: Counter[str] = Counter()
    pair_document_frequency: Counter[Tuple[str, str]] = Counter()
    for document_index, (_, tokens) in enumerate(de_documents):
        if deadline is not None and document_index % 256 == 0:
            deadline.check("WORD_DE_STATISTICS")
        words = [token.word for token in tokens]
        document_frequency.update(set(words))
        pair_document_frequency.update(set(zip(words, words[1:])))

    gold_rows: List[Tuple[Document, Tuple[WordOccurrence, ...], int, str, str, int]] = []
    gold_documents_by_word: Dict[str, set[str]] = defaultdict(set)
    for document_index, (document, tokens) in enumerate(a_documents):
        if deadline is not None and document_index % 256 == 0:
            deadline.check("WORD_A_GOLD_POOL")
        seen_pairs: set[Tuple[str, str]] = set()
        for index in range(len(tokens) - 1):
            cue = tokens[index].word
            gold = tokens[index + 1].word
            pair = (cue, gold)
            valid = (
                cue != gold
                and document_frequency[cue] >= 4
                and document_frequency[gold] >= 4
                and pair_document_frequency[pair] == 0
                and pair not in seen_pairs
            )
            if valid:
                character_offset = tokens[index + 1].start
                gold_rows.append(
                    (document, tokens, index, cue, gold, character_offset)
                )
                gold_documents_by_word[gold].add(document.text_hash)
            seen_pairs.add(pair)

    distractor_pool = sorted(gold_documents_by_word)
    pool_by_static_key: Dict[Tuple[int, int], List[str]] = defaultdict(list)
    for word in distractor_pool:
        pool_by_static_key[
            (len(word), int(math.log2(document_frequency[word])))
        ].append(word)

    queries: List[CountExactQuery] = []
    for row_index, (document, tokens, index, cue, gold, character_offset) in enumerate(gold_rows):
        if deadline is not None and row_index % 256 == 0:
            deadline.check("WORD_MATCHED_DECK")
        last_micro_start: Dict[str, int] = {}
        seen_pairs: set[Tuple[str, str]] = set()
        prefix_words: List[str] = []
        for prefix_index in range(index + 1):
            token = tokens[prefix_index]
            last_micro_start[token.word] = token.micro_start
            prefix_words.append(token.word)
            if prefix_index < index:
                seen_pairs.add(
                    (tokens[prefix_index].word, tokens[prefix_index + 1].word)
                )
        query_micro_start = tokens[index + 1].micro_start

        def recency_distance(word: str) -> Optional[int]:
            if word not in last_micro_start:
                return None
            distance = query_micro_start - last_micro_start[word]
            if distance <= 0:
                raise ProbeError("최근거리 0 이하")
            return distance

        def recency_bin_exact(word: str) -> Optional[int]:
            distance = recency_distance(word)
            return None if distance is None else int(math.log2(distance))

        def xnor_distance_bin(word: str) -> int:
            left = codec.id_to_frame[int(codec.char_to_id[cue[-1]])]
            right = codec.id_to_frame[int(codec.char_to_id[word[0]])]
            return ((left ^ right) & FRAME_MASK).bit_count() // 4

        static_key = (len(gold), int(math.log2(document_frequency[gold])))
        gold_recency = recency_bin_exact(gold)
        gold_xnor = xnor_distance_bin(gold)
        eligible: List[str] = []
        for candidate in pool_by_static_key[static_key]:
            if candidate in (cue, gold):
                continue
            if not (gold_documents_by_word[candidate] - {document.text_hash}):
                continue
            if pair_document_frequency[(cue, candidate)] != 0:
                continue
            if (cue, candidate) in seen_pairs:
                continue
            if recency_bin_exact(candidate) != gold_recency:
                continue
            if xnor_distance_bin(candidate) != gold_xnor:
                continue
            eligible.append(candidate)
        if len(eligible) < 3:
            continue
        eligible.sort(
            key=lambda candidate: hashlib.sha256(
                (
                    DISTRACTOR_SALT
                    + "|"
                    + document.text_hash
                    + "|"
                    + str(character_offset)
                    + "|"
                    + candidate
                ).encode("utf-8")
            ).digest()
        )
        distractors = (str(eligible[0]), str(eligible[1]), str(eligible[2]))
        if len({cue, gold, *distractors}) != 5:
            raise ProbeError("한 문항 안 어절 중복")
        query_key = hashlib.sha256(
            (
                QUERY_SALT
                + "|"
                + document.text_hash
                + "|"
                + str(character_offset)
            ).encode("utf-8")
        ).digest()
        recency = {
            word: recency_distance(word) for word in (gold, *distractors)
        }
        queries.append(
            CountExactQuery(
                query_key,
                document.source,
                document.text_hash,
                character_offset,
                cue,
                gold,
                distractors,
                recency,
                tuple(reversed(prefix_words[-4:])),
            )
        )

    queries.sort(key=lambda query: query.query_key)
    used_documents: set[str] = set()
    used_words: set[str] = set()
    source_counts: Counter[str] = Counter()
    selected: List[CountExactQuery] = []
    for query in queries:
        if source_counts[query.source] >= A_READ_PER_SOURCE:
            continue
        words = {query.cue, query.gold, *query.distractors}
        if query.text_hash in used_documents or words & used_words:
            continue
        selected.append(query)
        source_counts[query.source] += 1
        used_documents.add(query.text_hash)
        used_words.update(words)
        if all(source_counts[source] >= A_READ_PER_SOURCE for source in ALLOWED_SOURCES):
            break
    evidence = [query.evidence_row() for query in selected]
    manifest_sha = sha256_bytes(canonical_json_bytes(evidence))
    if manifest_sha != EXPECTED_QUERY_MANIFEST_SHA256:
        raise ProbeError(
            "NO_SCORE count-only deck SHA 불일치 "
            f"expected={EXPECTED_QUERY_MANIFEST_SHA256} actual={manifest_sha}"
        )
    if len(selected) != 72 or any(
        source_counts[source] != A_READ_PER_SOURCE for source in ALLOWED_SOURCES
    ):
        raise ProbeError(f"NOT_TESTED_BASE_RATE selected={len(selected)} sources={source_counts}")
    output: List[WordQuery] = []
    answer_positions: Counter[int] = Counter()
    for index, query in enumerate(selected):
        answer_index = index % 4
        candidates = list(query.distractors)
        candidates.insert(answer_index, query.gold)
        recencies = [query.recency_by_word[word] for word in candidates]
        output.append(
            WordQuery(
                query.source,
                query.text_hash,
                query.text_hash,
                query.character_offset,
                query.cue,
                tuple(candidates),
                (query.text_hash,) * 4,
                answer_index,
                tuple(recencies),
                query.fifo_recent,
                query.query_key.hex().upper(),
            )
        )
        answer_positions[answer_index] += 1
    if answer_positions != Counter({0: 18, 1: 18, 2: 18, 3: 18}):
        raise ProbeError("정답위치 18×4 실패")
    return tuple(output), {
        "selected": len(output),
        "selected_by_source": dict(sorted(source_counts.items())),
        "answer_positions": dict(sorted(answer_positions.items())),
        "selected_query_manifest_sha256": manifest_sha,
        "count_only_byte_exact": True,
        "potential_gold_occurrences": len(gold_rows),
        "fully_matched_queries_before_component_isolation": len(queries),
    }, document_frequency


def advance_frame(predictor: Predictor, start_state: int, frame: int) -> int:
    if isinstance(predictor, MachinePredictor):
        if predictor.frame_map is not None:
            frame = int(predictor.frame_map[int(frame)])
        state = 0 if predictor.frame_reset else int(start_state)
        for phase in range(GLIM_WIDTH):
            state = predictor.machine.step(state, phase, (frame >> phase) & 1)
        return state
    context = int(start_state)
    mask = (1 << predictor.order) - 1 if predictor.order else 0
    for phase in range(GLIM_WIDTH):
        if predictor.order:
            context = ((context << 1) | ((frame >> phase) & 1)) & mask
    return context


def advance_frames(predictor: Predictor, frames: Sequence[int], start_state: int = 0) -> int:
    state = int(start_state)
    for frame in frames:
        state = advance_frame(predictor, state, int(frame))
    return state


def word_probability(
    predictor: Predictor,
    start_state: int,
    frames: Sequence[int],
    cache: DistributionCache,
    frame_to_index: Mapping[int, int],
) -> Tuple[Fraction, int]:
    probability = Fraction(1, 1)
    state = int(start_state)
    for frame in frames:
        index = frame_to_index[int(frame)]
        distribution = cache.get(predictor, state)
        probability *= distribution.weights[index] / distribution.normalizer
        state = advance_frame(predictor, state, int(frame))
    return probability, state


def sealed_argmax_text(
    values: Sequence[Union[int, Fraction]],
    query_hash: str,
    label: str,
    candidates: Sequence[str],
) -> int:
    best = max(values)
    tied = [index for index, value in enumerate(values) if value == best]
    return min(
        tied,
        key=lambda index: sha256_text(
            f"{query_hash}|{label}|{candidates[index]}"
        ),
    )


def evaluate_word_read(
    codec: FrameCodec,
    queries: Sequence[WordQuery],
    predictors: Mapping[str, Predictor],
    word_support: Mapping[str, int],
    semantic_result: Mapping[str, Any],
    deadline: Optional[Deadline] = None,
) -> Mapping[str, Any]:
    cache = DistributionCache(codec.valid_frames)
    frame_to_index = {frame: index for index, frame in enumerate(codec.valid_frames)}
    model_labels = list(predictors)
    cheap_labels = ["frequency", "recency", "FIFO4", "XNOR"]
    correct: Counter[str] = Counter()
    correct_by_source: Dict[str, Counter[str]] = {
        source: Counter() for source in ALLOWED_SOURCES
    }
    flags: Dict[str, List[bool]] = {
        label: [] for label in model_labels + cheap_labels
    }
    main_states: Dict[str, int] = {}
    main_rows: Dict[str, Tuple[Fraction, ...]] = {}
    query_frames_by_hash: Dict[str, Tuple[int, ...]] = {
        query.item_hash: codec.encode_nonspace(query.query_word) for query in queries
    }
    candidate_frames_by_hash: Dict[str, Tuple[Tuple[int, ...], ...]] = {
        query.item_hash: tuple(
            codec.encode_nonspace(candidate) for candidate in query.candidates
        )
        for query in queries
    }
    # 정답·모형점수를 열기 전에 마지막 글몸 exact 통 안에서 donor를 봉인한다.
    donor_by_hash: Dict[str, WordQuery] = {}
    donor_rows: List[Tuple[str, str]] = []
    donor_groups = 0
    grouped: Dict[int, List[WordQuery]] = defaultdict(list)
    for query_index, query in enumerate(queries):
        if deadline is not None:
            deadline.check(f"WORD_READ_{query_index}")
        grouped[query_frames_by_hash[query.item_hash][-1]].append(query)
    for last_frame, group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda query: query.item_hash)
        if len(ordered) < 2:
            continue
        permutation = sha_sattolo_permutation(
            len(ordered),
            "GLIM3_219A|WORD_DONOR|" + "|".join(query.item_hash for query in ordered),
        )
        donor_groups += 1
        for index, query in enumerate(ordered):
            donor = ordered[permutation[index]]
            donor_by_hash[query.item_hash] = donor
            donor_rows.append((query.item_hash, donor.item_hash))
    donor_binding_sha256 = sha256_bytes(canonical_json_bytes(donor_rows))
    for query_index, query in enumerate(queries):
        if deadline is not None:
            deadline.check(f"WORD_DONOR_{query_index}")
        query_frames = query_frames_by_hash[query.item_hash]
        candidate_frames = candidate_frames_by_hash[query.item_hash]
        model_scores: Dict[str, Tuple[Fraction, ...]] = {}
        for label, predictor in predictors.items():
            state = advance_frames(predictor, query_frames, 0)
            scores = tuple(
                word_probability(
                    predictor,
                    state,
                    frames,
                    cache,
                    frame_to_index,
                )[0]
                for frames in candidate_frames
            )
            model_scores[label] = scores
            choice = sealed_argmax_text(scores, query.item_hash, label, query.candidates)
            hit = choice == query.answer_index
            flags[label].append(hit)
            if hit:
                correct[label] += 1
                correct_by_source[query.source][label] += 1
            if label == "MAIN":
                main_states[query.item_hash] = state
                main_rows[query.item_hash] = scores
        frequency_values = [word_support[word] for word in query.candidates]
        recency_values = [
            -10**15 if distance is None else -int(distance)
            for distance in query.recency_distances
        ]
        fifo_values: List[int] = []
        for word in query.candidates:
            try:
                fifo_values.append(4 - query.fifo_recent.index(word))
            except ValueError:
                fifo_values.append(0)
        query_last = query_frames[-1]
        xnor_values = [
            GLIM_WIDTH - (query_last ^ frames[0]).bit_count()
            for frames in candidate_frames
        ]
        for label, values in (
            ("frequency", frequency_values),
            ("recency", recency_values),
            ("FIFO4", fifo_values),
            ("XNOR", xnor_values),
        ):
            choice = sealed_argmax_text(values, query.item_hash, label, query.candidates)
            hit = choice == query.answer_index
            flags[label].append(hit)
            if hit:
                correct[label] += 1
                correct_by_source[query.source][label] += 1

    intervention_different = 0
    intervention_main_better = 0
    main_predictor = predictors["MAIN"]
    for query_index, query in enumerate(queries):
        if deadline is not None:
            deadline.check(f"WORD_INTERVENTION_{query_index}")
        donor = donor_by_hash.get(query.item_hash)
        if donor is None:
            continue
        donor_state = main_states[donor.item_hash]
        donor_row = tuple(
            word_probability(
                main_predictor,
                donor_state,
                frames,
                cache,
                frame_to_index,
            )[0]
            for frames in candidate_frames_by_hash[query.item_hash]
        )
        original_row = main_rows[query.item_hash]
        if donor_row != original_row:
            intervention_different += 1
        if original_row[query.answer_index] > donor_row[query.answer_index]:
            intervention_main_better += 1

    controls = [label for label in flags if label != "MAIN"]
    strongest = max(controls, key=lambda label: (correct[label], label))
    paired_by_control: Dict[str, Mapping[str, Any]] = {}
    paired_all_pass = True
    for label in controls:
        wins = sum(
            main and not control
            for main, control in zip(flags["MAIN"], flags[label])
        )
        losses = sum(
            control and not main
            for main, control in zip(flags["MAIN"], flags[label])
        )
        paired_pass, p_num, p_den = one_sided_binomial_pass(wins, losses)
        paired_by_control[label] = {
            "wins": wins,
            "losses": losses,
            "p_numerator": p_num,
            "p_denominator": p_den,
            "one_sided_p_le_005": paired_pass,
        }
        paired_all_pass = paired_all_pass and paired_pass
    maximum_p_label = max(
        controls,
        key=lambda label: Fraction(
            int(paired_by_control[label]["p_numerator"]),
            int(paired_by_control[label]["p_denominator"]),
        ),
    )
    source_differences = {
        source: correct_by_source[source]["MAIN"] - correct_by_source[source][strongest]
        for source in ALLOWED_SOURCES
    }
    passed = (
        len(queries) == 72
        and correct["MAIN"] >= 26
        and correct["MAIN"] - correct[strongest] >= 4
        and all(value >= 1 for value in source_differences.values())
        and paired_all_pass
        and intervention_different >= 16
        and intervention_main_better >= 12
        and bool(semantic_result.get("passed"))
    )
    return {
        "queries": len(queries),
        "correct": dict(sorted(correct.items())),
        "accuracy": {
            label: correct[label] / len(queries) for label in sorted(correct)
        },
        "strongest_control": strongest,
        "main_minus_control_correct": correct["MAIN"] - correct[strongest],
        "source_differences": source_differences,
        "paired_by_control": paired_by_control,
        "maximum_p_control": maximum_p_label,
        "maximum_p_le_005": paired_all_pass,
        "state_intervention": {
            "donor_groups": donor_groups,
            "donor_binding_sha256": donor_binding_sha256,
            "sealed_before_scores": True,
            "different": intervention_different,
            "main_better": intervention_main_better,
        },
        "semantic_t_ge_1": semantic_result,
        "distribution_cache_rows": len(cache.cache),
        "passed": passed,
    }


def verify_semantic_manifest(manifest: Mapping[str, Any]) -> None:
    expected = str(manifest.get("content_sha256", "")).upper()
    body = dict(manifest)
    body.pop("content_sha256", None)
    actual = sha256_bytes(canonical_json_bytes(body))
    if expected != actual or actual != MANIFEST_CONTENT_SHA256:
        raise ProbeError(
            f"semantic manifest content SHA 불일치 expected={expected} actual={actual}"
        )
    if manifest.get("score_opened") is not False:
        raise ProbeError("semantic manifest score already opened")


def semantic_projection(manifest: Mapping[str, Any]) -> Tuple[Mapping[str, Any], ...]:
    selected = manifest.get("semantic", {}).get("selected", {})
    donor_by_item: Dict[str, Mapping[str, Any]] = {}
    binding_rows: List[Mapping[str, str]] = []
    for endpoint in ENDPOINTS:
        raw = selected.get(endpoint)
        if not isinstance(raw, list) or len(raw) < 2:
            raise ProbeError(f"semantic {endpoint} rows")
        ordered = sorted(raw, key=lambda row: bytes.fromhex(str(row["item_hash"])))
        permutation = sattolo_permutation(len(ordered), DONOR_SEED)
        for index, row in enumerate(ordered):
            donor = ordered[permutation[index]]
            donor_by_item[str(row["item_hash"])] = donor
            binding_rows.append(
                {
                    "endpoint": endpoint,
                    "item_hash": str(row["item_hash"]),
                    "donor_item_hash": str(donor["item_hash"]),
                }
            )
    binding_sha = sha256_bytes(canonical_json_bytes(binding_rows))
    if binding_sha != DONOR_BINDING_SHA256:
        raise ProbeError(f"semantic donor binding drift {binding_sha}")
    opportunities: List[Mapping[str, Any]] = []
    for endpoint in ENDPOINTS:
        for row in selected[endpoint]:
            item_hash = str(row["item_hash"])
            donor = donor_by_item[item_hash]
            prompt = str(row["prompt"])
            donor_prompt = str(donor["prompt"])
            candidates = row.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise ProbeError("semantic candidates missing")
            for candidate in candidates:
                text = candidate.get("text")
                if not isinstance(text, str) or not text:
                    raise ProbeError("semantic candidate text missing")
                text_sha = sha256_text(text)
                for position in range(min(SEMANTIC_MAX_PREFIX, len(text))):
                    key = sha256_text(
                        "|".join(
                            (
                                "217A",
                                endpoint,
                                str(row["semantic_group_hash"]),
                                item_hash,
                                text_sha,
                                str(position),
                            )
                        )
                    )
                    opportunities.append(
                        {
                            "sample_key": key,
                            "endpoint": endpoint,
                            "prompt": prompt,
                            "donor_prompt": donor_prompt,
                            "candidate_text": text,
                            "t": position,
                        }
                    )
    count = len(opportunities) // SEMANTIC_SAMPLE_DENOMINATOR
    sample = tuple(
        sorted(opportunities, key=lambda row: bytes.fromhex(str(row["sample_key"])))[:count]
    )
    if len(opportunities) != 40_960 or len(sample) != 409:
        raise ProbeError(f"semantic sample drift {len(sample)}/{len(opportunities)}")
    return sample


def state_after_text(machine: Machine, codec: FrameCodec, text: str) -> int:
    state = 0
    for frame in codec.encode_nonspace(text):
        for phase in range(GLIM_WIDTH):
            state = machine.step(state, phase, (frame >> phase) & 1)
    return state


def semantic_direct_audit(
    root: Path,
    machine: Machine,
    codec: FrameCodec,
    deadline: Optional[Deadline] = None,
) -> Mapping[str, Any]:
    manifest_path = root / MANIFEST_NAME
    require_file_sha(manifest_path, MANIFEST_FILE_SHA256, "216D inner manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ProbeError("semantic manifest mapping 아님")
    verify_semantic_manifest(manifest)
    sample = semantic_projection(manifest)
    counts = {
        endpoint: {"sample_t_ge_1": 0, "state_difference": 0}
        for endpoint in ENDPOINTS
    }
    unique_states: set[int] = set()
    for row_index, row in enumerate(sample):
        if deadline is not None and row_index % 32 == 0:
            deadline.check("SEMANTIC_DIRECT_AUDIT")
        position = int(row["t"])
        if position < 1:
            continue
        prefix = str(row["candidate_text"])[:position]
        original = state_after_text(
            machine, codec, str(row["prompt"]) + prefix
        )
        donor = state_after_text(
            machine, codec, str(row["donor_prompt"]) + prefix
        )
        endpoint = str(row["endpoint"])
        counts[endpoint]["sample_t_ge_1"] += 1
        unique_states.add(original)
        unique_states.add(donor)
        if original != donor:
            counts[endpoint]["state_difference"] += 1
    passed = (
        all(counts[endpoint]["state_difference"] > 0 for endpoint in ENDPOINTS)
        and len(unique_states) >= 2
    )
    return {
        "counts": counts,
        "unique_states": len(unique_states),
        "passed": passed,
        "sample_sha256": sha256_bytes(
            canonical_json_bytes([row["sample_key"] for row in sample])
        ),
    }


def select_output_rows(
    rows: Sequence[PositionRow], total: int = A_OUTPUT_POSITIONS
) -> Tuple[PositionRow, ...]:
    ordered = sorted(rows, key=lambda row: row.item_hash)
    if len(ordered) < total:
        raise ProbeError(f"A output 표본 부족 {len(ordered)}/{total}")
    return tuple(ordered[:total])


def probability_product(probabilities: Iterable[Fraction]) -> Fraction:
    output = Fraction(1, 1)
    for probability in probabilities:
        output *= probability
    return output


def evaluate_output(
    rows: Sequence[PositionRow],
    predictors: Mapping[str, Predictor],
    documents_a: Sequence[Document],
    documents_final_training: Sequence[Document],
    vocab_frames: Sequence[int],
    deadline: Optional[Deadline] = None,
) -> Mapping[str, Any]:
    frame_to_index = {int(frame): index for index, frame in enumerate(vocab_frames)}
    if len(frame_to_index) != len(vocab_frames):
        raise ProbeError("vocab frame 전단사 위반")
    start_states = {
        label: predictor_start_states(predictor, documents_a, deadline)
        for label, predictor in predictors.items()
    }
    cache = DistributionCache(vocab_frames)
    active: List[PositionRow] = []
    inactive: List[PositionRow] = []
    inactive_exact = True
    for row_index, row in enumerate(rows):
        if deadline is not None:
            deadline.check(f"OUTPUT_ACTIVITY_{row_index}")
        main_state = start_states["MAIN"][row.key]
        main_distribution = cache.get(predictors["MAIN"], main_state)
        reset_state = start_states["C1_frame_reset"][row.key]
        reset_distribution = cache.get(
            predictors["C1_frame_reset"], reset_state
        )
        if distributions_equal(main_distribution, reset_distribution):
            inactive.append(row)
            inactive_exact = inactive_exact and distributions_equal(
                main_distribution, reset_distribution
            ) and main_distribution.argmax == reset_distribution.argmax
        else:
            active.append(row)
    probabilities_all: Dict[str, List[Fraction]] = {label: [] for label in predictors}
    probabilities_active: Dict[str, List[Fraction]] = {label: [] for label in predictors}
    for row_index, row in enumerate(rows):
        if deadline is not None:
            deadline.check(f"OUTPUT_SCORE_{row_index}")
        target_index = frame_to_index.get(row.target_frame)
        if target_index is None:
            raise ProbeError("A target가 valid vocab에 없음")
        is_active = row in active
        for label, predictor in predictors.items():
            state = start_states[label][row.key]
            distribution = cache.get(predictor, state)
            probability = distribution.weights[target_index] / distribution.normalizer
            probabilities_all[label].append(probability)
            if is_active:
                probabilities_active[label].append(probability)
    products_all = {
        label: probability_product(values) for label, values in probabilities_all.items()
    }
    products_active = {
        label: probability_product(values) for label, values in probabilities_active.items()
    }
    nll_all = {label: fraction_nll_bits(value) for label, value in products_all.items()}
    nll_active = {
        label: fraction_nll_bits(value) for label, value in products_active.items()
    }
    controls = [label for label in predictors if label != "MAIN"]
    strongest = max(controls, key=lambda label: (products_active[label], label))
    saved = nll_active[strongest] - nll_active["MAIN"]
    active_count = len(active)
    active_gain_exact = (
        pow(products_active["MAIN"], 200)
        >= pow(products_active[strongest], 200) * (1 << active_count)
        if active_count
        else False
    )
    global_nonregression = products_all["MAIN"] >= products_all["C0_phase_only"]
    main = predictors["MAIN"]
    c0 = predictors["C0_phase_only"]
    if not isinstance(main, MachinePredictor) or not isinstance(c0, MachinePredictor):
        raise ProbeError("C0 자료형 위반")
    # 삭제 감사에서는 저장된 C0 횟수를 그대로 복사하지 않는다. 같은 D+E를 K=1에
    # 독립 재흘려 얻은 횟수가 C0 final과 exact 같은지를 먼저 확인한다.
    root = root_machine()
    wiped_fit = fit_machine(root, documents_final_training)
    wiped = MachinePredictor(
        "WIPED_TO_C0", root, wiped_fit.counts, model_bits(root)
    )
    wipe_revert_exact = (
        main.machine.states >= 2
        and wiped.machine.delta == c0.machine.delta
        and wiped.train_counts == c0.train_counts
        and distributions_equal(cache.get(wiped, 0), cache.get(c0, 0))
    )
    passed = (
        active_count >= 48
        and global_nonregression
        and active_gain_exact
        and inactive_exact
        and wipe_revert_exact
    )
    return {
        "positions": len(rows),
        "active": active_count,
        "inactive": len(inactive),
        "inactive_C1_exact": inactive_exact,
        "nll_bits_all": nll_all,
        "nll_bits_active": nll_active,
        "strongest_control": strongest,
        "active_saved_bits": saved,
        "active_gain_ge_0005_exact": active_gain_exact,
        "global_C0_nonregression_exact": global_nonregression,
        "wipe_to_C0_exact": wipe_revert_exact,
        "wipe_recount_independent": True,
        "wipe_main_before_sha256": machine_sha256(main.machine),
        "wipe_after_sha256": machine_sha256(wiped.machine),
        "C0_sha256": machine_sha256(c0.machine),
        "active_gain_lower_bound_bits_per_frame": (
            saved / active_count if active_count else None
        ),
        "cache_rows": len(cache.cache),
        "passed": passed,
    }


def permute_frame(frame: int, permutation: Sequence[int]) -> int:
    output = 0
    for old_phase, new_phase in enumerate(permutation):
        output |= ((frame >> old_phase) & 1) << int(new_phase)
    return output


def permute_machine_and_counts(
    machine: Machine,
    counts: Counts,
    permutation: Sequence[int],
) -> Tuple[Machine, Counts]:
    if sorted(int(x) for x in permutation) != list(range(GLIM_WIDTH)):
        raise ProbeError("부호재배치 전단사 위반")
    delta = [0] * len(machine.delta)
    raw_counts = empty_counts(machine.states)
    for state in range(machine.states):
        for old_phase, new_phase in enumerate(permutation):
            for bit in (0, 1):
                delta[transition_index(state, new_phase, bit)] = machine.step(
                    state, old_phase, bit
                )
            raw_counts[state][new_phase][0] = counts[state][old_phase][0]
            raw_counts[state][new_phase][1] = counts[state][old_phase][1]
    return Machine(tuple(delta)), freeze_counts(raw_counts)


def frame_weight_with_phase_order(
    predictor: MachinePredictor,
    start_state: int,
    frame: int,
    phase_order: Sequence[int],
) -> Tuple[Fraction, int]:
    probability = Fraction(1, 1)
    state = int(start_state)
    for phase in phase_order:
        bit = (frame >> phase) & 1
        zero, one = predictor.train_counts[state][phase]
        probability *= Fraction((zero, one)[bit] + 1, zero + one + 2)
        state = predictor.machine.step(state, phase, bit)
    return probability, state


def conjugacy_audit(
    predictor: MachinePredictor,
    vocab_frames: Sequence[int],
) -> Mapping[str, Any]:
    permutation = list(range(GLIM_WIDTH))
    rng = random.Random(PERMUTATION_SEED)
    rng.shuffle(permutation)
    if permutation == list(range(GLIM_WIDTH)):
        raise ProbeError("부호재배치가 항등")
    transformed_machine, transformed_counts = permute_machine_and_counts(
        predictor.machine, predictor.train_counts, permutation
    )
    transformed = MachinePredictor(
        "CONJUGATE", transformed_machine, transformed_counts, predictor.charged_model_bits
    )
    inverse = [0] * GLIM_WIDTH
    for old_phase, new_phase in enumerate(permutation):
        inverse[new_phase] = old_phase
    cases = 0
    for state in range(predictor.machine.states):
        original_weights: List[Fraction] = []
        conjugate_weights: List[Fraction] = []
        for frame in vocab_frames:
            original = frame_weight(predictor, state, frame)
            transformed_frame = permute_frame(frame, permutation)
            if permute_frame(transformed_frame, inverse) != frame:
                raise ProbeError("부호재배치 역복호 불일치")
            conjugate = frame_weight_with_phase_order(
                transformed,
                state,
                transformed_frame,
                tuple(permutation),
            )
            if original != conjugate:
                raise ProbeError("부호재배치 conjugacy 불일치")
            original_weights.append(original[0])
            conjugate_weights.append(conjugate[0])
            cases += 1
        if original_weights != conjugate_weights:
            raise ProbeError("부호재배치 확률행 불일치")
        original_argmax = max(
            range(len(original_weights)), key=lambda index: (original_weights[index], -index)
        )
        conjugate_argmax = max(
            range(len(conjugate_weights)), key=lambda index: (conjugate_weights[index], -index)
        )
        if original_argmax != conjugate_argmax:
            raise ProbeError("부호재배치 순위/출력 불일치")
    return {
        "cases": cases,
        "permutation_sha256": sha256_bytes(canonical_json_bytes(permutation)),
        "bit_exact": True,
        "probability_rank_output_exact": True,
        "inverse_decode_exact": True,
    }


def source_counts(documents: Sequence[Document]) -> Mapping[str, int]:
    return dict(
        sorted(
            Counter(
                document.source for document in documents for _ in document.frames
            ).items()
        )
    )


def validate_data_contract(
    documents_d: Sequence[Document],
    documents_e: Sequence[Document],
    documents_a: Sequence[Document],
) -> Mapping[str, Any]:
    expected = {
        "D": D_FRAMES_PER_SOURCE,
        "E": E_FRAMES_PER_SOURCE,
        "A": A_FRAMES_PER_SOURCE,
    }
    groups = {"D": documents_d, "E": documents_e, "A": documents_a}
    hashes: Dict[str, set[str]] = {}
    for split, documents in groups.items():
        counts = source_counts(documents)
        if counts != {source: expected[split] for source in ALLOWED_SOURCES}:
            raise ProbeError(f"{split} 원천균형 불일치 {counts}")
        hashes[split] = {document.text_hash for document in documents}
        if any(document.split != split for document in documents):
            raise ProbeError(f"{split} 성분명찰 불일치")
    if hashes["D"] & hashes["E"] or hashes["D"] & hashes["A"] or hashes["E"] & hashes["A"]:
        raise ProbeError("D/E/A text_hash 성분 누출")
    total_frames = sum(len(document.frames) for documents in groups.values() for document in documents)
    return {
        "source_balanced": True,
        "component_disjoint": True,
        "total_frames": total_frames,
        "total_micro_symbols": total_frames * GLIM_WIDTH,
        "whitespace_visible_to_model": False,
        "fraction_of_962723852_chars": total_frames / 962_723_852,
    }


def run_official(root: Path) -> Mapping[str, Any]:
    if CARD_SHA256 == "PLACEHOLDER":
        raise ProbeError("공식 실행 잠금: 실험카드 SHA가 PLACEHOLDER")
    deadline = Deadline(TIME_BUDGET_SECONDS)
    require_file_sha(root / DESIGN_NAME, DESIGN_SHA256, "219 설계")
    require_file_sha(root / CARD_NAME, CARD_SHA256, "219A 카드")
    require_file_sha(root / COUNT_RESULT_NAME, COUNT_RESULT_SHA256, "219A 기저율 영수증")
    codec, codec_meta = load_codec(root)
    deadline.check("CODEC")
    documents_d, meta_d = collect_balanced_documents(
        codec, "D", D_FRAMES_PER_SOURCE, deadline
    )
    documents_e, meta_e = collect_balanced_documents(
        codec, "E", E_FRAMES_PER_SOURCE, deadline
    )
    documents_a, meta_a = collect_balanced_documents(
        codec, "A", A_FRAMES_PER_SOURCE, deadline
    )
    contract = validate_data_contract(documents_d, documents_e, documents_a)
    topology_documents, topology_meta = select_topology_documents(documents_d)
    deadline.check("INPUT_CONTRACT")

    learned = learn_machine(topology_documents, deadline)
    bundle = build_predictors(
        learned,
        topology_documents,
        documents_d,
        codec.valid_frames,
        deadline,
    )
    if learned.cap_hit or bundle.c4_learned.cap_hit:
        raise ProbeError(
            "NOT_TESTED_CAP "
            f"main_K={learned.machine.states} C4_K={bundle.c4_learned.machine.states}"
        )
    predictors = bundle.predictors
    e_scores: Dict[str, Mapping[str, Any]] = {}
    e_score_fractions: Dict[str, Fraction] = {}
    e_observed_counts: Dict[str, Counts] = {}
    for label, predictor in predictors.items():
        observed = predictor_observed_counts(predictor, documents_e)
        e_observed_counts[label] = observed
        score = beta_posterior_score(predictor.train_counts, observed)
        e_score_fractions[label] = score
        e_scores[label] = predictor_code(predictor, documents_e, score)
        deadline.check(f"E_ARM_{label}")
    control_labels = [label for label in predictors if label != "MAIN"]
    e_one_percent = {
        label: exact_one_percent_better(
            e_score_fractions["MAIN"], e_score_fractions[label]
        )
        for label in control_labels
    }
    strongest_e = max(
        control_labels,
        key=lambda label: (e_score_fractions[label], label),
    )
    main_sequence = state_sequence(learned.machine, documents_e)
    reset_sequence = state_sequence(learned.machine, documents_e, frame_reset=True)
    state_differences = sum(a != b for a, b in zip(main_sequence, reset_sequence))
    d_fit_full = fit_machine(learned.machine, documents_d)
    e_fit = fit_machine(learned.machine, documents_e)
    surgery_rows = [row for row in learned.history if row.get("surgery")]
    learning_pass = (
        2 <= learned.machine.states <= 7
        and not learned.cap_hit
        and not bundle.c4_learned.cap_hit
        and min(learned.fit.arrivals) >= MIN_STATE_VISITS_D
        and min(d_fit_full.arrivals) >= MIN_STATE_VISITS_E
        and min(e_fit.arrivals) >= MIN_STATE_VISITS_E
        and all(e_one_percent.values())
        and state_differences * 10 >= len(main_sequence)
        and len(set(main_sequence)) >= 2
        and bool(surgery_rows)
        and all(bool(item["revert_exact"]) for item in surgery_rows)
    )
    learning = {
        "states": learned.machine.states,
        "cap_hit": learned.cap_hit,
        "history": learned.history,
        "D_topology_arrivals": learned.fit.arrivals,
        "D_full_arrivals": d_fit_full.arrivals,
        "E_arrivals": e_fit.arrivals,
        "scores_E": e_scores,
        "one_percent_exact_by_control": e_one_percent,
        "strongest_control": strongest_e,
        "state_vs_frame_reset_differences": state_differences,
        "state_positions": len(main_sequence),
        "C3_order": bundle.c3_order,
        "C3_topology_selection": bundle.c3_selection,
        "C2": {
            "seed": bundle.c2.seed,
            "changed_destinations": bundle.c2.changed_destinations,
        },
        "C4": {
            "states": bundle.c4_learned.machine.states,
            "cap_hit": bundle.c4_learned.cap_hit,
            "history": bundle.c4_learned.history,
            "mapping": bundle.c4_mapping_meta,
        },
        "E_structure_recharge": 0,
        "passed": learning_pass,
    }
    read_result: Mapping[str, Any] = {"status": "NOT_TESTED"}
    output_result: Mapping[str, Any] = {"status": "NOT_TESTED"}
    conjugacy_result: Mapping[str, Any] = {"status": "NOT_TESTED"}
    verdict = "GLIM3_219A_BIT_SERIAL_CAUSAL_QUOTIENT_FAIL"
    final_recount: Mapping[str, Any] = {"status": "NOT_TESTED"}
    if learning_pass:
        predictors_final, final_recount = recount_final_predictors(
            predictors,
            documents_d,
            documents_e,
            deadline,
            e_observed_counts,
        )
        queries, query_meta, word_support = build_word_read_queries_count_exact(
            codec,
            tuple(documents_d) + tuple(documents_e),
            documents_a,
            deadline,
        )
        deadline.check("DECK_SEALED")
        semantic_result = semantic_direct_audit(root, learned.machine, codec, deadline)
        deadline.check("SEMANTIC_COMPLETE")
        read_payload = dict(
            evaluate_word_read(
                codec,
                queries,
                predictors_final,
                word_support,
                semantic_result,
                deadline,
            )
        )
        deadline.check("READ_COMPLETE")
        read_payload["deck"] = query_meta
        read_payload["A_parameter_updates"] = 0
        read_result = read_payload
        if bool(read_result["passed"]):
            a_rows = main_position_rows(learned.machine, documents_a)
            output_rows = select_output_rows(a_rows, A_OUTPUT_POSITIONS)
            output_result = evaluate_output(
                output_rows,
                predictors_final,
                documents_a,
                tuple(documents_d) + tuple(documents_e),
                codec.valid_frames,
                deadline,
            )
            deadline.check("OUTPUT_COMPLETE")
            conjugacy_result = conjugacy_audit(
                predictors_final["MAIN"], codec.valid_frames  # type: ignore[arg-type]
            )
            if bool(output_result["passed"]) and bool(conjugacy_result["bit_exact"]):
                verdict = "GLIM3_219A_BIT_SERIAL_CAUSAL_QUOTIENT_PASS"
    result: Dict[str, Any] = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "config": {
            "D_frames_per_source": D_FRAMES_PER_SOURCE,
            "D_topology_frames_per_source": D_TOPOLOGY_FRAMES_PER_SOURCE,
            "E_frames_per_source": E_FRAMES_PER_SOURCE,
            "A_frames_per_source": A_FRAMES_PER_SOURCE,
            "future_horizon": FUTURE_HORIZON,
            "max_states": MAX_STATES,
            "time_budget_seconds": TIME_BUDGET_SECONDS,
        },
        "integrity": {
            "design_sha256": DESIGN_SHA256,
            "card_sha256": CARD_SHA256,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "db_sha256_inherited": DB_SHA256_INHERITED,
            "count_only_result_sha256": COUNT_RESULT_SHA256,
        },
        "codec": codec_meta,
        "data": {
            "D": meta_d,
            "D_topology": topology_meta,
            "E": meta_e,
            "A": meta_a,
            "contract": contract,
        },
        "learning": learning,
        "C_final": final_recount,
        "read": read_result,
        "output": output_result,
        "conjugacy": conjugacy_result,
        "progress": (
            {"learning": 40, "inference": 52, "output": 33}
            if verdict.endswith("_PASS")
            else {"learning": 32, "inference": 47, "output": 30}
        ),
        "cost_ledger": {
            "required_search": "D_topology split/merge + C0..C4 + 3 serial gates",
            "valid_negative_result": verdict.endswith("_FAIL"),
            "reusable_asset": "count-only deck receipt and exact Beta scorer",
            "preventable_error": {
                "count_only_initial_salt_mismatch_seconds": 7.9,
                "current_run": 0,
            },
            "goal_drift": 0,
        },
        "elapsed_seconds": deadline.elapsed(),
        "rss_bytes": process_rss_bytes(),
    }
    if deadline.elapsed() > TIME_BUDGET_SECONDS:
        raise ProbeError("TIME_BUDGET_EXCEEDED before result write")
    atomic_write_json(root / RESULT_NAME, result)
    return result


def synthetic_document(frames: Sequence[int], name: str = "synthetic") -> Document:
    raw_text = "가" * len(frames)
    return Document(
        "D",
        "newspaper",
        sha256_text(name),
        name,
        0,
        raw_text,
        tuple(frames),
        False,
    )


def run_self_tests() -> Mapping[str, Any]:
    cases = 0

    # 1) 카드의 gamma와 exact 정수/유리수 산술을 작은 전 범위에서 직접 대조한다.
    if tuple(gamma_bits(value) for value in (1, 2, 3, 4, 8)) != (1, 3, 3, 5, 7):
        raise ProbeError("gamma 자기시험 실패")
    cases += 5
    for numerator, denominator, expected in (
        (1, 1, 0),
        (2, 1, 1),
        (3, 2, 1),
        (5, 2, 2),
    ):
        if ceil_log2_ratio(numerator, denominator) != expected:
            raise ProbeError("ceil_log2_ratio 자기시험 실패")
        cases += 1
    for zero in range(6):
        for one in range(6):
            raw = empty_counts(1)
            raw[0][0] = [zero, one]
            counts = freeze_counts(raw)
            direct = Fraction(
                math.factorial(zero) * math.factorial(one),
                math.factorial(zero + one + 1),
            )
            if Fraction(1, beta_unit_denominator(counts)) != direct:
                raise ProbeError(f"Beta 단위분모 전수실패 n0={zero} n1={one}")
            cases += 1
    for d0 in range(4):
        for d1 in range(4):
            train_raw = empty_counts(1)
            train_raw[0][0] = [d0, d1]
            train = freeze_counts(train_raw)
            train_unit = Fraction(
                math.factorial(d0) * math.factorial(d1),
                math.factorial(d0 + d1 + 1),
            )
            for e0 in range(4):
                for e1 in range(4):
                    observed_raw = empty_counts(1)
                    observed_raw[0][0] = [e0, e1]
                    observed = freeze_counts(observed_raw)
                    joint_unit = Fraction(
                        math.factorial(d0 + e0) * math.factorial(d1 + e1),
                        math.factorial(d0 + d1 + e0 + e1 + 1),
                    )
                    if beta_posterior_score(train, observed) != joint_unit / train_unit:
                        raise ProbeError("Beta 사후예측 Fraction 전수실패")
                    cases += 1
    if exact_one_percent_better(Fraction(1, 2), Fraction(1, 4)) is not True:
        raise ProbeError("E 1% exact 비교 자기시험 실패")
    if exact_one_percent_better(Fraction(1, 2), Fraction(1, 2)) is not False:
        raise ProbeError("E 동률 strict 금지 실패")
    cases += 2

    # 2) K=1, 알려진 K=2, 문서/글몸 초기화의 상태와 횟수를 exact로 고정한다.
    root = root_machine()
    validate_machine(root)
    if canonicalize_machine(root) != root or reachable_states(root) != (0,):
        raise ProbeError("root/BFS 자기시험 실패")
    cases += 2
    two_delta: List[int] = []
    for _state in range(2):
        for _phase in range(GLIM_WIDTH):
            two_delta.extend((0, 1))
    two_state = Machine(tuple(two_delta))
    validate_machine(two_state)
    reset_probe = (synthetic_document((FRAME_MASK, 0), "reset-combined"),)
    continuous_fit = fit_machine(two_state, reset_probe)
    frame_reset_fit = fit_machine(two_state, reset_probe, frame_reset=True)
    document_reset_fit = fit_machine(
        two_state,
        (
            synthetic_document((FRAME_MASK,), "reset-first"),
            synthetic_document((0,), "reset-second"),
        ),
    )
    if continuous_fit.visits != (58, 58) or frame_reset_fit.visits != (59, 57):
        raise ProbeError("K=2 알려진 상태방문수 실패")
    if frame_reset_fit.counts != document_reset_fit.counts:
        raise ProbeError("문서 reset/글몸 reset exact 횟수 실패")
    if continuous_fit.counts == frame_reset_fit.counts:
        raise ProbeError("C1 글몸초기화 직접발동 실패")
    if continuous_fit.counts[0][0] != (0, 1) or continuous_fit.counts[1][0] != (1, 0):
        raise ProbeError("K=2 알려진 phase0 횟수 실패")
    cases += 5

    # 3) 미래지문 분할, clone, 재흘림, 합동몫, BFS, 직렬화, 되돌리기를 묶어 검사한다.
    frames = tuple([1, FRAME_MASK] * 128)
    documents = (synthetic_document(frames),)
    root_fit = fit_machine(root, documents)
    if root_fit.micro_symbols != len(frames) * GLIM_WIDTH:
        raise ProbeError("fit micro-symbol 수 실패")
    profiles = collect_future_profiles(root, documents, GLIM_WIDTH)
    split = propose_split_for_state(root, documents, profiles, 0, GLIM_WIDTH, 4, 32)
    if split is None or not split.revert_exact or split.candidate.states != 2:
        raise ProbeError("분할 제안/되돌리기 실패")
    if any(split.candidate.step(1, phase, bit) != 0 for phase in range(GLIM_WIDTH) for bit in (0, 1)):
        raise ProbeError("분할 새상태 부모행 clone 실패")
    learned = learn_machine(
        documents,
        Deadline(60.0),
        max_states=2,
        horizon=GLIM_WIDTH,
        minimum_edge_support=4,
        minimum_group_arrivals=32,
    )
    learned_replay = learn_machine(
        documents,
        Deadline(60.0),
        max_states=2,
        horizon=GLIM_WIDTH,
        minimum_edge_support=4,
        minimum_group_arrivals=32,
    )
    if learned.machine.states != 2 or learned.machine != learned_replay.machine:
        raise ProbeError("미래지문 학습/동점 재생 실패")
    if not all(bool(item["revert_exact"]) for item in learned.history if item.get("surgery")):
        raise ProbeError("최종수술 exact 복귀 실패")
    quotient, blocks = congruence_merge(learned.machine, 0, 1)
    if quotient != root or blocks != ((0, 1),):
        raise ProbeError("최소 합동폐쇄/몫 실패")
    serial = canonical_json_bytes(
        {"delta": learned.machine.delta, "counts": learned.fit.counts}
    )
    restored = json.loads(serial.decode("utf-8"))
    restored_machine = Machine(tuple(int(value) for value in restored["delta"]))
    restored_counts = freeze_counts(restored["counts"])
    if (
        restored_machine != learned.machine
        or restored_counts != learned.fit.counts
        or topology_cost_denominator(restored_machine, restored_counts)
        != topology_cost_denominator(learned.machine, learned.fit.counts)
    ):
        raise ProbeError("BFS δ/C 직렬화 왕복 실패")
    cases += 8

    # 4) 대조군은 자기 횟수를 가지며 C4는 고정점 없는 문자재배치다.
    deranged = build_deranged_control(learned.machine)
    try:
        build_deranged_control(root)
    except ProbeError as exc:
        if terminal_verdict_from_error(str(exc)) != "NOT_TESTED_CONTROL":
            raise ProbeError("C2 K=1 종착판정 배선 자기시험 실패") from exc
    else:
        raise ProbeError("C2 K=1 구성불능 자기시험 실패")
    if not deranged.destination_multiset_preserved:
        raise ProbeError("Sattolo 목적지 multiset 실패")
    if deranged.changed_destinations != len(learned.machine.delta):
        raise ProbeError("Sattolo 목적지 고정점0 실패")
    if sha_sattolo_permutation(32, "replay") != sha_sattolo_permutation(32, "replay"):
        raise ProbeError("SHA 표본 재생 실패")
    synthetic_vocab_list = [1, FRAME_MASK]
    candidate_frame = 2
    while len(synthetic_vocab_list) < VALID_VOCAB:
        if candidate_frame not in synthetic_vocab_list:
            synthetic_vocab_list.append(candidate_frame)
        candidate_frame += 1
    synthetic_vocab = tuple(synthetic_vocab_list)
    c4_map, c4_meta = build_c4_frame_map(synthetic_vocab)
    if c4_meta["fixed_points"] != 0 or c4_meta["hamming_weight_changed"] <= 0:
        raise ProbeError("C4 고정점0/비공액 실패")
    if set(c4_map) != set(synthetic_vocab) or set(c4_map.values()) != set(synthetic_vocab):
        raise ProbeError("C4 문자 글몸 전단사 실패")
    bundle = build_predictors(
        learned,
        documents,
        documents,
        synthetic_vocab,
        Deadline(60.0),
    )
    predictors = bundle.predictors
    expected_labels = {
        "MAIN",
        "C0_phase_only",
        "C1_frame_reset",
        "C2_destination_sattolo",
        "C3_binary_ppm",
        "C4_frame_reassignment",
    }
    if set(predictors) != expected_labels:
        raise ProbeError("대조군 명찰 실패")
    if not isinstance(predictors["C3_binary_ppm"], PPMPredictor):
        raise ProbeError("PPM 자료형 실패")
    distinct_count_objects = {id(predictor.train_counts) for predictor in predictors.values()}
    if len(distinct_count_objects) != len(predictors):
        raise ProbeError("C0-C4 D 횟수 객체 공유 실패")
    cases += 9

    # 5) C_final은 모든 팔에서 독립 재흘림과 C_D+C_E가 exact 같아야 한다.
    documents_e = (synthetic_document(tuple([2, 3] * 64), "synthetic-E"),)
    predictors_final, final_receipt = recount_final_predictors(
        predictors, documents, documents_e
    )
    for label, predictor in predictors.items():
        expected = add_counts(
            predictor.train_counts,
            predictor_observed_counts(predictor, documents_e),
        )
        if predictors_final[label].train_counts != expected:
            raise ProbeError(f"{label} C_final exact합 자기시험 실패")
        if not final_receipt["arms"][label]["C_final_exact_sum"]:
            raise ProbeError(f"{label} C_final 영수증 실패")
        cases += 1
    c0_final = predictors_final["C0_phase_only"]
    if not isinstance(c0_final, MachinePredictor):
        raise ProbeError("C0 final 자료형 실패")
    independent_root_counts = fit_machine(root, documents + documents_e).counts
    if c0_final.train_counts != independent_root_counts:
        raise ProbeError("삭제 뒤 독립 root 재계수 복귀 실패")
    cases += 1

    # 6) 학습 projection은 frames 밖의 정답/로짓/손실 명찰을 읽지 않는다.
    poison_a = Document("D", "is_gold", "00" * 32, "logits", 0, "loss rank", frames, False)
    poison_b = Document("D", "answer_key", "01" * 32, "101_loss", 999, "is_gold", frames, False)
    poison_left = learn_machine(
        (poison_a,), Deadline(60.0), max_states=2,
        horizon=GLIM_WIDTH, minimum_edge_support=4, minimum_group_arrivals=32,
    )
    poison_right = learn_machine(
        (poison_b,), Deadline(60.0), max_states=2,
        horizon=GLIM_WIDTH, minimum_edge_support=4, minimum_group_arrivals=32,
    )
    if poison_left.machine != poison_right.machine or poison_left.fit != poison_right.fit:
        raise ProbeError("금지열쇠가 학습 projection에 유입")
    cases += 1

    main = predictors["MAIN"]
    if not isinstance(main, MachinePredictor):
        raise ProbeError("MAIN 자료형 실패")
    probability, end_state = frame_weight(main, 0, FRAME_MASK)
    if not 0 < probability <= 1 or not 0 <= end_state < main.machine.states:
        raise ProbeError("frame weight 실패")
    tiny_vocab = (1, 2, 3, FRAME_MASK)
    cache = DistributionCache(tiny_vocab)
    distribution = cache.get(main, 0)
    if distribution.normalizer <= 0 or len(distribution.weights) != len(tiny_vocab):
        raise ProbeError("distribution cache 실패")
    conjugacy = conjugacy_audit(main, tiny_vocab)
    if not conjugacy["bit_exact"] or conjugacy["cases"] != main.machine.states * len(tiny_vocab):
        raise ProbeError("부호재배치 자기시험 실패")
    if not one_sided_binomial_pass(10, 0)[0] or one_sided_binomial_pass(1, 1)[0]:
        raise ProbeError("exact binomial 자기시험 실패")
    cases += 5

    return {
        "experiment": EXPERIMENT,
        "mode": "SELF_TEST_ONLY",
        "passed": True,
        "cases": cases,
        "beta_fraction_exhaustive_cases": 36 + 256,
        "synthetic_states": learned.machine.states,
        "synthetic_history": learned.history,
        "controls": sorted(predictors),
        "C4": c4_meta,
        "C_final_exact": True,
        "forbidden_learning_projection_exact": True,
        "conjugacy": conjugacy,
        "official_locked": CARD_SHA256 == "PLACEHOLDER",
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true", help="합성자료 자기시험만 실행")
    group.add_argument("--run", action="store_true", help="봉인 뒤 공식 실행")
    return parser.parse_args(argv)


def terminal_verdict_from_error(message: str) -> str:
    """성능기각과 실행불능을 카드의 서로 다른 종착명찰로 가른다."""

    if "NOT_TESTED_CAP" in message:
        return "NOT_TESTED_CAP"
    if "TIME_BUDGET_EXCEEDED" in message:
        return "NOT_TESTED_TIME"
    if "NOT_TESTED_BASE_RATE" in message:
        return "NOT_TESTED_BASE_RATE"
    if "NOT_TESTED_CONTROL" in message:
        return "NOT_TESTED_CONTROL"
    return "NO_SCORE"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = Path(__file__).resolve().parent
    started = time.perf_counter()
    try:
        if args.self_test:
            result = run_self_tests()
        else:
            result = run_official(root)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    except ProbeError as exc:
        if args.run:
            verdict = terminal_verdict_from_error(str(exc))
            receipt = {
                "experiment": EXPERIMENT,
                "verdict": verdict,
                "error": str(exc),
                "layers": {
                    "learning": "NOT_TESTED" if verdict == "NO_SCORE" else verdict,
                    "read": "NOT_TESTED",
                    "output": "NOT_TESTED",
                },
                "progress": {"learning": 32, "inference": 47, "output": 30},
                "cost_ledger": {
                    "required_search": "공식 경로가 멈춘 지점까지",
                    "valid_negative_result": False,
                    "reusable_asset": "오류 종착 영수증",
                    "preventable_error": {
                        "count_only_initial_salt_mismatch_seconds": 7.9,
                        "current_run": verdict == "NO_SCORE",
                    },
                    "goal_drift": 0,
                },
                "elapsed_seconds": time.perf_counter() - started,
            }
            atomic_write_json(root / RESULT_NAME, receipt)
        label = terminal_verdict_from_error(str(exc)) if args.run else "SELF_TEST_FAIL"
        print(f"[{label}] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
