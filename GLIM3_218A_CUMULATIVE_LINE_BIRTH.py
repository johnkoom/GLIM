#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 218A — 누적잇셈 한선 상태탄생 직접발동.

자연 다음글몸만 보고 상태행 하나의 ADD2 후보를 제안한다. 발견 D의 비트부호는
제안에만 쓰고, 독립 E의 2,560-way exact 유리수와 모형비가 채택을 거부한다.
채택 뒤에만 A 미본자리와 217A 실제 후보채점길을 연다.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sqlite3
import struct
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple


EXPERIMENT = "GLIM3_218A_CUMULATIVE_LINE_BIRTH"
CARD_NAME = "GLIM3_218A_누적잇셈_한선상태탄생_직접발동_실험카드.md"
CARD_SHA256 = "83E66EB65322BA5830EAD6F4E0AFBA11098D74275151944B47ED783F3B0EBCD4"
DESIGN_NAME = "GLIM3_218_누적잇셈_예측빚불전이망_완성형설계.md"
RUNNER_NAME = "GLIM3_218A_CUMULATIVE_LINE_BIRTH.py"
SOURCE_SHA_NAME = "GLIM3_218A_CUMULATIVE_LINE_BIRTH_SOURCE_SHA256.txt"
RESULT_NAME = "GLIM3_218A_CUMULATIVE_LINE_BIRTH_RESULTS.json"

DB_PATH = Path(r"D:\GLIM_CORPUS_J25\working\lm_records.sqlite3")
DB_SHA256 = "5BD48FD281F9B8353C598B500A31A4D778C28E8865A769624D78222FD55C4724"
CHECKPOINT_PATH = Path("glim3_101_100m_ep1_final.pt")
CHECKPOINT_SHA256 = "E0726C216361AB0C6510F8E4FC34C6CDC3630C4C1399CB024F84085C2CDF3B30"
CHECKPOINT_CODE = "GLIM3_101_ROLE_ASSEMBLY_100M_200M_EP1"
MANIFEST_NAME = "glim3_216d_itsem_inner_manifest.json"
MANIFEST_FILE_SHA256 = "3AAA9E649ECAF1A58D2C842E86257744DF58B8CFAAED3391B5B3828D4AD147BF"
MANIFEST_CONTENT_SHA256 = "CBFB6AC6417B4BE9B12EE230578D4B4E581B4C3E6111E271169B3EC9ACE4A107"
DONOR_BINDING_SHA256 = "26AC758425E35E1E9B6D8B0B332452E0978BDEB5A0A9FE31E26ECD06525D5471"

GLIM_WIDTH = 58
FRAME_MASK = (1 << GLIM_WIDTH) - 1
TOTAL_VOCAB = 2_561
VALID_VOCAB = 2_560
VALID_IDS = tuple(range(1, TOTAL_VOCAB))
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

D_POSITIONS = 2_048
E_POSITIONS = 2_048
A_POOL_POSITIONS = 8_192
A_SCORE_POSITIONS = 1_024
RAW_CHAR_LIMIT = 10_000
TIME_BUDGET_SECONDS = 600.0
MAX_ROW_WIDTH = 15
SEMANTIC_SAMPLE_DENOMINATOR = 100
SEMANTIC_MAX_PREFIX = 8
SEED = 21_801
DONOR_SEED = 21_501
ENDPOINTS = ("context", "logic", "summary")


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


@dataclass(frozen=True)
class FrameCodec:
    char_to_id: Mapping[str, int]
    id_to_char: Mapping[int, str]
    id_to_frame: Tuple[int, ...]

    @property
    def valid_frames(self) -> Tuple[int, ...]:
        return tuple(self.id_to_frame[index] for index in VALID_IDS)

    def encode(self, text: str) -> Tuple[int, ...]:
        output: List[int] = []
        for character in text:
            token = int(self.char_to_id.get(character, 0))
            if token == 0:
                raise ProbeError(f"NO_SCORE OOV U+{ord(character):04X}")
            output.append(int(self.id_to_frame[token]))
        return tuple(output)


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
        for bit, raw in enumerate(row):
            value = int(raw)
            if float(value) != float(raw) or value not in (0, 1):
                raise ProbeError(f"frame bit 아님 token={token_id} bit={bit}")
            frame |= value << bit
        frames.append(frame)
    if frames[0] != 0 or 0 in frames[1:] or len(set(frames[1:])) != VALID_VOCAB:
        raise ProbeError("valid GLIM58 전단사 불일치")
    codec = FrameCodec(
        char_to_id=dict(char_to_id),
        id_to_char={int(v): str(k) for k, v in char_to_id.items() if int(v) in VALID_IDS},
        id_to_frame=tuple(frames),
    )
    metadata = {
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "vocab_rows": len(frames),
        "vocab_frame_sha256": sha256_bytes(b"".join(struct.pack("<Q", x) for x in frames)),
    }
    del payload, model_state, frame_table, rows
    gc.collect()
    require_file_sha(checkpoint, CHECKPOINT_SHA256, "101 checkpoint 재감사")
    return codec, metadata


@dataclass(frozen=True)
class Document:
    split: str
    text_hash: str
    record_id: str
    text: str
    frames: Tuple[int, ...]


def split_for_hash(text_hash: str) -> str:
    if len(text_hash) != 64:
        raise ProbeError("text_hash 길이 불일치")
    first = int(text_hash[:2], 16)
    for name, (low, high) in SPLIT_RANGES.items():
        if low <= first <= high:
            return name
    raise AssertionError("split coverage")


def collect_documents(codec: FrameCodec, split: str, scored_positions: int) -> Tuple[Tuple[Document, ...], Mapping[str, Any]]:
    if split not in SPLIT_RANGES:
        raise ProbeError(f"알 수 없는 split {split}")
    if not DB_PATH.is_file():
        raise ProbeError(f"J25 DB 없음: {DB_PATH}")
    query = """
        SELECT s.ordinal,s.text_hash,s.source,s.record_id,r.text
        FROM selected AS s JOIN lm_records AS r USING(text_hash)
        WHERE s.source IN (?,?,?)
        ORDER BY s.ordinal ASC,s.text_hash ASC
    """
    uri = f"file:{DB_PATH.as_posix()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    connection.execute("PRAGMA query_only=ON")
    documents: List[Document] = []
    used = 0
    raw_chars = 0
    sources: Dict[str, int] = defaultdict(int)
    try:
        for _ordinal, text_hash, source, record_id, text in connection.execute(query, ALLOWED_SOURCES):
            if split_for_hash(str(text_hash)) != split:
                continue
            if source in FORBIDDEN_SOURCES or source not in ALLOWED_SOURCES:
                raise ProbeError(f"금지원천 유입: {source}")
            if len(text) < 3:
                continue
            remaining = int(scored_positions) - used
            take = min(len(text) - 2, remaining)
            if take <= 0:
                break
            piece = str(text[: take + 2])
            frames = codec.encode(piece)
            documents.append(Document(split, str(text_hash), str(record_id), piece, frames))
            used += len(frames) - 2
            raw_chars += len(frames)
            sources[str(source)] += 1
            if used == int(scored_positions):
                break
    finally:
        connection.close()
    if used != int(scored_positions):
        raise ProbeError(f"{split} scored positions={used}, expected={scored_positions}")
    if raw_chars >= RAW_CHAR_LIMIT:
        raise ProbeError(f"{split} raw chars 상한 위반 {raw_chars}")
    return tuple(documents), {
        "split": split,
        "documents": len(documents),
        "scored_positions": used,
        "raw_chars": raw_chars,
        "text_hashes_sha256": sha256_bytes(canonical_json_bytes([x.text_hash for x in documents])),
        "sources": dict(sorted(sources.items())),
    }


Literal = Tuple[int, int]
Row = Tuple[Literal, ...]


@dataclass(frozen=True)
class LineModel:
    state_rows: Tuple[Row, ...]
    output_rows: Tuple[Row, ...]


def initial_model() -> LineModel:
    return LineModel(
        state_rows=tuple((((GLIM_WIDTH + bit), 1),) for bit in range(GLIM_WIDTH)),
        output_rows=tuple(((bit, 1),) for bit in range(GLIM_WIDTH)),
    )


def validate_row(row: Row) -> None:
    if len(row) < 1 or len(row) > MAX_ROW_WIDTH or len(row) % 2 != 1:
        raise ProbeError(f"행 선폭 위반 {len(row)}")
    sources = [int(x[0]) for x in row]
    if sources != sorted(sources) or len(sources) != len(set(sources)):
        raise ProbeError("행 원천좌표 canonical/중복 위반")
    for source, polarity in row:
        if not 0 <= int(source) < 118 or int(polarity) not in (0, 1):
            raise ProbeError("리터럴 범위 위반")


def validate_model(model: LineModel) -> None:
    if len(model.state_rows) != GLIM_WIDTH or len(model.output_rows) != GLIM_WIDTH:
        raise ProbeError("모형 행수 불일치")
    for row in model.state_rows + model.output_rows:
        validate_row(row)


def line_count(row: Row, source_bits: int) -> int:
    return sum((((source_bits >> source) & 1) == polarity) for source, polarity in row)


def line_value(row: Row, source_bits: int) -> int:
    count = line_count(row, source_bits)
    return int(2 * count > len(row))


def step(model: LineModel, previous_state: int, current_frame: int) -> Tuple[int, Tuple[Tuple[int, int], ...]]:
    if previous_state & ~FRAME_MASK or current_frame & ~FRAME_MASK:
        raise ProbeError("58비트 범위 위반")
    z = previous_state | (current_frame << GLIM_WIDTH) | (1 << 117)
    state = 0
    for bit, row in enumerate(model.state_rows):
        state |= line_value(row, z) << bit
    u = state | (current_frame << GLIM_WIDTH) | (1 << 117)
    odds: List[Tuple[int, int]] = []
    for row in model.output_rows:
        count = line_count(row, u)
        odds.append((2 * (len(row) - count) + 1, 2 * count + 1))
    return state, tuple(odds)


def model_object(model: LineModel) -> Mapping[str, Any]:
    return {
        "state_rows": [[[int(a), int(b)] for a, b in row] for row in model.state_rows],
        "output_rows": [[[int(a), int(b)] for a, b in row] for row in model.output_rows],
    }


def model_from_object(value: Mapping[str, Any]) -> LineModel:
    model = LineModel(
        state_rows=tuple(tuple((int(a), int(b)) for a, b in row) for row in value["state_rows"]),
        output_rows=tuple(tuple((int(a), int(b)) for a, b in row) for row in value["output_rows"]),
    )
    validate_model(model)
    return model


def model_sha(model: LineModel) -> str:
    return sha256_bytes(canonical_json_bytes(model_object(model)))


def gamma_length(value: int) -> int:
    if int(value) < 1:
        raise ProbeError("gamma 양수 필요")
    return 2 * (int(value).bit_length() - 1) + 1


def model_cost(model: LineModel) -> int:
    base = initial_model()
    rows = model.state_rows + model.output_rows
    base_rows = base.state_rows + base.output_rows
    changed = [(index, row) for index, row in enumerate(rows) if row != base_rows[index]]
    total = gamma_length(len(changed) + 1)
    for index, row in changed:
        if not 0 <= index < 116:
            raise ProbeError("row id overflow")
        width_index = (len(row) - 1) // 2
        if not 0 <= width_index < 8:
            raise ProbeError("width id overflow")
        total += 7 + 3 + 8 * len(row)
    return total


@dataclass(frozen=True)
class Record:
    split: str
    text_hash: str
    record_id: str
    offset: int
    previous_state: int
    current_frame: int
    state: int
    target_frame: int

    @property
    def key(self) -> Tuple[str, int]:
        return self.text_hash, self.offset


@dataclass(frozen=True)
class PowerRow:
    split: str
    text_hash: str
    record_id: str
    offset: int
    previous_state: int
    current_frame: int
    state: int

    @property
    def key(self) -> Tuple[str, int]:
        return self.text_hash, self.offset


def rollout(model: LineModel, documents: Sequence[Document]) -> Tuple[Record, ...]:
    validate_model(model)
    rows: List[Record] = []
    for document in documents:
        previous = 0
        if len(document.frames) < 3:
            raise ProbeError("문서에 warmup+score 글몸이 부족해")
        previous, _ = step(model, previous, int(document.frames[0]))
        for index in range(1, len(document.frames) - 1):
            current = int(document.frames[index])
            state, _ = step(model, previous, current)
            rows.append(
                Record(
                    document.split,
                    document.text_hash,
                    document.record_id,
                    index,
                    previous,
                    current,
                    state,
                    int(document.frames[index + 1]),
                )
            )
            previous = state
    return tuple(rows)


def rollout_power(model: LineModel, documents: Sequence[Document]) -> Tuple[PowerRow, ...]:
    """같은 자리 목표칸을 만들지 않는 점수-blind 인과 상태 projection."""
    validate_model(model)
    rows: List[PowerRow] = []
    for document in documents:
        previous = 0
        if len(document.frames) < 3:
            raise ProbeError("문서에 warmup+score 글몸이 부족해")
        previous, _ = step(model, previous, int(document.frames[0]))
        for index in range(1, len(document.frames) - 1):
            current = int(document.frames[index])
            state, _ = step(model, previous, current)
            rows.append(
                PowerRow(
                    document.split,
                    document.text_hash,
                    document.record_id,
                    index,
                    previous,
                    current,
                    state,
                )
            )
            previous = state
    return tuple(rows)


def c256(num: int, den: int) -> int:
    if not 0 < int(num) <= int(den):
        raise ProbeError("C256 fraction range")
    numerator = int(num) ** 256
    target = int(den) ** 256
    shift = max(0, target.bit_length() - numerator.bit_length())
    while (numerator << shift) < target:
        shift += 1
    while shift > 0 and (numerator << (shift - 1)) >= target:
        shift -= 1
    return shift


MATCH_COST = c256(3, 4)
MISMATCH_COST = c256(1, 4)


def bitsets(records: Sequence[Record]) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int]:
    n = len(records)
    state_sets = [0] * GLIM_WIDTH
    current_sets = [0] * GLIM_WIDTH
    target_sets = [0] * GLIM_WIDTH
    for position, record in enumerate(records):
        marker = 1 << position
        for bit in range(GLIM_WIDTH):
            if (record.previous_state >> bit) & 1:
                state_sets[bit] |= marker
            if (record.current_frame >> bit) & 1:
                current_sets[bit] |= marker
            if (record.target_frame >> bit) & 1:
                target_sets[bit] |= marker
    return tuple(state_sets), tuple(current_sets), tuple(target_sets), (1 << n) - 1


def literal_bits(source: int, polarity: int, states: Sequence[int], currents: Sequence[int], full: int) -> int:
    if 0 <= source < GLIM_WIDTH:
        value = int(states[source])
    elif GLIM_WIDTH <= source < 2 * GLIM_WIDTH:
        value = int(currents[source - GLIM_WIDTH])
    elif source == 116:
        value = 0
    elif source == 117:
        value = full
    else:
        raise ProbeError("literal source range")
    return value if int(polarity) == 1 else full ^ value


def signed_cost(prediction: int, target: int, count: int) -> int:
    matches = count - int((prediction ^ target).bit_count())
    return matches * MATCH_COST + (count - matches) * MISMATCH_COST


@dataclass(frozen=True)
class Proposal:
    mode: str
    row: int
    first_source: int
    first_polarity: int
    second_source: int
    second_polarity: int
    baseline_cost: int
    candidate_cost: int
    improvement: int

    def object(self) -> Mapping[str, Any]:
        first_option_count = 116 if self.mode == "state" else 114
        second_option_count = 114 if self.mode == "state" else 112
        return {
            "mode": self.mode,
            "row": self.row,
            "first_source": self.first_source,
            "first_polarity": self.first_polarity,
            "second_source": self.second_source,
            "second_polarity": self.second_polarity,
            "baseline_cost": self.baseline_cost,
            "candidate_cost": self.candidate_cost,
            "improvement": self.improvement,
            "first_option_count_per_row": first_option_count,
            "second_option_count_per_row": second_option_count,
            "output_row_count": GLIM_WIDTH,
            "global_proposals_selected": 1,
        }


def propose(records: Sequence[Record], *, state_allowed: bool) -> Proposal:
    if not records:
        raise ProbeError("empty D records")
    states, currents, targets, full = bitsets(records)
    n = len(records)
    candidates: List[Proposal] = []
    for row in range(GLIM_WIDTH):
        base = int(currents[row])
        target = int(targets[row])
        baseline_cost = signed_cost(base, target, n)
        if state_allowed:
            first_options = [(bit, polarity) for bit in range(GLIM_WIDTH) for polarity in (0, 1)]
        else:
            first_options = [
                (GLIM_WIDTH + bit, polarity)
                for bit in range(GLIM_WIDTH)
                if bit != row
                for polarity in (0, 1)
            ]
        first_rank: List[Tuple[int, int, int]] = []
        for source, polarity in first_options:
            prediction = literal_bits(source, polarity, states, currents, full)
            first_rank.append((signed_cost(prediction, target, n), source, polarity))
        first_cost, first_source, first_polarity = min(first_rank)
        del first_cost
        first = literal_bits(first_source, first_polarity, states, currents, full)
        second_rank: List[Tuple[int, int, int]] = []
        for bit in range(GLIM_WIDTH):
            source = GLIM_WIDTH + bit
            if source in (GLIM_WIDTH + row, first_source):
                continue
            for polarity in (0, 1):
                second = literal_bits(source, polarity, states, currents, full)
                majority = (base & first) | (base & second) | (first & second)
                second_rank.append((signed_cost(majority, target, n), source, polarity))
        candidate_cost, second_source, second_polarity = min(second_rank)
        candidates.append(
            Proposal(
                "state" if state_allowed else "current_only",
                row,
                first_source,
                first_polarity,
                second_source,
                second_polarity,
                baseline_cost,
                candidate_cost,
                baseline_cost - candidate_cost,
            )
        )
    best = sorted(
        candidates,
        key=lambda item: (
            -item.improvement,
            item.row,
            item.first_source,
            item.first_polarity,
            item.second_source,
            item.second_polarity,
        ),
    )[0]
    return best


def apply_proposal(model: LineModel, proposal: Proposal) -> LineModel:
    if proposal.improvement <= 0:
        raise ProbeError("DIRECT_PROPOSAL_ZERO_FAIL")
    rows = list(model.state_rows)
    literals = list(rows[proposal.row]) + [
        (proposal.first_source, proposal.first_polarity),
        (proposal.second_source, proposal.second_polarity),
    ]
    row = tuple(sorted((int(a), int(b)) for a, b in literals))
    validate_row(row)
    rows[proposal.row] = row
    candidate = LineModel(tuple(rows), model.output_rows)
    validate_model(candidate)
    return candidate


@dataclass(frozen=True)
class RationalScore:
    numerator: int
    denominator: int
    positions: int
    normalizer_cache: int

    def object(self) -> Mapping[str, Any]:
        return {
            "positions": self.positions,
            "numerator_bit_length": self.numerator.bit_length(),
            "denominator_bit_length": self.denominator.bit_length(),
            "normalizer_cache": self.normalizer_cache,
            "fraction_sha256": sha256_bytes(
                self.numerator.to_bytes((self.numerator.bit_length() + 7) // 8 or 1, "big")
                + b"|"
                + self.denominator.to_bytes((self.denominator.bit_length() + 7) // 8 or 1, "big")
            ),
        }


def output_is_state_copy(model: LineModel) -> bool:
    return model.output_rows == initial_model().output_rows


def exact_score(
    records: Sequence[Record],
    vocab_frames: Sequence[int],
    *,
    override_states: Optional[Sequence[int]] = None,
) -> RationalScore:
    if override_states is not None and len(override_states) != len(records):
        raise ProbeError("override state length mismatch")
    powers = [pow(3, value) for value in range(GLIM_WIDTH + 1)]
    cache: Dict[int, int] = {}
    numerator = 1
    denominator = 1
    for index, record in enumerate(records):
        state = int(override_states[index]) if override_states is not None else int(record.state)
        target = int(record.target_frame)
        matches = GLIM_WIDTH - ((state ^ target) & FRAME_MASK).bit_count()
        row_num = powers[matches]
        row_den = cache.get(state)
        if row_den is None:
            row_den = sum(powers[GLIM_WIDTH - ((state ^ frame) & FRAME_MASK).bit_count()] for frame in vocab_frames)
            cache[state] = row_den
        numerator *= row_num
        denominator *= row_den
        common = math.gcd(numerator, denominator)
        if common > 1:
            numerator //= common
            denominator //= common
    return RationalScore(numerator, denominator, len(records), len(cache))


def generic_exact_score(model: LineModel, records: Sequence[Record], vocab_frames: Sequence[int]) -> RationalScore:
    """자기시험용 일반 말문 exact 기준판. 공식 B=s 빠른길과 독립이다."""
    numerator = 1
    denominator = 1
    cache: Dict[Tuple[Tuple[Tuple[int, int], ...], ...], int] = {}
    for record in records:
        state, odds = step(model, record.previous_state, record.current_frame)
        if state != record.state:
            raise ProbeError("generic record state mismatch")
        row_num = 1
        for bit, (zero_weight, one_weight) in enumerate(odds):
            row_num *= one_weight if ((record.target_frame >> bit) & 1) else zero_weight
        signature = odds
        row_den = cache.get(signature)
        if row_den is None:
            row_den = 0
            for frame in vocab_frames:
                weight = 1
                for bit, (zero_weight, one_weight) in enumerate(odds):
                    weight *= one_weight if ((frame >> bit) & 1) else zero_weight
                row_den += weight
            cache[signature] = row_den
        numerator *= row_num
        denominator *= row_den
        common = math.gcd(numerator, denominator)
        if common > 1:
            numerator //= common
            denominator //= common
    return RationalScore(numerator, denominator, len(records), len(cache))


def posterior_better(candidate: RationalScore, candidate_cost: int, baseline: RationalScore, baseline_cost: int) -> Mapping[str, Any]:
    if candidate.positions != baseline.positions:
        raise ProbeError("posterior position mismatch")
    left = candidate.numerator * baseline.denominator * (1 << int(baseline_cost))
    right = baseline.numerator * candidate.denominator * (1 << int(candidate_cost))
    return {
        "passed": left > right,
        "left_bit_length": left.bit_length(),
        "right_bit_length": right.bit_length(),
        "left_minus_right_sign": (left > right) - (left < right),
    }


def one_percent_better(main: RationalScore, control: RationalScore) -> Mapping[str, Any]:
    if main.positions != control.positions:
        raise ProbeError("A position mismatch")
    left = pow(main.numerator, 100) * pow(control.denominator, 99)
    right = pow(control.numerator, 99) * pow(main.denominator, 100)
    return {
        "passed": left > right,
        "left_bit_length": left.bit_length(),
        "right_bit_length": right.bit_length(),
        "left_minus_right_sign": (left > right) - (left < right),
    }


def target_free_one_bit_power_upper(
    base_states: Sequence[int],
    control_states: Sequence[int],
    oracle_vocab_frames: Sequence[int],
    control_vocab_frames: Sequence[int],
    row: int,
    *,
    normalizer_cache: Optional[Dict[Tuple[str, int], int]] = None,
) -> Mapping[str, Any]:
    """실제 목표열을 읽지 않는 한 상태비트 1% 관문의 exact 최선상한."""
    if len(base_states) != len(control_states) or not base_states:
        raise ProbeError("power state length mismatch")
    if len(oracle_vocab_frames) != len(control_vocab_frames) or not oracle_vocab_frames:
        raise ProbeError("power vocab length mismatch")
    if not 0 <= int(row) < GLIM_WIDTH:
        raise ProbeError("power row range")
    powers = [pow(3, value) for value in range(GLIM_WIDTH + 1)]
    cache = {} if normalizer_cache is None else normalizer_cache
    oracle_vocab_key = sha256_bytes(b"".join(struct.pack("<Q", int(x)) for x in oracle_vocab_frames))
    control_vocab_key = sha256_bytes(b"".join(struct.pack("<Q", int(x)) for x in control_vocab_frames))
    oracle_states_seen = set()
    control_states_seen = set()
    denominator_power_cache: Dict[int, int] = {}

    def denominator_power(value: int) -> int:
        powered = denominator_power_cache.get(value)
        if powered is None:
            powered = pow(value, 100)
            denominator_power_cache[value] = powered
        return powered

    def balanced_product(values: Iterable[int]) -> int:
        level = [int(value) for value in values if int(value) != 1]
        if not level:
            return 1
        while len(level) > 1:
            level = [
                level[index] * level[index + 1] if index + 1 < len(level) else level[index]
                for index in range(0, len(level), 2)
            ]
        return level[0]

    total_three_exponent = 0
    numerator_counts: Counter[int] = Counter()
    denominator_counts: Counter[int] = Counter()
    choices = [0, 0]
    clear = ~(1 << int(row)) & FRAME_MASK
    paired_vocab = tuple(zip(oracle_vocab_frames, control_vocab_frames))
    for raw_base, raw_control in zip(base_states, control_states):
        base = int(raw_base) & FRAME_MASK
        control = int(raw_control) & FRAME_MASK
        oracle_zero = base & clear
        oracle_one = oracle_zero | (1 << int(row))
        oracle_states_seen.update((oracle_zero, oracle_one))
        control_states_seen.add(control)
        zero_key = (oracle_vocab_key, oracle_zero)
        one_key = (oracle_vocab_key, oracle_one)
        control_key = (control_vocab_key, control)
        zero_den = cache.get(zero_key)
        one_den = cache.get(one_key)
        control_den = cache.get(control_key)
        zero_sum = one_sum = control_sum = 0
        best_zero = best_one = -10**9
        for oracle_frame, control_frame in paired_vocab:
            oracle_frame = int(oracle_frame)
            control_frame = int(control_frame)
            zero_distance = ((oracle_zero ^ oracle_frame) & FRAME_MASK).bit_count()
            one_distance = zero_distance + (1 if ((oracle_frame >> int(row)) & 1) == 0 else -1)
            control_distance = ((control ^ control_frame) & FRAME_MASK).bit_count()
            best_zero = max(best_zero, GLIM_WIDTH - 100 * zero_distance + 99 * control_distance)
            best_one = max(best_one, GLIM_WIDTH - 100 * one_distance + 99 * control_distance)
            if zero_den is None:
                zero_sum += powers[GLIM_WIDTH - zero_distance]
            if one_den is None:
                one_sum += powers[GLIM_WIDTH - one_distance]
            if control_den is None:
                control_sum += powers[GLIM_WIDTH - control_distance]
        if zero_den is None:
            zero_den = zero_sum
            cache[zero_key] = zero_den
        if one_den is None:
            one_den = one_sum
            cache[one_key] = one_den
        if control_den is None:
            control_den = control_sum
            cache[control_key] = control_den
        alternatives = [(best_zero, zero_den, 0), (best_one, one_den, 1)]

        left_exp, left_den, _ = alternatives[0]
        right_exp, right_den, _ = alternatives[1]
        delta = left_exp - right_exp
        if delta >= 0:
            left_value = pow(3, delta) * denominator_power(right_den)
            right_value = denominator_power(left_den)
        else:
            left_value = denominator_power(right_den)
            right_value = pow(3, -delta) * denominator_power(left_den)
        chosen = alternatives[0] if left_value >= right_value else alternatives[1]
        total_three_exponent += chosen[0]
        numerator_counts[control_den] += 99
        denominator_counts[chosen[1]] += 100
        choices[chosen[2]] += 1

    stripped_numerator: Counter[int] = Counter()
    stripped_denominator: Counter[int] = Counter()
    for source, destination, sign in (
        (numerator_counts, stripped_numerator, 1),
        (denominator_counts, stripped_denominator, -1),
    ):
        for value, count in source.items():
            reduced = int(value)
            three_power = 0
            while reduced % 3 == 0:
                reduced //= 3
                three_power += 1
            total_three_exponent += sign * three_power * int(count)
            if reduced != 1:
                destination[reduced] += int(count)
    for value in set(stripped_numerator) & set(stripped_denominator):
        common = min(stripped_numerator[value], stripped_denominator[value])
        stripped_numerator[value] -= common
        stripped_denominator[value] -= common
        if stripped_numerator[value] == 0:
            del stripped_numerator[value]
        if stripped_denominator[value] == 0:
            del stripped_denominator[value]
    normalizer_numerator = balanced_product(
        pow(value, count) for value, count in stripped_numerator.items()
    )
    normalizer_denominator = balanced_product(
        pow(value, count) for value, count in stripped_denominator.items()
    )
    if total_three_exponent >= 0:
        left = pow(3, total_three_exponent) * normalizer_numerator
        right = normalizer_denominator
    else:
        left = normalizer_numerator
        right = pow(3, -total_three_exponent) * normalizer_denominator
    return {
        "passed": left > right,
        "target_fields_read": 0,
        "positions": len(base_states),
        "vocab_candidates_per_position": len(paired_vocab),
        "oracle_zero_choices": choices[0],
        "oracle_one_choices": choices[1],
        "oracle_normalizer_states": len(oracle_states_seen),
        "control_normalizer_states": len(control_states_seen),
        "shared_normalizer_cache_entries": len(cache),
        "uncancelled_numerator_factors": len(stripped_numerator),
        "uncancelled_denominator_factors": len(stripped_denominator),
        "total_three_exponent": total_three_exponent,
        "left_bit_length": left.bit_length(),
        "right_bit_length": right.bit_length(),
        "left_minus_right_sign": (left > right) - (left < right),
    }


def matched_permuted_codebook(codec: FrameCodec) -> FrameCodec:
    ordered = sorted(
        VALID_IDS,
        key=lambda token: hashlib.sha256(
            f"218A|C5|{token}|{codec.id_to_char[token]}".encode("utf-8")
        ).digest(),
    )
    permutation = sattolo_indices(len(ordered), SEED)
    frames = list(codec.id_to_frame)
    fixed = 0
    for index, token in enumerate(ordered):
        donor_token = ordered[permutation[index]]
        frames[token] = codec.id_to_frame[donor_token]
        fixed += int(token == donor_token)
    if fixed != 0 or len(set(frames[1:])) != VALID_VOCAB:
        raise ProbeError("C5 matched permutation failure")
    if sorted(frames[1:]) != sorted(codec.valid_frames):
        raise ProbeError("C5 frame multiset not preserved")
    original_ones = [sum((frame >> bit) & 1 for frame in codec.valid_frames) for bit in range(GLIM_WIDTH)]
    permuted_ones = [sum((frame >> bit) & 1 for frame in frames[1:]) for bit in range(GLIM_WIDTH)]
    if original_ones != permuted_ones or sorted(x.bit_count() for x in codec.valid_frames) != sorted(x.bit_count() for x in frames[1:]):
        raise ProbeError("C5 bit statistics not preserved")
    return FrameCodec(codec.char_to_id, codec.id_to_char, tuple(frames))


def recode_documents(documents: Sequence[Document], codec: FrameCodec) -> Tuple[Document, ...]:
    return tuple(Document(x.split, x.text_hash, x.record_id, x.text, codec.encode(x.text)) for x in documents)


def accepted_model(
    base: LineModel,
    proposal: Proposal,
    e_documents: Sequence[Document],
    vocab_frames: Sequence[int],
) -> Tuple[LineModel, Mapping[str, Any], RationalScore, RationalScore]:
    candidate = apply_proposal(base, proposal)
    if not output_is_state_copy(base) or not output_is_state_copy(candidate):
        raise ProbeError("218A exact 빠른길은 B=s에서만 허용")
    base_records = rollout(base, e_documents)
    candidate_records = rollout(candidate, e_documents)
    base_score = exact_score(base_records, vocab_frames)
    candidate_score = exact_score(candidate_records, vocab_frames)
    reverted = LineModel(base.state_rows, candidate.output_rows)
    reverted_records = rollout(reverted, e_documents)
    reverted_score = exact_score(reverted_records, vocab_frames)
    revert_exact = (
        model_sha(reverted) == model_sha(base)
        and all(
            a.previous_state == b.previous_state
            and a.current_frame == b.current_frame
            and a.state == b.state
            and a.target_frame == b.target_frame
            for a, b in zip(reverted_records, base_records)
        )
        and (reverted_score.numerator, reverted_score.denominator)
        == (base_score.numerator, base_score.denominator)
    )
    if not revert_exact:
        raise ProbeError("E candidate revert mismatch")
    verdict = posterior_better(candidate_score, model_cost(candidate), base_score, model_cost(base))
    final_model = candidate if verdict["passed"] else base
    return final_model, {
        "proposal": proposal.object(),
        "baseline_model_sha256": model_sha(base),
        "candidate_model_sha256": model_sha(candidate),
        "baseline_R": model_cost(base),
        "candidate_R": model_cost(candidate),
        "baseline_score": base_score.object(),
        "candidate_score": candidate_score.object(),
        "candidate_revert_exact": revert_exact,
        "posterior": verdict,
        "accepted": bool(verdict["passed"]),
    }, base_score, candidate_score


def select_a_rows(
    model: LineModel,
    d_documents: Sequence[Document],
    e_documents: Sequence[Document],
    a_documents: Sequence[Document],
) -> Tuple[Tuple[PowerRow, ...], Mapping[Tuple[str, int], Tuple[str, int]], Mapping[str, Any]]:
    seen_records = rollout_power(model, tuple(d_documents) + tuple(e_documents))
    seen_pairs = {(x.previous_state, x.current_frame) for x in seen_records}
    pool = rollout_power(model, a_documents)
    unseen = [x for x in pool if (x.previous_state, x.current_frame) not in seen_pairs]
    groups: Dict[Tuple[int, int], List[PowerRow]] = defaultdict(list)
    for record in unseen:
        groups[(record.current_frame, record.offset % 8)].append(record)
    donor: Dict[Tuple[str, int], Tuple[str, int]] = {}
    eligible: List[PowerRow] = []
    for group_key, values in sorted(groups.items()):
        ordered = sorted(values, key=lambda x: bytes.fromhex(sha256_text(f"218A|GROUP|{x.text_hash}|{x.offset}")))
        if len(ordered) < 2:
            continue
        seed = int.from_bytes(hashlib.sha256(repr(group_key).encode("ascii")).digest()[:8], "big") ^ SEED
        permutation = sattolo_indices(len(ordered), seed)
        for index, record in enumerate(ordered):
            target = ordered[permutation[index]]
            if record.key == target.key:
                raise ProbeError("A Sattolo fixed point")
            donor[record.key] = target.key
            eligible.append(record)
    ordered_eligible = sorted(
        eligible,
        key=lambda x: bytes.fromhex(sha256_text(f"218A|A|{x.text_hash}|{x.offset}")),
    )
    if len(ordered_eligible) < A_SCORE_POSITIONS:
        raise ProbeError(f"NOT_TESTED_A_BASE_RATE eligible={len(ordered_eligible)}")
    selected = tuple(ordered_eligible[:A_SCORE_POSITIONS])
    selected_donors = {x.key: donor[x.key] for x in selected}
    return selected, selected_donors, {
        "seen_pairs": len(seen_pairs),
        "a_pool": len(pool),
        "strict_unseen": len(unseen),
        "sattolo_eligible": len(ordered_eligible),
        "selected": len(selected),
        "sample_sha256": sha256_bytes(canonical_json_bytes([[x.text_hash, x.offset] for x in selected])),
        "fixed_points": 0,
    }


def records_by_key(records: Sequence[Record]) -> Mapping[Tuple[str, int], Record]:
    result = {x.key: x for x in records}
    if len(result) != len(records):
        raise ProbeError("record key duplicate")
    return result


def choose_records(index: Mapping[Tuple[str, int], Record], selected: Sequence[Record]) -> Tuple[Record, ...]:
    try:
        return tuple(index[x.key] for x in selected)
    except KeyError as exc:
        raise ProbeError(f"matched A key missing {exc}") from exc


def sattolo_indices(length: int, seed: int) -> Tuple[int, ...]:
    if length < 2:
        raise ProbeError("Sattolo length")
    rng = random.Random(int(seed))
    values = list(range(length))
    for index in range(length - 1, 0, -1):
        other = rng.randrange(index)
        values[index], values[other] = values[other], values[index]
    if any(index == value for index, value in enumerate(values)):
        raise ProbeError("Sattolo fixed point")
    return tuple(values)


def verify_manifest(manifest: Mapping[str, Any]) -> None:
    expected = str(manifest.get("content_sha256", "")).upper()
    body = dict(manifest)
    body.pop("content_sha256", None)
    actual = sha256_bytes(canonical_json_bytes(body))
    if expected != actual or actual != MANIFEST_CONTENT_SHA256:
        raise ProbeError(f"manifest content SHA mismatch expected={expected} actual={actual}")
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
        permutation = sattolo_indices(len(ordered), DONOR_SEED)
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
    sample = tuple(sorted(opportunities, key=lambda x: bytes.fromhex(str(x["sample_key"])))[:count])
    if len(opportunities) != 40_960 or len(sample) != 409:
        raise ProbeError(f"semantic sample drift {len(sample)}/{len(opportunities)}")
    return sample


def state_after_text(model: LineModel, codec: FrameCodec, text: str) -> int:
    state = 0
    for frame in codec.encode(text):
        state, _ = step(model, state, frame)
    return state


def semantic_direct_audit(root: Path, model: LineModel, codec: FrameCodec) -> Mapping[str, Any]:
    manifest_path = root / MANIFEST_NAME
    require_file_sha(manifest_path, MANIFEST_FILE_SHA256, "216D inner manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ProbeError("semantic manifest mapping")
    verify_manifest(manifest)
    sample = semantic_projection(manifest)
    counts = {endpoint: {"sample_t_ge_1": 0, "state_or_row_difference": 0} for endpoint in ENDPOINTS}
    unique_states: set[int] = set()
    for row in sample:
        position = int(row["t"])
        if position < 1:
            continue
        prefix = str(row["candidate_text"])[:position]
        original = state_after_text(model, codec, str(row["prompt"]) + prefix)
        donor = state_after_text(model, codec, str(row["donor_prompt"]) + prefix)
        endpoint = str(row["endpoint"])
        counts[endpoint]["sample_t_ge_1"] += 1
        unique_states.add(original)
        unique_states.add(donor)
        if original != donor:
            counts[endpoint]["state_or_row_difference"] += 1
    passed = all(counts[x]["state_or_row_difference"] > 0 for x in ENDPOINTS) and len(unique_states) >= 2
    return {
        "counts": counts,
        "unique_states": len(unique_states),
        "passed": passed,
        "sample_sha256": sha256_bytes(canonical_json_bytes([x["sample_key"] for x in sample])),
    }


def transform_frame(frame: int, permutation: Sequence[int], complement: int) -> int:
    result = 0
    for new_bit, old_bit in enumerate(permutation):
        result |= ((((frame >> int(old_bit)) & 1) ^ ((complement >> new_bit) & 1)) << new_bit)
    return result


def transform_model(model: LineModel, permutation: Sequence[int], state_complement: int, frame_complement: int) -> LineModel:
    if sorted(int(x) for x in permutation) != list(range(GLIM_WIDTH)):
        raise ProbeError("permutation")
    inverse = [0] * GLIM_WIDTH
    for new, old in enumerate(permutation):
        inverse[int(old)] = new

    def map_row(old_row: Row, output_flip: int) -> Row:
        mapped: List[Literal] = []
        for source, polarity in old_row:
            if source < GLIM_WIDTH:
                new_source = inverse[source]
                new_polarity = polarity ^ ((state_complement >> new_source) & 1)
            elif source < 2 * GLIM_WIDTH:
                new_source = GLIM_WIDTH + inverse[source - GLIM_WIDTH]
                new_polarity = polarity ^ ((frame_complement >> (new_source - GLIM_WIDTH)) & 1)
            else:
                new_source = source
                new_polarity = polarity
            if output_flip:
                new_polarity ^= 1
            mapped.append((new_source, new_polarity))
        return tuple(sorted(mapped))

    state_rows: List[Row] = []
    output_rows: List[Row] = []
    for new_bit, old_bit in enumerate(permutation):
        state_rows.append(map_row(model.state_rows[int(old_bit)], (state_complement >> new_bit) & 1))
        output_rows.append(map_row(model.output_rows[int(old_bit)], (frame_complement >> new_bit) & 1))
    transformed = LineModel(tuple(state_rows), tuple(output_rows))
    validate_model(transformed)
    return transformed


def selftest(root: Path) -> Mapping[str, Any]:
    rng = random.Random(218_001)
    for _ in range(10_000):
        width = rng.choice((1, 3, 5, 7, 9, 11, 13, 15))
        sources = sorted(rng.sample(range(118), width))
        row = tuple((source, rng.randrange(2)) for source in sources)
        z = rng.getrandbits(118)
        packed = line_value(row, z)
        scalar = int(sum(int(((z >> source) & 1) == polarity) for source, polarity in row) > width // 2)
        if packed != scalar:
            raise ProbeError("packed/scalar line mismatch")
    model = initial_model()
    for _ in range(1_000):
        previous = rng.getrandbits(GLIM_WIDTH)
        current = rng.getrandbits(GLIM_WIDTH)
        state, odds = step(model, previous, current)
        if state != current or any(pair not in ((3, 1), (1, 3)) for pair in odds):
            raise ProbeError("initial state/output mismatch")
    warmup_doc = Document("D", "00" * 32, "warmup", "abcde", (3, 5, 7, 9, 11))
    warmup_rows = rollout(model, (warmup_doc,))
    warmup_power_rows = rollout_power(model, (warmup_doc,))
    if len(warmup_rows) != 3 or warmup_rows[0].offset != 1 or warmup_rows[0].previous_state != 3:
        raise ProbeError("document warmup contract mismatch")
    if len(warmup_power_rows) != len(warmup_rows) or hasattr(warmup_power_rows[0], "target_frame"):
        raise ProbeError("PowerRow target-free contract mismatch")
    if any(
        (a.key, a.previous_state, a.current_frame, a.state)
        != (b.key, b.previous_state, b.current_frame, b.state)
        for a, b in zip(warmup_rows, warmup_power_rows)
    ):
        raise ProbeError("PowerRow causal projection mismatch")
    if not (c256(1, 1) == 0 and c256(1, 2) == 256 and c256(1, 4) == 512):
        raise ProbeError("C256 known values")
    fake_codec = FrameCodec(
        {},
        {token: f"T{token}" for token in VALID_IDS},
        tuple(range(TOTAL_VOCAB)),
    )
    fake_c5 = matched_permuted_codebook(fake_codec)
    if sorted(fake_c5.valid_frames) != sorted(fake_codec.valid_frames):
        raise ProbeError("C5 selftest multiset mismatch")
    if any(a == b for a, b in zip(fake_codec.valid_frames, fake_c5.valid_frames)):
        raise ProbeError("C5 selftest fixed point")
    for num in range(1, 9):
        for den in range(num, 9):
            value = c256(num, den)
            if (num ** 256) << value < den ** 256:
                raise ProbeError("C256 lower")
            if value and (num ** 256) << (value - 1) >= den ** 256:
                raise ProbeError("C256 minimal")
    small_vocab = (1, 2, 4, 7, 11, 19, 31)
    fake_records = (
        Record("D", "00" * 32, "r", 0, 0, 3, 5, 7),
    )
    score = exact_score(fake_records, small_vocab)
    powers = [pow(3, x) for x in range(GLIM_WIDTH + 1)]
    expected_den = sum(powers[GLIM_WIDTH - ((5 ^ x) & FRAME_MASK).bit_count()] for x in small_vocab)
    expected_num = powers[GLIM_WIDTH - ((5 ^ 7) & FRAME_MASK).bit_count()]
    common = math.gcd(expected_num, expected_den)
    if (score.numerator, score.denominator) != (expected_num // common, expected_den // common):
        raise ProbeError("exact small vocab mismatch")

    def brute_power_possible(
        base_states: Sequence[int],
        control_states: Sequence[int],
        oracle_frames: Sequence[int],
        control_frames: Sequence[int],
        row: int,
    ) -> bool:
        power_table = [pow(3, value) for value in range(GLIM_WIDTH + 1)]

        def probability(state: int, target: int, frames: Sequence[int]) -> Tuple[int, int]:
            numerator = power_table[GLIM_WIDTH - ((state ^ target) & FRAME_MASK).bit_count()]
            denominator = sum(
                power_table[GLIM_WIDTH - ((state ^ frame) & FRAME_MASK).bit_count()]
                for frame in frames
            )
            return numerator, denominator

        for target_indices in product(range(len(oracle_frames)), repeat=len(base_states)):
            oracle_num = oracle_den = control_num = control_den = 1
            for index, target_index in enumerate(target_indices):
                oracle_target = int(oracle_frames[target_index])
                control_target = int(control_frames[target_index])
                cleared = int(base_states[index]) & (~(1 << row) & FRAME_MASK)
                zero_num, zero_den = probability(cleared, oracle_target, oracle_frames)
                one_num, one_den = probability(cleared | (1 << row), oracle_target, oracle_frames)
                if zero_num * one_den >= one_num * zero_den:
                    chosen_num, chosen_den = zero_num, zero_den
                else:
                    chosen_num, chosen_den = one_num, one_den
                current_num, current_den = probability(
                    int(control_states[index]), control_target, control_frames
                )
                oracle_num *= chosen_num
                oracle_den *= chosen_den
                control_num *= current_num
                control_den *= current_den
            if pow(oracle_num, 100) * pow(control_den, 99) > pow(control_num, 99) * pow(oracle_den, 100):
                return True
        return False

    power_vocab = (1, 2, 4, 7)
    for _ in range(16):
        power_base = (rng.getrandbits(GLIM_WIDTH), rng.getrandbits(GLIM_WIDTH))
        power_control = (rng.getrandbits(GLIM_WIDTH), rng.getrandbits(GLIM_WIDTH))
        power_row = rng.randrange(GLIM_WIDTH)
        power_control_vocab = power_vocab if _ % 2 == 0 else (4, 1, 7, 2)
        upper = target_free_one_bit_power_upper(
            power_base, power_control, power_vocab, power_control_vocab, power_row
        )
        if bool(upper["passed"]) != brute_power_possible(
            power_base, power_control, power_vocab, power_control_vocab, power_row
        ):
            raise ProbeError("target-free power upper mismatch")
    encoded = canonical_json_bytes(model_object(model))
    restored = model_from_object(json.loads(encoded.decode("utf-8")))
    if model_sha(restored) != model_sha(model):
        raise ProbeError("model serialize mismatch")
    manual = Proposal("state", 7, 3, 1, GLIM_WIDTH + 11, 0, 100, 90, 10)
    candidate = apply_proposal(model, manual)
    changed_rows = sum(int(a != b) for a, b in zip(model.state_rows, candidate.state_rows))
    if changed_rows != 1 or candidate.state_rows[7] != tuple(sorted(((GLIM_WIDTH + 7, 1), (3, 1), (GLIM_WIDTH + 11, 0)))):
        raise ProbeError("ADD2 isolation mismatch")
    permutation = list(range(GLIM_WIDTH))
    rng.shuffle(permutation)
    state_comp = rng.getrandbits(GLIM_WIDTH)
    frame_comp = rng.getrandbits(GLIM_WIDTH)
    transformed = transform_model(candidate, permutation, state_comp, frame_comp)
    for _ in range(256):
        old_s = rng.getrandbits(GLIM_WIDTH)
        old_x = rng.getrandbits(GLIM_WIDTH)
        old_next, old_odds = step(candidate, old_s, old_x)
        new_s = transform_frame(old_s, permutation, state_comp)
        new_x = transform_frame(old_x, permutation, frame_comp)
        new_next, new_odds = step(transformed, new_s, new_x)
        if new_next != transform_frame(old_next, permutation, state_comp):
            raise ProbeError("coordinate conjugacy mismatch")
        for new_bit, old_bit in enumerate(permutation):
            expected = old_odds[int(old_bit)]
            if (frame_comp >> new_bit) & 1:
                expected = (expected[1], expected[0])
            if new_odds[new_bit] != expected:
                raise ProbeError("output odds conjugacy mismatch")
    synthetic: List[Record] = []
    for position in range(64):
        previous = rng.getrandbits(GLIM_WIDTH)
        current = rng.getrandbits(GLIM_WIDTH)
        state, _ = step(candidate, previous, current)
        target = rng.getrandbits(GLIM_WIDTH)
        synthetic.append(Record("D", f"{position:064x}", f"r{position}", 0, previous, current, state, target))
    if propose(synthetic, state_allowed=True) != propose(tuple(reversed(synthetic)), state_allowed=True):
        raise ProbeError("proposal order dependence")
    forward_score = exact_score(synthetic, small_vocab)
    reverse_score = exact_score(tuple(reversed(synthetic)), small_vocab)
    if (forward_score.numerator, forward_score.denominator) != (reverse_score.numerator, reverse_score.denominator):
        raise ProbeError("score order dependence")
    generic_forward = generic_exact_score(candidate, synthetic, small_vocab)
    if (forward_score.numerator, forward_score.denominator) != (generic_forward.numerator, generic_forward.denominator):
        raise ProbeError("fast/generic exact mismatch")
    transformed_records: List[Record] = []
    transformed_vocab = tuple(transform_frame(x, permutation, frame_comp) for x in small_vocab)
    for record in synthetic:
        transformed_records.append(
            Record(
                record.split,
                record.text_hash,
                record.record_id,
                record.offset,
                transform_frame(record.previous_state, permutation, state_comp),
                transform_frame(record.current_frame, permutation, frame_comp),
                transform_frame(record.state, permutation, state_comp),
                transform_frame(record.target_frame, permutation, frame_comp),
            )
        )
    transformed_score = generic_exact_score(transformed, transformed_records, transformed_vocab)
    if (forward_score.numerator, forward_score.denominator) != (transformed_score.numerator, transformed_score.denominator):
        raise ProbeError("probability conjugacy mismatch")
    source = (root / RUNNER_NAME).read_text(encoding="utf-8")
    forbidden = [
        "auto" + "grad",
        "back" + "ward(",
        "opti" + "mizer.",
        "Hard" + "SignSTE",
        "is" + "_gold",
        "101_" + "logits",
    ]
    hits = [token for token in forbidden if token in source]
    if hits:
        raise ProbeError(f"forbidden source tokens {hits}")
    return {
        "packed_scalar_cases": 10_000,
        "initial_cases": 1_000,
        "c256_cases": 39,
        "coordinate_cases": 256,
        "add2_isolated_rows": changed_rows,
        "c5_permutation_cases": VALID_VOCAB,
        "target_free_power_cases": 16,
        "target_free_power_paired_codebook_cases": 8,
        "target_free_projection_cases": len(warmup_power_rows),
        "order_cases": len(synthetic),
        "source_forbidden_hits": hits,
        "passed": True,
    }


def run_official(root: Path) -> Mapping[str, Any]:
    deadline = Deadline(TIME_BUDGET_SECONDS)
    require_file_sha(root / CARD_NAME, CARD_SHA256, "218A card")
    source_expected = (root / SOURCE_SHA_NAME).read_text(encoding="ascii").strip().upper()
    require_file_sha(root / RUNNER_NAME, source_expected, "218A runner")
    tests = selftest(root)
    deadline.check("selftest")
    require_file_sha(DB_PATH, DB_SHA256, "J25 SQLite")
    deadline.check("db_sha")
    codec, codec_audit = load_codec(root)
    c5_codec = matched_permuted_codebook(codec)
    deadline.check("codec")

    d_docs, d_audit = collect_documents(codec, "D", D_POSITIONS)
    e_docs, e_audit = collect_documents(codec, "E", E_POSITIONS)
    a_docs, a_audit = collect_documents(codec, "A", A_POOL_POSITIONS)
    hash_sets = [{x.text_hash for x in docs} for docs in (d_docs, e_docs, a_docs)]
    if (hash_sets[0] & hash_sets[1]) or (hash_sets[0] & hash_sets[2]) or (hash_sets[1] & hash_sets[2]):
        raise ProbeError("D/E/A text_hash overlap")
    deadline.check("data")

    base = initial_model()
    d_base_records = rollout(base, d_docs)
    main_proposal = propose(d_base_records, state_allowed=True)
    if main_proposal.improvement <= 0:
        raise ProbeError("DIRECT_PROPOSAL_ZERO_FAIL")
    main_model, main_e, _, _ = accepted_model(base, main_proposal, e_docs, codec.valid_frames)
    deadline.check("main_E")
    if not main_e["accepted"]:
        return {
            "experiment": EXPERIMENT,
            "verdict": "GLIM3_218A_CUMULATIVE_LINE_BIRTH_FAIL",
            "failed": ["main_E_acceptance"],
            "score_stage": "E_VETO__A_AND_SEMANTIC_LOCKED",
            "selftest": tests,
            "codec": codec_audit,
            "data": {"D": d_audit, "E": e_audit, "A": a_audit},
            "main_E": main_e,
            "elapsed_seconds": deadline.elapsed(),
            "rss_bytes": process_rss_bytes(),
            "progress": {"learning": 32, "inference": 47, "output": 30},
        }

    c0_proposal = propose(d_base_records, state_allowed=False)
    c0_model, c0_e, _, _ = accepted_model(base, c0_proposal, e_docs, codec.valid_frames)
    c5_d = recode_documents(d_docs, c5_codec)
    c5_e_docs = recode_documents(e_docs, c5_codec)
    c5_a_docs = recode_documents(a_docs, c5_codec)
    c5_base_records = rollout(base, c5_d)
    c5_proposal = propose(c5_base_records, state_allowed=True)
    c5_model, c5_e, _, _ = accepted_model(base, c5_proposal, c5_e_docs, c5_codec.valid_frames)
    deadline.check("controls_E")

    selected, donor_keys, a_base_rate = select_a_rows(main_model, d_docs, e_docs, a_docs)
    main_power_pool = records_by_key(rollout_power(main_model, a_docs))
    c0_power_pool = records_by_key(rollout_power(c0_model, a_docs))
    c3_power_pool = records_by_key(rollout_power(base, a_docs))
    c5_power_pool = records_by_key(rollout_power(c5_model, c5_a_docs))
    main_power_rows = choose_records(main_power_pool, selected)
    c0_power_rows = choose_records(c0_power_pool, selected)
    c3_power_rows = choose_records(c3_power_pool, selected)
    c5_power_rows = choose_records(c5_power_pool, selected)
    donor_states = tuple(main_power_pool[donor_keys[x.key]].state for x in selected)
    if any(donor_keys[x.key] == x.key for x in selected):
        raise ProbeError("C1 fixed point")

    oracle_base_states = tuple(record.state for record in c3_power_rows)
    power_normalizer_cache: Dict[Tuple[str, int], int] = {}
    power = {
        "C0_current_only": target_free_one_bit_power_upper(
            oracle_base_states,
            tuple(record.state for record in c0_power_rows),
            codec.valid_frames,
            codec.valid_frames,
            main_proposal.row,
            normalizer_cache=power_normalizer_cache,
        ),
        "C1_state_intervention": target_free_one_bit_power_upper(
            oracle_base_states,
            donor_states,
            codec.valid_frames,
            codec.valid_frames,
            main_proposal.row,
            normalizer_cache=power_normalizer_cache,
        ),
        "C3_unlearned": target_free_one_bit_power_upper(
            oracle_base_states,
            tuple(record.state for record in c3_power_rows),
            codec.valid_frames,
            codec.valid_frames,
            main_proposal.row,
            normalizer_cache=power_normalizer_cache,
        ),
        "C5_permuted_code": target_free_one_bit_power_upper(
            oracle_base_states,
            tuple(record.state for record in c5_power_rows),
            codec.valid_frames,
            c5_codec.valid_frames,
            main_proposal.row,
            normalizer_cache=power_normalizer_cache,
        ),
    }
    failed_power = [name for name, value in power.items() if not value["passed"]]
    if failed_power:
        return {
            "experiment": EXPERIMENT,
            "verdict": "GLIM3_218A_NOT_TESTED_POWER",
            "failed": [f"one_bit_oracle_cannot_beat_{name}_by_1pct" for name in failed_power],
            "score_stage": "TARGET_FREE_POWER_UPPER__ALL_A_SCORES_LOCKED",
            "selftest": tests,
            "codec": codec_audit,
            "data": {"D": d_audit, "E": e_audit, "A": a_audit, "A_base_rate": a_base_rate},
            "main_E": main_e,
            "controls_E": {"C0": c0_e, "C5": c5_e},
            "power": power,
            "elapsed_seconds": deadline.elapsed(),
            "rss_bytes": process_rss_bytes(),
            "progress": {"learning": 32, "inference": 47, "output": 30},
        }
    deadline.check("power")

    main_a_pool = records_by_key(rollout(main_model, a_docs))
    c0_a_pool = records_by_key(rollout(c0_model, a_docs))
    c3_a_pool = records_by_key(rollout(base, a_docs))
    c5_a_pool = records_by_key(rollout(c5_model, c5_a_docs))
    main_rows = choose_records(main_a_pool, selected)
    c0_rows = choose_records(c0_a_pool, selected)
    c3_rows = choose_records(c3_a_pool, selected)
    c5_rows = choose_records(c5_a_pool, selected)
    power_projection_exact = all(
        (full.key, full.previous_state, full.current_frame, full.state)
        == (blind.key, blind.previous_state, blind.current_frame, blind.state)
        for full_rows, blind_rows in (
            (main_rows, main_power_rows),
            (c0_rows, c0_power_rows),
            (c3_rows, c3_power_rows),
            (c5_rows, c5_power_rows),
        )
        for full, blind in zip(full_rows, blind_rows)
    )
    if not power_projection_exact:
        raise ProbeError("PowerRow/full A projection mismatch")
    main_score = exact_score(main_rows, codec.valid_frames)
    c0_score = exact_score(c0_rows, codec.valid_frames)
    c1_score = exact_score(main_rows, codec.valid_frames, override_states=donor_states)
    c3_score = exact_score(c3_rows, codec.valid_frames)
    c5_score = exact_score(c5_rows, c5_codec.valid_frames)
    comparisons = {
        "C0_current_only": one_percent_better(main_score, c0_score),
        "C1_state_intervention": one_percent_better(main_score, c1_score),
        "C3_unlearned": one_percent_better(main_score, c3_score),
        "C5_permuted_code": one_percent_better(main_score, c5_score),
    }
    direct_differences = sum(int(a.state != b) for a, b in zip(main_rows, c3_rows))
    intervention_differences = sum(int(row.state != donor) for row, donor in zip(main_rows, donor_states))
    unique_states = len({x.state for x in main_rows})
    reverted = LineModel(initial_model().state_rows, main_model.output_rows)
    reverted_pool = records_by_key(rollout(reverted, a_docs))
    reverted_rows = choose_records(reverted_pool, selected)
    reverted_score = exact_score(reverted_rows, codec.valid_frames)
    revert_exact = (
        model_sha(reverted) == model_sha(base)
        and all(a.state == b.state and a.target_frame == b.target_frame for a, b in zip(reverted_rows, c3_rows))
        and (reverted_score.numerator, reverted_score.denominator)
        == (c3_score.numerator, c3_score.denominator)
    )
    deadline.check("A_scores")

    semantic = semantic_direct_audit(root, main_model, codec)
    deadline.check("semantic")
    failed: List[str] = []
    if not all(bool(x["passed"]) for x in comparisons.values()):
        failed.extend(name for name, value in comparisons.items() if not value["passed"])
    if direct_differences <= 0:
        failed.append("A_main_vs_unlearned_state_difference")
    if intervention_differences <= 0:
        failed.append("A_state_intervention_difference")
    if unique_states < 2:
        failed.append("A_state_diversity")
    if not revert_exact:
        failed.append("candidate_revert_exact")
    if not semantic["passed"]:
        failed.append("semantic_t_ge_1_direct_activation")
    verdict = (
        "GLIM3_218A_CUMULATIVE_LINE_BIRTH_PASS"
        if not failed
        else "GLIM3_218A_CUMULATIVE_LINE_BIRTH_FAIL"
    )
    progress = (
        {"learning": 35, "inference": 48, "output": 30}
        if not failed
        else {"learning": 32, "inference": 47, "output": 30}
    )
    return {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "failed": failed,
        "score_stage": "A_AND_SEMANTIC_OPENED_AFTER_E_PASS",
        "selftest": tests,
        "integrity": {
            "card_sha256": CARD_SHA256,
            "runner_sha256": source_expected,
            "design_sha256": sha256_file(root / DESIGN_NAME),
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "manifest_file_sha256": MANIFEST_FILE_SHA256,
        },
        "codec": {
            **codec_audit,
            "C5_permuted_codebook_sha256": sha256_bytes(b"".join(struct.pack("<Q", x) for x in c5_codec.id_to_frame)),
            "C5_mapping_logical_bits": VALID_VOCAB * GLIM_WIDTH,
            "C5_bit_statistics_preserved": True,
            "C5_frame_multiset_preserved": True,
        },
        "data": {"D": d_audit, "E": e_audit, "A": a_audit, "A_base_rate": a_base_rate},
        "main_E": main_e,
        "controls_E": {"C0": c0_e, "C5": c5_e},
        "power": power,
        "A": {
            "main": main_score.object(),
            "C0": c0_score.object(),
            "C1": c1_score.object(),
            "C3": c3_score.object(),
            "C5": c5_score.object(),
            "comparisons": comparisons,
            "main_vs_unlearned_state_differences": direct_differences,
            "state_intervention_differences": intervention_differences,
            "unique_states": unique_states,
            "candidate_revert_exact": revert_exact,
            "target_free_power_projection_exact": power_projection_exact,
        },
        "semantic_direct": semantic,
        "elapsed_seconds": deadline.elapsed(),
        "rss_bytes": process_rss_bytes(),
        "progress": progress,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=EXPERIMENT)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--selftest", action="store_true")
    group.add_argument("--official", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    if args.selftest:
        result = selftest(root)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    started = time.perf_counter()
    try:
        result = run_official(root)
    except Exception as exc:
        result = {
            "experiment": EXPERIMENT,
            "verdict": "GLIM3_218A_NOT_TESTED_IMPLEMENTATION_OR_INPUT",
            "failed": [type(exc).__name__],
            "error": str(exc),
            "elapsed_seconds": time.perf_counter() - started,
            "progress": {"learning": 32, "inference": 47, "output": 30},
        }
    result_sha = atomic_write_json(root / RESULT_NAME, result)
    print(json.dumps({"verdict": result["verdict"], "result_sha256": result_sha, "elapsed_seconds": result["elapsed_seconds"]}, ensure_ascii=False, sort_keys=True))
    return 0 if result["verdict"].endswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
