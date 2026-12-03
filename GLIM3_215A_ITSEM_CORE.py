#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 215A 잇셈 자연 예측상태 — 순수 정수 학습핵
======================================================

계보
----
* 114D: 코퍼스의 방향 연결은 이미 있는 사건을 고르는 눈이 될 수 있었다.
* 116B~E: GLIM58 표면 닮음으로 미본 참여자를 빚는 길은 기각됐다.
* 137: exact 사건 장부는 역할 읽기에 강했지만 일반 언어 BPC를 바꾸지 않았다.
* 205~206: 표면 단어쌍 생횟수 흐름은 반복쌍만 회수하고 엄격 미본에서 멎었다.
* 214E~H: 서로 다른 과거를 미래효과로 합치고 가르는 예측상태 원리는
  합성세계에서 살아남았지만 자연문 성능은 아직 0%p였다.
* 215A REV6: 경계 없는 GLIM58 접미문맥을 발견자료 D의 116비트 미래지문으로만
  후보화하고, 독립 증거자료 E에서 실제 정수 KT 부호를 아낀 묶음만 승인한다.

이 파일의 범위
--------------
* 경계 없는 GLIM58 접미문맥 길이 1..8의 SpaceSaving 511칸/길이
* D 동결목록 exact 재계수와 116비트 미래지문
* E suffix별/후보군별 KT-rounded 선차비용과 승인 합침
* 동결 상태조회와 id0을 뺀 2,560-way exact 양의 정수가중치
* 16 MiB 논리상한, canonical 직렬화, bit/state 재명명 자기시험

이 파일이 하지 않는 일
----------------------
DB 읽기, BPC·NLL·log 계산, GLIM3 101 결합, 의미 금고 채점, 생성, float 학습,
역전파, optimizer. 문자 ID는 전달받은 GLIM58 전단사표의 exact 역주소로만
쓴다. GLIM58 해밍거리를 뜻으로 사용하지 않는다.

실행
----
    python GLIM3_215A_ITSEM_CORE.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import subprocess
import struct
import sys
import tempfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


CARD_NAME = "GLIM3_215A_선차뜻몫기_자연예측상태_실험카드.md"
CARD_SHA256 = "75F5378A5CCE53EA0BB7C31FDBB8F3B5FDC68FCFF096EA47E3D794818435F233"
FORMAT_MAGIC = b"GLIM215AITSEM\x00\x00\x00"
FORMAT_VERSION = 1

GLIM_WIDTH = 58
MAX_CONTEXT = 8
SPACESAVING_CAPACITY = 511
MAX_SUFFIXES = MAX_CONTEXT * SPACESAVING_CAPACITY  # 4,088
MAX_STATES = 4_096
MIN_D_SUPPORT = 32
MIN_E_MEMBER_SUPPORT = 16
VOCAB_ROWS = 2_561
UNK_ID = 0
VALID_ID_START = 1
VALID_VOCAB = 2_560
PERSISTENT_LIMIT = 16 << 20
WORKING_LIMIT = 16 << 20

UINT16_MAX = (1 << 16) - 1
UINT32_MAX = (1 << 32) - 1
UINT64_MAX = (1 << 64) - 1
FRAME_MASK = (1 << GLIM_WIDTH) - 1

PHASE_DISCOVERY_OFFER = "D_OFFER"
PHASE_DISCOVERY_RECOUNT = "D_RECOUNT"
PHASE_EVIDENCE = "E_EVIDENCE"
PHASE_FINAL = "FINAL"


class ItsemError(RuntimeError):
    """잇셈 판을 무효로 만드는 고정상한·순서·무결성 오류."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest().upper()


def _checked_u32(value: int, name: str) -> int:
    if not 0 <= int(value) <= UINT32_MAX:
        raise ItsemError(f"uint32 overflow: {name}={value}")
    return int(value)


def _checked_add_u32(value: int, delta: int, name: str) -> int:
    return _checked_u32(int(value) + int(delta), name)


def _checked_add_u64(value: int, delta: int, name: str) -> int:
    result = int(value) + int(delta)
    if not 0 <= result <= UINT64_MAX:
        raise ItsemError(f"uint64 overflow: {name}={result}")
    return result


def _validate_frame(frame: int) -> int:
    value = int(frame)
    if not 0 <= value <= FRAME_MASK:
        raise ItsemError(f"GLIM58 범위 밖 글몸: {value}")
    return value


def _frame_bits(frame: int) -> Iterator[int]:
    value = _validate_frame(frame)
    for bit in range(GLIM_WIDTH):
        yield (value >> bit) & 1


def _permute_frame(frame: int, permutation: Sequence[int]) -> int:
    """새 bit i가 옛 bit permutation[i]가 되게 전단사 재명명한다."""
    if tuple(sorted(int(x) for x in permutation)) != tuple(range(GLIM_WIDTH)):
        raise ItsemError("GLIM58 bit permutation must be a bijection")
    source = _validate_frame(frame)
    result = 0
    for new_bit, old_bit in enumerate(permutation):
        result |= ((source >> int(old_bit)) & 1) << new_bit
    return result


def kt_rounded_bit_cost(n0: int, n1: int, observed_bit: int) -> int:
    """REV6에 봉인된 log 없는 KT 올림 부호비."""
    zero = _checked_u32(n0, "kt_n0")
    one = _checked_u32(n1, "kt_n1")
    y = int(observed_bit)
    if y not in (0, 1):
        raise ItsemError("KT observed bit must be 0 or 1")
    num = 2 * (one if y else zero) + 1
    den = 2 * (zero + one) + 2
    ceil_div = (den + num - 1) // num
    return (ceil_div - 1).bit_length()


@dataclass
class BitPredictor:
    """58개 독립 bit의 0/1 uint32 횟수와 uint64 선차비용."""

    zeros: List[int] = field(default_factory=lambda: [0] * GLIM_WIDTH)
    ones: List[int] = field(default_factory=lambda: [0] * GLIM_WIDTH)
    support: int = 0
    cost: int = 0

    def __post_init__(self) -> None:
        if len(self.zeros) != GLIM_WIDTH or len(self.ones) != GLIM_WIDTH:
            raise ItsemError("bit predictor width mismatch")
        self.zeros = [_checked_u32(x, "predictor_zero") for x in self.zeros]
        self.ones = [_checked_u32(x, "predictor_one") for x in self.ones]
        self.support = _checked_u32(self.support, "predictor_support")
        if not 0 <= int(self.cost) <= UINT64_MAX:
            raise ItsemError("predictor cost overflow")
        self.cost = int(self.cost)

    def prospective_cost(self, frame: int) -> int:
        total = 0
        for bit, y in enumerate(_frame_bits(frame)):
            total += kt_rounded_bit_cost(self.zeros[bit], self.ones[bit], y)
        return total

    def observe(self, frame: int, *, charge: bool) -> int:
        value = _validate_frame(frame)
        charged = self.prospective_cost(value) if charge else 0
        if charge:
            self.cost = _checked_add_u64(self.cost, charged, "predictor_cost")
        for bit, y in enumerate(_frame_bits(value)):
            if y:
                self.ones[bit] = _checked_add_u32(self.ones[bit], 1, "predictor_one")
            else:
                self.zeros[bit] = _checked_add_u32(self.zeros[bit], 1, "predictor_zero")
        self.support = _checked_add_u32(self.support, 1, "predictor_support")
        return charged

    def exact_weight(self, frame: int) -> int:
        weight = 1
        for bit, y in enumerate(_frame_bits(frame)):
            count = self.ones[bit] if y else self.zeros[bit]
            weight *= 2 * count + 1
        return weight

    def permute_bits(self, permutation: Sequence[int]) -> "BitPredictor":
        if tuple(sorted(int(x) for x in permutation)) != tuple(range(GLIM_WIDTH)):
            raise ItsemError("predictor bit permutation must be bijective")
        return BitPredictor(
            zeros=[self.zeros[int(old)] for old in permutation],
            ones=[self.ones[int(old)] for old in permutation],
            support=self.support,
            cost=self.cost,
        )


@dataclass
class _SpaceSavingEntry:
    count: int
    error: int
    version: int


class _ReverseSuffix:
    """heap 동률에서 unsigned 사전순으로 가장 큰 suffix가 먼저 나오게 한다."""

    __slots__ = ("suffix",)

    def __init__(self, suffix: Tuple[int, ...]) -> None:
        self.suffix = suffix

    def __lt__(self, other: "_ReverseSuffix") -> bool:
        return self.suffix > other.suffix


class SpaceSavingTable:
    """REV6의 고정 511칸 SpaceSaving 한 문맥길이 표."""

    def __init__(self, length: int, capacity: int = SPACESAVING_CAPACITY) -> None:
        if not 1 <= int(length) <= MAX_CONTEXT:
            raise ItsemError("invalid suffix length")
        if int(capacity) <= 0:
            raise ItsemError("invalid SpaceSaving capacity")
        self.length = int(length)
        self.capacity = int(capacity)
        self.entries: Dict[Tuple[int, ...], _SpaceSavingEntry] = {}
        self._heap: List[Tuple[int, _ReverseSuffix, int]] = []

    def _push(self, suffix: Tuple[int, ...], entry: _SpaceSavingEntry) -> None:
        heapq.heappush(self._heap, (entry.count, _ReverseSuffix(suffix), entry.version))
        if len(self._heap) > 2 * self.capacity:
            # lazy stale node가 입력길이를 따라 자라는 일을 막는다. live 칸만 재건한다.
            self._heap = [
                (live.count, _ReverseSuffix(key), live.version)
                for key, live in self.entries.items()
            ]
            heapq.heapify(self._heap)

    def _victim(self) -> Tuple[Tuple[int, ...], _SpaceSavingEntry]:
        while self._heap:
            count, reverse, version = heapq.heappop(self._heap)
            suffix = reverse.suffix
            current = self.entries.get(suffix)
            if current is not None and current.count == count and current.version == version:
                return suffix, current
        raise ItsemError("SpaceSaving heap lost its live entry")

    def offer(self, suffix: Sequence[int]) -> None:
        key = tuple(_validate_frame(x) for x in suffix)
        if len(key) != self.length:
            raise ItsemError("SpaceSaving suffix length mismatch")
        current = self.entries.get(key)
        if current is not None:
            # SpaceSaving 근사횟수만 REV6 명시대로 uint32 최댓값에서 포화한다.
            current.count = min(current.count + 1, UINT32_MAX)
            current.version = _checked_add_u32(current.version, 1, "spacesaving_version")
            self._push(key, current)
            return
        if len(self.entries) < self.capacity:
            entry = _SpaceSavingEntry(count=1, error=0, version=0)
            self.entries[key] = entry
            self._push(key, entry)
            return
        victim_key, victim = self._victim()
        del self.entries[victim_key]
        replacement_count = min(victim.count + 1, UINT32_MAX)
        replacement = _SpaceSavingEntry(
            count=replacement_count,
            error=victim.count,
            version=0,
        )
        self.entries[key] = replacement
        self._push(key, replacement)

    def frozen_keys(self) -> Tuple[Tuple[int, ...], ...]:
        return tuple(sorted(self.entries))


@dataclass
class DiscoveryCount:
    support: int = 0
    zeros: List[int] = field(default_factory=lambda: [0] * GLIM_WIDTH)
    ones: List[int] = field(default_factory=lambda: [0] * GLIM_WIDTH)

    def observe(self, frame: int) -> None:
        self.support = _checked_add_u32(self.support, 1, "D_support")
        for bit, y in enumerate(_frame_bits(frame)):
            if y:
                self.ones[bit] = _checked_add_u32(self.ones[bit], 1, "D_one")
            else:
                self.zeros[bit] = _checked_add_u32(self.zeros[bit], 1, "D_zero")

    def fingerprint116(self) -> bytes:
        if self.support < MIN_D_SUPPORT:
            raise ItsemError("fingerprint requested below D support gate")
        # 학습 중 Python 큰정수를 금지하므로 116유효비트+끝 pad4를 15바이트로 싼다.
        fingerprint = bytearray(15)
        for bit in range(GLIM_WIDTH):
            shifted = (self.ones[bit] + 1) << 15
            if shifted > UINT64_MAX:
                raise ItsemError("D q15 uint64 overflow")
            _q15 = shifted // (self.support + 2)
            if not 0 <= _q15 <= (1 << 15):
                raise ItsemError("D q15 range mismatch")
            bucket = min(3, (4 * (self.ones[bit] + 1)) // (self.support + 2))
            offset = bit * 2
            byte_index = offset // 8
            shift = 6 - (offset % 8)
            fingerprint[byte_index] |= int(bucket) << shift
        if fingerprint[-1] & 0x0F:
            raise ItsemError("116-bit fingerprint padding mismatch")
        return bytes(fingerprint)


@dataclass(frozen=True)
class FrozenState:
    predictor: BitPredictor
    member_count: int
    approved_merge: bool


def _iter_suffixes_before(history: deque[int]) -> Iterator[Tuple[int, Tuple[int, ...]]]:
    values = tuple(history)
    upto = min(MAX_CONTEXT, len(values))
    for length in range(1, upto + 1):
        yield length, values[-length:]


class ItsemCore:
    """REV6 잇셈의 D 발견, E 증거, 최종 상태방출을 한정한 정수 핵."""

    def __init__(self, vocab_frames: Sequence[int]) -> None:
        frames = tuple(_validate_frame(x) for x in vocab_frames)
        if len(frames) != VOCAB_ROWS:
            raise ItsemError(f"checkpoint vocabulary must contain exactly {VOCAB_ROWS} rows")
        if len(set(frames)) != len(frames):
            raise ItsemError("GLIM58 vocabulary is not bijective")
        self.vocab_frames: Tuple[int, ...] = frames
        self.valid_frames: Tuple[int, ...] = frames[VALID_ID_START:]
        if len(self.valid_frames) != VALID_VOCAB:
            raise ItsemError("valid GLIM58 vocabulary row count mismatch")
        self.frame_to_token: Dict[int, int] = {
            frame: index for index, frame in enumerate(frames) if index != UNK_ID
        }
        self.vocab_sha256 = _sha256_bytes(b"".join(struct.pack("<Q", x) for x in frames))

        self.phase = PHASE_DISCOVERY_OFFER
        self.offer_tables = {
            length: SpaceSavingTable(length) for length in range(1, MAX_CONTEXT + 1)
        }
        self.frozen_suffixes: Tuple[Tuple[int, ...], ...] = ()
        self.frozen_by_length: Dict[int, set[Tuple[int, ...]]] = {}
        self.discovery_counts: Dict[Tuple[int, ...], DiscoveryCount] = {}

        self.survivors: Tuple[Tuple[int, ...], ...] = ()
        self.fingerprint_by_suffix: Dict[Tuple[int, ...], bytes] = {}
        self.candidate_groups: Dict[bytes, Tuple[Tuple[int, ...], ...]] = {}
        self.suffix_predictors: Dict[Tuple[int, ...], BitPredictor] = {}
        self.group_predictors: Dict[bytes, BitPredictor] = {}
        self.root_predictor = BitPredictor()

        self.suffix_to_state: Dict[Tuple[int, ...], int] = {}
        self.states: List[FrozenState] = []
        self.root_state_id = 0
        self.audit: Dict[str, Any] = {
            "card_revision": 6,
            "card_sha256": CARD_SHA256,
            "memory_full": False,
            "documents": {"D_offer": 0, "D_recount": 0, "E": 0},
            "frames": {"D_offer": 0, "D_recount": 0, "E": 0},
        }
        self._d_offer_stream_hash = hashlib.sha256()
        self._d_recount_stream_hash = hashlib.sha256()
        self._runtime_history: deque[int] = deque(maxlen=MAX_CONTEXT)

    # -------------------------- D 발견 첫 통과 --------------------------

    def discover_offer_document(self, frames: Iterable[int]) -> None:
        if self.phase != PHASE_DISCOVERY_OFFER:
            raise ItsemError("D offer called outside D_OFFER phase")
        history: deque[int] = deque(maxlen=MAX_CONTEXT)
        seen = 0
        document_hash = hashlib.sha256()
        for raw in frames:
            frame = self._require_vocab_frame(raw)
            document_hash.update(struct.pack("<Q", frame))
            for length, suffix in _iter_suffixes_before(history):
                self.offer_tables[length].offer(suffix)
            history.append(frame)
            seen += 1
        self._d_offer_stream_hash.update(struct.pack("<Q", seen))
        self._d_offer_stream_hash.update(document_hash.digest())
        self.audit["documents"]["D_offer"] += 1
        self.audit["frames"]["D_offer"] += seen
        self._check_working_limit()

    def freeze_candidates(self) -> None:
        if self.phase != PHASE_DISCOVERY_OFFER:
            raise ItsemError("freeze_candidates phase mismatch")
        keys: List[Tuple[int, ...]] = []
        by_length: Dict[int, set[Tuple[int, ...]]] = {}
        for length in range(1, MAX_CONTEXT + 1):
            frozen = self.offer_tables[length].frozen_keys()
            by_length[length] = set(frozen)
            keys.extend(frozen)
        if len(keys) > MAX_SUFFIXES:
            raise ItsemError("frozen suffix cap exceeded")
        self.frozen_suffixes = tuple(sorted(keys, key=lambda x: (len(x), x)))
        self.frozen_by_length = by_length
        self.discovery_counts = {suffix: DiscoveryCount() for suffix in self.frozen_suffixes}
        self.offer_tables = {}
        self.phase = PHASE_DISCOVERY_RECOUNT
        self.audit["D_frozen_suffixes"] = len(self.frozen_suffixes)
        self._check_working_limit()

    # -------------------------- D 발견 exact 재계수 --------------------------

    def discover_recount_document(self, frames: Iterable[int]) -> None:
        if self.phase != PHASE_DISCOVERY_RECOUNT:
            raise ItsemError("D recount called outside D_RECOUNT phase")
        history: deque[int] = deque(maxlen=MAX_CONTEXT)
        seen = 0
        document_hash = hashlib.sha256()
        for raw in frames:
            frame = self._require_vocab_frame(raw)
            document_hash.update(struct.pack("<Q", frame))
            for length, suffix in _iter_suffixes_before(history):
                if suffix in self.frozen_by_length.get(length, ()):
                    self.discovery_counts[suffix].observe(frame)
            history.append(frame)
            seen += 1
        self._d_recount_stream_hash.update(struct.pack("<Q", seen))
        self._d_recount_stream_hash.update(document_hash.digest())
        self.audit["documents"]["D_recount"] += 1
        self.audit["frames"]["D_recount"] += seen
        self._check_working_limit()

    def finish_discovery(self) -> None:
        if self.phase != PHASE_DISCOVERY_RECOUNT:
            raise ItsemError("finish_discovery phase mismatch")
        offer_digest = self._d_offer_stream_hash.hexdigest().upper()
        recount_digest = self._d_recount_stream_hash.hexdigest().upper()
        if (
            offer_digest != recount_digest
            or self.audit["documents"]["D_offer"] != self.audit["documents"]["D_recount"]
            or self.audit["frames"]["D_offer"] != self.audit["frames"]["D_recount"]
        ):
            raise ItsemError("D two-pass stream/order mismatch")
        self.audit["D_stream_sha256"] = offer_digest
        survivors: List[Tuple[int, ...]] = []
        fingerprints: Dict[Tuple[int, ...], bytes] = {}
        grouped: Dict[bytes, List[Tuple[int, ...]]] = {}
        for suffix in self.frozen_suffixes:
            counts = self.discovery_counts[suffix]
            if counts.support < MIN_D_SUPPORT:
                continue
            fingerprint = counts.fingerprint116()
            survivors.append(suffix)
            fingerprints[suffix] = fingerprint
            grouped.setdefault(fingerprint, []).append(suffix)

        self.survivors = tuple(sorted(survivors, key=lambda x: (len(x), x)))
        if len(self.survivors) > MAX_SUFFIXES:
            raise ItsemError("survivor suffix cap exceeded")
        self.fingerprint_by_suffix = fingerprints
        self.candidate_groups = {
            fingerprint: tuple(sorted(members, key=lambda x: (len(x), x)))
            for fingerprint, members in sorted(grouped.items())
            if len(members) >= 2
        }
        self.suffix_predictors = {suffix: BitPredictor() for suffix in self.survivors}
        self.group_predictors = {
            fingerprint: BitPredictor() for fingerprint in self.candidate_groups
        }
        self.root_predictor = BitPredictor()

        # D 횟수는 후보 제안에만 썼으므로 E가 열리기 전에 지운다.
        self.discovery_counts = {}
        self.frozen_suffixes = ()
        self.frozen_by_length = {
            length: {s for s in self.survivors if len(s) == length}
            for length in range(1, MAX_CONTEXT + 1)
        }
        self.phase = PHASE_EVIDENCE
        self.audit["D_survivors"] = len(self.survivors)
        self.audit["D_candidate_groups"] = len(self.candidate_groups)
        self.audit["D_candidate_suffixes"] = sum(len(x) for x in self.candidate_groups.values())
        self._check_working_limit()

    # -------------------------- E 독립 선차 증거 --------------------------

    def _longest_survivor(self, history: deque[int]) -> Optional[Tuple[int, ...]]:
        values = tuple(history)
        for length in range(min(MAX_CONTEXT, len(values)), 0, -1):
            suffix = values[-length:]
            if suffix in self.frozen_by_length.get(length, ()):
                return suffix
        return None

    def evidence_document(self, frames: Iterable[int]) -> None:
        if self.phase != PHASE_EVIDENCE:
            raise ItsemError("E evidence called outside E_EVIDENCE phase")
        history: deque[int] = deque(maxlen=MAX_CONTEXT)
        seen = 0
        for raw in frames:
            frame = self._require_vocab_frame(raw)
            suffix = self._longest_survivor(history)

            # root는 E 전역 방출행이다. 비용은 승격판정에 쓰지 않는다.
            self.root_predictor.observe(frame, charge=False)
            if suffix is not None:
                self.suffix_predictors[suffix].observe(frame, charge=True)
                fingerprint = self.fingerprint_by_suffix[suffix]
                pooled = self.group_predictors.get(fingerprint)
                if pooled is not None:
                    pooled.observe(frame, charge=True)
            history.append(frame)
            seen += 1
        self.audit["documents"]["E"] += 1
        self.audit["frames"]["E"] += seen
        self._check_working_limit()

    def finish_evidence(self) -> None:
        if self.phase != PHASE_EVIDENCE:
            raise ItsemError("finish_evidence phase mismatch")

        approved_by_fingerprint: Dict[bytes, bool] = {}
        group_rows_hash = hashlib.sha256()
        approved_group_count = 0
        approved_suffix_count = 0
        for fingerprint, members in sorted(self.candidate_groups.items()):
            separate_cost = 0
            member_supports: List[int] = []
            for suffix in members:
                predictor = self.suffix_predictors[suffix]
                separate_cost = _checked_add_u64(
                    separate_cost, predictor.cost, "group_separate_cost"
                )
                member_supports.append(predictor.support)
            pooled = self.group_predictors[fingerprint]
            gain = int(separate_cost) - int(pooled.cost)
            if not -(1 << 63) <= gain < (1 << 63):
                raise ItsemError("candidate group signed gain overflow")
            approved = all(x >= MIN_E_MEMBER_SUPPORT for x in member_supports) and gain > 0
            approved_by_fingerprint[fingerprint] = approved
            if approved:
                approved_group_count += 1
                approved_suffix_count += len(members)
            # 상세행은 입력길이 독립 고정폭으로 해시하고 영구 Python dict 목록은 두지 않는다.
            group_rows_hash.update(
                fingerprint
                + struct.pack(
                    "<HIQQqB",
                    len(members),
                    min(member_supports) if member_supports else 0,
                    separate_cost,
                    pooled.cost,
                    gain,
                    int(approved),
                )
            )

        states: List[FrozenState] = [
            FrozenState(self.root_predictor, member_count=0, approved_merge=False)
        ]
        suffix_to_state: Dict[Tuple[int, ...], int] = {}

        # 승인군을 지문 정렬로 먼저 번호 매겨 동일 실행의 상태명이 고정된다.
        for fingerprint, members in sorted(self.candidate_groups.items()):
            if not approved_by_fingerprint[fingerprint]:
                continue
            state_id = len(states)
            states.append(
                FrozenState(
                    self.group_predictors[fingerprint],
                    member_count=len(members),
                    approved_merge=True,
                )
            )
            for suffix in members:
                suffix_to_state[suffix] = state_id

        # 승인되지 않은 후보와 원래 singleton은 각자 자기 E 방출행을 쓴다.
        for suffix in self.survivors:
            if suffix in suffix_to_state:
                continue
            state_id = len(states)
            states.append(
                FrozenState(
                    self.suffix_predictors[suffix],
                    member_count=1,
                    approved_merge=False,
                )
            )
            suffix_to_state[suffix] = state_id

        if len(states) > MAX_STATES:
            self.audit["memory_full"] = True
            raise ItsemError(f"MEMORY_FULL: states={len(states)}>{MAX_STATES}")

        self.states = states
        self.suffix_to_state = suffix_to_state
        self.root_state_id = 0
        self.phase = PHASE_FINAL
        self.audit["E_group_rows_sha256"] = group_rows_hash.hexdigest().upper()
        self.audit["approved_groups"] = approved_group_count
        self.audit["approved_suffixes"] = approved_suffix_count
        self.audit["state_count"] = len(states)
        self.audit["suffix_count"] = len(self.survivors)

        # 최종 추론에 불필요한 E 분리표와 후보표는 지운다.
        self.suffix_predictors = {}
        self.group_predictors = {}
        self.candidate_groups = {}
        self.fingerprint_by_suffix = {}
        self.root_predictor = BitPredictor()
        self.reset_runtime()
        self._check_working_limit()
        self._check_persistent_limit()

    # -------------------------- 동결 상태조회·방출 --------------------------

    def reset_runtime(self) -> None:
        self._runtime_history = deque(maxlen=MAX_CONTEXT)

    def current_state_id(self) -> int:
        self._require_final()
        suffix = self._longest_survivor(self._runtime_history)
        return self.root_state_id if suffix is None else self.suffix_to_state[suffix]

    def advance(self, frame: int) -> int:
        self._require_final()
        value = self._require_vocab_frame(frame)
        self._runtime_history.append(value)
        return self.current_state_id()

    def state_for_context(self, frames: Sequence[int]) -> int:
        self._require_final()
        history: deque[int] = deque(maxlen=MAX_CONTEXT)
        for raw in frames:
            history.append(self._require_vocab_frame(raw))
        suffix = self._longest_survivor(history)
        return self.root_state_id if suffix is None else self.suffix_to_state[suffix]

    def state_member_count(self, state_id: int) -> int:
        state = self._state(state_id)
        return int(state.member_count)

    def exact_weight(self, state_id: int, frame: int) -> int:
        return self._state(state_id).predictor.exact_weight(self._require_vocab_frame(frame))

    def exact_weights(
        self, state_id: int, *, chunk_size: int = 256
    ) -> Tuple[Tuple[int, ...], int, int]:
        """id0을 뺀 2,560-way 양의 정수가중치, 합, 최대 곱 논리폭을 반환한다."""
        self._require_final()
        if int(chunk_size) != 256:
            raise ItsemError("REV6 vocabulary chunk_size is fixed at 256")
        predictor = self._state(state_id).predictor
        weights: List[int] = []
        total = 0
        max_bits = 0
        for start in range(0, len(self.valid_frames), chunk_size):
            for frame in self.valid_frames[start : start + chunk_size]:
                weight = predictor.exact_weight(frame)
                if weight <= 0:
                    raise ItsemError("non-positive exact vocabulary weight")
                weights.append(weight)
                total += weight
                max_bits = max(max_bits, weight.bit_length())
        if len(weights) != VALID_VOCAB or total <= 0:
            raise ItsemError("2,560-way normalization failure")
        return tuple(weights), total, max_bits

    # -------------------------- 메모리 원장 --------------------------

    def logical_working_ledger(self) -> Dict[str, int]:
        """공유 Python 참조도 독립 고정폭 레코드처럼 보수적으로 센 항목별 원장."""
        offer_entry_bytes = 0
        offer_heap_bytes = 0
        for table in self.offer_tables.values():
            for suffix in table.entries:
                offer_entry_bytes += 1 + 8 * len(suffix) + 4 + 4 + 4
            for _count, reverse, _version in table._heap:
                offer_heap_bytes += 1 + 8 * len(reverse.suffix) + 4 + 4

        frozen_list_bytes = sum(1 + 8 * len(s) for s in self.frozen_suffixes)
        frozen_index_bytes = sum(
            1 + 8 * len(suffix)
            for values in self.frozen_by_length.values()
            for suffix in values
        )
        discovery_bytes = sum(
            1 + 8 * len(suffix) + 4 + GLIM_WIDTH * 2 * 4
            for suffix in self.discovery_counts
        )
        survivor_bytes = sum(1 + 8 * len(s) for s in self.survivors)
        fingerprint_bytes = sum(
            1 + 8 * len(suffix) + 15 for suffix in self.fingerprint_by_suffix
        )
        group_membership_bytes = sum(
            15 + 2 + sum(1 + 8 * len(suffix) for suffix in members)
            for members in self.candidate_groups.values()
        )
        predictor_fixed = 4 + 8 + GLIM_WIDTH * 2 * 4
        suffix_predictor_bytes = sum(
            1 + 8 * len(suffix) + predictor_fixed for suffix in self.suffix_predictors
        )
        group_predictor_bytes = len(self.group_predictors) * (15 + predictor_fixed)
        root_predictor_bytes = predictor_fixed
        state_bytes = len(self.states) * (2 + 1 + predictor_fixed)
        mapping_bytes = sum(1 + 8 * len(s) + 2 for s in self.suffix_to_state)
        return {
            "vocab_rows": 8 * len(self.vocab_frames),
            # 아래 둘은 vocab_rows와 Python 객체를 공유하지만 카드가 요구한
            # 보수적 논리원장에서는 독립 고정폭 사본처럼 전액 계산한다.
            "valid_vocab_rows": 8 * len(self.valid_frames),
            "frame_to_token_map": (8 + 2) * len(self.frame_to_token),
            "vocab_sha256": 32,
            "offer_table_headers": 32 * len(self.offer_tables),
            "offer_entries": offer_entry_bytes,
            "offer_lazy_heap": offer_heap_bytes,
            "frozen_suffix_list": frozen_list_bytes,
            "frozen_length_index": frozen_index_bytes,
            "D_exact_records": discovery_bytes,
            "survivor_keys": survivor_bytes,
            "fingerprint_map": fingerprint_bytes,
            "candidate_membership": group_membership_bytes,
            "E_suffix_predictors": suffix_predictor_bytes,
            "E_group_predictors": group_predictor_bytes,
            "E_root_predictor": root_predictor_bytes,
            "final_states": state_bytes,
            "final_suffix_mapping": mapping_bytes,
            "D_stream_hashes": 64,
            "runtime_context": MAX_CONTEXT * 8,
            "audit_reserve": 4_096,
        }

    def logical_working_bytes(self) -> int:
        return sum(self.logical_working_ledger().values())

    def logical_persistent_bytes(self) -> int:
        self._require_final()
        return len(self.serialize())

    def _check_working_limit(self) -> None:
        ledger = self.logical_working_ledger()
        size = sum(ledger.values())
        self.audit["logical_working_ledger"] = ledger
        self.audit["logical_working_bytes"] = size
        if size > WORKING_LIMIT:
            self.audit["memory_full"] = True
            raise ItsemError(f"MEMORY_FULL: logical_working_bytes={size}")

    def _check_persistent_limit(self) -> None:
        size = len(self.serialize())
        self.audit["checkpoint_bytes"] = size
        if size > PERSISTENT_LIMIT:
            self.audit["memory_full"] = True
            raise ItsemError(f"MEMORY_FULL: checkpoint_bytes={size}")

    # -------------------------- canonical 직렬화 --------------------------

    def _audit_for_checkpoint(self) -> Dict[str, Any]:
        # 상태번호 변환 뒤에도 canonical 검사가 흔들리지 않는 실행독립 항목만 남긴다.
        keys = (
            "card_revision",
            "card_sha256",
            "memory_full",
            "documents",
            "frames",
            "D_frozen_suffixes",
            "D_survivors",
            "D_candidate_groups",
            "D_candidate_suffixes",
            "D_stream_sha256",
            "E_group_rows_sha256",
            "approved_groups",
            "approved_suffixes",
            "state_count",
            "suffix_count",
            "logical_working_ledger",
            "logical_working_bytes",
        )
        return {key: self.audit[key] for key in keys if key in self.audit}

    def serialize(self) -> bytes:
        self._require_final()
        if len(self.states) > MAX_STATES or len(self.suffix_to_state) > MAX_SUFFIXES:
            raise ItsemError("checkpoint cardinality exceeds REV6 cap")

        parts: List[bytes] = [FORMAT_MAGIC]
        parts.append(struct.pack("<H", FORMAT_VERSION))
        parts.append(bytes.fromhex(CARD_SHA256))
        parts.append(
            struct.pack(
                "<BBBBHHHHI",
                GLIM_WIDTH,
                MAX_CONTEXT,
                0,
                0,
                SPACESAVING_CAPACITY,
                MIN_D_SUPPORT,
                MIN_E_MEMBER_SUPPORT,
                len(self.vocab_frames),
                len(self.states),
            )
        )
        parts.append(struct.pack("<HH", len(self.suffix_to_state), self.root_state_id))
        for frame in self.vocab_frames:
            parts.append(struct.pack("<Q", frame))

        for state in self.states:
            predictor = state.predictor
            flags = 1 if state.approved_merge else 0
            parts.append(struct.pack("<HBIQ", state.member_count, flags, predictor.support, predictor.cost))
            for bit in range(GLIM_WIDTH):
                parts.append(struct.pack("<II", predictor.zeros[bit], predictor.ones[bit]))

        for suffix, state_id in sorted(self.suffix_to_state.items(), key=lambda x: (len(x[0]), x[0])):
            parts.append(struct.pack("<BH", len(suffix), state_id))
            for frame in suffix:
                parts.append(struct.pack("<Q", frame))

        audit_bytes = json.dumps(
            self._audit_for_checkpoint(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        parts.append(struct.pack("<I", len(audit_bytes)))
        parts.append(audit_bytes)
        body = b"".join(parts)
        payload = body + hashlib.sha256(body).digest()
        if len(payload) > PERSISTENT_LIMIT:
            raise ItsemError(f"MEMORY_FULL: checkpoint_bytes={len(payload)}")
        return payload

    def save(self, path: Path | str) -> None:
        Path(path).write_bytes(self.serialize())

    @classmethod
    def load(cls, source: bytes | bytearray | memoryview | Path | str) -> "ItsemCore":
        payload = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
        if len(payload) < len(FORMAT_MAGIC) + 2 + 32 + 32:
            raise ItsemError("checkpoint too short")
        body, digest = payload[:-32], payload[-32:]
        if hashlib.sha256(body).digest() != digest:
            raise ItsemError("checkpoint SHA mismatch")
        cursor = 0

        def take(size: int) -> bytes:
            nonlocal cursor
            end = cursor + int(size)
            if end > len(body):
                raise ItsemError("checkpoint truncated")
            chunk = body[cursor:end]
            cursor = end
            return chunk

        if take(len(FORMAT_MAGIC)) != FORMAT_MAGIC:
            raise ItsemError("checkpoint magic mismatch")
        (version,) = struct.unpack("<H", take(2))
        if version != FORMAT_VERSION:
            raise ItsemError("checkpoint version mismatch")
        if take(32).hex().upper() != CARD_SHA256:
            raise ItsemError("checkpoint card SHA mismatch")
        values = struct.unpack("<BBBBHHHHI", take(struct.calcsize("<BBBBHHHHI")))
        width, context, reserved0, reserved1, cap, d_min, e_min, vocab_count, state_count = values
        if (
            width != GLIM_WIDTH
            or context != MAX_CONTEXT
            or reserved0 != 0
            or reserved1 != 0
            or cap != SPACESAVING_CAPACITY
            or d_min != MIN_D_SUPPORT
            or e_min != MIN_E_MEMBER_SUPPORT
            or vocab_count != VOCAB_ROWS
            or state_count > MAX_STATES
        ):
            raise ItsemError("checkpoint REV6 constants mismatch")
        suffix_count, root_state_id = struct.unpack("<HH", take(4))
        if suffix_count > MAX_SUFFIXES or root_state_id >= state_count:
            raise ItsemError("checkpoint state/suffix header mismatch")
        vocab = [struct.unpack("<Q", take(8))[0] for _ in range(vocab_count)]
        core = cls(vocab)
        states: List[FrozenState] = []
        state_head_size = struct.calcsize("<HBIQ")
        for _ in range(state_count):
            member_count, flags, support, cost = struct.unpack("<HBIQ", take(state_head_size))
            if flags not in (0, 1):
                raise ItsemError("checkpoint state flag mismatch")
            zeros: List[int] = []
            ones: List[int] = []
            for _bit in range(GLIM_WIDTH):
                zero, one = struct.unpack("<II", take(8))
                zeros.append(zero)
                ones.append(one)
            states.append(
                FrozenState(
                    BitPredictor(zeros=zeros, ones=ones, support=support, cost=cost),
                    member_count=member_count,
                    approved_merge=bool(flags),
                )
            )
        suffix_to_state: Dict[Tuple[int, ...], int] = {}
        for _ in range(suffix_count):
            length, state_id = struct.unpack("<BH", take(3))
            if not 1 <= length <= MAX_CONTEXT or state_id >= state_count:
                raise ItsemError("checkpoint suffix record mismatch")
            suffix = tuple(struct.unpack("<Q", take(8))[0] for _ in range(length))
            if suffix in suffix_to_state:
                raise ItsemError("duplicate checkpoint suffix")
            for frame in suffix:
                if frame not in core.frame_to_token:
                    raise ItsemError("checkpoint suffix outside vocabulary")
            suffix_to_state[suffix] = state_id
        (audit_length,) = struct.unpack("<I", take(4))
        audit = json.loads(take(audit_length).decode("utf-8"))
        if cursor != len(body):
            raise ItsemError("checkpoint trailing body bytes")

        core.phase = PHASE_FINAL
        core.offer_tables = {}
        core.frozen_suffixes = ()
        core.discovery_counts = {}
        core.survivors = tuple(sorted(suffix_to_state, key=lambda x: (len(x), x)))
        core.frozen_by_length = {
            length: {s for s in core.survivors if len(s) == length}
            for length in range(1, MAX_CONTEXT + 1)
        }
        core.fingerprint_by_suffix = {}
        core.candidate_groups = {}
        core.suffix_predictors = {}
        core.group_predictors = {}
        core.states = states
        core.suffix_to_state = suffix_to_state
        core.root_state_id = root_state_id
        core.audit = audit
        core._d_offer_stream_hash = hashlib.sha256()
        core._d_recount_stream_hash = hashlib.sha256()
        core.root_predictor = BitPredictor()
        core.reset_runtime()
        if core.serialize() != payload:
            raise ItsemError("checkpoint is not canonical")
        return core

    # -------------------------- 불변성 변환 --------------------------

    def relabel_bits(self, permutation: Sequence[int]) -> "ItsemCore":
        self._require_final()
        perm = tuple(int(x) for x in permutation)
        if tuple(sorted(perm)) != tuple(range(GLIM_WIDTH)):
            raise ItsemError("bit relabel must be bijective")
        clone = ItsemCore([_permute_frame(x, perm) for x in self.vocab_frames])
        clone.phase = PHASE_FINAL
        clone.states = [
            FrozenState(
                state.predictor.permute_bits(perm),
                member_count=state.member_count,
                approved_merge=state.approved_merge,
            )
            for state in self.states
        ]
        clone.root_state_id = self.root_state_id
        clone.suffix_to_state = {
            tuple(_permute_frame(x, perm) for x in suffix): state_id
            for suffix, state_id in self.suffix_to_state.items()
        }
        clone.survivors = tuple(sorted(clone.suffix_to_state, key=lambda x: (len(x), x)))
        clone.frozen_by_length = {
            length: {s for s in clone.survivors if len(s) == length}
            for length in range(1, MAX_CONTEXT + 1)
        }
        clone.audit = json.loads(json.dumps(self.audit))
        clone.audit["vocab_sha256"] = clone.vocab_sha256
        clone.reset_runtime()
        clone._check_persistent_limit()
        return clone

    def relabel_states(self, permutation: Sequence[int]) -> "ItsemCore":
        self._require_final()
        perm = tuple(int(x) for x in permutation)
        if tuple(sorted(perm)) != tuple(range(len(self.states))):
            raise ItsemError("state relabel must be bijective")
        clone = ItsemCore(self.vocab_frames)
        clone.phase = PHASE_FINAL
        reordered: List[Optional[FrozenState]] = [None] * len(self.states)
        for old_id, state in enumerate(self.states):
            reordered[perm[old_id]] = state
        if any(state is None for state in reordered):
            raise ItsemError("state relabel left an empty slot")
        clone.states = [state for state in reordered if state is not None]
        clone.root_state_id = perm[self.root_state_id]
        clone.suffix_to_state = {
            suffix: perm[state_id] for suffix, state_id in self.suffix_to_state.items()
        }
        clone.survivors = self.survivors
        clone.frozen_by_length = {
            length: set(values) for length, values in self.frozen_by_length.items()
        }
        clone.audit = json.loads(json.dumps(self.audit))
        clone.reset_runtime()
        clone._check_persistent_limit()
        return clone

    # -------------------------- 검사·보조 --------------------------

    def stats(self) -> Dict[str, Any]:
        result = json.loads(json.dumps(self.audit))
        result.update(
            {
                "phase": self.phase,
                "vocab_size": len(self.vocab_frames),
                "vocab_sha256": self.vocab_sha256,
                "surviving_suffixes": len(self.survivors),
                "states": len(self.states),
                "logical_working_bytes": self.logical_working_bytes(),
            }
        )
        if self.phase == PHASE_FINAL:
            result["checkpoint_bytes"] = len(self.serialize())
        return result

    def _require_vocab_frame(self, frame: int) -> int:
        value = _validate_frame(frame)
        if value not in self.frame_to_token:
            raise ItsemError(f"OOV GLIM58 frame: {value}")
        return value

    def _require_final(self) -> None:
        if self.phase != PHASE_FINAL:
            raise ItsemError("operation requires FINAL phase")

    def _state(self, state_id: int) -> FrozenState:
        self._require_final()
        index = int(state_id)
        if not 0 <= index < len(self.states):
            raise ItsemError("state id outside checkpoint")
        return self.states[index]


def verify_card(path: Path | str = CARD_NAME) -> Dict[str, Any]:
    card_path = Path(path)
    if not card_path.is_file():
        raise ItsemError(f"REV6 card missing: {card_path}")
    digest = _sha256_bytes(card_path.read_bytes())
    if digest != CARD_SHA256:
        raise ItsemError(f"REV6 card SHA mismatch: {digest}")
    text = card_path.read_text(encoding="utf-8")
    required = (
        "REV6",
        "잇셈 자연 예측상태",
        "SpaceSaving",
        "511칸",
        "116비트",
        "gain(G)>0",
        "2,560-way",
        "VALID_IDS=1..2560",
    )
    missing = [token for token in required if token not in text]
    if missing:
        raise ItsemError(f"REV6 card constant text missing: {missing}")
    return {"path": str(card_path.resolve()), "sha256": digest, "required_tokens": len(required)}


def create_core(frame_table_u64: Sequence[int]) -> ItsemCore:
    """자료 실행기가 쓸 명시적 생성 API. id0 포함 총행 2,561을 받는다."""
    return ItsemCore(frame_table_u64)


def load_core(source: bytes | bytearray | memoryview | Path | str) -> ItsemCore:
    """canonical 잇셈 checkpoint를 읽는 명시적 API."""
    return ItsemCore.load(source)


def _restart_probe_payload(core: ItsemCore) -> Dict[str, Any]:
    """모든 저장 suffix를 다시 흘려 상태·방출·결정의 exact 지문을 만든다."""
    core._require_final()
    contexts: List[Tuple[int, ...]] = [()]
    contexts.extend(sorted(core.suffix_to_state, key=lambda value: (len(value), value)))
    digest = hashlib.sha256()
    for context in contexts:
        direct_state = core.state_for_context(context)
        core.reset_runtime()
        streamed_state = core.current_state_id()
        for frame in context:
            streamed_state = core.advance(frame)
        if streamed_state != direct_state:
            raise ItsemError("restart probe suffix replay state mismatch")
        weights, total, max_bits = core.exact_weights(direct_state)
        maximum = max(weights)
        argmax_offset = weights.index(maximum)  # 동점이면 가장 작은 유효 token id.
        argmax_token = VALID_ID_START + argmax_offset
        record = {
            "context": list(context),
            "state": direct_state,
            "weights_sha256": _sha256_bytes(
                b"".join(
                    len(str(weight)).to_bytes(4, "little") + str(weight).encode("ascii")
                    for weight in weights
                )
            ),
            "total": str(total),
            "max_weight_bits": max_bits,
            "argmax_token": argmax_token,
            "argmax_frame": core.vocab_frames[argmax_token],
        }
        encoded = json.dumps(
            record, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    core.reset_runtime()
    return {
        "checkpoint_sha256": _sha256_bytes(core.serialize()),
        "contexts": len(contexts),
        "suffix_replay_state_weights_argmax_sha256": digest.hexdigest().upper(),
    }


def _new_process_restart_probe(core: ItsemCore) -> Dict[str, Any]:
    """실제 새 Python 프로세스에서 canonical checkpoint를 읽어 exact 비교한다."""
    expected = _restart_probe_payload(core)
    with tempfile.TemporaryDirectory(prefix="glim215a_restart_") as temporary:
        checkpoint_path = Path(temporary) / "itsem_core.bin"
        checkpoint_path.write_bytes(core.serialize())
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--restart-probe",
            str(checkpoint_path),
        ]
        completed = subprocess.run(
            command,
            cwd=str(Path(__file__).resolve().parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="strict",
            timeout=60,
            check=False,
        )
        if completed.returncode != 0:
            raise ItsemError(
                "new-process restart probe failed: "
                + (completed.stderr.strip() or completed.stdout.strip())
            )
        try:
            observed = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise ItsemError("new-process restart probe emitted invalid JSON") from error
    if observed != expected:
        raise ItsemError("new-process restart state/weights/argmax mismatch")
    return expected


def _build_selftest_documents(vocab: Sequence[int]) -> Tuple[List[List[int]], List[List[int]]]:
    """두 서로 다른 suffix가 같은 미래분포를 갖는 작은 경계 없는 자료."""
    left, right = vocab[17], vocab[23]
    zeroish, oneish = vocab[41], vocab[42]
    discovery: List[List[int]] = []
    evidence: List[List[int]] = []

    # 문서별 초기화 덕분에 left/right보다 긴 suffix는 미래 표본을 반복해 얻지 못한다.
    for index in range(72):
        future = zeroish if index % 5 else oneish
        discovery.append([left, future, vocab[100 + index]])
        discovery.append([right, future, vocab[300 + index]])

    # E에서는 두 suffix가 같은 분포를 서로 다른 위상으로 보게 해 pooled 예측을 시험한다.
    pattern_left = [zeroish, zeroish, oneish, zeroish, oneish, zeroish]
    pattern_right = [oneish, zeroish, zeroish, oneish, zeroish, zeroish]
    for index in range(72):
        evidence.append([left, pattern_left[index % len(pattern_left)]])
        evidence.append([right, pattern_right[index % len(pattern_right)]])
    return discovery, evidence


def _e_decision_selftest(vocab: Sequence[int]) -> Dict[str, bool]:
    """gain 양수 승인과 gain/support 실패 되가르기를 한 판에서 직접 검증한다."""

    def predictor(support: int, cost: int) -> BitPredictor:
        return BitPredictor(
            zeros=[support] * GLIM_WIDTH,
            ones=[0] * GLIM_WIDTH,
            support=support,
            cost=cost,
        )

    suffixes = tuple((vocab[index],) for index in range(1, 7))
    approved_fp = bytes([0x10]) * 15
    gain_rejected_fp = bytes([0x20]) * 15
    support_rejected_fp = bytes([0x30]) * 15
    groups = {
        approved_fp: suffixes[0:2],
        gain_rejected_fp: suffixes[2:4],
        support_rejected_fp: suffixes[4:6],
    }
    decision = ItsemCore(vocab)
    decision.offer_tables = {}
    decision.phase = PHASE_EVIDENCE
    decision.survivors = suffixes
    decision.frozen_by_length = {1: set(suffixes)}
    decision.candidate_groups = groups
    decision.fingerprint_by_suffix = {
        suffix: fingerprint for fingerprint, members in groups.items() for suffix in members
    }
    decision.suffix_predictors = {
        suffixes[0]: predictor(16, 120),
        suffixes[1]: predictor(16, 120),
        suffixes[2]: predictor(16, 50),
        suffixes[3]: predictor(16, 50),
        suffixes[4]: predictor(15, 100),
        suffixes[5]: predictor(16, 100),
    }
    decision.group_predictors = {
        approved_fp: predictor(32, 200),       # gain=40, support 모두 16.
        gain_rejected_fp: predictor(32, 100),  # gain=0이라 되가른다.
        support_rejected_fp: predictor(31, 50),  # gain>0이나 한 구성원 support=15.
    }
    decision.root_predictor = BitPredictor()
    decision.finish_evidence()

    approved_left = decision.suffix_to_state[suffixes[0]]
    approved_right = decision.suffix_to_state[suffixes[1]]
    if approved_left != approved_right:
        raise AssertionError("gain-positive candidate did not merge")
    approved_state = decision.states[approved_left]
    if not approved_state.approved_merge or approved_state.member_count != 2:
        raise AssertionError("approved merge metadata mismatch")
    for left, right, label in (
        (suffixes[2], suffixes[3], "gain"),
        (suffixes[4], suffixes[5], "support"),
    ):
        left_state = decision.suffix_to_state[left]
        right_state = decision.suffix_to_state[right]
        if left_state == right_state:
            raise AssertionError(f"{label}-rejected candidate stayed merged")
        if decision.states[left_state].approved_merge or decision.states[right_state].approved_merge:
            raise AssertionError(f"{label}-rejected singleton metadata mismatch")
    if decision.audit.get("approved_groups") != 1 or decision.audit.get("approved_suffixes") != 2:
        raise AssertionError("E approval audit count mismatch")
    return {
        "positive_gain_merge": True,
        "zero_gain_split": True,
        "insufficient_support_split": True,
    }


def run_selftest(card_path: Path | str = CARD_NAME) -> Dict[str, Any]:
    card = verify_card(card_path)

    # SpaceSaving 교체·동률 규칙을 작은 독립표에서 정확히 확인한다.
    table = SpaceSavingTable(length=1, capacity=2)
    table.offer((1,))
    table.offer((2,))
    table.offer((3,))
    assert (2,) not in table.entries  # 동률이면 unsigned 사전순 가장 큰 2가 희생된다.
    assert table.entries[(3,)].count == 2 and table.entries[(3,)].error == 1
    for _ in range(100):
        table.offer((1,))
    assert len(table._heap) <= 2 * table.capacity

    saturated = SpaceSavingTable(length=1, capacity=1)
    saturated.offer((7,))
    saturated.entries[(7,)].count = UINT32_MAX
    saturated.entries[(7,)].version = 0
    saturated._heap = []
    saturated._push((7,), saturated.entries[(7,)])
    saturated.offer((7,))
    assert saturated.entries[(7,)].count == UINT32_MAX

    try:
        _checked_add_u32(UINT32_MAX, 1, "selftest_u32")
        raise AssertionError("uint32 overflow was accepted")
    except ItsemError as error:
        assert "uint32 overflow" in str(error)
    try:
        _checked_add_u64(UINT64_MAX, 1, "selftest_u64")
        raise AssertionError("uint64 overflow was accepted")
    except ItsemError as error:
        assert "uint64 overflow" in str(error)

    assert kt_rounded_bit_cost(0, 0, 0) == 1
    assert kt_rounded_bit_cost(7, 0, 1) == 4

    # 실제 checkpoint처럼 총 2,561행이며 id0은 출력 금지 <UNK>다.
    vocab = tuple(range(VOCAB_ROWS))
    overflow_predictor = BitPredictor(cost=UINT64_MAX)
    try:
        overflow_predictor.observe(vocab[1], charge=True)
        raise AssertionError("predictor uint64 cost overflow was accepted")
    except ItsemError as error:
        assert "uint64 overflow" in str(error)
    e_decisions = _e_decision_selftest(vocab)
    discovery_docs, evidence_docs = _build_selftest_documents(vocab)
    core = ItsemCore(vocab)
    assert core.audit["card_revision"] == 6
    assert 0 not in core.frame_to_token and len(core.valid_frames) == VALID_VOCAB
    oov_core = ItsemCore(vocab)
    try:
        oov_core.discover_offer_document([0])
        raise AssertionError("id0 <UNK> entered raw learning flow")
    except ItsemError:
        pass
    for doc in discovery_docs:
        core.discover_offer_document(doc)
    core.freeze_candidates()
    for doc in discovery_docs:
        core.discover_recount_document(doc)
    core.finish_discovery()
    assert core.survivors
    assert core.candidate_groups
    for doc in evidence_docs:
        core.evidence_document(doc)
    core.finish_evidence()

    assert core.phase == PHASE_FINAL
    assert core.audit.get("approved_groups", 0) >= 1
    assert core.audit.get("approved_suffixes", 0) >= 2
    assert 1 <= len(core.states) <= MAX_STATES
    assert len(core.suffix_to_state) <= MAX_SUFFIXES
    ledger = core.logical_working_ledger()
    assert ledger["valid_vocab_rows"] == 8 * VALID_VOCAB
    assert ledger["frame_to_token_map"] == (8 + 2) * VALID_VOCAB
    assert ledger["vocab_sha256"] == 32
    assert sum(ledger.values()) == core.logical_working_bytes()
    assert core.logical_working_bytes() <= WORKING_LIMIT
    checkpoint = core.serialize()
    assert len(checkpoint) <= PERSISTENT_LIMIT
    restarted = ItsemCore.load(checkpoint)
    assert restarted.serialize() == checkpoint

    probe_contexts = [
        [],
        [vocab[17]],
        [vocab[23]],
        [vocab[100], vocab[17]],
    ]
    for context in probe_contexts:
        state_a = core.state_for_context(context)
        state_b = restarted.state_for_context(context)
        assert state_a == state_b
        weights_a, total_a, bits_a = core.exact_weights(state_a)
        weights_b, total_b, bits_b = restarted.exact_weights(state_b)
        assert len(weights_a) == VALID_VOCAB
        assert weights_a == weights_b and total_a == total_b and bits_a == bits_b
        assert sum(weights_a) == total_a and all(x > 0 for x in weights_a)
    new_process_restart = _new_process_restart_probe(core)

    # GLIM58 bit 전단사: 입력·predictor행·출력을 같이 바꾸면 exact weight가 같다.
    bit_perm = tuple(reversed(range(GLIM_WIDTH)))
    bit_clone = core.relabel_bits(bit_perm)
    assert ItsemCore.load(bit_clone.serialize()).serialize() == bit_clone.serialize()
    for context in probe_contexts:
        mapped_context = [_permute_frame(x, bit_perm) for x in context]
        old_state = core.state_for_context(context)
        new_state = bit_clone.state_for_context(mapped_context)
        assert old_state == new_state
        for token in (1, 17, 23, 41, 42, 255, 2_560):
            old_frame = core.vocab_frames[token]
            new_frame = _permute_frame(old_frame, bit_perm)
            assert core.exact_weight(old_state, old_frame) == bit_clone.exact_weight(new_state, new_frame)

    # 상태번호 전단사: root까지 함께 옮기고 mapping과 방출행을 같이 옮긴다.
    state_perm = tuple(reversed(range(len(core.states))))
    state_clone = core.relabel_states(state_perm)
    assert ItsemCore.load(state_clone.serialize()).serialize() == state_clone.serialize()
    for context in probe_contexts:
        old_state = core.state_for_context(context)
        new_state = state_clone.state_for_context(context)
        assert new_state == state_perm[old_state]
        for frame in (vocab[17], vocab[23], vocab[41], vocab[42]):
            assert core.exact_weight(old_state, frame) == state_clone.exact_weight(new_state, frame)

    # D 두 통과의 문서·글몸 순서가 다르면 점수 전에 반드시 막힌다.
    mismatch = ItsemCore(vocab)
    mismatch.discover_offer_document([vocab[1], vocab[2]])
    mismatch.freeze_candidates()
    mismatch.discover_recount_document([vocab[1], vocab[3]])
    try:
        mismatch.finish_discovery()
        raise AssertionError("D pass mismatch was accepted")
    except ItsemError as exc:
        assert "two-pass" in str(exc)

    return {
        "verdict": "GLIM3_215A_ITSEM_CORE_SELFTEST_PASS",
        "card": card,
        "card_revision": core.audit["card_revision"],
        "phase": core.phase,
        "survivors": len(core.survivors),
        "candidate_groups": core.audit.get("D_candidate_groups", 0),
        "approved_groups": core.audit.get("approved_groups", 0),
        "approved_suffixes": core.audit.get("approved_suffixes", 0),
        "states": len(core.states),
        "checkpoint_bytes": len(checkpoint),
        "logical_working_bytes": core.logical_working_bytes(),
        "canonical_restart_exact": True,
        "canonical_restart_new_process_exact": True,
        "restart_probe_sha256": new_process_restart[
            "suffix_replay_state_weights_argmax_sha256"
        ],
        "restart_probe_contexts": new_process_restart["contexts"],
        "e_positive_gain_merge": e_decisions["positive_gain_merge"],
        "e_zero_gain_split": e_decisions["zero_gain_split"],
        "e_insufficient_support_split": e_decisions["insufficient_support_split"],
        "spacesaving_uint32_saturation": True,
        "uint32_uint64_overflow_rejected": True,
        "memory_ledger_complete_vocab_views": True,
        "bit_relabel_exact": True,
        "state_relabel_exact": True,
        "full_vocab_normalized": True,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GLIM3 215A 잇셈 순수 정수 학습핵")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true", help="점수 없는 결정론 자기시험")
    mode.add_argument(
        "--restart-probe",
        type=Path,
        metavar="CHECKPOINT",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--card", type=Path, default=Path(CARD_NAME), help="REV6 실험카드 경로")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.restart_probe is not None:
        result = _restart_probe_payload(ItsemCore.load(args.restart_probe))
    elif args.selftest:
        result = run_selftest(args.card)
    else:  # argparse mutually exclusive 방어
        raise SystemExit("점수 실행기는 아니다")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
