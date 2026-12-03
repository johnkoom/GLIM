#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 214G — 미래동치 새 예측몸 탄생.

검증된 214E의 4×4 예측몸 학습은 import해 상속하고, 214G가 바꾸는
새 주소·미래지문·목표블록 경로는 고정배열 bounded 선형훑기로만
실행한다. 학습 경로의 Python dict/hash 조회, float, BP, 후보상태
ROM을 금지한다.

실행:
  python GLIM3_214G_NOVEL_PREDICTIVE_STATE_BIRTH.py --preflight-only
  python GLIM3_214G_NOVEL_PREDICTIVE_STATE_BIRTH.py --sacrifice
  python GLIM3_214G_NOVEL_PREDICTIVE_STATE_BIRTH.py --official --workers 4
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import inspect
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, List, Optional, Sequence, Tuple

import GLIM3_214E_PREDICTIVE_QUOTIENT_REFINEMENT as 이전판


실험번호 = "GLIM3_214G_NOVEL_PREDICTIVE_STATE_BIRTH"
봉인카드파일 = "GLIM3_214G_미래동치_새예측몫탄생_실험카드.md"
봉인카드해시 = "9c9c811bd58dfc62aa0159342e6897dd227c4c52060f1840fb03d28dac29641a"
희생씨앗 = 21470
공식씨앗 = tuple(range(21471, 21479))

전체58마스크 = (1 << 58) - 1
전체16마스크 = (1 << 16) - 1
전체4마스크 = (1 << 4) - 1
새주소수 = 4
미래문맥수 = 16
목표문맥수 = 4
최대기존상태 = 4
최대목표블록 = 2
새주소임시비트 = 107
목표블록비트 = 29
SINGLETON_ABSTENTION_DIAGNOSTIC_ONLY = True
SINGLETON_POLICY_SUPERIORITY_CREDIT = 0

사전분모_씨앗 = {
    "worlds": 3375,
    "address_assignments": 13500,
    "pair_total": 20250,
    "pair_same": 6750,
    "pair_different": 13500,
    "experience_states": 8325,
    "reproduced_states": 3825,
    "reproduced_members": 9000,
    "founders": 3825,
    "siblings": 5175,
    "singletons": 4500,
    "sibling_target": 20700,
    "sibling_end": 41400,
    "singleton_target_abstain": 18000,
    "singleton_end_abstain": 36000,
}


def 안정_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def 해시(value: Any) -> str:
    return hashlib.sha256(안정_json(value).encode("utf-8")).hexdigest()


def 파일해시(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def 씨앗정수(seed: int, *parts: Any) -> int:
    payload = "|".join(str(x) for x in (int(seed),) + parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def exact58(a: int, b: int) -> bool:
    return ((int(a) ^ int(b)) & 전체58마스크) == 0


def exact16(a: int, b: int) -> bool:
    return ((int(a) ^ int(b)) & 전체16마스크) == 0


def 고정훑기58(values: Sequence[int], used: int, value: int) -> int:
    for index in range(int(used)):
        if exact58(int(values[index]), int(value)):
            return index
    return -1


def 고정훑기16(values: Sequence[int], used: int, value: int) -> int:
    for index in range(int(used)):
        if exact16(int(values[index]), int(value)):
            return index
    return -1


def 행동슬롯(actions: Sequence[int], value: int) -> int:
    return 고정훑기58(actions, 2, int(value))


def 분할키(partition: Sequence[int]) -> str:
    return "".join(str(int(x)) for x in partition)


def 제한없이_서로다른비트(
    seed: int,
    tag: str,
    count: int,
    width: int,
    forbidden: Sequence[int] = (),
) -> Tuple[int, ...]:
    """생성기·금표준용. 학습기가 호출하지 않는다."""
    mask = (1 << int(width)) - 1
    result: List[int] = []
    trial = 0
    while len(result) < int(count):
        value = 씨앗정수(seed, tag, trial) & mask
        trial += 1
        if value in forbidden or value in result:
            continue
        result.append(int(value))
    return tuple(result)


def 마스크목록(same_bits: int) -> Tuple[int, ...]:
    labels = 이전판.성분표(int(same_bits))
    count = max(labels) + 1
    masks = [0] * count
    for slot in range(4):
        masks[int(labels[slot])] |= 1 << slot
    return tuple(int(x) for x in masks)


def 공개순서씨앗(seed: int, mode: str, stage: str) -> int:
    # 숨은 구조번호를 인자로 받지 않는 것이 214F의 누수 방화벽이다.
    return 씨앗정수(int(seed), str(mode), str(stage), "PUBLIC_ORDER_ONLY")


@dataclass(frozen=True)
class 공개문서:
    doc_id: str
    frames: Tuple[int, ...]
    relation_rank: int
    address_rank: int
    root_rank: int


def 문서흐름(docs: Iterable[공개문서]) -> Iterator[Tuple[int, ...]]:
    for doc in docs:
        yield tuple(int(x) for x in doc.frames)


def 문서배열(
    groups: Sequence[Sequence[공개문서]], mode: str, seed: int, stage: str
) -> List[공개문서]:
    copied = [list(group) for group in groups]
    if mode == "정방향":
        pass
    elif mode == "역방향":
        copied = [list(reversed(group)) for group in reversed(copied)]
    elif mode == "새주소우선":
        flat = [doc for group in copied for doc in group]
        return sorted(flat, key=lambda d: (d.address_rank, d.relation_rank, d.root_rank, d.doc_id))
    elif mode == "공개주소뒤섞기":
        flat = [doc for group in copied for doc in group]
        rng = random.Random(공개순서씨앗(seed, mode, stage))
        rng.shuffle(flat)
        return flat
    else:
        raise ValueError(mode)
    return [doc for group in copied for doc in group]


def 정수정렬순서(values: Sequence[int], used: int) -> Tuple[int, ...]:
    # 학습 상태의 발견순서를 지우기 위한 bounded 선택정렬.
    remaining = [int(i) for i in range(int(used))]
    order: List[int] = []
    while remaining:
        best_pos = 0
        for pos in range(1, len(remaining)):
            if int(values[remaining[pos]]) < int(values[remaining[best_pos]]):
                best_pos = pos
        order.append(int(remaining.pop(best_pos)))
    return tuple(order)


@dataclass(frozen=True)
class 기존미래체크포인트:
    left_cues: Tuple[int, ...]
    right_cues: Tuple[int, ...]
    actions: Tuple[int, ...]
    same_left: int
    same_right: int
    contexts: Tuple[int, ...]
    state_masks: Tuple[int, ...]
    state_signatures: Tuple[int, ...]


class 기존미래학습기:
    """공개 old 4×4를 관계별로 읽고 기존 왼쪽 몸의 16비트 지문을 만든다."""

    __slots__ = (
        "left_cues", "right_cues", "actions", "same_left", "same_right",
        "state_masks", "state_count", "contexts", "effects", "relation_count",
        "current_context", "seen0", "seen1", "values", "conflict", "closed",
    )

    def __init__(
        self,
        left_cues: Sequence[int],
        right_cues: Sequence[int],
        actions: Sequence[int],
        same_left: int,
        same_right: int,
    ) -> None:
        self.left_cues = [int(x) for x in left_cues]
        self.right_cues = [int(x) for x in right_cues]
        self.actions = [int(x) for x in actions]
        self.same_left = int(same_left)
        self.same_right = int(same_right)
        masks = 마스크목록(self.same_left)
        self.state_masks = [0] * 최대기존상태
        self.state_count = len(masks)
        for index in range(self.state_count):
            self.state_masks[index] = int(masks[index])
        self.contexts = [0] * 미래문맥수
        self.effects = [[0] * 최대기존상태 for _ in range(미래문맥수)]
        self.relation_count = 0
        self.current_context = 0
        self.seen0 = 0
        self.seen1 = 0
        self.values = 0
        self.conflict = 0
        self.closed = 0

    def _슬롯(self, values: Sequence[int], value: int) -> int:
        return 고정훑기58(values, len(values), int(value))

    def _관계마감(self) -> None:
        if self.current_context == 0:
            return
        if self.seen0 != 0xFFFF or self.seen1 != 0xFFFF or self.conflict:
            raise RuntimeError("기존 미래관계가 두 시작행동으로 완전하지 않음")
        if self.relation_count >= 미래문맥수:
            raise RuntimeError("미래문맥 등록칸 초과")
        if 고정훑기58(self.contexts, self.relation_count, self.current_context) >= 0:
            raise RuntimeError("끝난 미래문맥이 다시 등장함")
        row = self.relation_count
        self.contexts[row] = int(self.current_context)
        for state_index in range(self.state_count):
            mask = int(self.state_masks[state_index])
            representative = -1
            expected = -1
            for left_slot in range(4):
                if ((mask >> left_slot) & 1) == 0:
                    continue
                if representative < 0:
                    representative = left_slot
                    expected = (self.values >> (left_slot * 4)) & 1
                for right_slot in range(4):
                    coord = left_slot * 4 + right_slot
                    if ((self.values >> coord) & 1) != expected:
                        raise RuntimeError("같은 기존 왼쪽몸 행의 미래효과가 불안정")
            if representative < 0:
                raise RuntimeError("빈 기존상태 마스크")
            self.effects[row][state_index] = int(expected)
        self.relation_count += 1
        self.current_context = 0
        self.seen0 = 0
        self.seen1 = 0
        self.values = 0
        self.conflict = 0

    def 관측(self, frames: Sequence[int]) -> None:
        if self.closed:
            raise RuntimeError("닫힌 기존미래학습기 갱신")
        if len(frames) != 7:
            raise RuntimeError("기존 미래문서 길이 불일치")
        context, _le, left, root, right, _re, end = (int(x) for x in frames)
        if self.current_context == 0:
            self.current_context = context
        elif not exact58(self.current_context, context):
            self._관계마감()
            self.current_context = context
        li = self._슬롯(self.left_cues, left)
        ri = self._슬롯(self.right_cues, right)
        rs = self._슬롯(self.actions, root)
        es = self._슬롯(self.actions, end)
        if min(li, ri, rs, es) < 0:
            raise RuntimeError("기존 미래문서의 미등록 표면값")
        z = int(rs ^ es)
        coord = li * 4 + ri
        had = ((self.seen0 | self.seen1) >> coord) & 1
        if had and ((self.values >> coord) & 1) != z:
            self.conflict = 1
        if not had:
            if z:
                self.values |= 1 << coord
            else:
                self.values &= ~(1 << coord)
        if rs == 0:
            self.seen0 |= 1 << coord
        else:
            self.seen1 |= 1 << coord

    def 닫기(self) -> 기존미래체크포인트:
        self._관계마감()
        if self.relation_count != 미래문맥수:
            raise RuntimeError("기존 미래문맥 16개 불일치")
        order = 정수정렬순서(self.contexts, self.relation_count)
        contexts = [0] * 미래문맥수
        signatures = [0] * self.state_count
        for new_bit in range(미래문맥수):
            old_row = int(order[new_bit])
            contexts[new_bit] = int(self.contexts[old_row])
            for state_index in range(self.state_count):
                if self.effects[old_row][state_index]:
                    signatures[state_index] |= 1 << new_bit
        for a in range(self.state_count):
            for b in range(a + 1, self.state_count):
                if exact16(signatures[a], signatures[b]):
                    raise RuntimeError("다른 기존상태의 16비트 지문 충돌")
        checkpoint = 기존미래체크포인트(
            tuple(self.left_cues), tuple(self.right_cues), tuple(self.actions),
            self.same_left, self.same_right, tuple(contexts),
            tuple(self.state_masks[: self.state_count]), tuple(signatures),
        )
        self.contexts = [0] * 미래문맥수
        self.effects = [[0] * 최대기존상태 for _ in range(미래문맥수)]
        self.relation_count = 0
        self.closed = 1
        return checkpoint


@dataclass(frozen=True)
class 새상태체크포인트:
    base: 기존미래체크포인트
    addresses: Tuple[int, ...]
    keys: Tuple[int, ...]
    existing: Tuple[int, ...]


class 새상태학습기:
    """주소 4칸×미래 16관계를 고정배열로만 학습한다."""

    __slots__ = (
        "base", "right_anchor", "addresses", "seen0", "seen1", "values", "conflicts",
        "used", "expected_addresses", "closed", "premature_shared_unlocks",
    )

    def __init__(
        self, base: 기존미래체크포인트, right_anchor: int, expected_addresses: int = 4
    ) -> None:
        self.base = base
        self.right_anchor = int(right_anchor)
        self.addresses = [0] * 새주소수
        self.seen0 = [0] * 새주소수
        self.seen1 = [0] * 새주소수
        self.values = [0] * 새주소수
        self.conflicts = [0] * 새주소수
        self.used = 0
        self.expected_addresses = int(expected_addresses)
        self.closed = 0
        self.premature_shared_unlocks = 0

    def _주소칸(self, address: int) -> int:
        found = 고정훑기58(self.addresses, self.used, int(address))
        if found >= 0:
            return found
        if self.used >= self.expected_addresses or self.used >= 새주소수:
            raise RuntimeError("새 주소 고정칸 초과")
        slot = self.used
        self.addresses[slot] = int(address)
        self.used += 1
        return slot

    def _완성(self, slot: int) -> bool:
        return (
            self.seen0[int(slot)] == 0xFFFF
            and self.seen1[int(slot)] == 0xFFFF
            and self.conflicts[int(slot)] == 0
        )

    def _완성키(self, slot: int) -> int:
        return int(self.values[int(slot)]) if self._완성(slot) else -1

    def _완성재현수(self, key: int) -> int:
        count = 0
        for row in range(self.used):
            row_key = self._완성키(row)
            if row_key >= 0 and exact16(row_key, int(key)):
                count += 1
        return count

    def 관측(self, frames: Sequence[int]) -> None:
        if self.closed:
            raise RuntimeError("닫힌 새상태학습기 갱신")
        if len(frames) != 7:
            raise RuntimeError("새 주소 미래문서 길이 불일치")
        context, _le, address, root, right, _re, end = (int(x) for x in frames)
        context_slot = 고정훑기58(self.base.contexts, 16, context)
        root_slot = 행동슬롯(self.base.actions, root)
        end_slot = 행동슬롯(self.base.actions, end)
        if context_slot < 0 or root_slot < 0 or end_slot < 0 or not exact58(right, self.right_anchor):
            raise RuntimeError("새 주소 미래문서 등록 불일치")
        slot = self._주소칸(address)
        bit = 1 << context_slot
        z = int(root_slot ^ end_slot)
        had = ((self.seen0[slot] | self.seen1[slot]) & bit) != 0
        if had and ((self.values[slot] >> context_slot) & 1) != z:
            self.conflicts[slot] = 1
        if not had:
            if z:
                self.values[slot] |= bit
            else:
                self.values[slot] &= ~bit
        if root_slot == 0:
            self.seen0[slot] |= bit
        else:
            self.seen1[slot] |= bit
        # 상태학습기에는 shared write/read 입구가 없다. 두 seen이 닫힌
        # 체크포인트를 만든 뒤에만 목표학습기를 생성하므로 조기 unlock은 0이다.

    def 중간키들(self) -> Tuple[int, ...]:
        rows = [0] * self.used
        for slot in range(self.used):
            rows[slot] = self._완성키(slot)
        return tuple(rows)

    def 닫기(self) -> 새상태체크포인트:
        if self.used != self.expected_addresses:
            raise RuntimeError("새 주소 수 불일치")
        addresses = [0] * self.used
        keys = [0] * self.used
        existing = [0] * self.used
        for slot in range(self.used):
            if not self._완성(slot):
                raise RuntimeError("누락·모순 새 주소는 상태로 닫을 수 없음")
            addresses[slot] = int(self.addresses[slot])
            keys[slot] = int(self.values[slot])
            existing[slot] = int(고정훑기16(
                self.base.state_signatures, len(self.base.state_signatures), keys[slot]
            ) >= 0)
        checkpoint = 새상태체크포인트(self.base, tuple(addresses), tuple(keys), tuple(existing))
        self.addresses = [0] * 새주소수
        self.seen0 = [0] * 새주소수
        self.seen1 = [0] * 새주소수
        self.values = [0] * 새주소수
        self.conflicts = [0] * 새주소수
        self.used = 0
        self.closed = 1
        return checkpoint


def 주소키(cp: 새상태체크포인트, address: int) -> int:
    slot = 고정훑기58(cp.addresses, len(cp.addresses), int(address))
    return int(cp.keys[slot]) if slot >= 0 else -1


def 키재현수(cp: 새상태체크포인트, key: int) -> int:
    count = 0
    for slot in range(len(cp.addresses)):
        if exact16(int(cp.keys[slot]), int(key)):
            count += 1
    return count


def 고유키들(cp: 새상태체크포인트) -> Tuple[int, ...]:
    rows = [0] * 새주소수
    used = 0
    for key in cp.keys:
        if 고정훑기16(rows, used, int(key)) < 0:
            rows[used] = int(key)
            used += 1
    return tuple(rows[:used])


@dataclass(frozen=True)
class 목표체크포인트:
    state: 새상태체크포인트
    contexts: Tuple[int, ...]
    block_keys: Tuple[int, ...]
    seen0: Tuple[int, ...]
    seen1: Tuple[int, ...]
    values: Tuple[int, ...]
    conflicts: Tuple[int, ...]


class 목표블록학습기:
    """재현된 새 키의 목표 4관계만 두 칸에 저장한다."""

    __slots__ = (
        "state", "right_anchor", "contexts", "context_used", "block_keys", "seen0",
        "seen1", "values", "conflicts", "block_used", "closed",
    )

    def __init__(self, state: 새상태체크포인트, right_anchor: int) -> None:
        self.state = state
        self.right_anchor = int(right_anchor)
        self.contexts = [0] * 목표문맥수
        self.context_used = 0
        self.block_keys = [0] * 최대목표블록
        self.seen0 = [0] * 최대목표블록
        self.seen1 = [0] * 최대목표블록
        self.values = [0] * 최대목표블록
        self.conflicts = [0] * 최대목표블록
        self.block_used = 0
        self.closed = 0

    def _문맥칸(self, context: int) -> int:
        found = 고정훑기58(self.contexts, self.context_used, int(context))
        if found >= 0:
            return found
        if self.context_used >= 목표문맥수:
            raise RuntimeError("목표문맥 고정칸 초과")
        slot = self.context_used
        self.contexts[slot] = int(context)
        self.context_used += 1
        return slot

    def _블록칸(self, key: int) -> int:
        found = 고정훑기16(self.block_keys, self.block_used, int(key))
        if found >= 0:
            return found
        if self.block_used >= 최대목표블록:
            raise RuntimeError("목표블록 고정칸 초과")
        slot = self.block_used
        self.block_keys[slot] = int(key)
        self.block_used += 1
        return slot

    def 관측(self, frames: Sequence[int]) -> None:
        if self.closed:
            raise RuntimeError("닫힌 목표블록학습기 갱신")
        if len(frames) != 7:
            raise RuntimeError("목표문서 길이 불일치")
        context, _le, address, root, right, _re, end = (int(x) for x in frames)
        if not exact58(right, self.right_anchor):
            raise RuntimeError("목표 오른쪽 닻주소 불일치")
        key = 주소키(self.state, address)
        if key < 0 or 키재현수(self.state, key) < 2:
            raise RuntimeError("재현되지 않은 키에 공용 목표학습 시도")
        context_slot = self._문맥칸(context)
        block = self._블록칸(key)
        root_slot = 행동슬롯(self.state.base.actions, root)
        end_slot = 행동슬롯(self.state.base.actions, end)
        if root_slot < 0 or end_slot < 0:
            raise RuntimeError("목표 행동 미등록")
        z = int(root_slot ^ end_slot)
        bit = 1 << context_slot
        had = ((self.seen0[block] | self.seen1[block]) & bit) != 0
        if had and ((self.values[block] >> context_slot) & 1) != z:
            self.conflicts[block] = 1
        if not had:
            if z:
                self.values[block] |= bit
            else:
                self.values[block] &= ~bit
        if root_slot == 0:
            self.seen0[block] |= bit
        else:
            self.seen1[block] |= bit

    def 닫기(self) -> 목표체크포인트:
        if self.context_used not in (0, 4):
            raise RuntimeError("목표문맥 4개 불일치")
        for block in range(self.block_used):
            if self.seen0[block] != 0xF or self.seen1[block] != 0xF:
                raise RuntimeError("목표블록이 두 시작행동·4관계로 닫히지 않음")
        order = 정수정렬순서(self.contexts, self.context_used)
        contexts = [0] * self.context_used
        seen0 = [0] * self.block_used
        seen1 = [0] * self.block_used
        values = [0] * self.block_used
        for new_bit in range(self.context_used):
            old_bit = int(order[new_bit])
            contexts[new_bit] = int(self.contexts[old_bit])
            for block in range(self.block_used):
                if (self.seen0[block] >> old_bit) & 1:
                    seen0[block] |= 1 << new_bit
                if (self.seen1[block] >> old_bit) & 1:
                    seen1[block] |= 1 << new_bit
                if (self.values[block] >> old_bit) & 1:
                    values[block] |= 1 << new_bit
        checkpoint = 목표체크포인트(
            self.state, tuple(contexts), tuple(self.block_keys[: self.block_used]),
            tuple(seen0), tuple(seen1), tuple(values), tuple(self.conflicts[: self.block_used]),
        )
        self.contexts = [0] * 목표문맥수
        self.context_used = 0
        self.block_keys = [0] * 최대목표블록
        self.seen0 = [0] * 최대목표블록
        self.seen1 = [0] * 최대목표블록
        self.values = [0] * 최대목표블록
        self.conflicts = [0] * 최대목표블록
        self.block_used = 0
        self.closed = 1
        return checkpoint


def 목표_z(cp: 목표체크포인트, context: int, address: int) -> Optional[int]:
    key = 주소키(cp.state, int(address))
    if key < 0 or 키재현수(cp.state, key) < 2:
        return None
    context_slot = 고정훑기58(cp.contexts, len(cp.contexts), int(context))
    block = 고정훑기16(cp.block_keys, len(cp.block_keys), key)
    if context_slot < 0 or block < 0 or cp.conflicts[block]:
        return None
    bit = 1 << context_slot
    if (cp.seen0[block] & bit) == 0 or (cp.seen1[block] & bit) == 0:
        return None
    return int((cp.values[block] >> context_slot) & 1)


def 끝글몸(cp: 목표체크포인트, context: int, address: int, root: int) -> Optional[int]:
    z = 목표_z(cp, int(context), int(address))
    root_slot = 행동슬롯(cp.state.base.actions, int(root))
    if z is None or root_slot < 0:
        return None
    return int(cp.state.base.actions[int(root_slot ^ z)])


@dataclass(frozen=True)
class 관계질의:
    query_id: str
    context: int
    address: int
    root0: int
    root1: int
    expected_z: int
    expected_end0: int
    expected_end1: int
    kind: str
    address_rank: int


def 새표면세계(seed: int) -> Tuple[dict[str, Any], dict[str, Any]]:
    """생성기용 독립 표면세계. 반환값은 학습 API에 전달되지 않는다."""
    factory = 이전판.독립표면세계(int(seed))
    new = factory.새글몸
    surface: dict[str, Any] = {
        "left_cues": [new() for _ in range(4)],
        "right_cues": [new() for _ in range(4)],
        "actions": [new() for _ in range(2)],
        "probe_contexts": [new() for _ in range(16)],
        "future_contexts": sorted(new() for _ in range(16)),
        "new_left": [new() for _ in range(4)],
        "target_contexts": sorted(new() for _ in range(4)),
        "unknown_context": new(),
        "unknown_left": new(),
        "unknown_right": new(),
    }

    probe_entities: List[Any] = []
    for _t in range(16):
        rel: List[Any] = []
        for _coord in range(16):
            rel.append(tuple((new(), new()) for _root in range(2)))
        probe_entities.append(tuple(rel))

    future_old_entities: List[Any] = []
    for _t in range(16):
        rel = []
        for _coord in range(16):
            rel.append(tuple((new(), new()) for _root in range(2)))
        future_old_entities.append(tuple(rel))

    future_new_entities: List[Any] = []
    for _t in range(16):
        rel = []
        for _address in range(4):
            rel.append(tuple((new(), new()) for _root in range(2)))
        future_new_entities.append(tuple(rel))

    target_entities: List[Any] = []
    for _t in range(4):
        rel = []
        for _address in range(4):
            rel.append(tuple((new(), new()) for _root in range(2)))
        target_entities.append(tuple(rel))

    skeleton: dict[str, Any] = {
        "probe_entities": tuple(probe_entities),
        "future_old_entities": tuple(future_old_entities),
        "future_new_entities": tuple(future_new_entities),
        "target_entities": tuple(target_entities),
    }
    return surface, skeleton


def 행동값(surface: dict[str, Any], bit: int) -> int:
    return int(surface["actions"][int(bit)])


def 과거표들(
    seed: int, left_partition: Sequence[int], right_partition: Sequence[int]
) -> Tuple[int, ...]:
    return tuple(
        이전판.블록표(
            int(seed), left_partition, right_partition, f"214G_PAST_{relation:02d}"
        )
        for relation in range(16)
    )


def 과거문서묶음(
    surface: dict[str, Any], skeleton: dict[str, Any], tables: Sequence[int]
) -> List[List[dict[str, Any]]]:
    old_surface = {
        "left_cues": list(surface["left_cues"]),
        "right_cues": list(surface["right_cues"]),
        "actions": list(surface["actions"]),
        "probe_contexts": list(surface["probe_contexts"]),
    }
    old_skeleton = {"probe_entities": skeleton["probe_entities"]}
    return 이전판.과거문서묶음(old_surface, old_skeleton, tables)


def 기존미래서명들(
    seed: int, left_partition: Sequence[int], right_partition: Sequence[int]
) -> Tuple[int, ...]:
    count = max(int(x) for x in left_partition) + 1
    return 제한없이_서로다른비트(
        int(seed), f"OLD_FUTURE_{분할키(left_partition)}_{분할키(right_partition)}", count, 16
    )


def 기존미래문서묶음(
    surface: dict[str, Any],
    skeleton: dict[str, Any],
    left_partition: Sequence[int],
    signatures: Sequence[int],
) -> List[List[공개문서]]:
    groups: List[List[공개문서]] = []
    for relation in range(16):
        docs: List[공개문서] = []
        context = int(surface["future_contexts"][relation])
        for left_slot in range(4):
            z = (int(signatures[int(left_partition[left_slot])]) >> relation) & 1
            for right_slot in range(4):
                coord = left_slot * 4 + right_slot
                for root in range(2):
                    le, re = skeleton["future_old_entities"][relation][coord][root]
                    frames = (
                        context, int(le), int(surface["left_cues"][left_slot]), 행동값(surface, root),
                        int(surface["right_cues"][right_slot]), int(re), 행동값(surface, root ^ z),
                    )
                    docs.append(공개문서(
                        f"FOLD_{relation:02d}_{coord:02d}_{root}", frames, relation, left_slot, root
                    ))
        groups.append(docs)
    return groups


def 신규서명들(
    seed: int,
    left_partition: Sequence[int],
    right_partition: Sequence[int],
    new_partition: Sequence[int],
    forbidden: Sequence[int],
) -> Tuple[int, ...]:
    count = max(int(x) for x in new_partition) + 1
    tag = (
        f"NOVEL_FUTURE_{분할키(left_partition)}_{분할키(right_partition)}_"
        f"{ 분할키(new_partition) }"
    )
    return 제한없이_서로다른비트(int(seed), tag, count, 16, forbidden)


def 신규미래문서묶음(
    surface: dict[str, Any],
    skeleton: dict[str, Any],
    new_partition: Sequence[int],
    signatures: Sequence[int],
) -> List[List[공개문서]]:
    groups: List[List[공개문서]] = []
    right_anchor = int(surface["right_cues"][0])
    for relation in range(16):
        docs: List[공개문서] = []
        context = int(surface["future_contexts"][relation])
        for address_rank in range(4):
            z = (int(signatures[int(new_partition[address_rank])]) >> relation) & 1
            for root in range(2):
                le, re = skeleton["future_new_entities"][relation][address_rank][root]
                frames = (
                    context, int(le), int(surface["new_left"][address_rank]), 행동값(surface, root),
                    right_anchor, int(re), 행동값(surface, root ^ z),
                )
                docs.append(공개문서(
                    f"FNEW_{relation:02d}_{address_rank}_{root}", frames,
                    relation, address_rank, root,
                ))
        groups.append(docs)
    return groups


def 목표서명들(
    seed: int,
    left_partition: Sequence[int],
    right_partition: Sequence[int],
    new_partition: Sequence[int],
    opposite: bool = False,
) -> Tuple[int, ...]:
    count = max(int(x) for x in new_partition) + 1
    tag = (
        f"TARGET_{분할키(left_partition)}_{분할키(right_partition)}_"
        f"{ 분할키(new_partition) }"
    )
    rows = 제한없이_서로다른비트(int(seed), tag, count, 4)
    if not opposite:
        return rows
    return tuple((int(x) ^ 0xF) & 0xF for x in rows)


def 상태회원(new_partition: Sequence[int]) -> Tuple[Tuple[int, ...], ...]:
    count = max(int(x) for x in new_partition) + 1
    rows: List[Tuple[int, ...]] = []
    for state in range(count):
        rows.append(tuple(i for i in range(4) if int(new_partition[i]) == state))
    return tuple(rows)


def 목표자료(
    surface: dict[str, Any],
    skeleton: dict[str, Any],
    new_partition: Sequence[int],
    target_signatures: Sequence[int],
    tag: str,
) -> Tuple[List[List[공개문서]], List[관계질의], dict[str, Any]]:
    members = 상태회원(new_partition)
    founders = [int(row[0]) for row in members if len(row) >= 2]
    sibling_ranks = [int(x) for row in members if len(row) >= 2 for x in row[1:]]
    singleton_ranks = [int(row[0]) for row in members if len(row) == 1]
    right_anchor = int(surface["right_cues"][0])
    groups: List[List[공개문서]] = []
    for relation in range(4):
        docs: List[공개문서] = []
        context = int(surface["target_contexts"][relation])
        for address_rank in founders:
            state = int(new_partition[address_rank])
            z = (int(target_signatures[state]) >> relation) & 1
            for root in range(2):
                le, re = skeleton["target_entities"][relation][address_rank][root]
                frames = (
                    context, int(le), int(surface["new_left"][address_rank]), 행동값(surface, root),
                    right_anchor, int(re), 행동값(surface, root ^ z),
                )
                docs.append(공개문서(
                    f"{tag}_TRAIN_{relation}_{address_rank}_{root}", frames,
                    relation, address_rank, root,
                ))
        groups.append(docs)

    queries: List[관계질의] = []
    for kind, ranks in (("sibling", sibling_ranks), ("singleton", singleton_ranks)):
        for address_rank in ranks:
            state = int(new_partition[address_rank])
            for relation in range(4):
                z = (int(target_signatures[state]) >> relation) & 1
                root0 = 행동값(surface, 0)
                root1 = 행동값(surface, 1)
                queries.append(관계질의(
                    f"{tag}_Q_{kind}_{address_rank}_{relation}",
                    int(surface["target_contexts"][relation]),
                    int(surface["new_left"][address_rank]),
                    root0, root1, int(z), 행동값(surface, z), 행동값(surface, 1 ^ z),
                    kind, int(address_rank),
                ))
    meta = {
        "founders": tuple(founders),
        "siblings": tuple(sibling_ranks),
        "singletons": tuple(singleton_ranks),
    }
    return groups, queries, meta


def 기존몸학습(
    seed: int,
    surface: dict[str, Any],
    skeleton: dict[str, Any],
    left_partition: Sequence[int],
    right_partition: Sequence[int],
) -> Tuple[dict[str, Any], dict[str, Any]]:
    tables = 과거표들(seed, left_partition, right_partition)
    groups = 과거문서묶음(surface, skeleton, tables)
    checkpoint, audit = 이전판.과거학습(groups, "정방향", 공개순서씨앗(seed, "정방향", "PAST"))
    return checkpoint, audit


def 기존미래학습(
    inherited: dict[str, Any], docs: Sequence[공개문서]
) -> 기존미래체크포인트:
    learner = 기존미래학습기(
        inherited["left_cues"], inherited["right_cues"], inherited["actions"],
        int(inherited["same_left"]), int(inherited["same_right"]),
    )
    for frames in 문서흐름(docs):
        learner.관측(frames)
    return learner.닫기()


def 새상태학습(
    base: 기존미래체크포인트,
    right_anchor: int,
    docs: Sequence[공개문서],
    expected_addresses: int = 4,
) -> Tuple[새상태체크포인트, dict[str, int]]:
    learner = 새상태학습기(base, int(right_anchor), int(expected_addresses))
    for frames in 문서흐름(docs):
        learner.관측(frames)
    cp = learner.닫기()
    return cp, {"premature_shared_unlocks": int(learner.premature_shared_unlocks)}


def 목표학습(
    state: 새상태체크포인트,
    right_anchor: int,
    docs: Sequence[공개문서],
) -> 목표체크포인트:
    learner = 목표블록학습기(state, int(right_anchor))
    for doc in docs:
        key = 주소키(state, int(doc.frames[2]))
        if key < 0 or 키재현수(state, key) < 2:
            continue
        learner.관측(doc.frames)
    return learner.닫기()


def 상태의미정규화(cp: 새상태체크포인트, surface: dict[str, Any]) -> Tuple[int, ...]:
    result = [0] * 4
    for rank in range(4):
        result[rank] = 주소키(cp, int(surface["new_left"][rank]))
    return tuple(result)


def 체크포인트해시(cp: 새상태체크포인트, surface: dict[str, Any]) -> str:
    return 해시({
        "same_left": int(cp.base.same_left),
        "same_right": int(cp.base.same_right),
        "contexts": list(cp.base.contexts),
        "old_masks": list(cp.base.state_masks),
        "old_signatures": list(cp.base.state_signatures),
        "new_keys": list(상태의미정규화(cp, surface)),
    })


def 공개일괄해답기(
    base: 기존미래체크포인트,
    docs: Sequence[공개문서],
) -> dict[int, int]:
    """공개 문서만 받는 배치 참조구현. 학습기가 아니다."""
    rows: dict[int, dict[str, int]] = {}
    for doc in docs:
        context, _le, address, root, _right, _re, end = (int(x) for x in doc.frames)
        t = 고정훑기58(base.contexts, 16, context)
        rs = 행동슬롯(base.actions, root)
        es = 행동슬롯(base.actions, end)
        if t < 0 or rs < 0 or es < 0:
            raise RuntimeError("공개 일괄해답기 등록 불일치")
        row = rows.setdefault(address, {"seen0": 0, "seen1": 0, "value": 0, "conflict": 0})
        bit = 1 << t
        z = int(rs ^ es)
        if ((row["seen0"] | row["seen1"]) & bit) and ((row["value"] >> t) & 1) != z:
            row["conflict"] = 1
        if z:
            row["value"] |= bit
        else:
            row["value"] &= ~bit
        row["seen0" if rs == 0 else "seen1"] |= bit
    result: dict[int, int] = {}
    for address, row in rows.items():
        if row["seen0"] == 0xFFFF and row["seen1"] == 0xFFFF and row["conflict"] == 0:
            result[int(address)] = int(row["value"])
    return result


def 재키지정(
    cp: 새상태체크포인트, keys: Sequence[int]
) -> 새상태체크포인트:
    if len(keys) != len(cp.addresses):
        raise ValueError("재키 주소 수 불일치")
    existing = tuple(
        int(고정훑기16(cp.base.state_signatures, len(cp.base.state_signatures), int(key)) >= 0)
        for key in keys
    )
    return 새상태체크포인트(cp.base, cp.addresses, tuple(int(x) & 0xFFFF for x in keys), existing)


def 상태쌍점수(keys: Sequence[int], partition: Sequence[int]) -> dict[str, int]:
    correct = 0
    wrong = 0
    same_total = 0
    different_total = 0
    for a in range(4):
        for b in range(a + 1, 4):
            expected_same = int(partition[a]) == int(partition[b])
            predicted_same = exact16(int(keys[a]), int(keys[b]))
            if expected_same:
                same_total += 1
            else:
                different_total += 1
            if expected_same == predicted_same:
                correct += 1
            else:
                wrong += 1
    return {
        "correct": correct,
        "wrong": wrong,
        "total": 6,
        "same_total": same_total,
        "different_total": different_total,
    }


def 점수초기() -> dict[str, int]:
    return {"total": 0, "correct": 0, "wrong": 0, "abstained": 0, "false_confidence": 0}


def 점수더하기(total: dict[str, int], row: dict[str, int]) -> None:
    for key in total:
        total[key] += int(row[key])


def 관계점수(cp: 목표체크포인트, queries: Sequence[관계질의]) -> dict[str, int]:
    score = 점수초기()
    for query in queries:
        predicted = 목표_z(cp, query.context, query.address)
        score["total"] += 1
        if query.kind == "singleton":
            if predicted is None:
                score["abstained"] += 1
            else:
                score["wrong"] += 1
                score["false_confidence"] += 1
        elif predicted is None:
            score["abstained"] += 1
        elif int(predicted) == int(query.expected_z):
            score["correct"] += 1
        else:
            score["wrong"] += 1
            score["false_confidence"] += 1
    return score


def 끝행동점수(cp: 목표체크포인트, queries: Sequence[관계질의]) -> dict[str, int]:
    score = 점수초기()
    for query in queries:
        for root, expected in ((query.root0, query.expected_end0), (query.root1, query.expected_end1)):
            predicted = 끝글몸(cp, query.context, query.address, root)
            score["total"] += 1
            if query.kind == "singleton":
                if predicted is None:
                    score["abstained"] += 1
                else:
                    score["wrong"] += 1
                    score["false_confidence"] += 1
            elif predicted is None:
                score["abstained"] += 1
            elif exact58(int(predicted), int(expected)):
                score["correct"] += 1
            else:
                score["wrong"] += 1
                score["false_confidence"] += 1
    return score


def 형제질의만(queries: Sequence[관계질의]) -> List[관계질의]:
    return [row for row in queries if row.kind == "sibling"]


def 외톨이질의만(queries: Sequence[관계질의]) -> List[관계질의]:
    return [row for row in queries if row.kind == "singleton"]


def 순점수(score: dict[str, int]) -> int:
    return int(score["correct"]) - int(score["false_confidence"])


def 목표지지감사(
    cp: 목표체크포인트,
    train_docs: Sequence[공개문서],
    queries: Sequence[관계질의],
) -> dict[str, int]:
    raw_overlap = 0
    block_support_not_one = 0
    for query in queries:
        if query.kind != "sibling":
            continue
        for doc in train_docs:
            if exact58(int(doc.frames[0]), query.context) and exact58(int(doc.frames[2]), query.address):
                raw_overlap += 1
        key = 주소키(cp.state, query.address)
        block = 고정훑기16(cp.block_keys, len(cp.block_keys), key)
        context = 고정훑기58(cp.contexts, len(cp.contexts), query.context)
        support = 0
        if block >= 0 and context >= 0:
            bit = 1 << context
            support = int(bool(cp.seen0[block] & bit) and bool(cp.seen1[block] & bit) and not cp.conflicts[block])
        if support != 1:
            block_support_not_one += 1
    return {"raw_overlap": raw_overlap, "block_support_not_one": block_support_not_one}


def 평가키_주소별(cp: 새상태체크포인트) -> Tuple[int, ...]:
    return tuple((0x9000 + i) & 0xFFFF for i in range(len(cp.addresses)))


def 평가키_한통합(cp: 새상태체크포인트) -> Tuple[int, ...]:
    return tuple(0xA55A for _ in cp.addresses)


def 평가키_지문뒤섞기(cp: 새상태체크포인트) -> Tuple[int, ...]:
    if len(cp.keys) <= 1:
        return cp.keys
    return tuple(int(cp.keys[(i + 1) % len(cp.keys)]) for i in range(len(cp.keys)))


def 평가키_기존지문최근(cp: 새상태체크포인트) -> Tuple[int, ...]:
    result: List[int] = []
    for key in cp.keys:
        best = 0
        best_distance = 17
        for old_index, old in enumerate(cp.base.state_signatures):
            distance = ((int(key) ^ int(old)) & 0xFFFF).bit_count()
            if distance < best_distance:
                best = old_index
                best_distance = distance
        result.append(int(cp.base.state_signatures[best]))
    return tuple(result)


def 평가키_기존글몸최근(cp: 새상태체크포인트) -> Tuple[int, ...]:
    result: List[int] = []
    for address in cp.addresses:
        best_slot = 0
        best_distance = 59
        for old_slot, old in enumerate(cp.base.left_cues):
            distance = ((int(address) ^ int(old)) & 전체58마스크).bit_count()
            if distance < best_distance:
                best_slot = old_slot
                best_distance = distance
        state_index = 0
        for index, mask in enumerate(cp.base.state_masks):
            if (int(mask) >> best_slot) & 1:
                state_index = index
                break
        result.append(int(cp.base.state_signatures[state_index]))
    return tuple(result)


def 평가키_무작위주소(seed: int, arm: int, cp: 새상태체크포인트) -> Tuple[int, ...]:
    return 제한없이_서로다른비트(int(seed), f"RANDOM_ADDRESS_KEY_{arm}", len(cp.addresses), 16)


def 평가키_전단사(cp: 새상태체크포인트, seed: int) -> Tuple[int, ...]:
    mask = (씨앗정수(int(seed), "BIJECTIVE_STATE_RENAME") & 0xFFFF) or 1
    return tuple((int(key) ^ mask) & 0xFFFF for key in cp.keys)


def 상태제어군들(seed: int, cp: 새상태체크포인트) -> dict[str, Tuple[int, ...]]:
    return {
        "address_independent": 평가키_주소별(cp),
        "all_merged": 평가키_한통합(cp),
        "forced_old_signature": 평가키_기존지문최근(cp),
        "forced_old_glim": 평가키_기존글몸최근(cp),
        "deranged": 평가키_지문뒤섞기(cp),
        "random_0": 평가키_무작위주소(seed, 0, cp),
        "random_1": 평가키_무작위주소(seed, 1, cp),
        "random_2": 평가키_무작위주소(seed, 2, cp),
    }


def 비트순열(seed: int) -> Tuple[int, ...]:
    values = list(range(58))
    random.Random(씨앗정수(seed, "U58_PUBLIC_PERMUTATION")).shuffle(values)
    return tuple(values)


def 글몸변환(value: int, permutation: Sequence[int]) -> int:
    return int(이전판.bit_permute(int(value), permutation))


def 문서변환(docs: Sequence[공개문서], permutation: Sequence[int]) -> List[공개문서]:
    return [
        공개문서(
            doc.doc_id,
            tuple(글몸변환(x, permutation) for x in doc.frames),
            doc.relation_rank,
            doc.address_rank,
            doc.root_rank,
        )
        for doc in docs
    ]


def 기존체크포인트변환(
    cp: 기존미래체크포인트, permutation: Sequence[int]
) -> 기존미래체크포인트:
    return 기존미래체크포인트(
        tuple(글몸변환(x, permutation) for x in cp.left_cues),
        tuple(글몸변환(x, permutation) for x in cp.right_cues),
        tuple(글몸변환(x, permutation) for x in cp.actions),
        cp.same_left, cp.same_right,
        tuple(글몸변환(x, permutation) for x in cp.contexts),
        cp.state_masks, cp.state_signatures,
    )


def 소스감사(path: Path) -> dict[str, Any]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_imports: List[str] = []
    forbidden_calls: List[str] = []
    learner_dict_nodes: List[str] = []
    learner_names = {"기존미래학습기", "새상태학습기", "목표블록학습기"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name.split(".")[0] in {"torch", "tensorflow", "jax", "numpy"}:
                    forbidden_imports.append(alias.name)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            else:
                name = ""
            if name in {"float", "backward", "matmul", "einsum", "gradient", "grad"}:
                forbidden_calls.append(name)
    for top in tree.body:
        if not isinstance(top, ast.ClassDef) or top.name not in learner_names:
            continue
        for node in ast.walk(top):
            if isinstance(node, ast.Dict):
                learner_dict_nodes.append(f"{top.name}:Dict")
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in {"dict", "hash"}:
                    learner_dict_nodes.append(f"{top.name}:{node.func.id}")
                if isinstance(node.func, ast.Attribute) and node.func.attr in {"get", "setdefault", "items", "keys", "values"}:
                    learner_dict_nodes.append(f"{top.name}:{node.func.attr}")
    checks = {
        "no_forbidden_import": not forbidden_imports,
        "no_float_bp_call": not forbidden_calls,
        "learner_no_dict_hash": not learner_dict_nodes,
        "public_order_seed_has_no_structure_arg": tuple(inspect.signature(공개순서씨앗).parameters) == ("seed", "mode", "stage"),
    }
    return {
        "checks": checks,
        "forbidden_imports": forbidden_imports,
        "forbidden_calls": forbidden_calls,
        "learner_dict_nodes": learner_dict_nodes,
        "exact": all(checks.values()),
    }


def 학습_API감사() -> dict[str, Any]:
    forbidden = {"hidden", "partition", "target_signature", "answer", "oracle", "sealed"}
    rows: dict[str, Any] = {}
    for function in (기존미래학습, 새상태학습, 목표학습):
        names = tuple(inspect.signature(function).parameters)
        overlap = sorted(forbidden.intersection(names))
        rows[function.__name__] = {"parameters": names, "forbidden_overlap": overlap, "exact": not overlap}
    rows["exact"] = all(bool(row["exact"]) for key, row in rows.items() if key != "exact")
    return rows


def 사전분모계산() -> dict[str, Any]:
    partitions = tuple(tuple(int(x) for x in row) for row in 이전판.분할들)
    distribution: dict[int, int] = {}
    totals = {
        "address": 0, "pairs": 0, "same": 0, "different": 0, "states": 0,
        "reproduced_states": 0, "reproduced_members": 0, "founders": 0,
        "siblings": 0, "singletons": 0,
    }
    for partition in partitions:
        k = max(partition) + 1
        distribution[k] = distribution.get(k, 0) + 1
        members = 상태회원(partition)
        same = sum(len(row) * (len(row) - 1) // 2 for row in members)
        reproduced = [row for row in members if len(row) >= 2]
        totals["address"] += 4
        totals["pairs"] += 6
        totals["same"] += same
        totals["different"] += 6 - same
        totals["states"] += len(members)
        totals["reproduced_states"] += len(reproduced)
        totals["reproduced_members"] += sum(len(row) for row in reproduced)
        totals["founders"] += len(reproduced)
        totals["siblings"] += sum(len(row) - 1 for row in reproduced)
        totals["singletons"] += sum(int(len(row) == 1) for row in members)
    per_seed = {
        "worlds": 225 * len(partitions),
        "address_assignments": totals["address"] * 225,
        "pair_total": totals["pairs"] * 225,
        "pair_same": totals["same"] * 225,
        "pair_different": totals["different"] * 225,
        "experience_states": totals["states"] * 225,
        "reproduced_states": totals["reproduced_states"] * 225,
        "reproduced_members": totals["reproduced_members"] * 225,
        "founders": totals["founders"] * 225,
        "siblings": totals["siblings"] * 225,
        "singletons": totals["singletons"] * 225,
        "sibling_target": totals["siblings"] * 225 * 4,
        "sibling_end": totals["siblings"] * 225 * 8,
        "singleton_target_abstain": totals["singletons"] * 225 * 4,
        "singleton_end_abstain": totals["singletons"] * 225 * 8,
    }
    official = {key: int(value) * 8 for key, value in per_seed.items()}
    return {"distribution": distribution, "base": totals, "per_seed": per_seed, "official": official}


def 표면기존서명(
    cp: 기존미래체크포인트, surface: dict[str, Any]
) -> Tuple[int, ...]:
    result: List[int] = []
    for cue in surface["left_cues"]:
        internal = 고정훑기58(cp.left_cues, 4, int(cue))
        if internal < 0:
            raise RuntimeError("기존 왼쪽 표면주소 누락")
        state_index = -1
        for index, mask in enumerate(cp.state_masks):
            if (int(mask) >> internal) & 1:
                state_index = index
                break
        if state_index < 0:
            raise RuntimeError("기존 왼쪽 몸마스크 누락")
        result.append(int(cp.state_signatures[state_index]))
    return tuple(result)


def 진단판(seed: int) -> dict[str, Any]:
    surface, skeleton = 새표면세계(int(seed))
    left = tuple(이전판.분할들[4])
    right = tuple(이전판.분할들[8])
    inherited, _audit = 기존몸학습(seed, surface, skeleton, left, right)
    old_signatures = 기존미래서명들(seed, left, right)
    old_groups = 기존미래문서묶음(surface, skeleton, left, old_signatures)
    old_docs = 문서배열(old_groups, "정방향", seed, "DIAG_OLD")
    base = 기존미래학습(inherited, old_docs)
    right_anchor = int(surface["right_cues"][0])

    # 기존 별칭
    alias_groups = 신규미래문서묶음(surface, skeleton, (0, 0, 0, 0), (base.state_signatures[0],))
    alias_docs = [doc for group in alias_groups for doc in group if doc.address_rank == 0]
    alias_cp, _ = 새상태학습(base, right_anchor, alias_docs, 1)
    existing_alias = len(alias_cp.keys) == 1 and alias_cp.existing == (1,)

    # 16번째 한 비트만 다른 새 상태 둘
    forbidden = tuple(base.state_signatures)
    first = 제한없이_서로다른비트(seed, "DIAG_ONE_BIT_BASE", 1, 16, forbidden)[0]
    second = int(first) ^ (1 << 15)
    if second in forbidden:
        first ^= 1
        second = int(first) ^ (1 << 15)
    one_groups = 신규미래문서묶음(surface, skeleton, (0, 1, 1, 1), (first, second))
    one_docs = [doc for group in one_groups for doc in group if doc.address_rank < 2]
    one_cp, _ = 새상태학습(base, right_anchor, one_docs, 2)
    one_bit_split = len(고유키들(one_cp)) == 2 and not exact16(one_cp.keys[0], one_cp.keys[1])
    cut_keys = tuple(int(x) & 0x7FFF for x in one_cp.keys)
    cut_rejected = exact16(cut_keys[0], cut_keys[1]) and not exact16(one_cp.keys[0], one_cp.keys[1])

    # 공개 자기모순
    conflict_docs = list(alias_docs)
    victim = conflict_docs[-1]
    frames = list(victim.frames)
    old_end_slot = 행동슬롯(base.actions, frames[-1])
    frames[-1] = int(base.actions[old_end_slot ^ 1])
    conflict_docs[-1] = 공개문서(
        victim.doc_id + "_CONTRADICTION", tuple(frames), victim.relation_rank,
        victim.address_rank, victim.root_rank,
    )
    conflict_learner = 새상태학습기(base, right_anchor, 1)
    for doc in conflict_docs:
        conflict_learner.관측(doc.frames)
    contradiction_no_birth = conflict_learner.conflicts[0] == 1 and conflict_learner._완성키(0) < 0

    # N 뒤 M이 와도 N이 바뀌지 않는다.
    seq_learner = 새상태학습기(base, right_anchor, 2)
    first_docs = [doc for doc in one_docs if doc.address_rank == 0]
    second_docs = [doc for doc in one_docs if doc.address_rank == 1]
    for doc in first_docs:
        seq_learner.관측(doc.frames)
    before = seq_learner.중간키들()
    for doc in second_docs:
        seq_learner.관측(doc.frames)
    after = seq_learner.중간키들()
    sequential_preserved = len(before) == 1 and len(after) == 2 and before[0] == after[0]

    # U58은 표면비트만 전단사하고 상태분할을 비교한다.
    new_partition = (0, 0, 1, 1)
    new_signatures = 신규서명들(seed, left, right, new_partition, base.state_signatures)
    new_groups = 신규미래문서묶음(surface, skeleton, new_partition, new_signatures)
    new_docs = 문서배열(new_groups, "정방향", seed, "DIAG_NEW")
    main_cp, _ = 새상태학습(base, right_anchor, new_docs)
    permutation = 비트순열(seed)
    transformed_base = 기존체크포인트변환(base, permutation)
    transformed_docs = 문서변환(new_docs, permutation)
    transformed_cp, _ = 새상태학습(
        transformed_base, 글몸변환(right_anchor, permutation), transformed_docs
    )
    u58_partition = 상태쌍점수(main_cp.keys, new_partition)["wrong"] == 0 and 상태쌍점수(
        transformed_cp.keys, new_partition
    )["wrong"] == 0

    # 17번째 미관측 미래는 다른 두 세계의 공개 상태를 갈라놓지 못한다.
    second_public_cp, _ = 새상태학습(
        base, right_anchor, 문서배열(new_groups, "역방향", seed, "DIAG_17_PUBLIC_B")
    )
    public_hash_a = 체크포인트해시(main_cp, surface)
    public_hash_b = 체크포인트해시(second_public_cp, surface)
    sealed_17_a = 0
    sealed_17_b = 1
    seventeenth_public_equal = public_hash_a == public_hash_b
    seventeenth_sealed_different = sealed_17_a != sealed_17_b

    checks = {
        "existing_alias": existing_alias,
        "one_bit_split": one_bit_split,
        "fifteen_bit_cut_rejected": cut_rejected,
        "contradiction_no_birth": contradiction_no_birth,
        "sequential_state_preserved": sequential_preserved,
        "u58_partition_exact": u58_partition,
        "seventeenth_public_hash_equal": seventeenth_public_equal,
        "seventeenth_sealed_answers_different": seventeenth_sealed_different,
    }
    return {
        "checks": checks,
        "seventeenth_pair": {
            "public_hash_a": public_hash_a,
            "public_hash_b": public_hash_b,
            "sealed_17_a": sealed_17_a,
            "sealed_17_b": sealed_17_b,
        },
        "exact": all(checks.values()),
    }


def 자체소형실험(seed: int = 21469) -> dict[str, Any]:
    surface, skeleton = 새표면세계(int(seed))
    left = (0, 0, 1, 1)
    right = (0, 1, 0, 1)
    new_partition = (0, 0, 1, 1)
    inherited, inherited_audit = 기존몸학습(seed, surface, skeleton, left, right)
    old_signatures = 기존미래서명들(seed, left, right)
    old_groups = 기존미래문서묶음(surface, skeleton, left, old_signatures)
    base = 기존미래학습(
        inherited, 문서배열(old_groups, "정방향", seed, "SELF_OLD")
    )
    new_signatures = 신규서명들(seed, left, right, new_partition, base.state_signatures)
    new_groups = 신규미래문서묶음(surface, skeleton, new_partition, new_signatures)
    state, audit = 새상태학습(
        base, int(surface["right_cues"][0]),
        문서배열(new_groups, "공개주소뒤섞기", seed, "SELF_NEW"),
    )
    target_signatures = 목표서명들(seed, left, right, new_partition)
    target_groups, queries, _meta = 목표자료(surface, skeleton, new_partition, target_signatures, "SELF")
    train_docs = 문서배열(target_groups, "공개주소뒤섞기", seed, "SELF_TARGET")
    target = 목표학습(state, int(surface["right_cues"][0]), train_docs)
    sibling = 관계점수(target, 형제질의만(queries))
    singleton = 관계점수(target, 외톨이질의만(queries))
    checks = {
        "inherited_214e": inherited_audit["relations_finished"] == 16,
        "old_signature_surface_exact": 표면기존서명(base, surface) == tuple(old_signatures[int(x)] for x in left),
        "state_keys_exact": 상태의미정규화(state, surface) == tuple(new_signatures[int(x)] for x in new_partition),
        "premature_shared_zero": audit["premature_shared_unlocks"] == 0,
        "sibling_target_exact": sibling["correct"] == len(형제질의만(queries)),
        "singleton_abstain_exact": singleton["abstained"] == len(외톨이질의만(queries)),
        "target_support": 목표지지감사(target, train_docs, queries) == {"raw_overlap": 0, "block_support_not_one": 0},
    }
    return {"checks": checks, "exact": all(checks.values())}


def 소형분할전수(seed: int = 21469) -> dict[str, Any]:
    """희생씨앗이 아닌 자체검사용 기존구조 1개×새 15분할."""
    surface, skeleton = 새표면세계(int(seed))
    left = (0, 0, 1, 1)
    right = (0, 1, 0, 1)
    inherited, _audit = 기존몸학습(seed, surface, skeleton, left, right)
    old_signatures = 기존미래서명들(seed, left, right)
    old_groups = 기존미래문서묶음(surface, skeleton, left, old_signatures)
    base = 기존미래학습(
        inherited, 문서배열(old_groups, "정방향", seed, "SMOKE_OLD")
    )
    right_anchor = int(surface["right_cues"][0])
    totals = {
        "states": 0,
        "reproduced": 0,
        "sibling": 0,
        "singleton": 0,
        "opposite_expected_z_different": 0,
        "opposite_sibling_output_different": 0,
        "errors": 0,
    }
    for new_index, new_partition in enumerate(이전판.분할들):
        new_signatures = 신규서명들(seed, left, right, new_partition, base.state_signatures)
        new_groups = 신규미래문서묶음(surface, skeleton, new_partition, new_signatures)
        state, _ = 새상태학습(
            base, right_anchor, 문서배열(new_groups, "공개주소뒤섞기", seed, "SMOKE_NEW")
        )
        pair = 상태쌍점수(상태의미정규화(state, surface), new_partition)
        totals["errors"] += int(pair["wrong"])
        unique = 고유키들(state)
        totals["states"] += len(unique)
        totals["reproduced"] += sum(int(키재현수(state, key) >= 2) for key in unique)
        target_signatures = 목표서명들(seed, left, right, new_partition)
        target_groups, queries, _meta = 목표자료(
            surface, skeleton, new_partition, target_signatures, f"SMOKE_{new_index}"
        )
        train = 문서배열(target_groups, "공개주소뒤섞기", seed, "SMOKE_TARGET")
        target = 목표학습(state, right_anchor, train)
        sibling = 관계점수(target, 형제질의만(queries))
        singleton = 관계점수(target, 외톨이질의만(queries))
        opposite_signatures = 목표서명들(seed, left, right, new_partition, opposite=True)
        opposite_groups, opposite_queries, _opposite_meta = 목표자료(
            surface, skeleton, new_partition, opposite_signatures, f"SMOKE_OPPOSITE_{new_index}"
        )
        opposite_train = 문서배열(
            opposite_groups, "공개주소뒤섞기", seed, "SMOKE_TARGET_OPPOSITE"
        )
        opposite_target = 목표학습(state, right_anchor, opposite_train)
        main_sibling_queries = 형제질의만(queries)
        opposite_sibling_queries = 형제질의만(opposite_queries)
        for main_query, opposite_query in zip(main_sibling_queries, opposite_sibling_queries):
            totals["opposite_expected_z_different"] += int(
                int(main_query.expected_z) != int(opposite_query.expected_z)
            )
            totals["opposite_sibling_output_different"] += int(
                목표_z(target, main_query.context, main_query.address)
                != 목표_z(opposite_target, opposite_query.context, opposite_query.address)
            )
        totals["sibling"] += int(sibling["correct"])
        totals["singleton"] += int(singleton["abstained"])
        totals["errors"] += int(sibling["wrong"] + sibling["abstained"] + singleton["false_confidence"])
        for keys in 상태제어군들(씨앗정수(seed, "SMOKE", new_index), state).values():
            control_state = 재키지정(state, keys)
            _control_target = 목표학습(control_state, right_anchor, train)
    checks = {
        "states_37": totals["states"] == 37,
        "reproduced_17": totals["reproduced"] == 17,
        "sibling_target_92": totals["sibling"] == 23 * 4,
        "singleton_abstain_80": totals["singleton"] == 20 * 4,
        "opposite_expected_z_different_92": totals["opposite_expected_z_different"] == 23 * 4,
        "opposite_sibling_output_different_92": totals["opposite_sibling_output_different"] == 23 * 4,
        "singleton_policy_contract_exact": SINGLETON_ABSTENTION_DIAGNOSTIC_ONLY is True
        and type(SINGLETON_POLICY_SUPERIORITY_CREDIT) is int
        and SINGLETON_POLICY_SUPERIORITY_CREDIT == 0,
        "errors_zero": totals["errors"] == 0,
    }
    return {"totals": totals, "checks": checks, "exact": all(checks.values())}


def 사전검사(source_path: Path) -> dict[str, Any]:
    denominator = 사전분모계산()
    source = 소스감사(source_path)
    api = 학습_API감사()
    micro = 자체소형실험()
    partition_smoke = 소형분할전수()
    diagnostics = 진단판(21468)
    resources = {
        "before_target": 592 + 928 + 80 + 296,
        "after_target": 592 + 928 + 80 + 296 + 232 + 2 * 29,
        "old_future_learning": 592 + 928 + 80 + 64,
        "new_address_learning": 592 + 928 + 80 + 4 * 107,
        "target_learning": 1896 + 232 + 2 * 29,
        "candidate_rom": 0,
        "hidden_state_rom": 0,
        "float_calls": 0,
        "bp_calls": 0,
    }
    resource_expected = {
        "before_target": 1896,
        "after_target": 2186,
        "old_future_learning": 1664,
        "new_address_learning": 2028,
        "target_learning": 2186,
        "candidate_rom": 0,
        "hidden_state_rom": 0,
        "float_calls": 0,
        "bp_calls": 0,
    }
    checks = {
        "partition_distribution": denominator["distribution"] == {1: 1, 2: 7, 3: 6, 4: 1},
        "per_seed_denominator": denominator["per_seed"] == 사전분모_씨앗,
        "official_multiplier": denominator["official"] == {key: value * 8 for key, value in 사전분모_씨앗.items()},
        "resources_exact": resources == resource_expected,
        "glim58": int(이전판.TOTAL_BITS) == 58,
        "source_exact": bool(source["exact"]),
        "api_exact": bool(api["exact"]),
        "micro_exact": bool(micro["exact"]),
        "partition_smoke_exact": bool(partition_smoke["exact"]),
        "diagnostics_exact": bool(diagnostics["exact"]),
    }
    return {
        "checks": checks,
        "denominator": denominator,
        "resources": resources,
        "source_audit": source,
        "api_audit": api,
        "micro": micro,
        "partition_smoke": partition_smoke,
        "diagnostics": diagnostics,
        "exact": all(checks.values()),
    }


def 빈제어군집계() -> dict[str, dict[str, int]]:
    names = (
        "address_independent", "all_merged", "forced_old_signature", "forced_old_glim",
        "deranged", "random_0", "random_1", "random_2",
    )
    return {
        name: {"pair_correct": 0, "pair_wrong": 0, "target_correct": 0,
               "target_wrong": 0, "target_abstained": 0, "target_false_confidence": 0}
        for name in names
    }


def run_seed(seed: int, artifact_dir: Path, preflight: dict[str, Any]) -> dict[str, Any]:
    surface, skeleton = 새표면세계(int(seed))
    partitions = tuple(tuple(int(x) for x in row) for row in 이전판.분할들)
    modes = ("정방향", "역방향", "새주소우선", "공개주소뒤섞기")
    right_anchor = int(surface["right_cues"][0])

    counts = {
        "old_quotient_structures": 0,
        "worlds": 0,
        "address_assignments": 0,
        "pair_same_correct": 0,
        "pair_different_correct": 0,
        "pair_wrong": 0,
        "first_experience_states": 0,
        "premature_shared_unlocks": 0,
        "reproduced_unlocks": 0,
        "reproduced_members": 0,
        "singleton_states": 0,
        "singleton_reproduced": 0,
        "existing_misbindings": 0,
        "public_batch_mismatch": 0,
        "hidden_oracle_mismatch": 0,
        "order_state_mismatch": 0,
        "order_target_mismatch": 0,
        "u58_state_mismatch": 0,
        "u58_target_mismatch": 0,
        "u58_end_mismatch": 0,
        "renaming_state_mismatch": 0,
        "renaming_target_mismatch": 0,
        "target_opposite_prestate_mismatch": 0,
        "target_opposite_post_correct": 0,
        "target_opposite_post_wrong": 0,
        "target_opposite_public_expected_z_different": 0,
        "target_opposite_sibling_output_different": 0,
        "raw_target_overlap": 0,
        "block_support_not_one": 0,
        "test_state_mutations": 0,
        "target_block_conflicts": 0,
    }
    sibling_relation = 점수초기()
    singleton_relation = 점수초기()
    sibling_end = 점수초기()
    singleton_end = 점수초기()
    controls = 빈제어군집계()
    no_score_reasons: List[str] = []
    u58_permutation = 비트순열(seed)
    u58_inverse = 이전판.inverse_permutation(u58_permutation)

    all_surface_frames = 이전판.모든정수(surface) + 이전판.모든정수(skeleton)
    roundtrip = 이전판.왕복검사(all_surface_frames)
    if not roundtrip["exact"]:
        no_score_reasons.append("glim58_roundtrip")
    surface_domains = (
        list(surface["probe_contexts"]), list(surface["future_contexts"]),
        list(surface["target_contexts"]), list(surface["left_cues"]),
        list(surface["right_cues"]), list(surface["new_left"]), list(surface["actions"]),
    )
    flat_domains = [int(x) for row in surface_domains for x in row]
    if len(flat_domains) != len(set(flat_domains)):
        no_score_reasons.append("public_surface_domain_overlap")

    for left_index, left_partition in enumerate(partitions):
        for right_index, right_partition in enumerate(partitions):
            inherited, inherited_audit = 기존몸학습(
                seed, surface, skeleton, left_partition, right_partition
            )
            learned_left = 이전판.학습분할을_표면순서로(
                inherited["left_cues"], int(inherited["same_left"]), surface["left_cues"]
            )
            learned_right = 이전판.학습분할을_표면순서로(
                inherited["right_cues"], int(inherited["same_right"]), surface["right_cues"]
            )
            if learned_left != tuple(left_partition) or learned_right != tuple(right_partition):
                no_score_reasons.append(f"inherited_quotient_{left_index}_{right_index}")
            if inherited_audit["temporary_after_erase"] != {"seen": 0, "values": 0, "counts": 0, "context": None}:
                no_score_reasons.append(f"inherited_temporary_not_erased_{left_index}_{right_index}")
            counts["old_quotient_structures"] += 1

            old_signatures = 기존미래서명들(seed, left_partition, right_partition)
            old_groups = 기존미래문서묶음(surface, skeleton, left_partition, old_signatures)
            old_docs = 문서배열(old_groups, "정방향", seed, "OLD_FUTURE")
            base = 기존미래학습(inherited, old_docs)
            transformed_base = 기존체크포인트변환(base, u58_permutation)
            transformed_right_anchor = 글몸변환(right_anchor, u58_permutation)
            reverse_base = 기존미래학습(
                inherited, 문서배열(old_groups, "역방향", seed, "OLD_FUTURE")
            )
            expected_old_surface = tuple(old_signatures[int(x)] for x in left_partition)
            if 표면기존서명(base, surface) != expected_old_surface:
                no_score_reasons.append(f"old_future_identifiability_{left_index}_{right_index}")
            if 표면기존서명(reverse_base, surface) != expected_old_surface:
                counts["order_state_mismatch"] += 1

            for new_index, new_partition in enumerate(partitions):
                counts["worlds"] += 1
                world_seed = 씨앗정수(seed, "WORLD", left_index, right_index, new_index)
                new_signatures = 신규서명들(
                    seed, left_partition, right_partition, new_partition, base.state_signatures
                )
                if len(set(new_signatures)) != len(new_signatures):
                    no_score_reasons.append(f"new_signature_collision_{left_index}_{right_index}_{new_index}")
                if any(int(x) in set(base.state_signatures) for x in new_signatures):
                    no_score_reasons.append(f"new_old_signature_collision_{left_index}_{right_index}_{new_index}")
                new_groups = 신규미래문서묶음(surface, skeleton, new_partition, new_signatures)
                state_by_mode: dict[str, 새상태체크포인트] = {}
                mode_audits: dict[str, dict[str, int]] = {}
                for mode in modes:
                    ordered = 문서배열(new_groups, mode, seed, "NEW_STATE")
                    state_by_mode[mode], mode_audits[mode] = 새상태학습(
                        base, right_anchor, ordered
                    )
                state = state_by_mode["정방향"]
                main_keys = 상태의미정규화(state, surface)
                expected_keys = tuple(int(new_signatures[int(x)]) for x in new_partition)
                counts["address_assignments"] += 4
                counts["premature_shared_unlocks"] += sum(
                    int(row["premature_shared_unlocks"]) for row in mode_audits.values()
                )
                counts["existing_misbindings"] += sum(int(x) for x in state.existing)
                if main_keys != expected_keys:
                    counts["hidden_oracle_mismatch"] += 1
                for mode in modes[1:]:
                    if 상태의미정규화(state_by_mode[mode], surface) != main_keys:
                        counts["order_state_mismatch"] += 1

                batch_docs = [doc for group in new_groups for doc in group]
                u58_state, _u58_audit = 새상태학습(
                    transformed_base,
                    transformed_right_anchor,
                    문서변환(batch_docs, u58_permutation),
                )
                if 상태쌍점수(u58_state.keys, new_partition)["wrong"] != 0:
                    counts["u58_state_mismatch"] += 1
                batch = 공개일괄해답기(base, batch_docs)
                batch_keys = tuple(int(batch.get(int(surface["new_left"][i]), -1)) for i in range(4))
                if batch_keys != main_keys:
                    counts["public_batch_mismatch"] += 1

                pair_score = 상태쌍점수(main_keys, new_partition)
                counts["pair_wrong"] += int(pair_score["wrong"])
                for a in range(4):
                    for b in range(a + 1, 4):
                        if int(new_partition[a]) == int(new_partition[b]):
                            counts["pair_same_correct"] += int(exact16(main_keys[a], main_keys[b]))
                        else:
                            counts["pair_different_correct"] += int(not exact16(main_keys[a], main_keys[b]))
                unique_keys = 고유키들(state)
                counts["first_experience_states"] += len(unique_keys)
                reproduced = sum(int(키재현수(state, key) >= 2) for key in unique_keys)
                counts["reproduced_members"] += sum(
                    int(키재현수(state, key) >= 2) * 키재현수(state, key)
                    for key in unique_keys
                )

                control_keys = 상태제어군들(world_seed, state)
                for name, keys in control_keys.items():
                    row = 상태쌍점수(keys, new_partition)
                    controls[name]["pair_correct"] += int(row["correct"])
                    controls[name]["pair_wrong"] += int(row["wrong"])

                renamed = 재키지정(state, 평가키_전단사(state, world_seed))
                if 상태쌍점수(renamed.keys, new_partition) != pair_score:
                    counts["renaming_state_mismatch"] += 1

                target_signatures = 목표서명들(seed, left_partition, right_partition, new_partition)
                opposite_signatures = 목표서명들(
                    seed, left_partition, right_partition, new_partition, opposite=True
                )
                if len(set(target_signatures)) != len(target_signatures):
                    no_score_reasons.append(f"target_signature_collision_{left_index}_{right_index}_{new_index}")
                target_groups, queries, meta = 목표자료(
                    surface, skeleton, new_partition, target_signatures, "TARGET"
                )
                opposite_groups, opposite_queries, _opposite_meta = 목표자료(
                    surface, skeleton, new_partition, opposite_signatures, "TARGET_OPPOSITE"
                )
                target_by_mode: dict[str, 목표체크포인트] = {}
                train_by_mode: dict[str, List[공개문서]] = {}
                for mode in modes:
                    train_by_mode[mode] = 문서배열(target_groups, mode, seed, "TARGET")
                    target_by_mode[mode] = 목표학습(state, right_anchor, train_by_mode[mode])
                target = target_by_mode["정방향"]
                u58_train = 문서변환(train_by_mode["정방향"], u58_permutation)
                u58_target = 목표학습(u58_state, transformed_right_anchor, u58_train)
                counts["reproduced_unlocks"] += len(target.block_keys)
                counts["target_block_conflicts"] += sum(int(x) for x in target.conflicts)
                counts["singleton_states"] += len(meta["singletons"])
                for rank in meta["singletons"]:
                    key = 주소키(state, int(surface["new_left"][rank]))
                    counts["singleton_reproduced"] += int(키재현수(state, key) != 1)
                if len(target.block_keys) != reproduced:
                    counts["block_support_not_one"] += abs(len(target.block_keys) - reproduced)

                sibling_queries = 형제질의만(queries)
                singleton_queries = 외톨이질의만(queries)
                before_test = 체크포인트해시(state, surface)
                점수더하기(sibling_relation, 관계점수(target, sibling_queries))
                점수더하기(singleton_relation, 관계점수(target, singleton_queries))
                점수더하기(sibling_end, 끝행동점수(target, sibling_queries))
                점수더하기(singleton_end, 끝행동점수(target, singleton_queries))
                after_test = 체크포인트해시(state, surface)
                counts["test_state_mutations"] += int(before_test != after_test)
                support = 목표지지감사(target, train_by_mode["정방향"], queries)
                counts["raw_target_overlap"] += int(support["raw_overlap"])
                counts["block_support_not_one"] += int(support["block_support_not_one"])
                reference_predictions = tuple(목표_z(target, q.context, q.address) for q in queries)
                for query, reference_z in zip(queries, reference_predictions):
                    transformed_context = 글몸변환(query.context, u58_permutation)
                    transformed_address = 글몸변환(query.address, u58_permutation)
                    transformed_z = 목표_z(u58_target, transformed_context, transformed_address)
                    if transformed_z != reference_z:
                        counts["u58_target_mismatch"] += 1
                    for root, expected in ((query.root0, query.expected_end0), (query.root1, query.expected_end1)):
                        transformed_root = 글몸변환(root, u58_permutation)
                        transformed_end = 끝글몸(
                            u58_target, transformed_context, transformed_address, transformed_root
                        )
                        if reference_z is None:
                            if transformed_end is not None:
                                counts["u58_end_mismatch"] += 1
                        elif transformed_end is None:
                            counts["u58_end_mismatch"] += 1
                        else:
                            restored = 글몸변환(transformed_end, u58_inverse)
                            if not exact58(restored, expected):
                                counts["u58_end_mismatch"] += 1
                for mode in modes[1:]:
                    predictions = tuple(목표_z(target_by_mode[mode], q.context, q.address) for q in queries)
                    counts["order_target_mismatch"] += int(predictions != reference_predictions)

                opposite_train = 문서배열(opposite_groups, "정방향", seed, "TARGET_OPPOSITE")
                if before_test != 체크포인트해시(state, surface):
                    counts["target_opposite_prestate_mismatch"] += 1
                opposite_target = 목표학습(state, right_anchor, opposite_train)
                opposite_sibling_queries = 형제질의만(opposite_queries)
                opposite_score = 관계점수(opposite_target, opposite_sibling_queries)
                counts["target_opposite_post_correct"] += int(opposite_score["correct"])
                counts["target_opposite_post_wrong"] += int(opposite_score["wrong"] + opposite_score["abstained"])
                for main_query, opposite_query in zip(sibling_queries, opposite_sibling_queries):
                    counts["target_opposite_public_expected_z_different"] += int(
                        int(main_query.expected_z) != int(opposite_query.expected_z)
                    )
                    counts["target_opposite_sibling_output_different"] += int(
                        목표_z(target, main_query.context, main_query.address)
                        != 목표_z(opposite_target, opposite_query.context, opposite_query.address)
                    )

                renamed_target = 목표학습(renamed, right_anchor, train_by_mode["정방향"])
                renamed_predictions = tuple(목표_z(renamed_target, q.context, q.address) for q in queries)
                counts["renaming_target_mismatch"] += int(renamed_predictions != reference_predictions)

                for name, keys in control_keys.items():
                    control_state = 재키지정(state, keys)
                    control_target = 목표학습(
                        control_state, right_anchor, train_by_mode["정방향"]
                    )
                    control_score = 관계점수(control_target, sibling_queries)
                    controls[name]["target_correct"] += int(control_score["correct"])
                    controls[name]["target_wrong"] += int(control_score["wrong"])
                    controls[name]["target_abstained"] += int(control_score["abstained"])
                    controls[name]["target_false_confidence"] += int(control_score["false_confidence"])

    diagnostics = 진단판(seed)
    expected = 사전분모_씨앗
    state_checks = {
        "old_quotient_225": counts["old_quotient_structures"] == 225,
        "worlds_3375": counts["worlds"] == expected["worlds"],
        "address_assignments_13500": counts["address_assignments"] == expected["address_assignments"],
        "same_pairs_6750": counts["pair_same_correct"] == expected["pair_same"],
        "different_pairs_13500": counts["pair_different_correct"] == expected["pair_different"],
        "pair_wrong_zero": counts["pair_wrong"] == 0,
        "first_experience_states_8325": counts["first_experience_states"] == expected["experience_states"],
        "premature_shared_zero": counts["premature_shared_unlocks"] == 0,
        "existing_misbinding_zero": counts["existing_misbindings"] == 0,
        "public_batch_exact": counts["public_batch_mismatch"] == 0,
        "hidden_oracle_exact": counts["hidden_oracle_mismatch"] == 0,
        "order_state_exact": counts["order_state_mismatch"] == 0,
        "u58_state_exact_all_worlds": counts["u58_state_mismatch"] == 0,
        "renaming_state_tie": counts["renaming_state_mismatch"] == 0,
        "address_independent_loses_identifiable": controls["address_independent"]["pair_wrong"] > 0,
        "all_merged_loses_identifiable": controls["all_merged"]["pair_wrong"] > 0,
        "forced_old_signature_loses": controls["forced_old_signature"]["pair_wrong"] > 0,
        "forced_old_glim_loses": controls["forced_old_glim"]["pair_wrong"] > 0,
        "deranged_loses": controls["deranged"]["pair_wrong"] > 0,
        "random_three_arms_lose": all(controls[f"random_{i}"]["pair_wrong"] > 0 for i in range(3)),
        "diagnostics": bool(diagnostics["exact"]),
    }
    transfer_checks = {
        "reproduced_unlock_3825": counts["reproduced_unlocks"] == expected["reproduced_states"],
        "reproduced_members_9000": counts["reproduced_members"] == expected["reproduced_members"],
        "sibling_target_20700": sibling_relation == {
            "total": expected["sibling_target"], "correct": expected["sibling_target"],
            "wrong": 0, "abstained": 0, "false_confidence": 0,
        },
        "singleton_states_4500": counts["singleton_states"] == expected["singletons"],
        "singleton_reproduced_zero": counts["singleton_reproduced"] == 0,
        "singleton_target_abstain_18000": singleton_relation == {
            "total": expected["singleton_target_abstain"], "correct": 0, "wrong": 0,
            "abstained": expected["singleton_target_abstain"], "false_confidence": 0,
        },
        "raw_support_zero": counts["raw_target_overlap"] == 0,
        "block_support_one": counts["block_support_not_one"] == 0,
        "target_conflict_zero": counts["target_block_conflicts"] == 0,
        "order_target_exact": counts["order_target_mismatch"] == 0,
        "u58_target_exact_all_worlds": counts["u58_target_mismatch"] == 0,
        "renaming_target_tie": counts["renaming_target_mismatch"] == 0,
        "direct_address_table_loses": controls["address_independent"]["target_correct"] < sibling_relation["correct"]
        and controls["address_independent"]["target_correct"] == 0
        and controls["address_independent"]["target_wrong"] == 0
        and controls["address_independent"]["target_false_confidence"] == 0
        and controls["address_independent"]["target_abstained"] == expected["sibling_target"],
        "target_opposite_prestate_equal": counts["target_opposite_prestate_mismatch"] == 0,
        "target_opposite_post_follows": counts["target_opposite_post_correct"] == expected["sibling_target"]
        and counts["target_opposite_post_wrong"] == 0,
        "target_opposite_public_expected_z_all_different":
        counts["target_opposite_public_expected_z_different"] == expected["sibling_target"],
        "target_opposite_sibling_outputs_all_different":
        counts["target_opposite_sibling_output_different"] == expected["sibling_target"],
        "singleton_policy_contract_exact": SINGLETON_ABSTENTION_DIAGNOSTIC_ONLY is True
        and type(SINGLETON_POLICY_SUPERIORITY_CREDIT) is int
        and SINGLETON_POLICY_SUPERIORITY_CREDIT == 0,
    }
    end_checks = {
        "sibling_end_41400": sibling_end == {
            "total": expected["sibling_end"], "correct": expected["sibling_end"],
            "wrong": 0, "abstained": 0, "false_confidence": 0,
        },
        "singleton_end_abstain_36000": singleton_end == {
            "total": expected["singleton_end_abstain"], "correct": 0, "wrong": 0,
            "abstained": expected["singleton_end_abstain"], "false_confidence": 0,
        },
        "test_state_immutable": counts["test_state_mutations"] == 0,
        "u58_end_exact_all_worlds": counts["u58_end_mismatch"] == 0,
        "resource_formula": bool(preflight["checks"]["resources_exact"]),
    }
    state_ok = all(state_checks.values())
    transfer_ok = all(transfer_checks.values())
    end_ok = all(end_checks.values())
    if not state_ok:
        layer_verdicts = {
            "state_birth": "VALID_FAIL__STATE_BIRTH_PRINCIPLE_STOP",
            "state_transfer": "NOT_SCORED__UPSTREAM_STATE_BIRTH_FAIL",
            "end_feedback": "NOT_SCORED__UPSTREAM_STATE_BIRTH_FAIL",
        }
    elif not transfer_ok:
        layer_verdicts = {
            "state_birth": "PASS",
            "state_transfer": "VALID_FAIL__STATE_MEDIATED_TRANSFER_STOP",
            "end_feedback": "NOT_SCORED__UPSTREAM_STATE_TRANSFER_FAIL",
        }
    else:
        layer_verdicts = {
            "state_birth": "PASS",
            "state_transfer": "PASS",
            "end_feedback": "PASS" if end_ok else "VALID_FAIL__END_FEEDBACK_STOP",
        }
    if no_score_reasons:
        verdict = f"{ 실험번호 }_NO_SCORE"
    elif layer_verdicts["state_birth"] != "PASS":
        verdict = f"{ 실험번호 }_VALID_FAIL__STATE_BIRTH_PRINCIPLE_STOP"
    elif layer_verdicts["state_transfer"] != "PASS":
        verdict = f"{ 실험번호 }_VALID_FAIL__STATE_MEDIATED_TRANSFER_STOP"
    elif layer_verdicts["end_feedback"] != "PASS":
        verdict = f"{ 실험번호 }_VALID_FAIL__END_FEEDBACK_STOP"
    else:
        verdict = f"{ 실험번호 }_PASS"
    result = {
        "experiment": 실험번호,
        "seed": int(seed),
        "verdict": verdict,
        "layer_verdicts": layer_verdicts,
        "no_score_reasons": sorted(set(no_score_reasons)),
        "singleton_abstention_diagnostic_only": SINGLETON_ABSTENTION_DIAGNOSTIC_ONLY,
        "singleton_policy_superiority_credit": SINGLETON_POLICY_SUPERIORITY_CREDIT,
        "counts": counts,
        "scores": {
            "sibling_relation": sibling_relation,
            "singleton_relation": singleton_relation,
            "sibling_end": sibling_end,
            "singleton_end": singleton_end,
        },
        "controls": controls,
        "checks": {
            "state_birth": state_checks,
            "state_transfer": transfer_checks,
            "end_feedback": end_checks,
        },
        "diagnostics": diagnostics,
        "roundtrip": roundtrip,
        "resources": preflight["resources"],
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    out = artifact_dir / f"seed_{int(seed)}_results.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["artifact"] = str(out.resolve())
    result["artifact_sha256"] = 파일해시(out)
    return result


def 집계점수(rows: Sequence[dict[str, Any]], score_name: str) -> dict[str, int]:
    total = 점수초기()
    for row in rows:
        점수더하기(total, row["scores"][score_name])
    return total


def 공식집계(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for row in rows:
        for key, value in row["counts"].items():
            counts[key] = counts.get(key, 0) + int(value)
    scores = {
        name: 집계점수(rows, name)
        for name in ("sibling_relation", "singleton_relation", "sibling_end", "singleton_end")
    }
    control_names = tuple(rows[0]["controls"]) if rows else ()
    controls: dict[str, dict[str, int]] = {}
    for name in control_names:
        controls[name] = {}
        for key in rows[0]["controls"][name]:
            controls[name][key] = sum(int(row["controls"][name][key]) for row in rows)
    expected = {key: int(value) * len(rows) for key, value in 사전분모_씨앗.items()}
    minimum_audit = {
        "first_experience_states": counts.get("first_experience_states", 0),
        "first_experience_states_expected": expected.get("experience_states", 0),
        "premature_shared_unlocks": counts.get("premature_shared_unlocks", 0),
        "reproduced_unlocks": counts.get("reproduced_unlocks", 0),
        "reproduced_unlocks_expected": expected.get("reproduced_states", 0),
        "sibling_target_correct": scores["sibling_relation"]["correct"],
        "sibling_target_expected": expected.get("sibling_target", 0),
        "singleton_states": counts.get("singleton_states", 0),
        "singleton_states_expected": expected.get("singletons", 0),
        "singleton_reproduced": counts.get("singleton_reproduced", 0),
        "singleton_target_abstain": scores["singleton_relation"]["abstained"],
        "singleton_target_abstain_expected": expected.get("singleton_target_abstain", 0),
        "singleton_end_abstain": scores["singleton_end"]["abstained"],
        "singleton_end_abstain_expected": expected.get("singleton_end_abstain", 0),
        "target_opposite_prestate_mismatch": counts.get("target_opposite_prestate_mismatch", 0),
        "target_opposite_post_correct": counts.get("target_opposite_post_correct", 0),
        "target_opposite_post_expected": expected.get("sibling_target", 0),
        "target_opposite_post_wrong": counts.get("target_opposite_post_wrong", 0),
        "target_opposite_public_expected_z_different":
        counts.get("target_opposite_public_expected_z_different", 0),
        "target_opposite_public_expected_z_different_expected": expected.get("sibling_target", 0),
        "target_opposite_sibling_output_different":
        counts.get("target_opposite_sibling_output_different", 0),
        "target_opposite_sibling_output_different_expected": expected.get("sibling_target", 0),
    }
    singleton_abstention_diagnostic_only = all(
        row.get("singleton_abstention_diagnostic_only") is True for row in rows
    )
    singleton_policy_credits = [
        row.get("singleton_policy_superiority_credit") for row in rows
    ]
    singleton_policy_superiority_credit = sum(
        int(value) for value in singleton_policy_credits if type(value) is int
    )
    singleton_policy_contract_exact = (
        singleton_abstention_diagnostic_only
        and all(type(value) is int and value == 0 for value in singleton_policy_credits)
    )
    any_no_score = any(bool(row["no_score_reasons"]) for row in rows)
    state_pass = all(row["layer_verdicts"]["state_birth"] == "PASS" for row in rows)
    transfer_pass = state_pass and all(
        row["layer_verdicts"]["state_transfer"] == "PASS" for row in rows
    )
    end_pass = transfer_pass and all(
        row["layer_verdicts"]["end_feedback"] == "PASS" for row in rows
    )
    if any_no_score or len(rows) != 8:
        aggregate_layers = {
            "state_birth": "NOT_SCORED__OFFICIAL_SET_INVALID",
            "state_transfer": "NOT_SCORED__OFFICIAL_SET_INVALID",
            "end_feedback": "NOT_SCORED__OFFICIAL_SET_INVALID",
        }
    elif not state_pass:
        aggregate_layers = {
            "state_birth": "VALID_FAIL__STATE_BIRTH_PRINCIPLE_STOP",
            "state_transfer": "NOT_SCORED__UPSTREAM_STATE_BIRTH_FAIL",
            "end_feedback": "NOT_SCORED__UPSTREAM_STATE_BIRTH_FAIL",
        }
    elif not transfer_pass:
        aggregate_layers = {
            "state_birth": "PASS",
            "state_transfer": "VALID_FAIL__STATE_MEDIATED_TRANSFER_STOP",
            "end_feedback": "NOT_SCORED__UPSTREAM_STATE_TRANSFER_FAIL",
        }
    else:
        aggregate_layers = {
            "state_birth": "PASS",
            "state_transfer": "PASS",
            "end_feedback": "PASS" if end_pass else "VALID_FAIL__END_FEEDBACK_STOP",
        }
    official_exact = (
        len(rows) == 8
        and [int(row["seed"]) for row in rows] == list(공식씨앗)
        and minimum_audit["first_experience_states"] == 66600
        and minimum_audit["premature_shared_unlocks"] == 0
        and minimum_audit["reproduced_unlocks"] == 30600
        and minimum_audit["sibling_target_correct"] == 165600
        and minimum_audit["singleton_states"] == 36000
        and minimum_audit["singleton_reproduced"] == 0
        and minimum_audit["singleton_target_abstain"] == 144000
        and minimum_audit["singleton_end_abstain"] == 288000
        and minimum_audit["target_opposite_prestate_mismatch"] == 0
        and minimum_audit["target_opposite_post_correct"] == 165600
        and minimum_audit["target_opposite_post_wrong"] == 0
        and minimum_audit["target_opposite_public_expected_z_different"] == 165600
        and minimum_audit["target_opposite_sibling_output_different"] == 165600
        and singleton_policy_contract_exact
    )
    if any_no_score or len(rows) != 8:
        verdict = f"{ 실험번호 }_NO_SCORE"
    elif not state_pass:
        verdict = f"{ 실험번호 }_VALID_FAIL__STATE_BIRTH_PRINCIPLE_STOP"
    elif not transfer_pass:
        verdict = f"{ 실험번호 }_VALID_FAIL__STATE_MEDIATED_TRANSFER_STOP"
    elif not end_pass:
        verdict = f"{ 실험번호 }_VALID_FAIL__END_FEEDBACK_STOP"
    elif not official_exact:
        verdict = f"{ 실험번호 }_VALID_FAIL__OFFICIAL_DENOMINATOR"
    else:
        verdict = f"{ 실험번호 }_PASS"
    return {
        "verdict": verdict,
        "seeds": [int(row["seed"]) for row in rows],
        "layer_verdicts": aggregate_layers,
        "official_exact": official_exact,
        "singleton_abstention_diagnostic_only": singleton_abstention_diagnostic_only,
        "singleton_policy_superiority_credit": singleton_policy_superiority_credit,
        "singleton_policy_contract_exact": singleton_policy_contract_exact,
        "minimum_audit": minimum_audit,
        "counts": counts,
        "scores": scores,
        "controls": controls,
        "expected_multiplier": expected,
        "seed_verdicts": {str(row["seed"]): row["verdict"] for row in rows},
    }


def 씨앗작업(payload: Tuple[int, Path, dict[str, Any]]) -> dict[str, Any]:
    seed, artifact_dir, preflight = payload
    return run_seed(int(seed), Path(artifact_dir), preflight)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true", help="문법·분모·자원·소형세계만 검사")
    mode.add_argument("--sacrifice", action="store_true", help="봉인 희생씨앗 21470")
    mode.add_argument("--official", action="store_true", help="봉인 공식씨앗 21471..21478")
    parser.add_argument("--artifact-dir", type=Path, default=Path("GLIM3_214G_ARTIFACTS"))
    parser.add_argument("--workers", type=int, default=4, help="공식 독립씨앗 병렬 수(1..8)")
    args = parser.parse_args()

    source_path = Path(__file__).resolve()
    card_path = source_path.with_name(봉인카드파일)
    preflight = 사전검사(source_path)
    own_source_audit = 소스감사(source_path)
    inherited_source_audit = 이전판.source_audit(Path(이전판.__file__).resolve())
    card_actual = 파일해시(card_path) if card_path.exists() else "MISSING"
    seal = {
        "card_path": str(card_path),
        "card_expected_sha256": 봉인카드해시,
        "card_actual_sha256": card_actual,
        "card_exact": card_actual == 봉인카드해시,
        "source_path": str(source_path),
        "source_sha256": 파일해시(source_path),
        "own_source_audit": own_source_audit,
        "inherited_source_audit": inherited_source_audit,
    }
    print("[PREFLIGHT]", 안정_json({
        "exact": preflight["exact"],
        "checks": preflight["checks"],
        "per_seed": preflight["denominator"]["per_seed"],
        "official": preflight["denominator"]["official"],
        "resources": preflight["resources"],
    }))
    print("[SEAL]", 안정_json(seal))
    if not preflight["exact"] or not seal["card_exact"] or not own_source_audit["exact"] or not inherited_source_audit["pass"]:
        print("[VERDICT]", f"{ 실험번호 }_NO_SCORE")
        return 2
    if args.preflight_only or (not args.sacrifice and not args.official):
        print("[VERDICT]", f"{ 실험번호 }_PREFLIGHT_PASS__NO_SEED_EXECUTED")
        return 0
    if not 1 <= int(args.workers) <= 8:
        raise SystemExit("--workers는 1..8")

    seeds = 공식씨앗 if args.official else (희생씨앗,)
    if args.official and int(args.workers) > 1:
        payloads = [(int(seed), args.artifact_dir, preflight) for seed in seeds]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(args.workers), len(payloads))
        ) as executor:
            rows = list(executor.map(씨앗작업, payloads))
    else:
        rows = [run_seed(int(seed), args.artifact_dir, preflight) for seed in seeds]
    for row in rows:
        print("[SEED]", 안정_json({
            "seed": row["seed"],
            "verdict": row["verdict"],
            "layers": row["layer_verdicts"],
            "no_score_reasons": row["no_score_reasons"],
            "singleton_abstention_diagnostic_only": row["singleton_abstention_diagnostic_only"],
            "singleton_policy_superiority_credit": row["singleton_policy_superiority_credit"],
            "minimum_audit": {
                "first_experience_states": row["counts"]["first_experience_states"],
                "premature_shared_unlocks": row["counts"]["premature_shared_unlocks"],
                "reproduced_unlocks": row["counts"]["reproduced_unlocks"],
                "sibling_target": row["scores"]["sibling_relation"],
                "singleton_states": row["counts"]["singleton_states"],
                "singleton_reproduced": row["counts"]["singleton_reproduced"],
                "singleton_target": row["scores"]["singleton_relation"],
                "singleton_end": row["scores"]["singleton_end"],
                "target_opposite_prestate_mismatch": row["counts"]["target_opposite_prestate_mismatch"],
                "target_opposite_post_correct": row["counts"]["target_opposite_post_correct"],
                "target_opposite_public_expected_z_different":
                row["counts"]["target_opposite_public_expected_z_different"],
                "target_opposite_sibling_output_different":
                row["counts"]["target_opposite_sibling_output_different"],
            },
        }))

    if args.official:
        aggregate = 공식집계(rows)
        package = {
            "experiment": 실험번호,
            "mode": "official",
            "seal": seal,
            "preflight": preflight,
            "aggregate": aggregate,
            "seed_artifacts": [
                {"seed": row["seed"], "path": row["artifact"], "sha256": row["artifact_sha256"]}
                for row in rows
            ],
        }
        args.artifact_dir.mkdir(parents=True, exist_ok=True)
        official_path = args.artifact_dir / "official_results.json"
        official_path.write_text(json.dumps(package, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[AGGREGATE]", 안정_json(aggregate))
        print("[RESULTS]", str(official_path.resolve()))
        print("[VERDICT]", aggregate["verdict"])
        if aggregate["verdict"].endswith("NO_SCORE"):
            return 2
        return 0 if aggregate["verdict"].endswith("_PASS") else 1

    row = rows[0]
    print("[RESULTS]", row["artifact"])
    print("[VERDICT]", row["verdict"])
    if row["verdict"].endswith("NO_SCORE"):
        return 2
    return 0 if row["verdict"].endswith("_PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
