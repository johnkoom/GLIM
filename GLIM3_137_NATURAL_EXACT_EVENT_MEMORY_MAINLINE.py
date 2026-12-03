#!/usr/bin/env python3
"""GLIM3 137: 검증된 자연 정확주소 사건기억 통합 모듈.

134~136에서 통과한 최소 원리만 남긴다.

- 낱말은 가역 58비트 글몸의 정확주소다.
- 사건은 (술어, 주어, 목적어) 주소 세쌍이다.
- 최근 사건은 최대 8칸만 보관한다.
- 술어+질의 참여자가 정확히 한 칸과 완전일치할 때만 반대 역할을 읽는다.
- 모호하면 유보하고, 호출자가 명시적으로 지운다.
- 발동 때만 읽은 낱말을 방출하고 비발동은 몸통 출력을 그대로 통과시킨다.

유사도, Hamming 거리, float 의미기하, 학습, 영구 추가는 없다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114


CODE_VERSION = "GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE_V1"
CAPACITY = 8
SELFTEST_RESULTS = Path("glim3_137_natural_exact_event_memory_selftest.json")


class ReadDirection(str, Enum):
    SUBJECT_TO_OBJECT = "주어에서_목적어"
    OBJECT_TO_SUBJECT = "목적어에서_주어"


@dataclass(frozen=True)
class EventSlot:
    predicate_address: bytes
    subject_address: bytes
    object_address: bytes


@dataclass(frozen=True)
class ReadResult:
    fired: bool
    value: str | None
    reason: str
    matched_slot: int | None


def word_address(word: str) -> bytes:
    """낱말을 길이머리와 음절별 가역 58비트 글몸으로 바꾼다."""
    return a104.exact_word_address(word)


def restore_word(address: bytes) -> str:
    """정확주소를 원래 낱말로 역복원한다."""
    return d114.decode_exact_word_address(address)


class NaturalExactEventMemory:
    """최근 자연사건을 최대 8칸 보관하는 결정론적 유한장부."""

    def __init__(self, capacity: int = CAPACITY) -> None:
        if capacity != CAPACITY:
            raise ValueError("검증된 통합판의 사건칸은 정확히 8개다")
        self._slots: list[EventSlot] = []

    @property
    def active_slots(self) -> int:
        return len(self._slots)

    def write(self, predicate: str, subject: str, object_: str) -> None:
        slot = EventSlot(
            predicate_address=word_address(predicate),
            subject_address=word_address(subject),
            object_address=word_address(object_),
        )
        if len(self._slots) == CAPACITY:
            self._slots.pop(0)
        self._slots.append(slot)

    def read(
        self,
        predicate: str,
        participant: str,
        direction: ReadDirection,
    ) -> ReadResult:
        predicate_address = word_address(predicate)
        participant_address = word_address(participant)
        if direction == ReadDirection.SUBJECT_TO_OBJECT:
            key_name = "subject_address"
            value_name = "object_address"
        elif direction == ReadDirection.OBJECT_TO_SUBJECT:
            key_name = "object_address"
            value_name = "subject_address"
        else:
            raise ValueError(f"알 수 없는 읽기 방향: {direction}")

        matches = [
            index for index, slot in enumerate(self._slots)
            if slot.predicate_address == predicate_address
            and getattr(slot, key_name) == participant_address
        ]
        if not matches:
            return ReadResult(False, None, "일치없음_유보", None)
        if len(matches) != 1:
            return ReadResult(False, None, "여러칸일치_유보", None)
        index = matches[0]
        value = restore_word(getattr(self._slots[index], value_name))
        return ReadResult(True, value, "고유완전일치", index)

    def erase(self) -> None:
        """활성 사건장부를 명시적으로 전부 지운다."""
        self._slots.clear()


def split_lane_output(base_output: str, read_result: ReadResult) -> str:
    """발동하면 장부값, 유보하면 몸통 출력을 한 글자도 바꾸지 않는다."""
    return read_result.value if read_result.fired else base_output


def self_test() -> dict[str, Any]:
    memory = NaturalExactEventMemory()
    events = [
        ("읽었다", "철수", "책"),
        ("보았다", "영희", "별"),
        ("만들었다", "세종", "한글"),
        ("건넸다", "민수", "편지"),
        ("찾았다", "아이", "열쇠"),
        ("심었다", "농부", "나무"),
        ("그렸다", "화가", "바다"),
        ("열었다", "선장", "문"),
    ]
    inverse_mismatches = 0
    for predicate, subject, object_ in events:
        memory.write(predicate, subject, object_)
        for word in (predicate, subject, object_):
            inverse_mismatches += int(restore_word(word_address(word)) != word)

    forward = memory.read(
        "읽었다", "철수", ReadDirection.SUBJECT_TO_OBJECT
    )
    reverse = memory.read(
        "보았다", "별", ReadDirection.OBJECT_TO_SUBJECT
    )
    base = "몸통원문"
    miss = memory.read(
        "없는술어", "철수", ReadDirection.SUBJECT_TO_OBJECT
    )
    off_trigger_exact = split_lane_output(base, miss) == base

    memory.write("새사건", "새주어", "새목적어")
    evicted = not memory.read(
        "읽었다", "철수", ReadDirection.SUBJECT_TO_OBJECT
    ).fired
    bounded = memory.active_slots == CAPACITY

    memory.write("겹친다", "같은이", "첫째")
    memory.write("겹친다", "같은이", "둘째")
    ambiguous = memory.read(
        "겹친다", "같은이", ReadDirection.SUBJECT_TO_OBJECT
    )
    ambiguity_abstained = not ambiguous.fired and ambiguous.reason == "여러칸일치_유보"

    memory.erase()
    erased = memory.active_slots == 0
    checks = {
        "주소_역복원": inverse_mismatches == 0,
        "정방향_읽기": forward.fired and forward.value == "책",
        "역방향_읽기": reverse.fired and reverse.value == "영희",
        "비발동_몸통완전통과": off_trigger_exact,
        "8칸_상한과_가장오래된칸퇴거": bounded and evicted,
        "모호성_유보": ambiguity_abstained,
        "명시적_지우기": erased,
    }
    return {
        "code_version": CODE_VERSION,
        "passed": all(checks.values()),
        "checks": checks,
        "constants": {
            "capacity": CAPACITY,
            "similarity_operations": 0,
            "learned_parameters": 0,
            "persistent_addition": 0,
        },
    }


def main() -> None:
    result = self_test()
    temporary = SELFTEST_RESULTS.with_suffix(SELFTEST_RESULTS.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(SELFTEST_RESULTS)
    print(f"[137] {'PASS' if result['passed'] else 'FAIL'}")
    for name, ok in result["checks"].items():
        print(f"  {'PASS' if ok else 'FAIL'} {name}")


if __name__ == "__main__":
    main()
