#!/usr/bin/env python3
"""GLIM3 141: 검증된 화자 자리주소를 유한 담화 실체상태로 봉인한다.

140에서 통과한 최소 원리만 담는다.

- 1인칭 표면형은 현재 화자 자리주소에 결속한다.
- 제3자 낱말은 기존 가역 58비트 exact 주소를 유지한다.
- 한 대화의 참여자는 최대 8명이다.
- 대화 경계에서 모든 상태를 명시적으로 지운다.
- 학습, 유사도, Hamming 거리, 영구 추가는 없다.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137


CODE_VERSION = "GLIM3_141_FINITE_DEICTIC_ENTITY_STATE_V1"
MAX_PARTICIPANTS = 8
FIRST_PERSON_FORMS = frozenset(
    {"나는", "난", "내가", "저는", "전", "제가", "우리는", "우린", "우리가", "저희는", "저희가"}
)
SELFTEST_RESULTS = Path("glim3_141_finite_deictic_entity_state_selftest.json")


class AddressKind(str, Enum):
    SPEAKER_SLOT = "화자자리"
    LEXICAL_WORD = "낱말주소"


@dataclass(frozen=True)
class EntityAddress:
    kind: AddressKind
    document_id: str
    payload: bytes


class FiniteDeicticEntityState:
    """현재 대화의 화자자리와 낱말주소를 분리하는 결정론적 상태."""

    def __init__(self) -> None:
        self._document_id: str | None = None
        self._participants: tuple[str, ...] = ()
        self._speaker_id: str | None = None

    @property
    def active(self) -> bool:
        return self._document_id is not None

    @property
    def current_speaker(self) -> str | None:
        return self._speaker_id

    def begin_document(self, document_id: str, participant_ids: list[str]) -> None:
        unique = tuple(dict.fromkeys(str(item) for item in participant_ids))
        if not document_id:
            raise ValueError("문서 ID가 비었다")
        if not unique or len(unique) > MAX_PARTICIPANTS:
            raise ValueError("참여자는 1명 이상 8명 이하여야 한다")
        self._document_id = str(document_id)
        self._participants = unique
        self._speaker_id = None

    def begin_turn(self, speaker_id: str) -> None:
        if self._document_id is None:
            raise RuntimeError("대화 문서를 먼저 열어야 한다")
        speaker_id = str(speaker_id)
        if speaker_id not in self._participants:
            raise ValueError("등록되지 않은 화자다")
        self._speaker_id = speaker_id

    def resolve(self, surface: str) -> EntityAddress:
        if self._document_id is None:
            raise RuntimeError("활성 대화가 없다")
        if surface in FIRST_PERSON_FORMS:
            if self._speaker_id is None:
                raise RuntimeError("현재 화자가 없는 1인칭 결속은 금지한다")
            payload = self._speaker_id.encode("utf-8")
            return EntityAddress(AddressKind.SPEAKER_SLOT, self._document_id, payload)
        return EntityAddress(
            AddressKind.LEXICAL_WORD,
            self._document_id,
            g137.word_address(surface),
        )

    def restore_lexical(self, address: EntityAddress) -> str:
        if address.kind != AddressKind.LEXICAL_WORD:
            raise ValueError("화자 자리주소를 낱말로 역복원할 수 없다")
        return g137.restore_word(address.payload)

    def erase(self) -> None:
        self._document_id = None
        self._participants = ()
        self._speaker_id = None


def self_test() -> dict[str, Any]:
    state = FiniteDeicticEntityState()
    state.begin_document("대화1", ["화자A", "화자B"])
    state.begin_turn("화자A")
    a_forms = [state.resolve(form) for form in ("나는", "저는", "내가", "제가")]
    same_speaker_variants = len(set(a_forms)) == 1

    state.begin_turn("화자B")
    b_address = state.resolve("나는")
    turn_change_separates = b_address != a_forms[0]

    lexical = state.resolve("철수")
    lexical_roundtrip = state.restore_lexical(lexical) == "철수"
    lexical_separate_kind = lexical.kind == AddressKind.LEXICAL_WORD

    rejected_unknown_speaker = False
    try:
        state.begin_turn("화자C")
    except ValueError:
        rejected_unknown_speaker = True

    rejected_over_capacity = False
    try:
        state.begin_document("과밀", [str(index) for index in range(9)])
    except ValueError:
        rejected_over_capacity = True

    state.erase()
    erased = not state.active and state.current_speaker is None
    checks = {
        "같은화자_다른1인칭형_동일주소": same_speaker_variants,
        "발화차례변경_화자주소분리": turn_change_separates,
        "제3자낱말_정확역복원": lexical_roundtrip,
        "화자자리와낱말주소_종류분리": lexical_separate_kind,
        "미등록화자_거부": rejected_unknown_speaker,
        "참여자8명상한": rejected_over_capacity,
        "명시적지우기": erased,
    }
    return {
        "code_version": CODE_VERSION,
        "passed": all(checks.values()),
        "checks": checks,
        "constants": {
            "max_participants": MAX_PARTICIPANTS,
            "first_person_forms": sorted(FIRST_PERSON_FORMS),
            "learned_parameters": 0,
            "similarity_operations": 0,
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
    print(f"[141] {'PASS' if result['passed'] else 'FAIL'}")
    for name, passed in result["checks"].items():
        print(f"  {'PASS' if passed else 'FAIL'} {name}")


if __name__ == "__main__":
    main()

