#!/usr/bin/env python3
"""GLIM3 통합결속기: 129의 자연 사건을 150의 정확주소 출력 소켓에 잇는다.

이 모듈은 새 의미모형을 학습하지 않는다. 검증된 세 부품만 직렬로 연결한다.

1. GLIM3 129의 동결 T1 스캐너가 입력에 실제로 있는 주어-목적어-서술어를 찾는다.
2. GLIM3 150이 화자/사건/역할을 가역 58비트 정확주소로 보관한다.
3. 명시적 역할질문이 고유하게 복원될 때만 그 낱말을 직접 출력한다.

일치가 없거나 둘 이상이면 발동하지 않는다. 이때 호출자는 GLIM3 101 출력을 그대로
사용해야 한다. CCTC, 외부 사전학습 모형, 임베딩, 유사도, 역전파는 사용하지 않는다.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any, Literal

import GLIM3_129_NATURAL_BINARY_EVENT_GRAPH as g129
import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_141_FINITE_DEICTIC_ENTITY_STATE as g141
import GLIM3_150_BATTLESHIP_MAINLINE as g150


CODE_VERSION = "GLIM3_INTEGRATED_BINDER_V1"
QUALIFIED_BASES_PATH = Path(__file__).with_name("glim3_117e_qualified_nominal_bases.json")
EVENT_CAPACITY = 8
DEFAULT_PARTICIPANTS = ("사용자", "글림")

Direction = Literal["S_TO_O", "O_TO_S"]

_S_TO_O = re.compile(
    r"^\s*(?P<participant>.+?)(?:은|는|이|가)\s+(?:무엇을|뭘)\s+"
    r"(?P<predicate>[^?？]+?)\s*[?？]\s*$"
)
_O_TO_S = re.compile(
    r"^\s*(?P<participant>.+?)(?:을|를)\s+누가\s+"
    r"(?P<predicate>[^?？]+?)\s*[?？]\s*$"
)


def _load_qualified_bases() -> frozenset[str]:
    payload = json.loads(QUALIFIED_BASES_PATH.read_text(encoding="utf-8"))
    bases = payload.get("bases")
    if not isinstance(bases, list) or not bases:
        raise ValueError("동결 명사 기저 자산이 비었어")
    return frozenset(str(item) for item in bases)


QUALIFIED_BASES = _load_qualified_bases()


def has_final_consonant(word: str) -> bool:
    """마지막 한글 음절의 받침 유무만 결정론적으로 판정한다."""
    if not word:
        return False
    code = ord(word[-1])
    return 0xAC00 <= code <= 0xD7A3 and (code - 0xAC00) % 28 != 0


def topic_particle(word: str) -> str:
    return "은" if has_final_consonant(word) else "는"


def object_particle(word: str) -> str:
    return "을" if has_final_consonant(word) else "를"


@dataclass(frozen=True)
class BinderQuery:
    direction: Direction
    predicate: str
    participant: str
    turn_hex: str | None = None


@dataclass(frozen=True)
class BoundEvent:
    event_index: int
    sentence: str
    subject: str
    object: str
    predicate: str
    turn_hex: str
    ask_object: str
    ask_subject: str


@dataclass(frozen=True)
class BinderAnswer:
    fired: bool
    value: str | None
    reason: str
    query: BinderQuery | None


def parse_natural_query(text: str) -> BinderQuery | None:
    """증명 범위인 두 명시적 역할질문만 받는다."""
    match = _S_TO_O.match(text)
    if match:
        return BinderQuery(
            direction="S_TO_O",
            predicate=match.group("predicate").strip(),
            participant=match.group("participant").strip(),
        )
    match = _O_TO_S.match(text)
    if match:
        return BinderQuery(
            direction="O_TO_S",
            predicate=match.group("predicate").strip(),
            participant=match.group("participant").strip(),
        )
    return None


def _split_sentences(text: str) -> list[str]:
    pieces = re.split(r"[\r\n]+|(?<=[.!。！])\s+", text)
    return [piece.strip().rstrip(".!。！ ") for piece in pieces if piece.strip()]


class IntegratedBinder:
    """대화 하나에 한정된 8칸 가역 사건결속 상태."""

    def __init__(
        self,
        document_id: str = "glim3-web-session",
        participants: tuple[str, ...] = DEFAULT_PARTICIPANTS,
    ) -> None:
        self.document_id = str(document_id)
        self.participants = tuple(dict.fromkeys(str(item) for item in participants))
        if not self.participants or len(self.participants) > 8:
            raise ValueError("참여자는 1명 이상 8명 이하여야 해")
        self.ship = g150.GLIM3Battleship()
        self._records: list[BoundEvent] = []
        self._next_index = 0
        self._current_speaker = self.participants[0]
        self._open()

    def _open(self) -> None:
        self.ship.begin_document(self.document_id, list(self.participants))
        self.ship.begin_turn(self._current_speaker)

    def reset(self) -> None:
        self.ship.erase()
        self._records.clear()
        self._next_index = 0
        self._current_speaker = self.participants[0]
        self._open()

    def begin_turn(self, speaker_id: str) -> None:
        speaker_id = str(speaker_id)
        if speaker_id not in self.participants:
            raise ValueError("등록되지 않은 화자야")
        self.ship.begin_turn(speaker_id)
        self._current_speaker = speaker_id

    def observe(self, text: str, speaker_id: str = "사용자") -> list[BoundEvent]:
        """동결 T1 스캐너가 직접 찾은 사건만 150에 기록한다."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("입력 문장이 비었어")
        self.begin_turn(speaker_id)
        added: list[BoundEvent] = []
        for sentence in _split_sentences(text):
            event = g129.extract_t1(sentence, QUALIFIED_BASES)
            if event is None:
                continue
            event_index = self._next_index
            turn = self.ship.write(
                event_index,
                0,
                event["predicate"],
                event["subject"],
                event["object"],
            )
            record = BoundEvent(
                event_index=event_index,
                sentence=event["sentence"],
                subject=event["subject"],
                object=event["object"],
                predicate=event["predicate"],
                turn_hex=turn.hex(),
                ask_object=(
                    f"{event['subject']}{topic_particle(event['subject'])} "
                    f"무엇을 {event['predicate']}?"
                ),
                ask_subject=(
                    f"{event['object']}{object_particle(event['object'])} "
                    f"누가 {event['predicate']}?"
                ),
            )
            self._next_index += 1
            self._records.append(record)
            if len(self._records) > EVENT_CAPACITY:
                self._records.pop(0)
            added.append(record)
        return added

    @staticmethod
    def _turn_bytes(turn_hex: str | None) -> bytes | None:
        if turn_hex is None:
            return None
        try:
            return bytes.fromhex(turn_hex)
        except ValueError as error:
            raise ValueError("사건주소가 올바른 16진수가 아니야") from error

    def _read_subject(
        self, turn: bytes | None, predicate: str, object_surface: str
    ) -> str | None:
        """144의 슬롯에서 목적어→주어를 같은 exact 규칙으로 역방향 읽는다."""
        predicate_address = g137.word_address(predicate)
        object_address = g137.word_address(object_surface)
        matches = [
            slot
            for slot in self.ship.events.slots
            if (turn is None or slot.turn == turn)
            and slot.predicate == predicate_address
            and slot.object == object_address
        ]
        if len(matches) != 1:
            return None
        address = matches[0].subject
        if address.kind == g141.AddressKind.LEXICAL_WORD:
            return g137.restore_word(address.payload)
        return address.payload.decode("utf-8")

    def answer_query(self, query: BinderQuery, speaker_id: str = "사용자") -> BinderAnswer:
        self.begin_turn(speaker_id)
        turn = self._turn_bytes(query.turn_hex)
        if query.direction == "S_TO_O":
            result = self.ship.read(turn, query.predicate, query.participant)
            return BinderAnswer(result.fired, result.value, result.reason, query)
        if query.direction == "O_TO_S":
            value = self._read_subject(turn, query.predicate, query.participant)
            return BinderAnswer(
                value is not None,
                value,
                "역할역방향_고유일치" if value is not None else "모호또는없음_유보",
                query,
            )
        raise ValueError("지원하지 않는 역할 방향이야")

    def answer_natural(self, text: str, speaker_id: str = "사용자") -> BinderAnswer:
        query = parse_natural_query(text)
        if query is None:
            return BinderAnswer(False, None, "명시적역할질문아님_유보", None)
        return self.answer_query(query, speaker_id)

    def split_output(self, base_output: str, answer: BinderAnswer) -> str:
        """150의 출력 소켓: 발동값 또는 101 몸통을 수정 없이 선택한다."""
        result = g150.BattleRead(answer.fired, answer.value, answer.reason)
        return self.ship.split_output(base_output, result)

    def state(self) -> dict[str, Any]:
        return {
            "code_version": CODE_VERSION,
            "event_capacity": EVENT_CAPACITY,
            "event_count": len(self._records),
            "events": [asdict(record) for record in self._records],
            "current_speaker": self._current_speaker,
            "external_model": None,
            "cctc": None,
            "learned_parameters_added": 0,
        }


def self_test() -> dict[str, Any]:
    binder = IntegratedBinder(document_id="통합결속기자기시험")
    sentence = "열한 번째 책을 집필 중이시던 엄마는 작가로서 내게 조언을 건네셨다"
    events = binder.observe(sentence)
    parsed = len(events) == 1
    if parsed:
        event = events[0]
        forward = binder.answer_natural(event.ask_object)
        reverse = binder.answer_natural(event.ask_subject)
        explicit = binder.answer_query(
            BinderQuery("S_TO_O", event.predicate, event.subject, event.turn_hex)
        )
    else:
        forward = reverse = explicit = BinderAnswer(False, None, "미발동", None)
    miss = binder.answer_natural("엄마는 무엇을 배워나갔다?")
    socket_hit = binder.split_output("GLIM3_101_몸통", forward)
    socket_miss = binder.split_output("GLIM3_101_몸통", miss)
    state_before_reset = binder.state()
    binder.reset()
    checks = {
        "129자연사건직접발동": parsed,
        "주어에서목적어직접출력": forward.value == "조언",
        "목적어에서주어직접출력": reverse.value == "엄마",
        "사건주소직접출력": explicit.value == "조언",
        "없는결속유보": not miss.fired,
        "발동시결속값직접출력": socket_hit == "조언",
        "유보시101완전통과": socket_miss == "GLIM3_101_몸통",
        "58비트낱말왕복": g137.restore_word(g137.word_address("조언")) == "조언",
        "8칸유한상태": state_before_reset["event_capacity"] == 8,
        "명시적지우기": binder.state()["event_count"] == 0,
        "150회귀없음": g150.self_test()["passed"],
    }
    return {
        "code_version": CODE_VERSION,
        "passed": all(checks.values()),
        "checks": checks,
        "claim_boundary": (
            "동결 T1 스캐너가 입력에서 직접 찾은 사건과 exact 역할질문만 결속한다. "
            "바꿔말하기, 일반 상식, 자유생성 의미 향상은 주장하지 않는다."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(self_test(), ensure_ascii=False, indent=2))
