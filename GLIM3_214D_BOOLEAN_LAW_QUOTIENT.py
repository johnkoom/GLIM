#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 214D — 전불함수 문맥법칙몫
=================================

214C는 관계종류 표를 없앴지만 XOR 합성법칙은 선천적으로 받았다.
214D는 두 입력 불 함수 16개와 왼쪽/오른쪽 잠재비트 배정 전부를
4,096비트 생존판에서 함께 경쟁시킨다.

훈련은 4×4 조합 중 답과 독립인 12칸이고, 시험은 고정 완전대응
4칸 support 0이다. 비상수 102개 미래표는 exact 복원하고, 넓은
후보공간에서 식별되지 않는 상수 2개는 보류해야 한다.

이 코드는 float, 미분, 역전파, 최적화기, 완성쌍 작용표를 쓰지 않는다.
후보소거는 고정 4,096비트 정수판의 AND 연산으로 실행된다.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from glim_encoder import TOTAL_BITS, decode_syllable, encode_syllable


실험번호 = "GLIM3_214D"
공식씨앗 = tuple(range(21441, 21449))
희생씨앗 = 21440
왼조각수 = 4
오른조각수 = 4
후보수 = 16 * 16 * 16
훈련조합수 = 12
훈련사례수 = 훈련조합수 * 2
행동칸상한 = 훈련사례수 * 2
후보검사상한 = 훈련사례수 * 후보수
전체후보마스크 = (1 << 후보수) - 1
전체58마스크 = (1 << TOTAL_BITS) - 1

# 숨은 답보다 먼저 고정한 반대대각선 완전대응.
시험좌표: Tuple[Tuple[int, int], ...] = ((0, 3), (1, 2), (2, 1), (3, 0))
훈련좌표: Tuple[Tuple[int, int], ...] = tuple(
    (i, j)
    for i in range(왼조각수)
    for j in range(오른조각수)
    if (i, j) not in 시험좌표
)
문서순서들 = ("관계먼저", "행동먼저", "공동뒤섞기", "재뒤섞기")

함수족 = {
    "상수0": (0,),
    "희소문턱": (1, 2, 4, 8),
    "왼쪽의존": (3, 12),
    "오른쪽의존": (5, 10),
    "홀짝": (6, 9),
    "조밀문턱": (7, 11, 13, 14),
    "상수1": (15,),
}


def 안정_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def 해시(value: Any) -> str:
    return hashlib.sha256(안정_json(value).encode("utf-8")).hexdigest()


def 파일해시(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def 글자에서_글몸(ch: str) -> int:
    bits = encode_syllable(ch)
    if bits is None or len(bits) != TOTAL_BITS:
        raise ValueError(ch)
    return int(bits, 2)


def 글몸에서_글자(frame: int) -> str:
    return decode_syllable(format(int(frame), f"0{TOTAL_BITS}b"))


def 왕복검사(frames: Iterable[int]) -> Dict[str, Any]:
    values = sorted(set(int(x) for x in frames))
    errors: List[Any] = []
    for value in values:
        try:
            if 글자에서_글몸(글몸에서_글자(value)) != value:
                errors.append(value)
        except Exception as exc:  # pragma: no cover - 감사층
            errors.append({"frame": value, "error": repr(exc)})
    return {"checked": len(values), "errors": errors, "exact": not errors}


def exact_글몸(a: int, b: int) -> bool:
    return ((int(a) ^ int(b)) & 전체58마스크) == 0


def 좌표번호(i: int, j: int) -> int:
    return int(i) * 4 + int(j)


def 표값(table: int, coord: Tuple[int, int]) -> int:
    return (int(table) >> 좌표번호(*coord)) & 1


def 함수값(function: int, x: int, y: int) -> int:
    return (int(function) >> (2 * int(x) + int(y))) & 1


def 후보분해(candidate: int) -> Tuple[int, int, int]:
    value = int(candidate)
    return value & 15, (value >> 4) & 15, (value >> 8) & 15


def 후보예측(candidate: int, left_slot: int, right_slot: int) -> int:
    function, left_assignment, right_assignment = 후보분해(candidate)
    x = (left_assignment >> int(left_slot)) & 1
    y = (right_assignment >> int(right_slot)) & 1
    return 함수값(function, x, y)


def 후보완성표(candidate: int) -> int:
    table = 0
    for i in range(4):
        for j in range(4):
            table |= 후보예측(candidate, i, j) << 좌표번호(i, j)
    return table


후보완성표들: Tuple[int, ...] = tuple(후보완성표(h) for h in range(후보수))


def 좌표한값마스크(coord_index: int) -> int:
    mask = 0
    for candidate, table in enumerate(후보완성표들):
        if (table >> int(coord_index)) & 1:
            mask |= 1 << candidate
    return mask


좌표1후보마스크: Tuple[int, ...] = tuple(좌표한값마스크(c) for c in range(16))


def 함수후보마스크(functions: Sequence[int]) -> int:
    wanted = tuple(int(x) for x in functions)
    mask = 0
    for candidate in range(후보수):
        function, _, _ = 후보분해(candidate)
        if function in wanted:
            mask |= 1 << candidate
    return mask


함수족후보마스크 = {name: 함수후보마스크(values) for name, values in 함수족.items()}


def 완성표별후보마스크() -> Tuple[Tuple[int, int], ...]:
    rows: Dict[int, int] = {}
    for candidate, table in enumerate(후보완성표들):
        rows[table] = rows.get(table, 0) | (1 << candidate)
    return tuple(sorted(rows.items()))


완성표후보마스크 = 완성표별후보마스크()
고유완성표: Tuple[int, ...] = tuple(table for table, _ in 완성표후보마스크)
불변후보표ROM비트 = 후보수 * 16
불변좌표마스크ROM비트 = 16 * 후보수
불변몫마스크ROM비트 = len(완성표후보마스크) * 후보수
불변함수족마스크ROM비트 = len(함수족) * 후보수
불변논리ROM비트 = (
    불변후보표ROM비트
    + 불변좌표마스크ROM비트
    + 불변몫마스크ROM비트
    + 불변함수족마스크ROM비트
)


def 생존완성표들(alive: int) -> List[int]:
    return [table for table, mask in 완성표후보마스크 if int(alive) & mask]


def 균형배정들() -> Tuple[int, ...]:
    return tuple(mask for mask in range(16) if int(mask).bit_count() == 2)


def 평가표와출처() -> Tuple[Tuple[int, ...], Dict[int, Tuple[int, int, int]], Dict[int, str]]:
    tables: Dict[int, Tuple[int, int, int]] = {}
    classes: Dict[int, str] = {}
    for function in range(16):
        family = next(name for name, values in 함수족.items() if function in values)
        for left_assignment in 균형배정들():
            for right_assignment in 균형배정들():
                candidate = function | (left_assignment << 4) | (right_assignment << 8)
                table = 후보완성표들[candidate]
                tables.setdefault(table, (function, left_assignment, right_assignment))
                old = classes.setdefault(table, family)
                if old != family:
                    raise AssertionError("균형 평가표 함수족이 겹침")
    return tuple(sorted(tables)), tables, classes


평가표들, 평가표출처, 평가표종류 = 평가표와출처()
비상수평가표 = tuple(table for table in 평가표들 if table not in (0, (1 << 16) - 1))


def 관측마스크(coords: Sequence[Tuple[int, int]]) -> int:
    return sum(1 << 좌표번호(i, j) for i, j in coords)


def 투영이유일한가(mask: int, targets: Sequence[int]) -> bool:
    projection: Dict[int, int] = {}
    for table in 고유완성표:
        key = int(table) & int(mask)
        old = projection.get(key)
        if old is None:
            projection[key] = table
        elif old != table:
            projection[key] = -1
    return all(projection.get(int(table) & int(mask)) == table for table in targets)


def 완전대응들() -> Tuple[Tuple[Tuple[int, int], ...], ...]:
    return tuple(tuple((i, p[i]) for i in range(4)) for p in itertools.permutations(range(4)))


def 식별성_사전검사() -> Dict[str, Any]:
    if 후보수 != 4096 or len(고유완성표) != 520 or len(평가표들) != 104:
        return {
            "pass": False,
            "candidate_count": 후보수,
            "unique_tables": len(고유완성표),
            "evaluation_tables": len(평가표들),
        }

    per_cell_balance = []
    for coord_index in range(16):
        ones = sum((table >> coord_index) & 1 for table in 평가표들)
        per_cell_balance.append({"coord": coord_index, "zero": len(평가표들) - ones, "one": ones})

    valid_matchings: List[List[List[int]]] = []
    matching_rows: List[Dict[str, Any]] = []
    for matching in 완전대응들():
        train = tuple((i, j) for i in range(4) for j in range(4) if (i, j) not in matching)
        mask = 관측마스크(train)
        nonconstant_unique = 투영이유일한가(mask, 비상수평가표)
        constants = []
        for table in (0, (1 << 16) - 1):
            survivors = [h for h in 고유완성표 if (h & mask) == (table & mask)]
            ambiguity = []
            for coord in matching:
                ambiguity.append(sorted({표값(h, coord) for h in survivors}))
            constants.append(
                {
                    "table": table,
                    "unique_survivors": len(survivors),
                    "ambiguity": ambiguity,
                }
            )
        row_pass = (
            nonconstant_unique
            and all(r["unique_survivors"] == 5 for r in constants)
            and all(values == [0, 1] for r in constants for values in r["ambiguity"])
        )
        if row_pass:
            valid_matchings.append([[i, j] for i, j in matching])
        matching_rows.append(
            {
                "test_matching": [[i, j] for i, j in matching],
                "nonconstant_unique": nonconstant_unique,
                "constants": constants,
                "pass": row_pass,
            }
        )

    valid_11_masks = 0
    for cells in itertools.combinations(range(16), 11):
        mask = sum(1 << c for c in cells)
        if 투영이유일한가(mask, 비상수평가표):
            valid_11_masks += 1

    valid_12_masks = 0
    for cells in itertools.combinations(range(16), 12):
        mask = sum(1 << c for c in cells)
        if 투영이유일한가(mask, 비상수평가표):
            valid_12_masks += 1

    fixed_train_mask = 관측마스크(훈련좌표)
    survivor_distribution: Dict[int, int] = {}
    quotient_distribution: Dict[int, int] = {}
    class_distribution: Dict[str, int] = {}
    target_rows = []
    for table in 평가표들:
        alive = 전체후보마스크
        for coord in 훈련좌표:
            one_mask = 좌표1후보마스크[좌표번호(*coord)]
            alive &= one_mask if 표값(table, coord) else (전체후보마스크 ^ one_mask)
        raw_count = alive.bit_count()
        quotient_count = len(생존완성표들(alive))
        survivor_distribution[raw_count] = survivor_distribution.get(raw_count, 0) + 1
        quotient_distribution[quotient_count] = quotient_distribution.get(quotient_count, 0) + 1
        class_name = 평가표종류[table]
        class_distribution[class_name] = class_distribution.get(class_name, 0) + 1
        ambiguity = []
        for coord in 시험좌표:
            values = sorted(
                {
                    표값(candidate_table, coord)
                    for candidate_table in 생존완성표들(alive)
                }
            )
            ambiguity.append(values)
        target_rows.append(
            {
                "table": table,
                "class": class_name,
                "raw_survivors": raw_count,
                "quotient_survivors": quotient_count,
                "test_values": ambiguity,
            }
        )

    unfactored_ambiguity = [[0, 1] for _ in 시험좌표]
    fixed_matching = [[i, j] for i, j in 시험좌표]
    passed = all(
        (
            len(valid_matchings) == 24,
            valid_11_masks == 0,
            valid_12_masks == 24,
            all(x["zero"] == 52 and x["one"] == 52 for x in per_cell_balance),
            survivor_distribution == {4: 90, 44: 12, 468: 2},
            quotient_distribution == {1: 102, 5: 2},
            class_distribution
            == {
                "상수0": 1,
                "희소문턱": 36,
                "왼쪽의존": 6,
                "오른쪽의존": 6,
                "홀짝": 18,
                "조밀문턱": 36,
                "상수1": 1,
            },
            fixed_matching in valid_matchings,
            all(
                (all(values == [표값(row["table"], coord)] for values, coord in zip(row["test_values"], 시험좌표)))
                if row["table"] not in (0, (1 << 16) - 1)
                else all(values == [0, 1] for values in row["test_values"])
                for row in target_rows
            ),
        )
    )
    return {
        "candidate_count": 후보수,
        "unique_tables": len(고유완성표),
        "evaluation_tables": len(평가표들),
        "nonconstant_tables": len(비상수평가표),
        "per_cell_balance": per_cell_balance,
        "valid_perfect_matchings": len(valid_matchings),
        "valid_11_masks": valid_11_masks,
        "valid_12_masks": valid_12_masks,
        "fixed_test_matching": fixed_matching,
        "survivor_distribution": {str(k): v for k, v in sorted(survivor_distribution.items())},
        "quotient_distribution": {str(k): v for k, v in sorted(quotient_distribution.items())},
        "class_distribution": class_distribution,
        "unfactored_completions": 16,
        "unfactored_test_ambiguity": unfactored_ambiguity,
        "matching_rows": matching_rows,
        "pass": passed,
    }


class 독립표면세계:
    def __init__(self, seed: int):
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.pool = list(range(0xAC00, 0xD7A4))
        self.rng.shuffle(self.pool)
        self.used: List[str] = []

    def 새글몸(self) -> int:
        while self.pool:
            ch = chr(self.pool.pop())
            if ch in self.used:
                continue
            self.used.append(ch)
            frame = 글자에서_글몸(ch)
            if 글몸에서_글자(frame) == ch:
                return frame
        raise RuntimeError("GLIM58 풀이 소진됨")

    def 표면(self) -> Dict[str, Any]:
        left_cues = [self.새글몸() for _ in range(4)]
        right_cues = [self.새글몸() for _ in range(4)]
        grammar = {name: self.새글몸() for name in ("B", "E", "A", "Q", "ON", "OFF", "Y")}
        return {"left_cues": left_cues, "right_cues": right_cues, "grammar": grammar}

    def 골격(self) -> Dict[str, Any]:
        train_rows: List[Dict[str, Any]] = []
        test_rows: List[Dict[str, Any]] = []
        for coord_index, (i, j) in enumerate(훈련좌표):
            for root_action in (0, 1):
                case_index = coord_index * 2 + root_action
                train_rows.append(
                    {
                        "coord": [i, j],
                        "root_action": root_action,
                        "left_entity": self.새글몸(),
                        "right_entity": self.새글몸(),
                        "relation_doc_id": f"D{case_index:03d}",
                        "left_behavior_doc_id": f"D{훈련사례수 + case_index * 2:03d}",
                        "right_behavior_doc_id": f"D{훈련사례수 + case_index * 2 + 1:03d}",
                        "occurrence_left": self.새글몸(),
                        "occurrence_right": self.새글몸(),
                    }
                )
        for coord_index, (i, j) in enumerate(시험좌표):
            for root_action in (0, 1):
                test_rows.append(
                    {
                        "coord": [i, j],
                        "root_action": root_action,
                        "left_entity": self.새글몸(),
                        "right_entity": self.새글몸(),
                        "query_id": f"Q{coord_index * 2 + root_action:03d}",
                        "occurrence_left": self.새글몸(),
                        "occurrence_right": self.새글몸(),
                    }
                )
        return {
            "train_rows": train_rows,
            "test_rows": test_rows,
            "unknown_cue": self.새글몸(),
        }

    def 표자료(
        self,
        surface: Dict[str, Any],
        skeleton: Dict[str, Any],
        table_index: int,
    ) -> Dict[str, Any]:
        table = int(평가표들[int(table_index)])
        left_cues = list(surface["left_cues"])
        right_cues = list(surface["right_cues"])
        grammar = dict(surface["grammar"])
        relation_docs: List[Dict[str, Any]] = []
        behavior_docs: List[Dict[str, Any]] = []
        test_public: List[Dict[str, Any]] = []
        test_hidden: List[Dict[str, Any]] = []

        def action_literal(bit: int) -> int:
            return grammar["ON"] if int(bit) == 0 else grammar["OFF"]

        for row in skeleton["train_rows"]:
            i, j = [int(x) for x in row["coord"]]
            z = 표값(table, (i, j))
            root_action = int(row["root_action"])
            left_entity = int(row["left_entity"])
            right_entity = int(row["right_entity"])
            relation_docs.append(
                {
                    "doc_id": str(row["relation_doc_id"]),
                    "frames": [
                        left_entity,
                        grammar["B"],
                        left_cues[i],
                        right_cues[j],
                        grammar["E"],
                        right_entity,
                    ],
                }
            )
            behavior_docs.extend(
                (
                    {
                        "doc_id": str(row["left_behavior_doc_id"]),
                        "frames": [
                            left_entity,
                            grammar["A"],
                            grammar["Q"],
                            action_literal(root_action),
                            grammar["Y"],
                        ],
                    },
                    {
                        "doc_id": str(row["right_behavior_doc_id"]),
                        "frames": [
                            right_entity,
                            grammar["A"],
                            grammar["Q"],
                            action_literal(root_action ^ z),
                            grammar["Y"],
                        ],
                    },
                )
            )

        for row in skeleton["test_rows"]:
            i, j = [int(x) for x in row["coord"]]
            z = 표값(table, (i, j))
            root_action = int(row["root_action"])
            left_entity = int(row["left_entity"])
            right_entity = int(row["right_entity"])
            query_id = str(row["query_id"])
            test_public.append(
                {
                    "query_id": query_id,
                    "relation_frames": [
                        left_entity,
                        grammar["B"],
                        left_cues[i],
                        right_cues[j],
                        grammar["E"],
                        right_entity,
                    ],
                    "root_behavior_frames": [
                        left_entity,
                        grammar["A"],
                        grammar["Q"],
                        action_literal(root_action),
                        grammar["Y"],
                    ],
                }
            )
            test_hidden.append(
                {
                    "query_id": query_id,
                    "coord": [i, j],
                    "z": z,
                    "expected": action_literal(root_action ^ z),
                }
            )

        all_docs = relation_docs + behavior_docs
        all_frames = [int(x) for doc in all_docs for x in doc["frames"]]
        train_entities = [
            int(x)
            for row in skeleton["train_rows"]
            for x in (row["left_entity"], row["right_entity"])
        ]
        test_entities = [
            int(x)
            for row in skeleton["test_rows"]
            for x in (row["left_entity"], row["right_entity"])
        ]
        train_pairs = {(d["frames"][2], d["frames"][3]) for d in relation_docs}
        test_pairs = {(q["relation_frames"][2], q["relation_frames"][3]) for q in test_public}
        provenance = 평가표출처[table]
        return {
            "table_index": int(table_index),
            "public_train": {"relation_docs": relation_docs, "behavior_docs": behavior_docs},
            "public_test": {"queries": test_public},
            "public_control": {
                "train_occurrence_pairs": [
                    [int(row["occurrence_left"]), int(row["occurrence_right"])]
                    for row in skeleton["train_rows"]
                ],
                "test_occurrence_pairs": [
                    [int(row["occurrence_left"]), int(row["occurrence_right"])]
                    for row in skeleton["test_rows"]
                ],
                "unknown_cue": int(skeleton["unknown_cue"]),
            },
            "sealed_hidden": {
                "test_hidden": test_hidden,
                "hidden_table": table,
                "class": 평가표종류[table],
                "canonical_provenance": list(provenance),
            },
            "integrity": {
                "relation_docs": len(relation_docs),
                "behavior_docs": len(behavior_docs),
                "train_cases": len(relation_docs),
                "test_queries": len(test_public),
                "train_entities": len(set(train_entities)),
                "test_entities": len(set(test_entities)),
                "participant_disjoint": not set(train_entities).intersection(test_entities),
                "train_complete_pairs": len(train_pairs),
                "test_complete_pairs": len(test_pairs),
                "complete_pair_support_overlap": len(train_pairs.intersection(test_pairs)),
                "unique_doc_ids": len({doc["doc_id"] for doc in all_docs}),
                "all_frame_count": len(all_frames),
                "roundtrip": 왕복검사(
                    all_frames
                    + [x for q in test_public for x in q["relation_frames"]]
                    + [
                        int(x)
                        for key in ("train_occurrence_pairs", "test_occurrence_pairs")
                        for pair in (
                            [
                                [int(r["occurrence_left"]), int(r["occurrence_right"])]
                                for r in (
                                    skeleton["train_rows"]
                                    if key == "train_occurrence_pairs"
                                    else skeleton["test_rows"]
                                )
                            ]
                        )
                        for x in pair
                    ]
                    + [int(skeleton["unknown_cue"])]
                ),
            },
        }


def 문서배열(public_train: Dict[str, Any], mode: str, seed: int) -> List[Dict[str, Any]]:
    relation_docs = [dict(doc, frames=list(doc["frames"])) for doc in public_train["relation_docs"]]
    behavior_docs = [dict(doc, frames=list(doc["frames"])) for doc in public_train["behavior_docs"]]
    if mode == "관계먼저":
        return relation_docs + behavior_docs
    if mode == "행동먼저":
        return behavior_docs + relation_docs
    docs = relation_docs + behavior_docs
    salt = 0x214D01 if mode == "공동뒤섞기" else 0x214D02
    random.Random(int(seed) ^ salt).shuffle(docs)
    return docs


class 한번흐름:
    def __init__(self, documents: Iterable[Dict[str, Any]]):
        self._documents = documents
        self._used = False
        self.read_counts: Dict[str, int] = {}
        self.frame_read_counts: Dict[Tuple[str, int], int] = {}
        self.duplicate_source_ids = 0

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        if self._used:
            raise RuntimeError("학습 스트림 재시작 금지")
        self._used = True
        seen_source_ids: List[str] = []
        for stream_doc_index, doc in enumerate(self._documents):
            doc_id = str(doc["doc_id"])
            if doc_id in seen_source_ids:
                self.duplicate_source_ids += 1
            seen_source_ids.append(doc_id)
            self.read_counts[doc_id] = self.read_counts.get(doc_id, 0) + 1
            frames = [int(x) for x in doc["frames"]]
            for frame_index, frame in enumerate(frames):
                key = (doc_id, frame_index)
                self.frame_read_counts[key] = self.frame_read_counts.get(key, 0) + 1
                yield {
                    "stream_doc_index": stream_doc_index,
                    "doc_len": len(frames),
                    "frame_index": frame_index,
                    "frame": frame,
                    "document_end": frame_index == len(frames) - 1,
                }


@dataclass(slots=True)
class 보류사례:
    left_entity: int
    right_entity: int
    left_slot: int
    right_slot: int
    credited: bool = False


class 문맥법칙학습기:
    """학습본체에는 자료키 dict/set이 없다. 고정칸 목록과 정수 비트판만 쓴다."""

    __slots__ = (
        "initial_alive",
        "flip_all_training_z",
        "trace_quotients",
        "left_cues",
        "right_cues",
        "alive",
        "pending",
        "behaviors",
        "action_literals",
        "grammar_B",
        "grammar_E",
        "grammar_A",
        "grammar_Q",
        "grammar_Y",
        "candidate_checks",
        "candidate_eliminations",
        "local_updates",
        "pending_scans",
        "behavior_scans",
        "cue_comparisons",
        "max_pending",
        "max_behaviors",
        "max_left_cues",
        "max_right_cues",
        "semantic_updates_before_document_end",
        "survivor_trace",
        "hash_chain",
    )

    def __init__(
        self,
        initial_alive: int = 전체후보마스크,
        flip_all_training_z: bool = False,
        trace_quotients: bool = False,
    ):
        self.initial_alive = int(initial_alive)
        self.flip_all_training_z = bool(flip_all_training_z)
        self.trace_quotients = bool(trace_quotients)
        self.left_cues: List[int] = []
        self.right_cues: List[int] = []
        self.alive = int(initial_alive)
        self.pending: List[보류사례] = []
        self.behaviors: List[Tuple[int, int]] = []
        self.action_literals: List[int] = []
        self.grammar_B: List[int] = []
        self.grammar_E: List[int] = []
        self.grammar_A: List[int] = []
        self.grammar_Q: List[int] = []
        self.grammar_Y: List[int] = []
        self.candidate_checks = 0
        self.candidate_eliminations = 0
        self.local_updates = 0
        self.pending_scans = 0
        self.behavior_scans = 0
        self.cue_comparisons = 0
        self.max_pending = 0
        self.max_behaviors = 0
        self.max_left_cues = 0
        self.max_right_cues = 0
        self.semantic_updates_before_document_end = 0
        self.survivor_trace: List[Tuple[int, int]] = []
        self.hash_chain = "0" * 64

    @staticmethod
    def _고유등록(values: List[int], value: int, limit: int, label: str) -> int:
        for index, old in enumerate(values):
            if exact_글몸(old, value):
                return index
        if len(values) >= limit:
            raise RuntimeError(f"{label} 고정상한 초과")
        values.append(int(value))
        return len(values) - 1

    def _조각등록(self, side: str, value: int) -> int:
        values = self.left_cues if side == "L" else self.right_cues
        limit = 왼조각수 if side == "L" else 오른조각수
        for index, old in enumerate(values):
            self.cue_comparisons += 1
            if exact_글몸(old, value):
                return index
        if len(values) >= limit:
            raise RuntimeError(f"{side} 조각 고정상한 초과")
        values.append(int(value))
        if side == "L":
            self.max_left_cues = max(self.max_left_cues, len(values))
        else:
            self.max_right_cues = max(self.max_right_cues, len(values))
        return len(values) - 1

    def _행동찾기(self, entity: int) -> Optional[int]:
        for old_entity, literal in self.behaviors:
            self.behavior_scans += 1
            if exact_글몸(old_entity, entity):
                return int(literal)
        return None

    def _행동기록(self, entity: int, literal: int) -> None:
        for index, (old_entity, old_literal) in enumerate(self.behaviors):
            self.behavior_scans += 1
            if exact_글몸(old_entity, entity):
                if not exact_글몸(old_literal, literal):
                    raise RuntimeError("한 참여자의 행동 literal 충돌")
                self.behaviors[index] = (old_entity, old_literal)
                return
        if len(self.behaviors) >= 행동칸상한:
            raise RuntimeError("행동칸 고정상한 초과")
        self.behaviors.append((int(entity), int(literal)))
        self.max_behaviors = max(self.max_behaviors, len(self.behaviors))

    def _후보소거(self, left_slot: int, right_slot: int, z: int) -> None:
        observed = int(z) ^ int(self.flip_all_training_z)
        coord_index = 좌표번호(left_slot, right_slot)
        one_mask = 좌표1후보마스크[coord_index]
        before = self.alive.bit_count()
        self.alive &= one_mask if observed else (전체후보마스크 ^ one_mask)
        after = self.alive.bit_count()
        self.candidate_checks += 후보수
        self.candidate_eliminations += before - after
        self.local_updates += 1
        if self.trace_quotients:
            self.survivor_trace.append((after, len(생존완성표들(self.alive))))

    def _신용시도(self, pending_index: int) -> None:
        row = self.pending[pending_index]
        if row.credited:
            return
        left_literal = self._행동찾기(row.left_entity)
        right_literal = self._행동찾기(row.right_entity)
        if left_literal is None or right_literal is None:
            return
        z = 0 if exact_글몸(left_literal, right_literal) else 1
        self._후보소거(row.left_slot, row.right_slot, z)
        row.credited = True

    def _관계문서(self, frames: Sequence[int]) -> None:
        left_entity, B, left_cue, right_cue, E, right_entity = [int(x) for x in frames]
        self._고유등록(self.grammar_B, B, 1, "B 문법")
        self._고유등록(self.grammar_E, E, 1, "E 문법")
        left_slot = self._조각등록("L", left_cue)
        right_slot = self._조각등록("R", right_cue)
        if len(self.pending) >= 훈련사례수:
            raise RuntimeError("pending 고정상한 초과")
        self.pending.append(
            보류사례(
                left_entity=left_entity,
                right_entity=right_entity,
                left_slot=left_slot,
                right_slot=right_slot,
            )
        )
        self.max_pending = max(self.max_pending, len(self.pending))
        self._신용시도(len(self.pending) - 1)

    def _행동문서(self, frames: Sequence[int]) -> None:
        entity, A, Q, literal, Y = [int(x) for x in frames]
        self._고유등록(self.grammar_A, A, 1, "A 문법")
        self._고유등록(self.grammar_Q, Q, 1, "Q 문법")
        self._고유등록(self.grammar_Y, Y, 1, "Y 문법")
        self._고유등록(self.action_literals, literal, 2, "행동 literal")
        self._행동기록(entity, literal)
        for index, row in enumerate(self.pending):
            self.pending_scans += 1
            if exact_글몸(row.left_entity, entity) or exact_글몸(row.right_entity, entity):
                self._신용시도(index)

    def 학습(self, stream: 한번흐름) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        current_doc_index: Optional[int] = None
        current_doc_len = 0
        frame_buffer: List[int] = []
        frame_events = 0
        semantic_version = 0

        for event in stream:
            frame_events += 1
            stream_doc_index = int(event["stream_doc_index"])
            frame_index = int(event["frame_index"])
            document_end = bool(event["document_end"])
            if frame_index == 0:
                if current_doc_index is not None:
                    raise RuntimeError("앞 문서가 끝나기 전에 새 문서가 시작됨")
                current_doc_index = stream_doc_index
                current_doc_len = int(event["doc_len"])
                frame_buffer = []
            if current_doc_index != stream_doc_index or frame_index != len(frame_buffer):
                raise RuntimeError("프레임 흐름 순서 불일치")
            frame_buffer.append(int(event["frame"]))
            before_version = semantic_version
            if not document_end:
                self.semantic_updates_before_document_end += int(semantic_version != before_version)
                self.hash_chain = hashlib.sha256(
                    (self.hash_chain + 해시(event) + str(before_version)).encode("utf-8")
                ).hexdigest()
                continue
            if len(frame_buffer) != current_doc_len:
                raise RuntimeError("문서끝 프레임 수 불일치")
            before_updates = self.local_updates
            if len(frame_buffer) == 6:
                self._관계문서(frame_buffer)
            elif len(frame_buffer) == 5:
                self._행동문서(frame_buffer)
            else:
                raise RuntimeError(f"알 수 없는 문서 길이 {len(frame_buffer)}")
            semantic_version += int(self.local_updates != before_updates)
            self.hash_chain = hashlib.sha256(
                (self.hash_chain + 해시(event) + str(semantic_version)).encode("utf-8")
            ).hexdigest()
            current_doc_index = None
            current_doc_len = 0
            frame_buffer = []

        if current_doc_index is not None:
            raise RuntimeError("끝나지 않은 마지막 문서")
        if len(self.left_cues) != 4 or len(self.right_cues) != 4:
            raise RuntimeError("조각등록 수 불일치")
        if len(self.action_literals) != 2:
            raise RuntimeError("행동 literal 수 불일치")
        credited = sum(int(row.credited) for row in self.pending)
        if credited != len(self.pending):
            raise RuntimeError("미정산 pending 사례")

        checkpoint = {
            "format": "GLIM3_214D_BOOLEAN_LAW_QUOTIENT_V1",
            "left_cues": list(self.left_cues),
            "right_cues": list(self.right_cues),
            "alive": int(self.alive),
            "action_literals": list(self.action_literals),
            "core_bits": 8 * TOTAL_BITS + 후보수 + 2 * TOTAL_BITS,
        }
        before_erase = {
            "pending": len(self.pending),
            "behaviors": len(self.behaviors),
            "credited": credited,
        }
        self.pending.clear()
        self.behaviors.clear()
        after_erase = {"pending": len(self.pending), "behaviors": len(self.behaviors)}

        def 금지그릇(value: Any) -> List[str]:
            if isinstance(value, (dict, set)):
                return [type(value).__name__]
            if isinstance(value, (list, tuple)):
                found: List[str] = []
                for item in value:
                    found.extend(금지그릇(item))
                return found
            if isinstance(value, 보류사례):
                return 금지그릇(
                    (value.left_entity, value.right_entity, value.left_slot, value.right_slot, value.credited)
                )
            return []

        forbidden: List[str] = []
        for slot_name in self.__slots__:
            forbidden.extend(금지그릇(getattr(self, slot_name)))
        audit = {
            "max_document_reads": max(stream.read_counts.values(), default=0),
            "max_frame_reads": max(stream.frame_read_counts.values(), default=0),
            "duplicate_doc_ids": stream.duplicate_source_ids,
            "documents_read": len(stream.read_counts),
            "frame_events": frame_events,
            "semantic_updates_before_document_end": self.semantic_updates_before_document_end,
            "left_cues": len(self.left_cues),
            "right_cues": len(self.right_cues),
            "alive_candidates": int(self.alive).bit_count(),
            "alive_quotients": len(생존완성표들(self.alive)),
            "candidate_checks": self.candidate_checks,
            "candidate_eliminations": self.candidate_eliminations,
            "local_updates": self.local_updates,
            "pending_scans": self.pending_scans,
            "behavior_scans": self.behavior_scans,
            "cue_comparisons": self.cue_comparisons,
            "max_pending": self.max_pending,
            "max_behaviors": self.max_behaviors,
            "max_left_cues": self.max_left_cues,
            "max_right_cues": self.max_right_cues,
            "before_erase": before_erase,
            "after_erase": after_erase,
            "survivor_trace": [list(x) for x in self.survivor_trace],
            "core_forbidden_containers": forbidden,
            "hash_chain": self.hash_chain,
        }
        return checkpoint, audit


def cue_index(cues: Sequence[int], value: int) -> Optional[int]:
    for index, old in enumerate(cues):
        if exact_글몸(old, value):
            return index
    return None


def checkpoint_predict_z(checkpoint: Dict[str, Any], left_cue: int, right_cue: int) -> Optional[int]:
    left_slot = cue_index(checkpoint["left_cues"], int(left_cue))
    right_slot = cue_index(checkpoint["right_cues"], int(right_cue))
    if left_slot is None or right_slot is None:
        return None
    alive = int(checkpoint["alive"])
    if alive == 0:
        return None
    one_mask = 좌표1후보마스크[좌표번호(left_slot, right_slot)]
    ones = alive & one_mask
    zeros = alive & (전체후보마스크 ^ one_mask)
    if ones and not zeros:
        return 1
    if zeros and not ones:
        return 0
    return None


def checkpoint_predict_literal(
    checkpoint: Dict[str, Any],
    left_cue: int,
    right_cue: int,
    root_literal: int,
) -> Optional[int]:
    z = checkpoint_predict_z(checkpoint, left_cue, right_cue)
    if z is None:
        return None
    literals = [int(x) for x in checkpoint["action_literals"]]
    root_index = cue_index(literals, int(root_literal))
    if root_index is None:
        return None
    return literals[root_index ^ int(z)]


def canonical_prediction_table(
    checkpoint: Dict[str, Any],
    left_cues: Sequence[int],
    right_cues: Sequence[int],
) -> List[Optional[int]]:
    return [
        checkpoint_predict_z(checkpoint, left_cues[i], right_cues[j])
        for i in range(4)
        for j in range(4)
    ]


def score_prediction_table(
    predictions: Sequence[Optional[int]],
    hidden_table: int,
    coords: Sequence[Tuple[int, int]] = 시험좌표,
) -> Dict[str, Any]:
    answered = 0
    correct = 0
    false_confidence = 0
    rows = []
    for coord in coords:
        truth = 표값(hidden_table, coord)
        pred = predictions[좌표번호(*coord)]
        if pred is not None:
            answered += 1
            correct += int(int(pred) == truth)
            false_confidence += int(int(pred) != truth)
        rows.append({"coord": list(coord), "prediction": pred, "truth": truth})
    return {
        "answered": answered,
        "correct": correct,
        "false_confidence": false_confidence,
        "abstained": len(coords) - answered,
        "total": len(coords),
        "rows": rows,
    }


def score_test_queries(
    checkpoint: Dict[str, Any],
    test_public: Sequence[Dict[str, Any]],
    test_hidden: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    hidden_by_id = {str(row["query_id"]): row for row in test_hidden}
    answered = 0
    correct = 0
    false_confidence = 0
    rows = []
    for query in test_public:
        relation = [int(x) for x in query["relation_frames"]]
        root = [int(x) for x in query["root_behavior_frames"]]
        pred = checkpoint_predict_literal(checkpoint, relation[2], relation[3], root[3])
        hidden = hidden_by_id[str(query["query_id"])]
        expected = int(hidden["expected"])
        if pred is not None:
            answered += 1
            correct += int(exact_글몸(pred, expected))
            false_confidence += int(not exact_글몸(pred, expected))
        rows.append(
            {
                "query_id": str(query["query_id"]),
                "prediction": pred,
                "expected": expected,
            }
        )
    return {
        "answered": answered,
        "correct": correct,
        "false_confidence": false_confidence,
        "abstained": len(test_public) - answered,
        "total": len(test_public),
        "rows": rows,
    }


def train_one(
    public_train: Dict[str, Any],
    mode: str,
    seed: int,
    initial_alive: int = 전체후보마스크,
    flip_all_training_z: bool = False,
    trace_quotients: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    docs = 문서배열(public_train, mode, seed)
    stream = 한번흐름(docs)
    learner = 문맥법칙학습기(
        initial_alive=initial_alive,
        flip_all_training_z=flip_all_training_z,
        trace_quotients=trace_quotients,
    )
    return learner.학습(stream)


def 공개훈련관측(public_train: Dict[str, Any]) -> List[Dict[str, Any]]:
    behavior_map: Dict[int, int] = {}
    for doc in public_train["behavior_docs"]:
        entity, _, _, literal, _ = [int(x) for x in doc["frames"]]
        old = behavior_map.get(entity)
        if old is not None and not exact_글몸(old, literal):
            raise RuntimeError("공개 행동 충돌")
        behavior_map[entity] = literal
    rows: List[Dict[str, Any]] = []
    for doc in public_train["relation_docs"]:
        left_entity, _, left_cue, right_cue, _, right_entity = [int(x) for x in doc["frames"]]
        left_literal = behavior_map[left_entity]
        right_literal = behavior_map[right_entity]
        rows.append(
            {
                "left_cue": left_cue,
                "right_cue": right_cue,
                "z": 0 if exact_글몸(left_literal, right_literal) else 1,
            }
        )
    return rows


def batch_checkpoint(
    public_train: Dict[str, Any],
    initial_alive: int = 전체후보마스크,
) -> Dict[str, Any]:
    observations = 공개훈련관측(public_train)
    left_cues: List[int] = []
    right_cues: List[int] = []
    alive = int(initial_alive)
    for row in observations:
        left_slot = 문맥법칙학습기._고유등록(left_cues, int(row["left_cue"]), 4, "batch L")
        right_slot = 문맥법칙학습기._고유등록(right_cues, int(row["right_cue"]), 4, "batch R")
        one_mask = 좌표1후보마스크[좌표번호(left_slot, right_slot)]
        alive &= one_mask if int(row["z"]) else (전체후보마스크 ^ one_mask)
    action_literals: List[int] = []
    for doc in public_train["behavior_docs"]:
        문맥법칙학습기._고유등록(action_literals, int(doc["frames"][3]), 2, "batch 행동")
    return {
        "format": "GLIM3_214D_BATCH_ORACLE",
        "left_cues": left_cues,
        "right_cues": right_cues,
        "alive": alive,
        "action_literals": action_literals,
        "core_bits": 8 * TOTAL_BITS + 후보수 + 2 * TOTAL_BITS,
    }


def unique_observations(public_train: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = 공개훈련관측(public_train)
    unique: List[Dict[str, Any]] = []
    for row in rows:
        found = None
        for old in unique:
            if exact_글몸(old["left_cue"], row["left_cue"]) and exact_글몸(
                old["right_cue"], row["right_cue"]
            ):
                found = old
                break
        if found is None:
            unique.append(dict(row))
        elif int(found["z"]) != int(row["z"]):
            raise RuntimeError("같은 완성쌍의 공개 z 충돌")
    return unique


def control_prediction_tables(
    public_train: Dict[str, Any],
    public_test: Dict[str, Any],
    surface: Dict[str, Any],
) -> Dict[str, Any]:
    observations = unique_observations(public_train)
    direct_pairs = {
        (int(row["left_cue"]), int(row["right_cue"])): int(row["z"]) for row in observations
    }
    direct_predictions: List[Optional[int]] = [None] * 16
    direct_query_hits = 0
    for query in public_test["queries"]:
        relation = [int(x) for x in query["relation_frames"]]
        key = (relation[2], relation[3])
        direct_query_hits += int(key in direct_pairs)

    left_predictions: List[Optional[int]] = [None] * 16
    right_predictions: List[Optional[int]] = [None] * 16
    for i in range(4):
        values = [
            int(row["z"])
            for row in observations
            if exact_글몸(row["left_cue"], surface["left_cues"][i])
        ]
        left_value = int(sum(values) * 2 >= len(values))
        for j in range(4):
            left_predictions[좌표번호(i, j)] = left_value
    for j in range(4):
        values = [
            int(row["z"])
            for row in observations
            if exact_글몸(row["right_cue"], surface["right_cues"][j])
        ]
        right_value = int(sum(values) * 2 >= len(values))
        for i in range(4):
            right_predictions[좌표번호(i, j)] = right_value

    values = [int(row["z"]) for row in observations]
    majority_value: Optional[int]
    if sum(values) * 2 == len(values):
        majority_value = None
    else:
        majority_value = int(sum(values) * 2 > len(values))
    recent_value = int(values[-1])
    return {
        "direct": {
            "predictions": direct_predictions,
            "train_pairs": len(direct_pairs),
            "test_query_lookups": len(public_test["queries"]),
            "test_query_hits": direct_query_hits,
        },
        "left_only": left_predictions,
        "right_only": right_predictions,
        "fixed_preserve": [0] * 16,
        "fixed_flip": [1] * 16,
        "train_majority": [majority_value] * 16,
        "recent": [recent_value] * 16,
        "unfactored": {
            "predictions": [None] * 16,
            "completions": 16,
            "ambiguity": [[0, 1] for _ in 시험좌표],
        },
    }


def occurrence_rename_control(
    public_train: Dict[str, Any],
    public_test: Dict[str, Any],
    public_control: Dict[str, Any],
) -> Dict[str, Any]:
    observations = 공개훈련관측(public_train)
    train_pairs = [tuple(int(x) for x in p) for p in public_control["train_occurrence_pairs"]]
    test_pairs = [tuple(int(x) for x in p) for p in public_control["test_occurrence_pairs"]]
    lookup: Dict[Tuple[int, int], int] = {}
    for pair, row in zip(train_pairs, observations):
        lookup[pair] = int(row["z"])
    hits = sum(int(pair in lookup) for pair in test_pairs)
    return {
        "train_occurrences": len(train_pairs),
        "test_occurrences": len(test_pairs),
        "test_hits": hits,
        "cue_overlap": len(
            {x for pair in train_pairs for x in pair}.intersection(
                {x for pair in test_pairs for x in pair}
            )
        ),
        "public_test_queries": len(public_test["queries"]),
    }


def contradiction_control(public_train: Dict[str, Any]) -> Dict[str, Any]:
    observations = unique_observations(public_train)
    alive = 전체후보마스크
    # 독립 batch 감사에서는 조각을 공개 등장순서로 등록한다.
    left_cues: List[int] = []
    right_cues: List[int] = []
    constraints: List[Tuple[int, int, int]] = []
    for row in observations:
        i = 문맥법칙학습기._고유등록(left_cues, int(row["left_cue"]), 4, "conflict L")
        j = 문맥법칙학습기._고유등록(right_cues, int(row["right_cue"]), 4, "conflict R")
        constraints.append((i, j, int(row["z"])))
    first_i, first_j, first_z = constraints[0]
    constraints.append((first_i, first_j, first_z ^ 1))
    for i, j, z in constraints:
        one_mask = 좌표1후보마스크[좌표번호(i, j)]
        alive &= one_mask if z else (전체후보마스크 ^ one_mask)
    return {
        "constraints": len(constraints),
        "alive_candidates": alive.bit_count(),
        "alive_quotients": len(생존완성표들(alive)),
        "false_confidence": 0 if alive == 0 else None,
    }


def bit_permute(value: int, permutation: Sequence[int]) -> int:
    result = 0
    for old_position, new_position in enumerate(permutation):
        result |= ((int(value) >> old_position) & 1) << int(new_position)
    return result


def inverse_permutation(permutation: Sequence[int]) -> List[int]:
    inverse = [0] * len(permutation)
    for old_position, new_position in enumerate(permutation):
        inverse[int(new_position)] = int(old_position)
    return inverse


def transform_public_train(
    public_train: Dict[str, Any],
    permutation: Sequence[int],
) -> Dict[str, Any]:
    return {
        key: [
            {
                "doc_id": str(doc["doc_id"]),
                "frames": [bit_permute(int(x), permutation) for x in doc["frames"]],
            }
            for doc in public_train[key]
        ]
        for key in ("relation_docs", "behavior_docs")
    }


def transform_public_test(
    public_test: Dict[str, Any],
    permutation: Sequence[int],
) -> Dict[str, Any]:
    return {
        "queries": [
            {
                "query_id": str(query["query_id"]),
                "relation_frames": [
                    bit_permute(int(x), permutation) for x in query["relation_frames"]
                ],
                "root_behavior_frames": [
                    bit_permute(int(x), permutation) for x in query["root_behavior_frames"]
                ],
            }
            for query in public_test["queries"]
        ]
    }


def checkpoint_schema_audit(
    checkpoint: Dict[str, Any],
    public_train: Dict[str, Any],
) -> Dict[str, Any]:
    checkpoint_frames = {
        int(x)
        for key in ("left_cues", "right_cues", "action_literals")
        for x in checkpoint[key]
    }
    train_entities = {
        int(doc["frames"][0])
        for doc in public_train["behavior_docs"]
    }
    forbidden_keys = {
        "pair_table",
        "complete_table",
        "hidden_function",
        "hidden_assignment",
        "train_entities",
        "test_answers",
    }
    return {
        "keys": sorted(checkpoint),
        "forbidden_key_overlap": sorted(forbidden_keys.intersection(checkpoint)),
        "train_entity_overlap": len(train_entities.intersection(checkpoint_frames)),
        "core_bits": int(checkpoint["core_bits"]),
    }


def public_skeleton_signature(
    public_train: Dict[str, Any],
    public_test: Dict[str, Any],
) -> str:
    train_rows = []
    for doc in public_train["relation_docs"]:
        train_rows.append(["R", str(doc["doc_id"]), list(doc["frames"])])
    for doc in public_train["behavior_docs"]:
        frames = list(doc["frames"])
        frames[3] = "ACTION"
        train_rows.append(["A", str(doc["doc_id"]), frames])
    test_rows = []
    for query in public_test["queries"]:
        test_rows.append(
            [
                str(query["query_id"]),
                list(query["relation_frames"]),
                list(query["root_behavior_frames"]),
            ]
        )
    return 해시({"train": train_rows, "test": test_rows})


def source_audit(path: Path) -> Dict[str, Any]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = []
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(str(node.module))
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calls.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                calls.append(node.func.attr)
    forbidden_modules = {"torch", "tensorflow", "jax", "numpy"}
    forbidden_calls = {"backward", "grad", "optimizer", "Adam", "SGD"}
    return {
        "imports": sorted(set(imports)),
        "forbidden_modules": sorted(forbidden_modules.intersection(imports)),
        "forbidden_calls": sorted(forbidden_calls.intersection(calls)),
        "pass": not forbidden_modules.intersection(imports) and not forbidden_calls.intersection(calls),
    }


def hidden_oracle_predictions(
    table: int,
    provenance: Sequence[int],
) -> Dict[str, Any]:
    function, left_assignment, right_assignment = [int(x) for x in provenance]
    true_function_mask = 함수후보마스크((function,))
    true_assignment_mask = 0
    for f in range(16):
        candidate = f | (left_assignment << 4) | (right_assignment << 8)
        true_assignment_mask |= 1 << candidate

    def apply(initial: int) -> Tuple[int, List[Optional[int]]]:
        alive = int(initial)
        for coord in 훈련좌표:
            one_mask = 좌표1후보마스크[좌표번호(*coord)]
            alive &= one_mask if 표값(table, coord) else (전체후보마스크 ^ one_mask)
        predictions: List[Optional[int]] = []
        for coord_index in range(16):
            one_mask = 좌표1후보마스크[coord_index]
            ones = alive & one_mask
            zeros = alive & (전체후보마스크 ^ one_mask)
            predictions.append(1 if ones and not zeros else 0 if zeros and not ones else None)
        return alive, predictions

    function_alive, function_predictions = apply(true_function_mask)
    assignment_alive, assignment_predictions = apply(true_assignment_mask)
    return {
        "true_function_given": {
            "alive": function_alive.bit_count(),
            "score": score_prediction_table(function_predictions, table),
        },
        "true_assignments_given": {
            "alive": assignment_alive.bit_count(),
            "score": score_prediction_table(assignment_predictions, table),
        },
    }


def run_table(
    seed: int,
    table_index: int,
    surface: Dict[str, Any],
    dataset: Dict[str, Any],
) -> Dict[str, Any]:
    public_train = dataset["public_train"]
    public_test = dataset["public_test"]
    public_control = dataset["public_control"]
    integrity = dataset["integrity"]

    checkpoints: Dict[str, Dict[str, Any]] = {}
    order_rows: Dict[str, Dict[str, Any]] = {}
    for order_index, mode in enumerate(문서순서들):
        checkpoint, audit = train_one(
            public_train,
            mode,
            seed ^ order_index,
            trace_quotients=mode == "관계먼저",
        )
        checkpoints[mode] = checkpoint
        order_rows[mode] = {
            "audit": audit,
            "schema": checkpoint_schema_audit(checkpoint, public_train),
            "prediction_table": canonical_prediction_table(
                checkpoint, surface["left_cues"], surface["right_cues"]
            ),
        }

    batch = batch_checkpoint(public_train)
    batch_predictions = canonical_prediction_table(batch, surface["left_cues"], surface["right_cues"])
    flipped, flipped_audit = train_one(
        public_train,
        "관계먼저",
        seed ^ 0xF11F,
        flip_all_training_z=True,
    )
    flipped_predictions = canonical_prediction_table(
        flipped, surface["left_cues"], surface["right_cues"]
    )

    permutation = list(range(TOTAL_BITS))
    random.Random(seed ^ 0x58D).shuffle(permutation)
    transformed_train = transform_public_train(public_train, permutation)
    transformed_test = transform_public_test(public_test, permutation)
    u_checkpoint, u_audit = train_one(
        transformed_train,
        "관계먼저",
        seed ^ 0x58D,
    )
    transformed_left = [bit_permute(int(x), permutation) for x in surface["left_cues"]]
    transformed_right = [bit_permute(int(x), permutation) for x in surface["right_cues"]]
    u_predictions = canonical_prediction_table(u_checkpoint, transformed_left, transformed_right)
    inverse = inverse_permutation(permutation)
    u_roundtrip_frames = [
        int(x)
        for doc in transformed_train["relation_docs"] + transformed_train["behavior_docs"]
        for x in doc["frames"]
    ] + [
        int(x)
        for query in transformed_test["queries"]
        for key in ("relation_frames", "root_behavior_frames")
        for x in query[key]
    ]
    u_inverse_errors = sum(
        int(bit_permute(int(value), inverse) != original)
        for value, original in zip(
            u_roundtrip_frames,
            [
                int(x)
                for doc in public_train["relation_docs"] + public_train["behavior_docs"]
                for x in doc["frames"]
            ]
            + [
                int(x)
                for query in public_test["queries"]
                for key in ("relation_frames", "root_behavior_frames")
                for x in query[key]
            ],
        )
    )

    fixed_family_predictions: Dict[str, List[Optional[int]]] = {}
    for name in ("홀짝", "희소문턱", "조밀문턱", "왼쪽의존", "오른쪽의존"):
        control_checkpoint = batch_checkpoint(public_train, 함수족후보마스크[name])
        fixed_family_predictions[name] = canonical_prediction_table(
            control_checkpoint, surface["left_cues"], surface["right_cues"]
        )

    controls = control_prediction_tables(public_train, public_test, surface)
    occurrence = occurrence_rename_control(public_train, public_test, public_control)
    contradiction = contradiction_control(public_train)
    unknown = checkpoint_predict_z(
        checkpoints["관계먼저"],
        int(public_control["unknown_cue"]),
        int(surface["right_cues"][0]),
    )

    # 여기까지 sealed_hidden을 열지 않았다. 학습·대조 체크포인트를 모두
    # 동결한 뒤에만 봉인답을 개봉하여 채점한다.
    sealed_hidden = dataset["sealed_hidden"]
    hidden_table = int(sealed_hidden["hidden_table"])
    hidden_class = str(sealed_hidden["class"])
    test_hidden = list(sealed_hidden["test_hidden"])
    transformed_hidden = [
        {
            **dict(row),
            "expected": bit_permute(int(row["expected"]), permutation),
        }
        for row in test_hidden
    ]
    u_checkpoint_before_test = 해시(u_checkpoint)
    u_leaf_score = score_test_queries(
        u_checkpoint,
        transformed_test["queries"],
        transformed_hidden,
    )
    u_checkpoint_after_test = 해시(u_checkpoint)
    is_constant = hidden_table in (0, (1 << 16) - 1)
    main_predictions = order_rows["관계먼저"]["prediction_table"]

    for mode in 문서순서들:
        checkpoint_before_test = 해시(checkpoints[mode])
        order_rows[mode]["relation_score"] = score_prediction_table(
            order_rows[mode]["prediction_table"], hidden_table
        )
        order_rows[mode]["leaf_score"] = score_test_queries(
            checkpoints[mode], public_test["queries"], test_hidden
        )
        checkpoint_after_test = 해시(checkpoints[mode])
        order_rows[mode]["test_state_audit"] = {
            "before_hash": checkpoint_before_test,
            "after_hash": checkpoint_after_test,
            "state_updates": int(checkpoint_before_test != checkpoint_after_test),
        }

    main_relation = order_rows["관계먼저"]["relation_score"]
    main_leaf = order_rows["관계먼저"]["leaf_score"]
    batch_score = score_prediction_table(batch_predictions, hidden_table)
    flipped_score = score_prediction_table(flipped_predictions, hidden_table)
    u_score = score_prediction_table(u_predictions, hidden_table)
    control_scores = {
        "direct": score_prediction_table(controls["direct"]["predictions"], hidden_table),
        "unfactored": score_prediction_table(controls["unfactored"]["predictions"], hidden_table),
        "left_only": score_prediction_table(controls["left_only"], hidden_table),
        "right_only": score_prediction_table(controls["right_only"], hidden_table),
        "fixed_preserve": score_prediction_table(controls["fixed_preserve"], hidden_table),
        "fixed_flip": score_prediction_table(controls["fixed_flip"], hidden_table),
        "train_majority": score_prediction_table(controls["train_majority"], hidden_table),
        "recent": score_prediction_table(controls["recent"], hidden_table),
        "fixed_families": {
            name: score_prediction_table(predictions, hidden_table)
            for name, predictions in fixed_family_predictions.items()
        },
    }
    hidden_oracles = hidden_oracle_predictions(
        hidden_table,
        sealed_hidden["canonical_provenance"],
    )

    expected_alive = 468 if is_constant else 44 if hidden_class in ("왼쪽의존", "오른쪽의존") else 4
    expected_quotients = 5 if is_constant else 1
    order_document_id_hashes = {
        mode: 해시(
            [
                str(doc["doc_id"])
                for doc in 문서배열(public_train, mode, seed ^ order_index)
            ]
        )
        for order_index, mode in enumerate(문서순서들)
    }
    flipped_relation_ok = (
        flipped_score["answered"] == 0
        if is_constant
        else (
            flipped_score["answered"] == 4
            and flipped_score["correct"] == 0
            and flipped_score["false_confidence"] == 4
        )
    )
    order_prediction_tables = [order_rows[mode]["prediction_table"] for mode in 문서순서들]
    row_pass = all(
        (
            integrity["relation_docs"] == 24,
            integrity["behavior_docs"] == 48,
            integrity["train_cases"] == 24,
            integrity["test_queries"] == 8,
            integrity["train_entities"] == 48,
            integrity["test_entities"] == 16,
            integrity["participant_disjoint"],
            integrity["train_complete_pairs"] == 12,
            integrity["test_complete_pairs"] == 4,
            integrity["complete_pair_support_overlap"] == 0,
            integrity["unique_doc_ids"] == 72,
            integrity["roundtrip"]["exact"],
            all(predictions == order_prediction_tables[0] for predictions in order_prediction_tables),
            batch_predictions == main_predictions,
            u_predictions == main_predictions,
            main_relation["answered"] == (0 if is_constant else 4),
            main_relation["correct"] == (0 if is_constant else 4),
            main_relation["false_confidence"] == 0,
            main_leaf["answered"] == (0 if is_constant else 8),
            main_leaf["correct"] == (0 if is_constant else 8),
            main_leaf["false_confidence"] == 0,
            order_rows["관계먼저"]["audit"]["alive_candidates"] == expected_alive,
            order_rows["관계먼저"]["audit"]["alive_quotients"] == expected_quotients,
            all(
                order_rows[mode]["audit"]["candidate_checks"] == 후보검사상한
                for mode in 문서순서들
            ),
            all(order_rows[mode]["audit"]["local_updates"] == 24 for mode in 문서순서들),
            all(order_rows[mode]["audit"]["max_pending"] == 24 for mode in 문서순서들),
            all(order_rows[mode]["audit"]["max_behaviors"] == 48 for mode in 문서순서들),
            all(order_rows[mode]["audit"]["max_document_reads"] == 1 for mode in 문서순서들),
            all(order_rows[mode]["audit"]["max_frame_reads"] == 1 for mode in 문서순서들),
            all(
                order_rows[mode]["audit"]["semantic_updates_before_document_end"] == 0
                for mode in 문서순서들
            ),
            all(not order_rows[mode]["audit"]["core_forbidden_containers"] for mode in 문서순서들),
            all(order_rows[mode]["audit"]["after_erase"] == {"pending": 0, "behaviors": 0} for mode in 문서순서들),
            all(not order_rows[mode]["schema"]["forbidden_key_overlap"] for mode in 문서순서들),
            all(order_rows[mode]["schema"]["train_entity_overlap"] == 0 for mode in 문서순서들),
            all(order_rows[mode]["schema"]["core_bits"] == 4676 for mode in 문서순서들),
            all(
                order_rows[mode]["test_state_audit"]["state_updates"] == 0
                for mode in 문서순서들
            ),
            batch_score == main_relation,
            u_score == main_relation,
            u_leaf_score["answered"] == main_leaf["answered"],
            u_leaf_score["correct"] == main_leaf["correct"],
            u_leaf_score["false_confidence"] == main_leaf["false_confidence"],
            u_leaf_score["abstained"] == main_leaf["abstained"],
            u_leaf_score["total"] == main_leaf["total"],
            u_checkpoint_before_test == u_checkpoint_after_test,
            u_inverse_errors == 0,
            flipped_relation_ok,
            flipped_audit["candidate_checks"] == 후보검사상한,
            u_audit["candidate_checks"] == 후보검사상한,
            controls["direct"]["test_query_hits"] == 0,
            control_scores["direct"]["answered"] == 0,
            controls["unfactored"]["completions"] == 16,
            all(values == [0, 1] for values in controls["unfactored"]["ambiguity"]),
            control_scores["unfactored"]["answered"] == 0,
            occurrence["test_hits"] == 0,
            occurrence["cue_overlap"] == 0,
            contradiction["alive_candidates"] == 0,
            contradiction["alive_quotients"] == 0,
            contradiction["false_confidence"] == 0,
            unknown is None,
        )
    )
    return {
        "table_index": int(table_index),
        "hidden_table": hidden_table,
        "class": hidden_class,
        "is_constant": is_constant,
        "integrity": integrity,
        "public_skeleton_signature": public_skeleton_signature(public_train, public_test),
        "order_document_id_hashes": order_document_id_hashes,
        "orders": order_rows,
        "batch_oracle": {"score": batch_score, "prediction_table": batch_predictions},
        "u58": {
            "score": u_score,
            "leaf_score": u_leaf_score,
            "test_state_audit": {
                "before_hash": u_checkpoint_before_test,
                "after_hash": u_checkpoint_after_test,
                "state_updates": int(u_checkpoint_before_test != u_checkpoint_after_test),
            },
            "inverse_roundtrip_errors": u_inverse_errors,
            "audit": u_audit,
            "prediction_table": u_predictions,
        },
        "flipped_future": {
            "score": flipped_score,
            "audit": flipped_audit,
            "prediction_table": flipped_predictions,
        },
        "controls": {
            **control_scores,
            "direct_audit": controls["direct"],
            "unfactored_audit": controls["unfactored"],
            "occurrence_rename": occurrence,
            "contradiction": contradiction,
            "unknown_prediction": unknown,
            "hidden_oracles": hidden_oracles,
        },
        "pass": row_pass,
    }


def sum_score(rows: Sequence[Dict[str, Any]], path: Sequence[str]) -> Dict[str, int]:
    keys = ("answered", "correct", "false_confidence", "abstained", "total")
    result = {key: 0 for key in keys}
    for row in rows:
        value: Any = row
        for key in path:
            value = value[key]
        for key in keys:
            result[key] += int(value[key])
    return result


def run_seed(seed: int, artifact_dir: Path, preflight: Dict[str, Any]) -> Dict[str, Any]:
    started = time.perf_counter()
    world = 독립표면세계(seed)
    surface = world.표면()
    skeleton = world.골격()
    rows: List[Dict[str, Any]] = []
    for table_index in range(len(평가표들)):
        dataset = world.표자료(surface, skeleton, table_index)
        rows.append(run_table(seed, table_index, surface, dataset))

    nonconstant = [row for row in rows if not row["is_constant"]]
    constants = [row for row in rows if row["is_constant"]]
    action_all = sum_score(rows, ("orders", "관계먼저", "relation_score"))
    action_nonconstant = sum_score(nonconstant, ("orders", "관계먼저", "relation_score"))
    action_constants = sum_score(constants, ("orders", "관계먼저", "relation_score"))
    leaf_all = sum_score(rows, ("orders", "관계먼저", "leaf_score"))
    leaf_nonconstant = sum_score(nonconstant, ("orders", "관계먼저", "leaf_score"))
    leaf_constants = sum_score(constants, ("orders", "관계먼저", "leaf_score"))

    fixed_family_aggregate = {
        name: sum_score(rows, ("controls", "fixed_families", name))
        for name in ("홀짝", "희소문턱", "조밀문턱", "왼쪽의존", "오른쪽의존")
    }
    fixed_family_nonconstant = {
        name: sum_score(nonconstant, ("controls", "fixed_families", name))
        for name in ("홀짝", "희소문턱", "조밀문턱", "왼쪽의존", "오른쪽의존")
    }
    other_controls = {
        name: sum_score(rows, ("controls", name))
        for name in (
            "left_only",
            "right_only",
            "fixed_preserve",
            "fixed_flip",
            "train_majority",
            "recent",
        )
    }
    flipped = sum_score(rows, ("flipped_future", "score"))
    direct_hits = sum(row["controls"]["direct_audit"]["test_query_hits"] for row in rows)
    occurrence_hits = sum(row["controls"]["occurrence_rename"]["test_hits"] for row in rows)
    skeleton_signatures = {row["public_skeleton_signature"] for row in rows}
    order_document_signature_counts = {
        mode: len({row["order_document_id_hashes"][mode] for row in rows})
        for mode in 문서순서들
    }
    class_counts: Dict[str, int] = {}
    for row in rows:
        class_counts[row["class"]] = class_counts.get(row["class"], 0) + 1
    exact_worlds = {
        name: sum(
            int(row["controls"]["fixed_families"][name]["correct"] == 4)
            for row in nonconstant
        )
        for name in fixed_family_nonconstant
    }

    gates = {
        "preflight_pass": bool(preflight["pass"]),
        "all_104_rows_pass": len(rows) == 104 and all(row["pass"] for row in rows),
        "surface_skeleton_one": len(skeleton_signatures) == 1,
        "all_104_tables_share_each_document_order": all(
            count == 1 for count in order_document_signature_counts.values()
        ),
        "class_counts_exact": class_counts
        == {
            "상수0": 1,
            "희소문턱": 36,
            "왼쪽의존": 6,
            "오른쪽의존": 6,
            "홀짝": 18,
            "조밀문턱": 36,
            "상수1": 1,
        },
        "nonconstant_action_408": action_nonconstant
        == {"answered": 408, "correct": 408, "false_confidence": 0, "abstained": 0, "total": 408},
        "constant_action_abstain_8": action_constants
        == {"answered": 0, "correct": 0, "false_confidence": 0, "abstained": 8, "total": 8},
        "nonconstant_leaf_816": leaf_nonconstant
        == {"answered": 816, "correct": 816, "false_confidence": 0, "abstained": 0, "total": 816},
        "constant_leaf_abstain_16": leaf_constants
        == {"answered": 0, "correct": 0, "false_confidence": 0, "abstained": 16, "total": 16},
        "xor_control_128": fixed_family_aggregate["홀짝"]["answered"] == 128
        and fixed_family_aggregate["홀짝"]["correct"] == 128,
        "sparse_control_196": fixed_family_aggregate["희소문턱"]["answered"] == 196
        and fixed_family_aggregate["희소문턱"]["correct"] == 196,
        "dense_control_196": fixed_family_aggregate["조밀문턱"]["answered"] == 196
        and fixed_family_aggregate["조밀문턱"]["correct"] == 196,
        "best_fixed_nonconstant_48_worlds": exact_worlds["희소문턱"] == 48
        and exact_worlds["조밀문턱"] == 48
        and max(exact_worlds.values()) < 102,
        "left_only_176": other_controls["left_only"]["correct"] == 176,
        "right_only_176": other_controls["right_only"]["correct"] == 176,
        "fixed_controls_208": other_controls["fixed_preserve"]["correct"] == 208
        and other_controls["fixed_flip"]["correct"] == 208,
        "recent_240": other_controls["recent"]["correct"] == 240,
        "train_majority_224_of_320": other_controls["train_majority"]["answered"] == 320
        and other_controls["train_majority"]["correct"] == 224,
        "flipped_all_408_wrong": flipped
        == {"answered": 408, "correct": 0, "false_confidence": 408, "abstained": 8, "total": 416},
        "direct_lookup_zero": direct_hits == 0,
        "occurrence_lookup_zero": occurrence_hits == 0,
    }
    verdict = (
        "GLIM3_214D_BOOLEAN_LAW_QUOTIENT_PASS"
        if all(gates.values())
        else "GLIM3_214D_BOOLEAN_LAW_QUOTIENT_VALID_FAIL__PRINCIPLE_STOP"
    )
    result = {
        "experiment": 실험번호,
        "seed": int(seed),
        "surface_hash": 해시(surface),
        "skeleton_hash": 해시(skeleton),
        "evaluation_table_hash": 해시(list(평가표들)),
        "preflight_summary": {
            key: preflight[key]
            for key in (
                "candidate_count",
                "unique_tables",
                "evaluation_tables",
                "nonconstant_tables",
                "valid_perfect_matchings",
                "valid_11_masks",
                "valid_12_masks",
                "survivor_distribution",
                "quotient_distribution",
            )
        },
        "resource_audit": {
            "mutable_checkpoint_bits": 4676,
            "immutable_candidate_table_rom_bits": 불변후보표ROM비트,
            "immutable_coordinate_mask_rom_bits": 불변좌표마스크ROM비트,
            "immutable_quotient_audit_rom_bits": 불변몫마스크ROM비트,
            "immutable_function_family_mask_rom_bits": 불변함수족마스크ROM비트,
            "immutable_logical_rom_bits": 불변논리ROM비트,
            "immutable_logical_rom_kib": 불변논리ROM비트 / 8 / 1024,
            "python_object_overhead_included": False,
        },
        "aggregate": {
            "action_all": action_all,
            "action_nonconstant": action_nonconstant,
            "action_constants": action_constants,
            "leaf_all": leaf_all,
            "leaf_nonconstant": leaf_nonconstant,
            "leaf_constants": leaf_constants,
            "fixed_families": fixed_family_aggregate,
            "fixed_families_nonconstant": fixed_family_nonconstant,
            "fixed_family_exact_nonconstant_worlds": exact_worlds,
            "other_controls": other_controls,
            "flipped_future": flipped,
            "direct_query_hits": direct_hits,
            "occurrence_query_hits": occurrence_hits,
            "class_counts": class_counts,
            "surface_skeleton_signatures": len(skeleton_signatures),
            "order_document_signature_counts": order_document_signature_counts,
        },
        "gates": gates,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - started,
        "verdict": verdict,
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_dir / f"seed_{seed}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[SEED {seed}] verdict={verdict} "
        f"action={action_all['correct']}/{action_all['answered']} "
        f"coverage={action_all['answered']}/{action_all['total']} "
        f"leaf={leaf_all['correct']}/{leaf_all['answered']} "
        f"seconds={result['elapsed_seconds']:.3f}"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--official", action="store_true")
    group.add_argument("--sacrifice", action="store_true")
    group.add_argument("--seed", type=int)
    group.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path(__file__).with_name("GLIM3_214D_ARTIFACTS"),
    )
    args = parser.parse_args()

    code_path = Path(__file__).resolve()
    code_sha = 파일해시(code_path)
    source = source_audit(code_path)
    preflight = 식별성_사전검사()
    print(
        "[PREFLIGHT] "
        + 안정_json(
            {
                "candidate_count": preflight.get("candidate_count"),
                "unique_tables": preflight.get("unique_tables"),
                "evaluation_tables": preflight.get("evaluation_tables"),
                "nonconstant_tables": preflight.get("nonconstant_tables"),
                "valid_perfect_matchings": preflight.get("valid_perfect_matchings"),
                "valid_11_masks": preflight.get("valid_11_masks"),
                "valid_12_masks": preflight.get("valid_12_masks"),
                "survivors": preflight.get("survivor_distribution"),
                "quotients": preflight.get("quotient_distribution"),
                "pass": preflight.get("pass"),
            }
        )
    )
    if not preflight.get("pass") or not source["pass"]:
        print("[VERDICT] GLIM3_214D_BOOLEAN_LAW_QUOTIENT_NO_SCORE")
        return 2
    if args.preflight_only:
        return 0

    seeds = 공식씨앗 if args.official else (args.seed if args.seed is not None else 희생씨앗,)
    results = [run_seed(int(seed), args.artifact_dir, preflight) for seed in seeds]
    aggregate = {
        "action_answered": sum(r["aggregate"]["action_all"]["answered"] for r in results),
        "action_correct": sum(r["aggregate"]["action_all"]["correct"] for r in results),
        "action_total": sum(r["aggregate"]["action_all"]["total"] for r in results),
        "leaf_answered": sum(r["aggregate"]["leaf_all"]["answered"] for r in results),
        "leaf_correct": sum(r["aggregate"]["leaf_all"]["correct"] for r in results),
        "leaf_total": sum(r["aggregate"]["leaf_all"]["total"] for r in results),
        "constant_action_abstained": sum(
            r["aggregate"]["action_constants"]["abstained"] for r in results
        ),
        "constant_leaf_abstained": sum(
            r["aggregate"]["leaf_constants"]["abstained"] for r in results
        ),
    }
    official_pass = all(
        r["verdict"] == "GLIM3_214D_BOOLEAN_LAW_QUOTIENT_PASS" for r in results
    )
    if args.official:
        official_pass = official_pass and aggregate == {
            "action_answered": 3264,
            "action_correct": 3264,
            "action_total": 3328,
            "leaf_answered": 6528,
            "leaf_correct": 6528,
            "leaf_total": 6656,
            "constant_action_abstained": 64,
            "constant_leaf_abstained": 128,
        }
    verdict = (
        "GLIM3_214D_BOOLEAN_LAW_QUOTIENT_PASS"
        if official_pass
        else "GLIM3_214D_BOOLEAN_LAW_QUOTIENT_VALID_FAIL__PRINCIPLE_STOP"
    )
    outer = {
        "experiment": 실험번호,
        "official": bool(args.official),
        "code_sha256": code_sha,
        "source_audit": source,
        "preflight": preflight,
        "seeds": [int(x) for x in seeds],
        "seed_verdicts": [r["verdict"] for r in results],
        "aggregate": aggregate,
        "verdict": verdict,
    }
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    output_name = "official_results.json" if args.official else f"run_{'_'.join(map(str, seeds))}.json"
    output_path = args.artifact_dir / output_name
    output_path.write_text(json.dumps(outer, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[AGGREGATE] " + 안정_json(aggregate))
    print(f"[VERDICT] {verdict}")
    print(f"[RESULTS] {output_path.resolve()}")
    return 0 if verdict == "GLIM3_214D_BOOLEAN_LAW_QUOTIENT_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
