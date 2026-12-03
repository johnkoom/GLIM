#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 214E — 미래동치 자기분할·새 관계 이전
================================================

214D는 두 입력 불 함수와 이진 잠재배정 4,096개를 고정 후보 ROM에
펼쳐 놓고 자료와 모순되는 후보를 지웠다. 그러나 왼쪽·오른쪽 조각이
각각 정확히 두 부류라는 차수는 선천적으로 받았다.

214E는 후보은행을 버린다. 왼쪽 조각쌍 6비트와 오른쪽 조각쌍 6비트를
모두 1(아직 같은 미래일 수 있음)로 시작하고, 16개 과거 관계의 원시
미래효과가 다를 때만 해당 비트를 1->0으로 지운다. 남은 연결성분이
자료가 만든 예측동치 몫이며 차수는 (kL,kR)로 저절로 나온다.

새 목표 관계에서는 공개 12칸을 원시쌍표가 아니라 몫블록의 seen/value
2비트에 쓴다. 시험 원시쌍 자체는 support 0이어도 그 몫블록을 봤으면
복원하고, 블록을 못 봤거나 충돌하면 보류한다.

학습핵은 exact GLIM58 주소, XOR 같음/다름, 정수 비트마스크만 쓴다.
float, 미분, 역전파, 최적화기, 행렬곱, 거대 후보 ROM은 없다.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from glim_encoder import TOTAL_BITS, decode_syllable, encode_syllable


실험번호 = "GLIM3_214E"
희생씨앗 = 21450
공식씨앗 = tuple(range(21451, 21459))
조각수 = 4
과거관계수 = 16
전체58마스크 = (1 << TOTAL_BITS) - 1
전체16마스크 = (1 << 16) - 1
쌍목록: Tuple[Tuple[int, int], ...] = tuple(itertools.combinations(range(4), 2))
문서순서들 = ("정방향", "관계별역방향", "시작행동교차", "씨앗뒤섞기")
완전대응들: Tuple[Tuple[int, ...], ...] = tuple(itertools.permutations(range(4)))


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


def exact_글몸(a: int, b: int) -> bool:
    return ((int(a) ^ int(b)) & 전체58마스크) == 0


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


def 모든정수(value: Any) -> List[int]:
    if isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [int(value)]
    if isinstance(value, dict):
        rows: List[int] = []
        for item in value.values():
            rows.extend(모든정수(item))
        return rows
    if isinstance(value, (list, tuple)):
        rows = []
        for item in value:
            rows.extend(모든정수(item))
        return rows
    return []


def 좌표번호(i: int, j: int) -> int:
    return int(i) * 4 + int(j)


def 표값(table: int, i: int, j: int) -> int:
    return (int(table) >> 좌표번호(i, j)) & 1


def 이름없는분할들() -> Tuple[Tuple[int, ...], ...]:
    rows: List[Tuple[int, ...]] = []

    def walk(prefix: List[int], maximum: int) -> None:
        if len(prefix) == 4:
            rows.append(tuple(prefix))
            return
        for value in range(maximum + 2):
            walk(prefix + [value], max(maximum, value))

    walk([0], 0)
    return tuple(rows)


분할들 = 이름없는분할들()
분할차수 = tuple(max(row) + 1 for row in 분할들)


def 정규화분할(values: Sequence[int]) -> Tuple[int, ...]:
    old_values: List[int] = []
    result: List[int] = []
    for value in values:
        value = int(value)
        if value not in old_values:
            old_values.append(value)
        result.append(old_values.index(value))
    return tuple(result)


def 학습분할을_표면순서로(
    cues_in_checkpoint: Sequence[int],
    same_bits: int,
    surface_cues: Sequence[int],
) -> Tuple[int, ...]:
    labels = 성분표(same_bits)
    surface_labels: List[int] = []
    for cue in surface_cues:
        slot = cue_번호(cues_in_checkpoint, int(cue))
        if slot is None:
            raise RuntimeError("표면 조각이 체크포인트에 없음")
        surface_labels.append(labels[slot])
    return 정규화분할(surface_labels)


def 쌍비트번호(a: int, b: int) -> int:
    x, y = sorted((int(a), int(b)))
    return 쌍목록.index((x, y))


def 같은가(same_bits: int, a: int, b: int) -> bool:
    if int(a) == int(b):
        return True
    return bool((int(same_bits) >> 쌍비트번호(a, b)) & 1)


def 성분표(same_bits: int) -> Tuple[int, ...]:
    labels = [-1] * 4
    next_label = 0
    for i in range(4):
        if labels[i] >= 0:
            continue
        labels[i] = next_label
        for j in range(i + 1, 4):
            if 같은가(same_bits, i, j):
                labels[j] = next_label
        next_label += 1
    # 동일비트가 실제 동치관계인지 확인한다.
    for i in range(4):
        for j in range(4):
            if 같은가(same_bits, i, j) != (labels[i] == labels[j]):
                raise RuntimeError("동일비트가 추이성을 잃음")
    return tuple(labels)


def 분할에서_동일비트(partition: Sequence[int]) -> int:
    bits = 0
    for bit_index, (a, b) in enumerate(쌍목록):
        if int(partition[a]) == int(partition[b]):
            bits |= 1 << bit_index
    return bits


def 결정비트(seed: int, *parts: Any) -> int:
    payload = "|".join(str(x) for x in (int(seed),) + parts).encode("utf-8")
    return hashlib.sha256(payload).digest()[0] & 1


def 블록표(
    seed: int,
    left_partition: Sequence[int],
    right_partition: Sequence[int],
    tag: str,
) -> int:
    left_key = "".join(str(int(x)) for x in left_partition)
    right_key = "".join(str(int(x)) for x in right_partition)
    core: Dict[Tuple[int, int], int] = {}
    table = 0
    for i in range(4):
        for j in range(4):
            key = (int(left_partition[i]), int(right_partition[j]))
            if key not in core:
                core[key] = 결정비트(seed, left_key, right_key, tag, key[0], key[1])
            table |= int(core[key]) << 좌표번호(i, j)
    return table


def 일괄동일비트(tables: Sequence[int], side: str) -> int:
    bits = (1 << len(쌍목록)) - 1
    for bit_index, (a, b) in enumerate(쌍목록):
        different = False
        for table in tables:
            if side == "left":
                different = any(표값(table, a, j) != 표값(table, b, j) for j in range(4))
            else:
                different = any(표값(table, i, a) != 표값(table, i, b) for i in range(4))
            if different:
                bits &= ~(1 << bit_index)
                break
    return bits


def 훈련시험좌표(matching: Sequence[int]) -> Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]:
    test = tuple((i, int(matching[i])) for i in range(4))
    train = tuple((i, j) for i in range(4) for j in range(4) if (i, j) not in test)
    return train, test


def 안전응답량_사전계산() -> Dict[str, Any]:
    strata: Dict[str, Dict[str, Any]] = {}
    answered = 0
    total = 0
    direct_total = 0
    for left in 분할들:
        for right in 분할들:
            key = f"{max(left)+1}x{max(right)+1}"
            row = strata.setdefault(key, {"answered": 0, "total": 0})
            for matching in 완전대응들:
                train, test = 훈련시험좌표(matching)
                seen_blocks = {(left[i], right[j]) for i, j in train}
                count = sum(int((left[i], right[j]) in seen_blocks) for i, j in test)
                row["answered"] += count
                row["total"] += len(test)
                answered += count
                total += len(test)
                if max(left) + 1 == 4 and max(right) + 1 == 4:
                    direct_total += len(test)
    return {
        "relation_answered": answered,
        "relation_total": total,
        "leaf_answered": answered * 2,
        "leaf_total": total * 2,
        "direct_relation_total": direct_total,
        "direct_leaf_total": direct_total * 2,
        "strata": strata,
    }


사전응답량 = 안전응답량_사전계산()


class 독립표면세계:
    def __init__(self, seed: int):
        self.rng = random.Random(int(seed))
        self.pool = list(range(0xAC00, 0xD7A4))
        self.rng.shuffle(self.pool)
        self.used: set[str] = set()

    def 새글몸(self) -> int:
        while self.pool:
            ch = chr(self.pool.pop())
            if ch in self.used:
                continue
            self.used.add(ch)
            frame = 글자에서_글몸(ch)
            if 글몸에서_글자(frame) == ch:
                return frame
        raise RuntimeError("GLIM58 풀이 소진됨")

    def 만들기(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        surface = {
            "left_cues": [self.새글몸() for _ in range(4)],
            "right_cues": [self.새글몸() for _ in range(4)],
            "actions": [self.새글몸() for _ in range(2)],
            "probe_contexts": [self.새글몸() for _ in range(과거관계수)],
            "target_context": self.새글몸(),
            "unknown_left": self.새글몸(),
            "unknown_right": self.새글몸(),
            "unknown_context": self.새글몸(),
        }

        probe_entities: List[Any] = []
        for _relation in range(과거관계수):
            relation_rows: List[Any] = []
            for _coord in range(16):
                relation_rows.append(
                    tuple((self.새글몸(), self.새글몸()) for _root in range(2))
                )
            probe_entities.append(tuple(relation_rows))

        target_entities: List[Any] = []
        for _mask_index in range(len(완전대응들)):
            coord_rows: List[Any] = []
            for _coord in range(16):
                coord_rows.append(
                    tuple((self.새글몸(), self.새글몸()) for _root in range(2))
                )
            target_entities.append(tuple(coord_rows))

        skeleton = {
            "probe_entities": tuple(probe_entities),
            "target_entities": tuple(target_entities),
        }
        return surface, skeleton


def 행동값(surface: Dict[str, Any], bit: int) -> int:
    return int(surface["actions"][int(bit)])


def 사건문서(
    doc_id: str,
    context: int,
    left_entity: int,
    left_cue: int,
    root_literal: int,
    right_cue: int,
    right_entity: int,
    end_literal: int,
) -> Dict[str, Any]:
    return {
        "doc_id": str(doc_id),
        "frames": [
            int(context),
            int(left_entity),
            int(left_cue),
            int(root_literal),
            int(right_cue),
            int(right_entity),
            int(end_literal),
        ],
    }


def 과거문서묶음(
    surface: Dict[str, Any],
    skeleton: Dict[str, Any],
    tables: Sequence[int],
) -> List[List[Dict[str, Any]]]:
    groups: List[List[Dict[str, Any]]] = []
    for relation_index, table in enumerate(tables):
        docs: List[Dict[str, Any]] = []
        for i in range(4):
            for j in range(4):
                coord = 좌표번호(i, j)
                z = 표값(table, i, j)
                for root in (0, 1):
                    left_entity, right_entity = skeleton["probe_entities"][relation_index][coord][root]
                    docs.append(
                        사건문서(
                            f"P{relation_index:02d}_{coord:02d}_{root}",
                            surface["probe_contexts"][relation_index],
                            left_entity,
                            surface["left_cues"][i],
                            행동값(surface, root),
                            surface["right_cues"][j],
                            right_entity,
                            행동값(surface, root ^ z),
                        )
                    )
        groups.append(docs)
    return groups


def 목표자료(
    surface: Dict[str, Any],
    skeleton: Dict[str, Any],
    table: int,
    matching_index: int,
) -> Dict[str, Any]:
    train_coords, test_coords = 훈련시험좌표(완전대응들[int(matching_index)])
    train_docs: List[Dict[str, Any]] = []
    queries: List[Dict[str, Any]] = []
    hidden: List[Dict[str, Any]] = []
    for i, j in train_coords:
        coord = 좌표번호(i, j)
        z = 표값(table, i, j)
        for root in (0, 1):
            left_entity, right_entity = skeleton["target_entities"][matching_index][coord][root]
            train_docs.append(
                사건문서(
                    f"T{matching_index:02d}_{coord:02d}_{root}",
                    surface["target_context"],
                    left_entity,
                    surface["left_cues"][i],
                    행동값(surface, root),
                    surface["right_cues"][j],
                    right_entity,
                    행동값(surface, root ^ z),
                )
            )
    for i, j in test_coords:
        coord = 좌표번호(i, j)
        z = 표값(table, i, j)
        for root in (0, 1):
            left_entity, right_entity = skeleton["target_entities"][matching_index][coord][root]
            query_id = f"Q{matching_index:02d}_{coord:02d}_{root}"
            queries.append(
                {
                    "query_id": query_id,
                    "frames": [
                        int(surface["target_context"]),
                        int(left_entity),
                        int(surface["left_cues"][i]),
                        행동값(surface, root),
                        int(surface["right_cues"][j]),
                        int(right_entity),
                    ],
                    "coord": [i, j],
                    "root": root,
                }
            )
            hidden.append(
                {
                    "query_id": query_id,
                    "coord": [i, j],
                    "z": z,
                    "expected": 행동값(surface, root ^ z),
                }
            )
    return {
        "public_train": {"documents": train_docs},
        "public_test": {"queries": queries},
        "sealed_hidden": {"rows": hidden, "table": int(table)},
        "train_coords": train_coords,
        "test_coords": test_coords,
    }


def 공개목표관측(
    documents: Sequence[Dict[str, Any]],
    quotient_checkpoint: Dict[str, Any],
    surface: Dict[str, Any],
) -> Tuple[Tuple[int, int, int], ...]:
    rows: Dict[Tuple[int, int], int] = {}
    for doc in documents:
        frames = [int(x) for x in doc["frames"]]
        if len(frames) != 7:
            raise RuntimeError("공개 목표문서 길이 불일치")
        _context, _left_entity, left_cue, root, right_cue, _right_entity, end = frames
        i = cue_번호(surface["left_cues"], left_cue)
        j = cue_번호(surface["right_cues"], right_cue)
        root_slot = cue_번호(quotient_checkpoint["actions"], root)
        end_slot = cue_번호(quotient_checkpoint["actions"], end)
        if None in (i, j, root_slot, end_slot):
            raise RuntimeError("공개 목표관측 등록 불일치")
        z = int(root_slot != end_slot)
        key = (int(i), int(j))
        if key in rows and rows[key] != z:
            raise RuntimeError("공개 목표관측 자체 충돌")
        rows[key] = z
    if len(rows) != 12:
        raise RuntimeError("공개 목표관측 12칸 불일치")
    return tuple((i, j, rows[(i, j)]) for i, j in sorted(rows))


def 문서배열(
    groups: Sequence[Sequence[Dict[str, Any]]],
    mode: str,
    seed: int,
) -> List[Dict[str, Any]]:
    copied = [list(group) for group in groups]
    if mode == "정방향":
        pass
    elif mode == "관계별역방향":
        copied = [list(reversed(group)) for group in reversed(copied)]
    elif mode == "시작행동교차":
        copied = [sorted(group, key=lambda d: (d["frames"][3], d["doc_id"])) for group in copied]
    elif mode == "씨앗뒤섞기":
        rng = random.Random(int(seed))
        rng.shuffle(copied)
        for group in copied:
            rng.shuffle(group)
    else:
        raise ValueError(mode)
    return [doc for group in copied for doc in group]


class 한번문서흐름:
    def __init__(self, docs: Iterable[Dict[str, Any]]):
        self.docs = list(docs)
        self.read_counts: Dict[str, int] = {}
        ids = [str(doc["doc_id"]) for doc in self.docs]
        self.duplicate_source_ids = len(ids) - len(set(ids))

    def __iter__(self) -> Iterator[Tuple[str, Tuple[int, ...]]]:
        for doc in self.docs:
            doc_id = str(doc["doc_id"])
            self.read_counts[doc_id] = self.read_counts.get(doc_id, 0) + 1
            if self.read_counts[doc_id] != 1:
                raise RuntimeError("문서를 두 번 읽음")
            frames = tuple(int(x) for x in doc["frames"])
            yield doc_id, frames


def cue_번호(cues: Sequence[int], value: int) -> Optional[int]:
    for index, old in enumerate(cues):
        if exact_글몸(old, int(value)):
            return index
    return None


def register_exact(values: List[int], value: int, limit: int, label: str) -> int:
    old = cue_번호(values, int(value))
    if old is not None:
        return old
    if len(values) >= int(limit):
        raise RuntimeError(f"{label} 등록칸 초과")
    values.append(int(value))
    return len(values) - 1


class 미래동치학습기:
    __slots__ = (
        "left_cues",
        "right_cues",
        "actions",
        "same_left",
        "same_right",
        "current_context",
        "seen_contexts",
        "current_seen",
        "current_values",
        "current_counts",
        "relations_finished",
        "documents",
        "frame_reads",
        "bit_clears",
        "temporary_erases",
        "max_temporary_seen",
    )

    def __init__(self) -> None:
        self.left_cues: List[int] = []
        self.right_cues: List[int] = []
        self.actions: List[int] = []
        self.same_left = (1 << len(쌍목록)) - 1
        self.same_right = (1 << len(쌍목록)) - 1
        self.current_context: Optional[int] = None
        self.seen_contexts: List[int] = []
        self.current_seen = 0
        self.current_values = 0
        self.current_counts = [0] * 16
        self.relations_finished = 0
        self.documents = 0
        self.frame_reads = 0
        self.bit_clears = 0
        self.temporary_erases = 0
        self.max_temporary_seen = 0

    def _행동효과(self, root: int, end: int) -> int:
        root_slot = register_exact(self.actions, int(root), 2, "행동")
        end_slot = register_exact(self.actions, int(end), 2, "행동")
        return int(root_slot != end_slot)

    def _현재관계_마감(self) -> None:
        if self.current_context is None:
            return
        if self.current_seen != 전체16마스크 or any(count != 2 for count in self.current_counts):
            raise RuntimeError("과거 관계 4×4 두 시작행동이 완전하지 않음")
        before_left = self.same_left
        before_right = self.same_right
        for bit_index, (a, b) in enumerate(쌍목록):
            if any(표값(self.current_values, a, j) != 표값(self.current_values, b, j) for j in range(4)):
                self.same_left &= ~(1 << bit_index)
            if any(표값(self.current_values, i, a) != 표값(self.current_values, i, b) for i in range(4)):
                self.same_right &= ~(1 << bit_index)
        self.bit_clears += (before_left ^ self.same_left).bit_count()
        self.bit_clears += (before_right ^ self.same_right).bit_count()
        self.relations_finished += 1
        self.current_context = None
        self.current_seen = 0
        self.current_values = 0
        self.current_counts = [0] * 16
        self.temporary_erases += 1

    def 학습(self, stream: 한번문서흐름) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        for _doc_id, frames in stream:
            if len(frames) != 7:
                raise RuntimeError("과거 사건문서 길이 불일치")
            context, _left_entity, left_cue, root, right_cue, _right_entity, end = frames
            if self.current_context is None:
                if cue_번호(self.seen_contexts, context) is not None:
                    raise RuntimeError("끝난 과거 관계가 다시 나타남")
                self.current_context = int(context)
                self.seen_contexts.append(int(context))
            elif not exact_글몸(self.current_context, context):
                self._현재관계_마감()
                if cue_번호(self.seen_contexts, context) is not None:
                    raise RuntimeError("끝난 과거 관계가 다시 나타남")
                self.current_context = int(context)
                self.seen_contexts.append(int(context))
            left_slot = register_exact(self.left_cues, left_cue, 4, "왼쪽 조각")
            right_slot = register_exact(self.right_cues, right_cue, 4, "오른쪽 조각")
            z = self._행동효과(root, end)
            coord = 좌표번호(left_slot, right_slot)
            old_seen = (self.current_seen >> coord) & 1
            if old_seen and ((self.current_values >> coord) & 1) != z:
                raise RuntimeError("같은 과거 원시쌍의 미래효과 충돌")
            self.current_seen |= 1 << coord
            if z:
                self.current_values |= 1 << coord
            else:
                self.current_values &= ~(1 << coord)
            self.current_counts[coord] += 1
            self.max_temporary_seen = max(self.max_temporary_seen, self.current_seen.bit_count())
            self.documents += 1
            self.frame_reads += len(frames)

        self._현재관계_마감()
        if self.relations_finished != 과거관계수:
            raise RuntimeError("과거 관계 수 불일치")
        if len(self.left_cues) != 4 or len(self.right_cues) != 4 or len(self.actions) != 2:
            raise RuntimeError("등록칸 수 불일치")
        checkpoint = {
            "format": "GLIM3_214E_PREDICTIVE_QUOTIENT_V1",
            "left_cues": list(self.left_cues),
            "right_cues": list(self.right_cues),
            "actions": list(self.actions),
            "same_left": int(self.same_left),
            "same_right": int(self.same_right),
            "core_bits_before_target": 8 * TOTAL_BITS + 12 + 2 * TOTAL_BITS,
        }
        audit = {
            "documents": self.documents,
            "frame_reads": self.frame_reads,
            "max_document_reads": max(stream.read_counts.values(), default=0),
            "duplicate_source_ids": stream.duplicate_source_ids,
            "relations_finished": self.relations_finished,
            "left_cues": len(self.left_cues),
            "right_cues": len(self.right_cues),
            "actions": len(self.actions),
            "bit_clears": self.bit_clears,
            "temporary_erases": self.temporary_erases,
            "temporary_after_erase": {
                "seen": self.current_seen,
                "values": self.current_values,
                "counts": sum(self.current_counts),
                "context": self.current_context,
            },
            "max_temporary_seen": self.max_temporary_seen,
            "probe_contexts_erased_from_checkpoint": not any(
                key.startswith("probe_context") for key in checkpoint
            ),
        }
        return checkpoint, audit


def 과거학습(
    groups: Sequence[Sequence[Dict[str, Any]]],
    mode: str,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    learner = 미래동치학습기()
    stream = 한번문서흐름(문서배열(groups, mode, seed))
    return learner.학습(stream)


def 목표학습(
    quotient_checkpoint: Dict[str, Any],
    documents: Sequence[Dict[str, Any]],
    mode: str,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    groups = [list(documents)]
    ordered = 문서배열(groups, mode, seed)
    stream = 한번문서흐름(ordered)
    left_cues = [int(x) for x in quotient_checkpoint["left_cues"]]
    right_cues = [int(x) for x in quotient_checkpoint["right_cues"]]
    actions = [int(x) for x in quotient_checkpoint["actions"]]
    left_labels = 성분표(int(quotient_checkpoint["same_left"]))
    right_labels = 성분표(int(quotient_checkpoint["same_right"]))
    target_context: Optional[int] = None
    raw_seen = 0
    raw_values = 0
    raw_counts = [0] * 16
    block_seen = 0
    block_values = 0
    conflict = False
    documents_read = 0
    frames_read = 0
    for _doc_id, frames in stream:
        if len(frames) != 7:
            raise RuntimeError("목표 사건문서 길이 불일치")
        context, _left_entity, left_cue, root, right_cue, _right_entity, end = frames
        if target_context is None:
            target_context = int(context)
        elif not exact_글몸(target_context, context):
            raise RuntimeError("목표 관계문맥이 둘 이상")
        left_slot = cue_번호(left_cues, left_cue)
        right_slot = cue_번호(right_cues, right_cue)
        root_slot = cue_번호(actions, root)
        end_slot = cue_번호(actions, end)
        if None in (left_slot, right_slot, root_slot, end_slot):
            raise RuntimeError("목표 문서에 미등록 조각 또는 행동")
        z = int(root_slot != end_slot)
        coord = 좌표번호(int(left_slot), int(right_slot))
        if (raw_seen >> coord) & 1 and ((raw_values >> coord) & 1) != z:
            conflict = True
        raw_seen |= 1 << coord
        if z:
            raw_values |= 1 << coord
        else:
            raw_values &= ~(1 << coord)
        raw_counts[coord] += 1
        block = int(left_labels[int(left_slot)]) * 4 + int(right_labels[int(right_slot)])
        if (block_seen >> block) & 1 and ((block_values >> block) & 1) != z:
            conflict = True
        block_seen |= 1 << block
        if z:
            block_values |= 1 << block
        else:
            block_values &= ~(1 << block)
        documents_read += 1
        frames_read += len(frames)
    if raw_seen.bit_count() != 12 or any(count not in (0, 2) for count in raw_counts):
        raise RuntimeError("목표 공개 12칸 두 시작행동 불일치")
    # 목표 공개 12칸이 있으므로 정상 상태에서 block_seen==0은 불가능하다.
    # 충돌은 별도 1비트를 늘리지 않고 기존 32비트 칸의 불가능한 표식
    # (seen=0, values=1)로 보존한다.
    stored_seen = 0 if conflict else int(block_seen)
    stored_values = 1 if conflict else int(block_values)
    checkpoint = {
        **dict(quotient_checkpoint),
        "target_context": int(target_context) if target_context is not None else None,
        "block_seen": stored_seen,
        "block_values": stored_values,
        "core_bits": 624,
        "routing_bits": TOTAL_BITS,
        "checkpoint_bits": 624 + TOTAL_BITS,
    }
    audit = {
        "documents": documents_read,
        "frame_reads": frames_read,
        "max_document_reads": max(stream.read_counts.values(), default=0),
        "duplicate_source_ids": stream.duplicate_source_ids,
        "raw_pairs": raw_seen.bit_count(),
        "raw_observations": sum(raw_counts),
        "block_seen": block_seen.bit_count(),
        "conflict": bool(conflict),
        "raw_pair_table_erased_from_checkpoint": not any(
            key.startswith("raw_") for key in checkpoint
        ),
    }
    return checkpoint, audit


def 체크포인트_충돌(checkpoint: Dict[str, Any]) -> bool:
    return int(checkpoint.get("block_seen", 0)) == 0 and int(checkpoint.get("block_values", 0)) == 1


def checkpoint_predict_z(
    checkpoint: Dict[str, Any], context: int, left_cue: int, right_cue: int
) -> Optional[int]:
    target_context = checkpoint.get("target_context")
    if target_context is None or not exact_글몸(int(target_context), int(context)):
        return None
    if 체크포인트_충돌(checkpoint):
        return None
    left_slot = cue_번호(checkpoint["left_cues"], int(left_cue))
    right_slot = cue_번호(checkpoint["right_cues"], int(right_cue))
    if left_slot is None or right_slot is None:
        return None
    left_labels = 성분표(int(checkpoint["same_left"]))
    right_labels = 성분표(int(checkpoint["same_right"]))
    block = left_labels[left_slot] * 4 + right_labels[right_slot]
    if not ((int(checkpoint["block_seen"]) >> block) & 1):
        return None
    return (int(checkpoint["block_values"]) >> block) & 1


def checkpoint_predict_literal(
    checkpoint: Dict[str, Any], context: int, left_cue: int, right_cue: int, root: int
) -> Optional[int]:
    z = checkpoint_predict_z(checkpoint, context, left_cue, right_cue)
    if z is None:
        return None
    root_slot = cue_번호(checkpoint["actions"], int(root))
    if root_slot is None:
        return None
    return int(checkpoint["actions"][root_slot ^ z])


def 끝행동예측들(
    checkpoint: Dict[str, Any], public_queries: Sequence[Dict[str, Any]]
) -> Tuple[Optional[int], ...]:
    rows: List[Optional[int]] = []
    for query in public_queries:
        context, _left_entity, left_cue, root, right_cue, _right_entity = [
            int(x) for x in query["frames"]
        ]
        rows.append(
            checkpoint_predict_literal(checkpoint, context, left_cue, right_cue, root)
        )
    return tuple(rows)


def 예측표(checkpoint: Dict[str, Any], surface: Dict[str, Any]) -> Tuple[Optional[int], ...]:
    rows: List[Optional[int]] = []
    for i in range(4):
        for j in range(4):
            rows.append(
                checkpoint_predict_z(
                    checkpoint,
                    surface["target_context"],
                    surface["left_cues"][i],
                    surface["right_cues"][j],
                )
            )
    return tuple(rows)


def 점수초기() -> Dict[str, int]:
    return {"answered": 0, "correct": 0, "false_confidence": 0, "abstained": 0, "total": 0}


def 점수더하기(total: Dict[str, int], row: Dict[str, int]) -> None:
    for key in total:
        total[key] += int(row[key])


def 관계점수(
    checkpoint: Dict[str, Any],
    surface: Dict[str, Any],
    test_coords: Sequence[Tuple[int, int]],
    hidden_table: int,
) -> Dict[str, int]:
    score = 점수초기()
    for i, j in test_coords:
        pred = checkpoint_predict_z(
            checkpoint,
            surface["target_context"],
            surface["left_cues"][i],
            surface["right_cues"][j],
        )
        truth = 표값(hidden_table, i, j)
        score["total"] += 1
        if pred is None:
            score["abstained"] += 1
        else:
            score["answered"] += 1
            score["correct"] += int(pred == truth)
            score["false_confidence"] += int(pred != truth)
    return score


def 끝행동점수(
    checkpoint: Dict[str, Any],
    public_queries: Sequence[Dict[str, Any]],
    hidden_rows: Sequence[Dict[str, Any]],
) -> Dict[str, int]:
    hidden_by_id = {str(row["query_id"]): row for row in hidden_rows}
    score = 점수초기()
    for query in public_queries:
        frames = [int(x) for x in query["frames"]]
        context, _left_entity, left_cue, root, right_cue, _right_entity = frames
        pred = checkpoint_predict_literal(checkpoint, context, left_cue, right_cue, root)
        truth = int(hidden_by_id[str(query["query_id"])]["expected"])
        score["total"] += 1
        if pred is None:
            score["abstained"] += 1
        else:
            score["answered"] += 1
            score["correct"] += int(exact_글몸(pred, truth))
            score["false_confidence"] += int(not exact_글몸(pred, truth))
    return score


def 관측블록체크포인트(
    quotient_checkpoint: Dict[str, Any],
    surface: Dict[str, Any],
    left_labels_surface: Sequence[int],
    right_labels_surface: Sequence[int],
    observations: Sequence[Tuple[int, int, int]],
) -> Dict[str, Any]:
    # 대조군·oracle용. 표면순서 분할을 체크포인트 내부 조각순서로 옮긴다.
    internal_left: List[int] = []
    internal_right: List[int] = []
    for cue in quotient_checkpoint["left_cues"]:
        index = cue_번호(surface["left_cues"], int(cue))
        if index is None:
            raise RuntimeError("oracle 왼쪽 조각 불일치")
        internal_left.append(int(left_labels_surface[index]))
    for cue in quotient_checkpoint["right_cues"]:
        index = cue_번호(surface["right_cues"], int(cue))
        if index is None:
            raise RuntimeError("oracle 오른쪽 조각 불일치")
        internal_right.append(int(right_labels_surface[index]))
    same_left = 분할에서_동일비트(정규화분할(internal_left))
    same_right = 분할에서_동일비트(정규화분할(internal_right))
    cp = {
        **dict(quotient_checkpoint),
        "same_left": same_left,
        "same_right": same_right,
        "target_context": int(surface["target_context"]),
        "block_seen": 0,
        "block_values": 0,
        "core_bits": 624,
        "routing_bits": TOTAL_BITS,
        "checkpoint_bits": 624 + TOTAL_BITS,
    }
    left_internal_labels = 성분표(same_left)
    right_internal_labels = 성분표(same_right)
    conflict = False
    for i, j, z in observations:
        li = cue_번호(cp["left_cues"], surface["left_cues"][i])
        rj = cue_번호(cp["right_cues"], surface["right_cues"][j])
        if li is None or rj is None:
            raise RuntimeError("대조군 조각 불일치")
        block = left_internal_labels[li] * 4 + right_internal_labels[rj]
        if (int(cp["block_seen"]) >> block) & 1:
            if ((int(cp["block_values"]) >> block) & 1) != z:
                conflict = True
        cp["block_seen"] = int(cp["block_seen"]) | (1 << block)
        if z:
            cp["block_values"] = int(cp["block_values"]) | (1 << block)
        else:
            cp["block_values"] = int(cp["block_values"]) & ~(1 << block)
    if conflict:
        cp["block_seen"] = 0
        cp["block_values"] = 1
    return cp


def 공개분할대조체크포인트(
    quotient_checkpoint: Dict[str, Any],
    surface: Dict[str, Any],
    public_left_labels: Sequence[int],
    public_right_labels: Sequence[int],
    public_observations: Sequence[Tuple[int, int, int]],
) -> Dict[str, Any]:
    """봉인답 없이, 공개 학습결과와 공개 목표관측만 받는 대조군 입구."""
    return 관측블록체크포인트(
        quotient_checkpoint,
        surface,
        public_left_labels,
        public_right_labels,
        public_observations,
    )


def 뒤섞은분할(partition: Sequence[int], seed: int) -> Tuple[int, ...]:
    perm = list(range(4))
    random.Random(int(seed)).shuffle(perm)
    return 정규화분할([int(partition[perm[i]]) for i in range(4)])


def 좌표뒤섞기(seed: int) -> Tuple[int, ...]:
    rng = random.Random(int(seed))
    while True:
        perm = list(range(16))
        rng.shuffle(perm)
        # 행 하나가 원래 행/열 하나로만 가지 않는 비분리 순열만 허용한다.
        separable = True
        for i in range(4):
            old_rows = {perm[좌표번호(i, j)] // 4 for j in range(4)}
            old_cols = {perm[좌표번호(i, j)] % 4 for j in range(4)}
            if len(old_rows) > 1 and len(old_cols) > 1:
                separable = False
                break
        if not separable:
            return tuple(perm)


def 표좌표뒤섞기(table: int, permutation: Sequence[int]) -> int:
    result = 0
    for new_coord, old_coord in enumerate(permutation):
        result |= ((int(table) >> int(old_coord)) & 1) << new_coord
    return result


def k2_후보표(candidate: int) -> int:
    function = int(candidate) & 15
    left_assignment = (int(candidate) >> 4) & 15
    right_assignment = (int(candidate) >> 8) & 15
    table = 0
    for i in range(4):
        for j in range(4):
            x = (left_assignment >> i) & 1
            y = (right_assignment >> j) & 1
            z = (function >> (2 * x + y)) & 1
            table |= z << 좌표번호(i, j)
    return table


k2표들 = tuple(k2_후보표(candidate) for candidate in range(4096))
k2좌표1마스크 = tuple(
    sum(
        (1 << candidate)
        for candidate, table in enumerate(k2표들)
        if (int(table) >> coord) & 1
    )
    for coord in range(16)
)
k2전체마스크 = (1 << 4096) - 1


def k2_예측(observations: Sequence[Tuple[int, int, int]], test_coords: Sequence[Tuple[int, int]]) -> List[Optional[int]]:
    alive = k2전체마스크
    for i, j, truth in observations:
        one_mask = k2좌표1마스크[좌표번호(i, j)]
        alive &= one_mask if truth else (k2전체마스크 ^ one_mask)
        if not alive:
            return [None for _ in test_coords]
    predictions: List[Optional[int]] = []
    for i, j in test_coords:
        one_mask = k2좌표1마스크[좌표번호(i, j)]
        ones = alive & one_mask
        zeros = alive & (k2전체마스크 ^ one_mask)
        predictions.append(1 if ones and not zeros else 0 if zeros and not ones else None)
    return predictions


def 목록점수(predictions: Sequence[Optional[int]], truths: Sequence[int]) -> Dict[str, int]:
    score = 점수초기()
    for pred, truth in zip(predictions, truths):
        score["total"] += 1
        if pred is None:
            score["abstained"] += 1
        else:
            score["answered"] += 1
            score["correct"] += int(int(pred) == int(truth))
            score["false_confidence"] += int(int(pred) != int(truth))
    return score


def bit_permute(value: int, permutation: Sequence[int]) -> int:
    result = 0
    for new_index, old_index in enumerate(permutation):
        result |= ((int(value) >> int(old_index)) & 1) << int(new_index)
    return result


def inverse_permutation(permutation: Sequence[int]) -> Tuple[int, ...]:
    inverse = [0] * len(permutation)
    for new_index, old_index in enumerate(permutation):
        inverse[int(old_index)] = int(new_index)
    return tuple(inverse)


def transform_docs(docs: Sequence[Dict[str, Any]], permutation: Sequence[int]) -> List[Dict[str, Any]]:
    return [
        {
            "doc_id": str(doc["doc_id"]),
            "frames": [bit_permute(int(x), permutation) for x in doc["frames"]],
        }
        for doc in docs
    ]


def transform_surface(surface: Dict[str, Any], permutation: Sequence[int]) -> Dict[str, Any]:
    return {
        key: (
            [bit_permute(int(x), permutation) for x in value]
            if isinstance(value, list)
            else bit_permute(int(value), permutation)
        )
        for key, value in surface.items()
    }


def transform_queries(queries: Sequence[Dict[str, Any]], permutation: Sequence[int]) -> List[Dict[str, Any]]:
    return [
        {
            **dict(query),
            "frames": [bit_permute(int(x), permutation) for x in query["frames"]],
        }
        for query in queries
    ]


def transform_hidden(hidden: Sequence[Dict[str, Any]], permutation: Sequence[int]) -> List[Dict[str, Any]]:
    return [
        {**dict(row), "expected": bit_permute(int(row["expected"]), permutation)}
        for row in hidden
    ]


def checkpoint_schema_audit(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    forbidden = {
        "hidden_partition",
        "target_table",
        "test_answers",
        "probe_tables",
        "train_raw_pairs",
        "participants",
    }
    overlap = sorted(forbidden.intersection(checkpoint))
    return {"keys": sorted(checkpoint), "forbidden_key_overlap": overlap, "pass": not overlap}


def source_audit(path: Path) -> Dict[str, Any]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden_calls: List[str] = []
    forbidden_imports: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names]
            for name in names:
                if name.split(".")[0] in {"torch", "tensorflow", "jax", "numpy"}:
                    forbidden_imports.append(name)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr
            else:
                name = ""
            if name in {"float", "backward", "matmul", "einsum", "gradient", "grad"}:
                forbidden_calls.append(name)
    return {
        "forbidden_imports": forbidden_imports,
        "forbidden_calls": forbidden_calls,
        "pass": not forbidden_imports and not forbidden_calls,
    }


def 사전검사() -> Dict[str, Any]:
    counts: Dict[int, int] = {}
    for order in 분할차수:
        counts[int(order)] = counts.get(int(order), 0) + 1
    structures = len(분할들) * len(분할들)
    masks = len(완전대응들)
    checks = {
        "partition_counts": counts == {1: 1, 2: 7, 3: 6, 4: 1},
        "structure_count_225": structures == 225,
        "perfect_matchings_24": masks == 24 and len(set(완전대응들)) == 24,
        "relation_expected_19200_of_21600": 사전응답량["relation_answered"] == 19200
        and 사전응답량["relation_total"] == 21600,
        "leaf_expected_38400_of_43200": 사전응답량["leaf_answered"] == 38400
        and 사전응답량["leaf_total"] == 43200,
        "direct_expected_96": 사전응답량["direct_relation_total"] == 96,
        "glim_total_bits_58": TOTAL_BITS == 58,
    }
    return {
        "partition_counts": counts,
        "structures": structures,
        "perfect_matchings": masks,
        "expected": 사전응답량,
        "checks": checks,
        "pass": all(checks.values()),
    }


def 빈대조군점수() -> Dict[str, Dict[str, int]]:
    return {
        "k2": 점수초기(),
        "random_partition": 점수초기(),
        "deranged_future": 점수초기(),
        "majority": 점수초기(),
        "recent": 점수초기(),
        "fixed_zero": 점수초기(),
        "fixed_one": 점수초기(),
        "direct": 점수초기(),
        "union": 점수초기(),
    }


def run_seed(seed: int, artifact_dir: Path, preflight: Dict[str, Any]) -> Dict[str, Any]:
    started = time.perf_counter()
    world = 독립표면세계(seed)
    surface, skeleton = world.만들기()
    surface_frames = (
        list(surface["left_cues"])
        + list(surface["right_cues"])
        + list(surface["actions"])
        + list(surface["probe_contexts"])
        + [surface["target_context"], surface["unknown_left"], surface["unknown_right"], surface["unknown_context"]]
    )
    all_world_frames = surface_frames + 모든정수(skeleton)
    roundtrip = 왕복검사(all_world_frames)
    probe_entities = set(모든정수(skeleton["probe_entities"]))
    target_entities = set(모든정수(skeleton["target_entities"]))
    past_target_participant_overlap = len(probe_entities.intersection(target_entities))
    past_target_context_overlap = len(
        set(int(x) for x in surface["probe_contexts"]).intersection({int(surface["target_context"])})
    )
    forbidden_training_arguments = {
        "hidden_partition",
        "target_table",
        "test_answers",
        "probe_tables",
        "sealed_hidden",
    }
    probe_api_arguments = 미래동치학습기.학습.__code__.co_varnames[
        : 미래동치학습기.학습.__code__.co_argcount
    ]
    target_api_arguments = 목표학습.__code__.co_varnames[: 목표학습.__code__.co_argcount]
    training_api_forbidden_overlap = sorted(
        forbidden_training_arguments.intersection(probe_api_arguments + target_api_arguments)
    )
    control_api_arguments = (
        공개분할대조체크포인트.__code__.co_varnames[
            : 공개분할대조체크포인트.__code__.co_argcount
        ]
        + k2_예측.__code__.co_varnames[: k2_예측.__code__.co_argcount]
    )
    control_api_forbidden_overlap = sorted(
        forbidden_training_arguments.intersection(control_api_arguments)
    )
    main_quotient_bits = 8 * TOTAL_BITS + 12 + 2 * TOTAL_BITS
    logical_resources = {
        "main_quotient_bits": main_quotient_bits,
        "main_target_block_bits": 32,
        "main_core_checkpoint_bits": main_quotient_bits + 32,
        "routing_context_bits": TOTAL_BITS,
        "checkpoint_bits": main_quotient_bits + 32 + TOTAL_BITS,
        "main_candidate_rom_bits": 0,
        "control_k2_table_rom_bits": len(k2표들) * 16,
        "control_k2_coordinate_mask_rom_bits": len(k2좌표1마스크) * 4096,
        "control_k2_all_mask_rom_bits": 4096,
        "control_k2_rom_bits": len(k2표들) * 16
        + len(k2좌표1마스크) * 4096
        + 4096,
        "control_k2_alive_transient_bits": 4096,
        "past_relation_value_seen_bits": 32,
        "past_relation_count_bits": 32,
        "past_current_context_bits": TOTAL_BITS,
        "past_seen_context_addresses_bits": 과거관계수 * TOTAL_BITS,
        "past_execution_peak_functional_bits": main_quotient_bits
        + TOTAL_BITS
        + 과거관계수 * TOTAL_BITS
        + 32
        + 32,
        "target_execution_peak_functional_bits": main_quotient_bits
        + TOTAL_BITS
        + 32
        + 32
        + 32
        + 1,
    }
    permutation = list(range(TOTAL_BITS))
    random.Random(int(seed) ^ 0x58E).shuffle(permutation)
    inverse = inverse_permutation(permutation)
    u_surface = transform_surface(surface, permutation)
    inverse_errors = sum(
        int(bit_permute(bit_permute(int(value), permutation), inverse) != int(value))
        for value in all_world_frames
    )
    coordinate_permutation = 좌표뒤섞기(int(seed) ^ 0xD3A)

    aggregate_relation = 점수초기()
    aggregate_leaf = 점수초기()
    direct_relation = 점수초기()
    direct_leaf = 점수초기()
    controls = 빈대조군점수()
    main_by_order = {
        f"{left_order}x{right_order}": 점수초기()
        for left_order in range(1, 5)
        for right_order in range(1, 5)
    }
    k2_by_order = {
        key: 점수초기() for key in main_by_order
    }
    structure_exact = 0
    structure_rows: List[Dict[str, Any]] = []
    order_mismatches = 0
    batch_mismatches = 0
    oracle_mismatches = 0
    u58_mismatches = 0
    u58_leaf_mismatches = 0
    u58_prediction_mismatches = 0
    u58_quotient_mismatches = 0
    u58_test_state_updates = 0
    test_state_updates = 0
    temporary_erase_failures = 0
    direct_test_hits = 0
    occurrence_test_hits = 0
    contradiction_failures = 0
    unknown_failures = 0
    schema_failures = 0
    row_failures = 0
    identifiability_failures = 0
    resource_failures = 0
    probe_document_hashes_by_mode: Dict[str, List[str]] = {mode: [] for mode in 문서순서들}
    target_document_hashes_by_mode: Dict[str, List[str]] = {
        f"{mode}:{matching_index}": []
        for mode in 문서순서들
        for matching_index in range(len(완전대응들))
    }

    for left_index, left_partition in enumerate(분할들):
        for right_index, right_partition in enumerate(분할들):
            structure_index = left_index * len(분할들) + right_index
            probe_tables = tuple(
                블록표(seed, left_partition, right_partition, f"probe-{relation_index}")
                for relation_index in range(과거관계수)
            )
            target_table = 블록표(seed, left_partition, right_partition, "target")
            groups = 과거문서묶음(surface, skeleton, probe_tables)
            quotient_checkpoints: Dict[str, Dict[str, Any]] = {}
            quotient_audits: Dict[str, Dict[str, Any]] = {}
            for mode_index, mode in enumerate(문서순서들):
                order_seed = int(seed) ^ (mode_index * 0x9E37)
                docs = 문서배열(groups, mode, order_seed)
                probe_document_hashes_by_mode[mode].append(
                    해시([str(doc["doc_id"]) for doc in docs])
                )
                checkpoint, audit = 과거학습(groups, mode, order_seed)
                quotient_checkpoints[mode] = checkpoint
                quotient_audits[mode] = audit

            main_quotient = quotient_checkpoints["정방향"]
            learned_left = 학습분할을_표면순서로(
                main_quotient["left_cues"], main_quotient["same_left"], surface["left_cues"]
            )
            learned_right = 학습분할을_표면순서로(
                main_quotient["right_cues"], main_quotient["same_right"], surface["right_cues"]
            )
            batch_left_bits = 일괄동일비트(probe_tables, "left")
            batch_right_bits = 일괄동일비트(probe_tables, "right")
            batch_left = 정규화분할(성분표(batch_left_bits))
            batch_right = 정규화분할(성분표(batch_right_bits))
            partition_exact = learned_left == left_partition and learned_right == right_partition
            batch_exact = learned_left == batch_left and learned_right == batch_right
            identifiable = batch_left == left_partition and batch_right == right_partition
            structure_exact += int(partition_exact)
            batch_mismatches += int(not batch_exact)
            identifiability_failures += int(not identifiable)
            if any(
                audit["temporary_erases"] != 과거관계수
                or audit["temporary_after_erase"] != {"seen": 0, "values": 0, "counts": 0, "context": None}
                or not audit["probe_contexts_erased_from_checkpoint"]
                for audit in quotient_audits.values()
            ):
                temporary_erase_failures += 1

            deranged_tables = tuple(
                표좌표뒤섞기(table, coordinate_permutation) for table in probe_tables
            )
            deranged_groups = 과거문서묶음(surface, skeleton, deranged_tables)
            deranged_quotient, _deranged_audit = 과거학습(
                deranged_groups, "정방향", int(seed) ^ 0xD3A
            )
            deranged_left = 학습분할을_표면순서로(
                deranged_quotient["left_cues"],
                deranged_quotient["same_left"],
                surface["left_cues"],
            )
            deranged_right = 학습분할을_표면순서로(
                deranged_quotient["right_cues"],
                deranged_quotient["same_right"],
                surface["right_cues"],
            )

            structure_relation = 점수초기()
            structure_leaf = 점수초기()
            structure_pass = partition_exact and batch_exact and identifiable
            structure_prediction_rows: List[Any] = []
            first_mask_payload: Optional[Dict[str, Any]] = None

            for matching_index, _matching in enumerate(완전대응들):
                dataset = 목표자료(surface, skeleton, target_table, matching_index)
                public_docs = dataset["public_train"]["documents"]
                checkpoints: Dict[str, Dict[str, Any]] = {}
                audits: Dict[str, Dict[str, Any]] = {}
                predictions_by_mode: Dict[str, Tuple[Optional[int], ...]] = {}
                for mode_index, mode in enumerate(문서순서들):
                    order_seed = int(seed) ^ (mode_index * 0xA511)
                    target_document_hashes_by_mode[f"{mode}:{matching_index}"].append(
                        해시(
                            [
                                str(doc["doc_id"])
                                for doc in 문서배열([public_docs], mode, order_seed)
                            ]
                        )
                    )
                    cp, audit = 목표학습(quotient_checkpoints[mode], public_docs, mode, order_seed)
                    checkpoints[mode] = cp
                    audits[mode] = audit
                    predictions_by_mode[mode] = 예측표(cp, surface)

                public_observations = 공개목표관측(public_docs, main_quotient, surface)
                train_coords = tuple((i, j) for i, j, _z in public_observations)
                test_coords = dataset["test_coords"]
                public_queries = dataset["public_test"]["queries"]
                leaf_predictions_by_mode = {
                    mode: 끝행동예측들(checkpoints[mode], public_queries)
                    for mode in 문서순서들
                }
                k2_public_predictions = k2_예측(public_observations, test_coords)
                public_values = [int(z) for _i, _j, z in public_observations]
                majority_public = int(sum(public_values) * 2 >= len(public_values))
                recent_public = int(public_values[-1])
                random_checkpoints: List[Dict[str, Any]] = []
                for control_seed in range(3):
                    random_left = 뒤섞은분할(
                        learned_left,
                        int(seed) ^ (structure_index << 4) ^ (control_seed * 0x771),
                    )
                    random_right = 뒤섞은분할(
                        learned_right,
                        int(seed) ^ (structure_index << 6) ^ (control_seed * 0x991),
                    )
                    random_checkpoints.append(
                        공개분할대조체크포인트(
                            main_quotient,
                            surface,
                            random_left,
                            random_right,
                            public_observations,
                        )
                    )
                deranged_cp = 공개분할대조체크포인트(
                    main_quotient,
                    surface,
                    deranged_left,
                    deranged_right,
                    public_observations,
                )

                # 여기까지 main 학습·체크포인트를 모두 동결했다. 이제 sealed 답을 연다.
                sealed_hidden = dataset["sealed_hidden"]
                hidden_rows = sealed_hidden["rows"]
                hidden_table = int(sealed_hidden["table"])
                main_cp = checkpoints["정방향"]
                relation_score = 관계점수(main_cp, surface, test_coords, hidden_table)
                leaf_score = 끝행동점수(main_cp, public_queries, hidden_rows)
                for mode in 문서순서들:
                    before_test = 해시(checkpoints[mode])
                    _mode_relation = 관계점수(
                        checkpoints[mode], surface, test_coords, hidden_table
                    )
                    _mode_leaf = 끝행동점수(
                        checkpoints[mode], public_queries, hidden_rows
                    )
                    after_test = 해시(checkpoints[mode])
                    test_state_updates += int(before_test != after_test)
                    if _mode_relation != relation_score or _mode_leaf != leaf_score:
                        order_mismatches += 1
                        structure_pass = False
                점수더하기(aggregate_relation, relation_score)
                점수더하기(aggregate_leaf, leaf_score)
                점수더하기(structure_relation, relation_score)
                점수더하기(structure_leaf, leaf_score)

                canonical = predictions_by_mode["정방향"]
                if any(predictions != canonical for predictions in predictions_by_mode.values()):
                    order_mismatches += 1
                    structure_pass = False
                canonical_leaf = leaf_predictions_by_mode["정방향"]
                if any(
                    predictions != canonical_leaf
                    for predictions in leaf_predictions_by_mode.values()
                ):
                    order_mismatches += 1
                    structure_pass = False

                oracle_cp = 관측블록체크포인트(
                    main_quotient,
                    surface,
                    left_partition,
                    right_partition,
                    public_observations,
                )
                oracle_predictions = 예측표(oracle_cp, surface)
                if oracle_predictions != canonical:
                    oracle_mismatches += 1
                    structure_pass = False

                # 직접쌍표와 발생새이름은 목표 시험에서 항상 새 주소다.
                train_raw = set(train_coords)
                direct_test_hits += sum(int(coord in train_raw) for coord in test_coords)
                train_entities = {
                    int(frame)
                    for doc in public_docs
                    for frame in (doc["frames"][1], doc["frames"][5])
                }
                test_entities = {
                    int(frame)
                    for query in dataset["public_test"]["queries"]
                    for frame in (query["frames"][1], query["frames"][5])
                }
                occurrence_test_hits += len(train_entities.intersection(test_entities))
                direct_score = 목록점수([None] * 4, [표값(hidden_table, i, j) for i, j in test_coords])
                union_score = 목록점수([None] * 4, [표값(hidden_table, i, j) for i, j in test_coords])
                점수더하기(controls["direct"], direct_score)
                점수더하기(controls["union"], union_score)

                truths = [표값(hidden_table, i, j) for i, j in test_coords]
                k2_score = 목록점수(k2_public_predictions, truths)
                점수더하기(controls["k2"], k2_score)
                order_key = f"{max(left_partition) + 1}x{max(right_partition) + 1}"
                점수더하기(main_by_order[order_key], relation_score)
                점수더하기(k2_by_order[order_key], k2_score)
                점수더하기(controls["majority"], 목록점수([majority_public] * 4, truths))
                점수더하기(controls["recent"], 목록점수([recent_public] * 4, truths))
                점수더하기(controls["fixed_zero"], 목록점수([0] * 4, truths))
                점수더하기(controls["fixed_one"], 목록점수([1] * 4, truths))

                random_scores = 점수초기()
                for random_cp in random_checkpoints:
                    점수더하기(
                        random_scores,
                        관계점수(random_cp, surface, test_coords, hidden_table),
                    )
                점수더하기(controls["random_partition"], random_scores)

                점수더하기(
                    controls["deranged_future"],
                    관계점수(deranged_cp, surface, test_coords, hidden_table),
                )

                if max(left_partition) + 1 == 4 and max(right_partition) + 1 == 4:
                    점수더하기(direct_relation, relation_score)
                    점수더하기(direct_leaf, leaf_score)

                structure_prediction_rows.append(
                    {
                        "matching": matching_index,
                        "relation": relation_score,
                        "leaf": leaf_score,
                        "prediction_hash": 해시(canonical),
                    }
                )

                if matching_index == 0:
                    first_mask_payload = {
                        "dataset": dataset,
                        "public_docs": public_docs,
                        "checkpoint": main_cp,
                        "checkpoints": dict(checkpoints),
                        "relation_score": relation_score,
                        "leaf_score": leaf_score,
                    }

            if first_mask_payload is None:
                raise RuntimeError("첫 목표배치 누락")

            # U58은 구조마다 첫 공통배치의 네 문서순서 모두에서
            # 실제 학습·시험 경로와 모든 예측을 다시 탄다.
            u_groups = [transform_docs(group, permutation) for group in groups]
            u_docs = transform_docs(first_mask_payload["public_docs"], permutation)
            dataset0 = first_mask_payload["dataset"]
            u_queries = transform_queries(dataset0["public_test"]["queries"], permutation)
            u_hidden = transform_hidden(dataset0["sealed_hidden"]["rows"], permutation)
            for mode_index, mode in enumerate(문서순서들):
                probe_order_seed = int(seed) ^ (mode_index * 0x9E37)
                target_order_seed = int(seed) ^ (mode_index * 0xA511)
                u_quotient, _u_probe_audit = 과거학습(
                    u_groups, mode, probe_order_seed
                )
                u_cp, _u_target_audit = 목표학습(
                    u_quotient, u_docs, mode, target_order_seed
                )
                main_mode_cp = first_mask_payload["checkpoints"][mode]
                u_before_test = 해시(u_cp)
                u_relation = 관계점수(
                    u_cp,
                    u_surface,
                    dataset0["test_coords"],
                    int(dataset0["sealed_hidden"]["table"]),
                )
                u_leaf = 끝행동점수(u_cp, u_queries, u_hidden)
                u_prediction_table = 예측표(u_cp, u_surface)
                main_prediction_table = 예측표(main_mode_cp, surface)
                u_leaf_predictions = 끝행동예측들(u_cp, u_queries)
                restored_u_leaf_predictions = tuple(
                    None if value is None else bit_permute(int(value), inverse)
                    for value in u_leaf_predictions
                )
                main_leaf_predictions = 끝행동예측들(
                    main_mode_cp, dataset0["public_test"]["queries"]
                )
                u_after_test = 해시(u_cp)
                u58_test_state_updates += int(u_before_test != u_after_test)
                if u_relation != first_mask_payload["relation_score"]:
                    u58_mismatches += 1
                    structure_pass = False
                if u_leaf != first_mask_payload["leaf_score"]:
                    u58_leaf_mismatches += 1
                    structure_pass = False
                if (
                    u_prediction_table != main_prediction_table
                    or restored_u_leaf_predictions != main_leaf_predictions
                ):
                    u58_prediction_mismatches += 1
                    structure_pass = False
                u_left_surface = 학습분할을_표면순서로(
                    u_quotient["left_cues"],
                    u_quotient["same_left"],
                    u_surface["left_cues"],
                )
                u_right_surface = 학습분할을_표면순서로(
                    u_quotient["right_cues"],
                    u_quotient["same_right"],
                    u_surface["right_cues"],
                )
                main_left_surface = 학습분할을_표면순서로(
                    quotient_checkpoints[mode]["left_cues"],
                    quotient_checkpoints[mode]["same_left"],
                    surface["left_cues"],
                )
                main_right_surface = 학습분할을_표면순서로(
                    quotient_checkpoints[mode]["right_cues"],
                    quotient_checkpoints[mode]["same_right"],
                    surface["right_cues"],
                )
                if (
                    u_left_surface != main_left_surface
                    or u_right_surface != main_right_surface
                ):
                    u58_quotient_mismatches += 1
                    structure_pass = False

            # 같은 원시쌍의 두 시작행동 중 하나만 뒤집어 공개모순을 만든다.
            contradiction_docs = [
                {"doc_id": str(doc["doc_id"]), "frames": list(doc["frames"])}
                for doc in first_mask_payload["public_docs"]
            ]
            bad = contradiction_docs[1]
            root_literal = int(bad["frames"][3])
            root_slot = cue_번호(main_quotient["actions"], root_literal)
            if root_slot is None:
                raise RuntimeError("모순판 행동 불일치")
            old_end = int(bad["frames"][6])
            old_end_slot = cue_번호(main_quotient["actions"], old_end)
            if old_end_slot is None:
                raise RuntimeError("모순판 끝행동 불일치")
            bad["frames"][6] = int(main_quotient["actions"][old_end_slot ^ 1])
            contradiction_cp, _ = 목표학습(
                main_quotient, contradiction_docs, "정방향", int(seed) ^ 0xC017
            )
            contradiction_score = 관계점수(
                contradiction_cp,
                surface,
                first_mask_payload["dataset"]["test_coords"],
                target_table,
            )
            if not 체크포인트_충돌(contradiction_cp) or contradiction_score["answered"] != 0:
                contradiction_failures += 1
                structure_pass = False

            sample_cp = first_mask_payload["checkpoint"]
            if not (
                int(sample_cp.get("core_bits", -1)) == 624
                and int(sample_cp.get("routing_bits", -1)) == TOTAL_BITS
                and int(sample_cp.get("checkpoint_bits", -1)) == 624 + TOTAL_BITS
                and logical_resources["main_quotient_bits"] == 592
                and logical_resources["main_core_checkpoint_bits"] == 624
                and logical_resources["checkpoint_bits"] == 682
                and logical_resources["control_k2_rom_bits"] == 135168
                and logical_resources["past_execution_peak_functional_bits"] == 1642
                and logical_resources["target_execution_peak_functional_bits"] == 747
            ):
                resource_failures += 1
                structure_pass = False
            unknown_predictions = (
                checkpoint_predict_z(sample_cp, surface["unknown_context"], surface["left_cues"][0], surface["right_cues"][0]),
                checkpoint_predict_z(sample_cp, surface["target_context"], surface["unknown_left"], surface["right_cues"][0]),
                checkpoint_predict_z(sample_cp, surface["target_context"], surface["left_cues"][0], surface["unknown_right"]),
            )
            if any(value is not None for value in unknown_predictions):
                unknown_failures += 1
                structure_pass = False
            if not checkpoint_schema_audit(sample_cp)["pass"]:
                schema_failures += 1
                structure_pass = False

            expected_structure_answered = sum(
                int((left_partition[i], right_partition[j]) in {
                    (left_partition[a], right_partition[b]) for a, b in 훈련시험좌표(m)[0]
                })
                for m in 완전대응들
                for i, j in 훈련시험좌표(m)[1]
            )
            structure_pass = structure_pass and (
                structure_relation["answered"] == expected_structure_answered
                and structure_relation["correct"] == expected_structure_answered
                and structure_relation["false_confidence"] == 0
                and structure_leaf["answered"] == expected_structure_answered * 2
                and structure_leaf["correct"] == expected_structure_answered * 2
                and structure_leaf["false_confidence"] == 0
            )
            row_failures += int(not structure_pass)
            structure_rows.append(
                {
                    "structure_index": structure_index,
                    "hidden_partition": [list(left_partition), list(right_partition)],
                    "hidden_order": [max(left_partition) + 1, max(right_partition) + 1],
                    "learned_partition": [list(learned_left), list(learned_right)],
                    "learned_order": [max(learned_left) + 1, max(learned_right) + 1],
                    "probe_hash": 해시(probe_tables),
                    "target_hash": 해시(target_table),
                    "relation": structure_relation,
                    "leaf": structure_leaf,
                    "prediction_rows_hash": 해시(structure_prediction_rows),
                    "pass": structure_pass,
                }
            )

    # 각 모드의 문서배열은 225개 숨은 구조 전체에서 같은 하나의 서명이어야 한다.
    order_signature_counts = {
        mode: len(set(values)) for mode, values in probe_document_hashes_by_mode.items()
    }
    target_order_signature_counts = {
        key: len(set(values)) for key, values in target_document_hashes_by_mode.items()
    }
    main_net = aggregate_relation["correct"] - aggregate_relation["false_confidence"]
    random_net = controls["random_partition"]["correct"] - controls["random_partition"]["false_confidence"]
    # 무작위분할은 3팔 합계라 공정 비교를 위해 팔당 평균의 분자를 비교한다.
    random_dominated = main_net * 3 > random_net
    deranged_net = controls["deranged_future"]["correct"] - controls["deranged_future"]["false_confidence"]
    k2_net = controls["k2"]["correct"] - controls["k2"]["false_confidence"]
    main_non_k2_net = sum(
        row["correct"] - row["false_confidence"]
        for key, row in main_by_order.items()
        if key != "2x2"
    )
    k2_non_k2_net = sum(
        row["correct"] - row["false_confidence"]
        for key, row in k2_by_order.items()
        if key != "2x2"
    )

    source = source_audit(Path(__file__))
    gates = {
        "preflight": bool(preflight["pass"]),
        "roundtrip": bool(roundtrip["exact"]),
        "structure_225_exact": structure_exact == 225,
        "relation_19200_exact": aggregate_relation == {
            "answered": 19200,
            "correct": 19200,
            "false_confidence": 0,
            "abstained": 2400,
            "total": 21600,
        },
        "leaf_38400_exact": aggregate_leaf == {
            "answered": 38400,
            "correct": 38400,
            "false_confidence": 0,
            "abstained": 4800,
            "total": 43200,
        },
        "direct_4x4_abstains": direct_relation == {
            "answered": 0,
            "correct": 0,
            "false_confidence": 0,
            "abstained": 96,
            "total": 96,
        }
        and direct_leaf == {
            "answered": 0,
            "correct": 0,
            "false_confidence": 0,
            "abstained": 192,
            "total": 192,
        },
        "all_rows_pass": row_failures == 0,
        "order_exact": order_mismatches == 0,
        "order_hidden_independent": all(count == 1 for count in order_signature_counts.values())
        and all(count == 1 for count in target_order_signature_counts.values()),
        "batch_oracle_exact": batch_mismatches == 0,
        "hidden_oracle_exact": oracle_mismatches == 0,
        "u58_exact": u58_mismatches == 0
        and u58_leaf_mismatches == 0
        and u58_prediction_mismatches == 0
        and u58_quotient_mismatches == 0
        and u58_test_state_updates == 0
        and inverse_errors == 0,
        "test_state_updates_zero": test_state_updates == 0 and u58_test_state_updates == 0,
        "temporary_erased": temporary_erase_failures == 0,
        "direct_and_occurrence_hits_zero": direct_test_hits == 0 and occurrence_test_hits == 0,
        "past_target_surface_disjoint": past_target_participant_overlap == 0
        and past_target_context_overlap == 0,
        "training_api_hidden_free": not training_api_forbidden_overlap,
        "control_api_hidden_free": not control_api_forbidden_overlap,
        "contradiction_and_unknown_abstain": contradiction_failures == 0 and unknown_failures == 0,
        "checkpoint_schema_clean": schema_failures == 0,
        "random_partition_dominated": random_dominated,
        "deranged_future_dominated": main_net > deranged_net,
        "fixed_k2_dominated": main_net > k2_net,
        "fixed_k2_non_2x2_dominated": main_non_k2_net > k2_non_k2_net,
        "resource_bits": resource_failures == 0,
        "source_binary_clean": bool(source["pass"]),
    }
    no_score_gate_names = (
        "preflight",
        "roundtrip",
        "order_hidden_independent",
        "direct_and_occurrence_hits_zero",
        "past_target_surface_disjoint",
        "training_api_hidden_free",
        "control_api_hidden_free",
        "checkpoint_schema_clean",
    )
    no_score_gate_failures = [
        name for name in no_score_gate_names if not bool(gates[name])
    ]
    verdict = (
        "GLIM3_214E_PREDICTIVE_QUOTIENT_REFINEMENT_NO_SCORE"
        if identifiability_failures or no_score_gate_failures
        else (
            "GLIM3_214E_PREDICTIVE_QUOTIENT_REFINEMENT_PASS"
            if all(gates.values())
            else "GLIM3_214E_PREDICTIVE_QUOTIENT_REFINEMENT_VALID_FAIL__PRINCIPLE_STOP"
        )
    )
    result = {
        "experiment": 실험번호,
        "seed": int(seed),
        "verdict": verdict,
        "elapsed_seconds": time.perf_counter() - started,
        "surface_hash": 해시(surface),
        "skeleton_hash": 해시(skeleton),
        "roundtrip": roundtrip,
        "preflight": preflight,
        "resources": logical_resources,
        "aggregate": {
            "structure_exact": structure_exact,
            "relation": aggregate_relation,
            "leaf": aggregate_leaf,
            "direct_4x4_relation": direct_relation,
            "direct_4x4_leaf": direct_leaf,
            "controls": controls,
            "main_by_hidden_order": main_by_order,
            "k2_by_hidden_order": k2_by_order,
        },
        "audits": {
            "row_failures": row_failures,
            "identifiability_failures": identifiability_failures,
            "order_mismatches": order_mismatches,
            "order_signature_counts": order_signature_counts,
            "target_order_signature_counts": target_order_signature_counts,
            "batch_mismatches": batch_mismatches,
            "oracle_mismatches": oracle_mismatches,
            "u58_mismatches": u58_mismatches,
            "u58_leaf_mismatches": u58_leaf_mismatches,
            "u58_prediction_mismatches": u58_prediction_mismatches,
            "u58_quotient_mismatches": u58_quotient_mismatches,
            "u58_test_state_updates": u58_test_state_updates,
            "u58_inverse_errors": inverse_errors,
            "test_state_updates": test_state_updates,
            "temporary_erase_failures": temporary_erase_failures,
            "direct_test_hits": direct_test_hits,
            "occurrence_test_hits": occurrence_test_hits,
            "past_target_participant_overlap": past_target_participant_overlap,
            "past_target_context_overlap": past_target_context_overlap,
            "probe_training_api_arguments": list(probe_api_arguments),
            "target_training_api_arguments": list(target_api_arguments),
            "training_api_forbidden_overlap": training_api_forbidden_overlap,
            "control_api_arguments": list(control_api_arguments),
            "control_api_forbidden_overlap": control_api_forbidden_overlap,
            "no_score_gate_failures": no_score_gate_failures,
            "contradiction_failures": contradiction_failures,
            "unknown_failures": unknown_failures,
            "schema_failures": schema_failures,
            "resource_failures": resource_failures,
            "source": source,
        },
        "gates": gates,
        "structures": structure_rows,
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / f"seed_{seed}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=희생씨앗)
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--artifact-dir", type=Path, default=Path("GLIM3_214E_ARTIFACTS"))
    args = parser.parse_args()

    preflight = 사전검사()
    print("[PREFLIGHT] " + 안정_json({
        "pass": preflight["pass"],
        "partition_counts": preflight["partition_counts"],
        "structures": preflight["structures"],
        "matchings": preflight["perfect_matchings"],
        "relation": [사전응답량["relation_answered"], 사전응답량["relation_total"]],
        "leaf": [사전응답량["leaf_answered"], 사전응답량["leaf_total"]],
    }))
    if not preflight["pass"]:
        print("[VERDICT] GLIM3_214E_PREDICTIVE_QUOTIENT_REFINEMENT_NO_SCORE")
        return 2

    seeds = 공식씨앗 if args.official else (int(args.seed),)
    results: List[Dict[str, Any]] = []
    for seed in seeds:
        result = run_seed(seed, args.artifact_dir, preflight)
        results.append(result)
        print("[SEED] " + 안정_json({
            "seed": seed,
            "verdict": result["verdict"],
            "elapsed_s": round(result["elapsed_seconds"], 3),
            "structure": result["aggregate"]["structure_exact"],
            "relation": result["aggregate"]["relation"],
            "leaf": result["aggregate"]["leaf"],
            "failed_gates": [name for name, value in result["gates"].items() if not value],
        }))

    aggregate = {
        "seeds": len(results),
        "passes": sum(int(r["verdict"].endswith("_PASS")) for r in results),
        "structure_exact": sum(r["aggregate"]["structure_exact"] for r in results),
        "relation_answered": sum(r["aggregate"]["relation"]["answered"] for r in results),
        "relation_correct": sum(r["aggregate"]["relation"]["correct"] for r in results),
        "relation_total": sum(r["aggregate"]["relation"]["total"] for r in results),
        "leaf_answered": sum(r["aggregate"]["leaf"]["answered"] for r in results),
        "leaf_correct": sum(r["aggregate"]["leaf"]["correct"] for r in results),
        "leaf_total": sum(r["aggregate"]["leaf"]["total"] for r in results),
        "false_confidence": sum(
            r["aggregate"]["relation"]["false_confidence"]
            + r["aggregate"]["leaf"]["false_confidence"]
            for r in results
        ),
    }
    any_no_score = any(r["verdict"].endswith("_NO_SCORE") for r in results)
    official_pass = (not any_no_score) and all(
        r["verdict"].endswith("_PASS") for r in results
    )
    if args.official and not any_no_score:
        official_pass = official_pass and aggregate == {
            "seeds": 8,
            "passes": 8,
            "structure_exact": 1800,
            "relation_answered": 153600,
            "relation_correct": 153600,
            "relation_total": 172800,
            "leaf_answered": 307200,
            "leaf_correct": 307200,
            "leaf_total": 345600,
            "false_confidence": 0,
        }
    official = {
        "experiment": 실험번호,
        "official": bool(args.official),
        "seeds": list(seeds),
        "code_sha256": 파일해시(Path(__file__)),
        "preflight": preflight,
        "aggregate": aggregate,
        "seed_verdicts": [{"seed": r["seed"], "verdict": r["verdict"]} for r in results],
        "verdict": (
            "GLIM3_214E_PREDICTIVE_QUOTIENT_REFINEMENT_NO_SCORE"
            if any_no_score
            else (
                "GLIM3_214E_PREDICTIVE_QUOTIENT_REFINEMENT_PASS"
                if official_pass
                else "GLIM3_214E_PREDICTIVE_QUOTIENT_REFINEMENT_VALID_FAIL__PRINCIPLE_STOP"
            )
        ),
    }
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    output_name = "official_results.json" if args.official else f"run_{seeds[0]}.json"
    (args.artifact_dir / output_name).write_text(
        json.dumps(official, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[AGGREGATE] " + 안정_json(aggregate))
    print("[VERDICT] " + official["verdict"])
    print("[RESULTS] " + str((args.artifact_dir / output_name).resolve()))
    return 2 if any_no_score else (0 if official_pass else 1)


if __name__ == "__main__":
    raise SystemExit(main())
