#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 214C — 문맥인수 무표지 관계몫
===================================

214B는 관계종류 한 칸 표지를 받은 뒤 그 종류의 보존/반전 작용을 배웠다.
214C는 완성 관계표지를 없앤다. 생 GLIM58 왼조각과 오른조각이 미래행동을
어떻게 바꾸는지 128비트 인수후보에서 맞지 않는 후보만 국소 소거한다.

    z(왼, 오른) = a[왼] XOR b[오른]

훈련 8조합은 숨은 답과 독립인 고정 8-cycle이고, 시험 8조합은 완성표현
support 0이다. float, 미분, 역전파, 완성표현 작용사전은 없다.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from glim_encoder import TOTAL_BITS, decode_syllable, encode_syllable


실험번호 = "GLIM3_214C"
공식씨앗 = tuple(range(21431, 21439))
희생씨앗 = 21430
왼조각수 = 4
오른조각수 = 4
후보수 = 128
훈련사례수 = 16
행동칸상한 = 32
후보검사상한 = 훈련사례수 * 후보수
전체58마스크 = (1 << TOTAL_BITS) - 1

# 답을 보기 전에 봉인한 K4,4 Hamiltonian cycle.
훈련좌표: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (1, 0),
    (1, 1),
    (2, 1),
    (2, 2),
    (3, 2),
    (3, 3),
    (0, 3),
)
시험좌표: Tuple[Tuple[int, int], ...] = tuple(
    (i, j)
    for i in range(왼조각수)
    for j in range(오른조각수)
    if (i, j) not in 훈련좌표
)
단절제거좌표 = ((0, 0), (2, 2))
문서순서들 = ("관계먼저", "행동먼저", "공동뒤섞기", "재뒤섞기")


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
        except Exception as exc:  # pragma: no cover - 감사용
            errors.append({"frame": value, "error": repr(exc)})
    return {"checked": len(values), "errors": errors, "exact": not errors}


def exact_글몸(a: int, b: int) -> bool:
    return ((int(a) ^ int(b)) & 전체58마스크) == 0


def 균형벡터들() -> List[Tuple[int, ...]]:
    rows: List[Tuple[int, ...]] = []
    for ones in itertools.combinations(range(4), 2):
        rows.append(tuple(int(i in ones) for i in range(4)))
    return rows


def 균형미래행렬들() -> List[Tuple[int, ...]]:
    # (a,b)와 (~a,~b)는 같은 z표이므로 미래표 기준으로 중복을 제거한다.
    tables: Dict[Tuple[int, ...], Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
    for a in 균형벡터들():
        for b in 균형벡터들():
            table = tuple(a[i] ^ b[j] for i in range(4) for j in range(4))
            tables.setdefault(table, (a, b))
    result = sorted(tables)
    if len(result) != 18:
        raise AssertionError(f"균형 미래행렬 수 {len(result)}")
    return result


균형미래표 = 균형미래행렬들()


def 표값(table: Sequence[int], coord: Tuple[int, int]) -> int:
    return int(table[coord[0] * 4 + coord[1]])


def 후보비트(candidate: int, variable_index: int) -> int:
    # variable 0은 gauge로 0에 고정한다. 나머지 7비트가 후보 번호다.
    if variable_index == 0:
        return 0
    return (int(candidate) >> (int(variable_index) - 1)) & 1


def 후보예측(candidate: int, left_slot: int, right_slot: int) -> int:
    return 후보비트(candidate, left_slot) ^ 후보비트(candidate, 4 + right_slot)


def canonical_후보표(candidate: int) -> Tuple[int, ...]:
    return tuple(후보예측(candidate, i, j) for i in range(4) for j in range(4))


def compatible_candidates(
    observations: Sequence[Tuple[int, int, int]],
) -> List[int]:
    return [
        h
        for h in range(후보수)
        if all(후보예측(h, i, j) == z for i, j, z in observations)
    ]


def 성분들(edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    # 수학 사전검사용. 학습본체 상태가 아니다.
    adjacency: Dict[int, List[int]] = {i: [] for i in range(8)}
    for i, j in edges:
        u, v = i, 4 + j
        adjacency[u].append(v)
        adjacency[v].append(u)
    result: List[List[int]] = []
    unseen = set(range(8))
    while unseen:
        root = min(unseen)
        stack = [root]
        component: List[int] = []
        unseen.remove(root)
        while stack:
            node = stack.pop()
            component.append(node)
            for nxt in adjacency[node]:
                if nxt in unseen:
                    unseen.remove(nxt)
                    stack.append(nxt)
        result.append(sorted(component))
    return sorted(result)


def 식별성_사전검사() -> Dict[str, Any]:
    all_candidate_tables = [canonical_후보표(h) for h in range(후보수)]
    unique_candidate_tables = len(set(all_candidate_tables))
    matrix_rows: List[Dict[str, Any]] = []
    all_pass = unique_candidate_tables == 후보수

    per_cell_balance = []
    for coord in tuple(훈련좌표) + tuple(시험좌표):
        zeros = sum(표값(table, coord) == 0 for table in 균형미래표)
        ones = len(균형미래표) - zeros
        per_cell_balance.append({"coord": list(coord), "zero": zeros, "one": ones})
        all_pass &= zeros == 9 and ones == 9

    disconnected_edges = [c for c in 훈련좌표 if c not in 단절제거좌표]
    disconnected_components = 성분들(disconnected_edges)

    for matrix_index, table in enumerate(균형미래표):
        observations = [(i, j, 표값(table, (i, j))) for i, j in 훈련좌표]
        survivors = compatible_candidates(observations)
        test_consensus = []
        for i, j in 시험좌표:
            values = sorted({후보예측(h, i, j) for h in survivors})
            test_consensus.append(values)

        one_z_coord = 훈련좌표[0]
        one_z = 표값(table, one_z_coord)
        balanced_pool = [u for u in 균형미래표 if 표값(u, one_z_coord) == one_z]
        topology_one_z_ambiguous = all(
            sorted({표값(u, coord) for u in balanced_pool}) == [0, 1]
            for coord in 시험좌표
        )

        disconnected_observations = [
            (i, j, 표값(table, (i, j))) for i, j in disconnected_edges
        ]
        disconnected_survivors = compatible_candidates(disconnected_observations)
        component_of: Dict[int, int] = {}
        for component_index, component in enumerate(disconnected_components):
            for node in component:
                component_of[node] = component_index
        cross_coords = [
            (i, j)
            for i in range(4)
            for j in range(4)
            if component_of[i] != component_of[4 + j]
        ]
        cross_ambiguous = all(
            sorted({후보예측(h, i, j) for h in disconnected_survivors}) == [0, 1]
            for i, j in cross_coords
        )

        contradiction_survivors = compatible_candidates(
            observations + [(훈련좌표[0][0], 훈련좌표[0][1], 1 - observations[0][2])]
        )

        row_pass = (
            len(survivors) == 1
            and all(len(values) == 1 for values in test_consensus)
            and all(test_consensus[k][0] == 표값(table, coord) for k, coord in enumerate(시험좌표))
            and topology_one_z_ambiguous
            and len(disconnected_survivors) == 2
            and cross_ambiguous
            and len(contradiction_survivors) == 0
        )
        all_pass &= row_pass
        matrix_rows.append(
            {
                "matrix_index": matrix_index,
                "survivors": len(survivors),
                "test_consensus": test_consensus,
                "balanced_worlds_after_one_z": len(balanced_pool),
                "topology_one_z_ambiguous": topology_one_z_ambiguous,
                "disconnected_survivors": len(disconnected_survivors),
                "cross_query_count": len(cross_coords),
                "cross_ambiguous": cross_ambiguous,
                "contradiction_survivors": len(contradiction_survivors),
                "pass": row_pass,
            }
        )

    unfactored_completions = list(range(1 << len(시험좌표)))
    unfactored_ambiguity = [
        sorted({(completion >> test_index) & 1 for completion in unfactored_completions})
        for test_index in range(len(시험좌표))
    ]
    return {
        "candidate_count": 후보수,
        "unique_candidate_tables": unique_candidate_tables,
        "balanced_hidden_tables": len(균형미래표),
        "per_cell_balance": per_cell_balance,
        "unfactored_completions_after_8_cells": len(unfactored_completions),
        "unfactored_every_test_cell_ambiguous": all(
            values == [0, 1] for values in unfactored_ambiguity
        ),
        "unfactored_ambiguity": unfactored_ambiguity,
        "disconnected_components": disconnected_components,
        "matrices": matrix_rows,
        "pass": bool(all_pass),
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
                train_rows.append(
                    {
                        "coord": [i, j],
                        "root_action": root_action,
                        "left_entity": self.새글몸(),
                        "right_entity": self.새글몸(),
                        "relation_doc_id": f"D{coord_index * 2 + root_action:03d}",
                        "left_behavior_doc_id": f"D{16 + (coord_index * 2 + root_action) * 2:03d}",
                        "right_behavior_doc_id": f"D{17 + (coord_index * 2 + root_action) * 2:03d}",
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
                    }
                )
        return {"train_rows": train_rows, "test_rows": test_rows}

    def 행렬자료(
        self,
        surface: Dict[str, Any],
        skeleton: Dict[str, Any],
        matrix_index: int,
    ) -> Dict[str, Any]:
        table = 균형미래표[int(matrix_index)]
        left_cues = list(surface["left_cues"])
        right_cues = list(surface["right_cues"])
        grammar = dict(surface["grammar"])
        relation_docs: List[Dict[str, Any]] = []
        behavior_docs: List[Dict[str, Any]] = []
        test_public: List[Dict[str, Any]] = []
        test_hidden: List[Dict[str, Any]] = []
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

        def action_literal(bit: int) -> int:
            return grammar["ON"] if int(bit) == 0 else grammar["OFF"]

        for row in skeleton["train_rows"]:
            i, j = [int(x) for x in row["coord"]]
            z = 표값(table, (i, j))
            root_action = int(row["root_action"])
            left_entity, right_entity = int(row["left_entity"]), int(row["right_entity"])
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
            left_entity, right_entity = int(row["left_entity"]), int(row["right_entity"])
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
        all_frames = [int(x) for d in all_docs for x in d["frames"]]
        train_pairs = {(d["frames"][2], d["frames"][3]) for d in relation_docs}
        test_pairs = {(q["relation_frames"][2], q["relation_frames"][3]) for q in test_public}
        return {
            "matrix_index": int(matrix_index),
            "public_train": {"relation_docs": relation_docs, "behavior_docs": behavior_docs},
            "public_test": {"queries": test_public},
            "sealed_hidden": {"test_hidden": test_hidden, "hidden_table": list(table)},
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
                "unique_doc_ids": len({d["doc_id"] for d in all_docs}),
                "all_frame_count": len(all_frames),
                "roundtrip": 왕복검사(all_frames + [x for q in test_public for x in q["relation_frames"]]),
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
    salt = 0x214C01 if mode == "공동뒤섞기" else 0x214C02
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
                    # 원자료 doc_id는 감사층에만 있고 학습기에는 들어가지 않는다.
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


class 문맥인수학습기:
    """학습본체에는 자료키 dict/set이 없다. 고정칸 목록과 정수 bitset만 쓴다."""

    __slots__ = (
        "flip_all_training_z",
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
        "hash_chain",
    )

    def __init__(self, flip_all_training_z: bool = False):
        self.flip_all_training_z = bool(flip_all_training_z)
        self.left_cues: List[int] = []
        self.right_cues: List[int] = []
        self.alive = (1 << 후보수) - 1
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
        new_alive = 0
        for candidate in range(후보수):
            self.candidate_checks += 1
            bit = 1 << candidate
            predicted = 후보예측(candidate, left_slot, right_slot)
            if (self.alive & bit) and predicted == observed:
                new_alive |= bit
        before = self.alive.bit_count()
        after = new_alive.bit_count()
        self.candidate_eliminations += before - after
        self.alive = new_alive
        self.local_updates += 1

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

    def _상태요약(self) -> List[Any]:
        return [
            list(self.left_cues),
            list(self.right_cues),
            int(self.alive),
            [
                [r.left_entity, r.right_entity, r.left_slot, r.right_slot, int(r.credited)]
                for r in self.pending
            ],
            [list(x) for x in self.behaviors],
            list(self.action_literals),
            self.local_updates,
        ]

    def 학습(self, stream: 한번흐름) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        current_doc_index: Optional[int] = None
        current_doc_len = 0
        frame_buffer: List[int] = []
        frame_events = 0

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
            before = 해시(self._상태요약())
            if not document_end:
                after = 해시(self._상태요약())
                self.semantic_updates_before_document_end += int(before != after)
                self.hash_chain = hashlib.sha256(
                    (self.hash_chain + 해시(event) + before + after).encode("utf-8")
                ).hexdigest()
                continue
            if len(frame_buffer) != current_doc_len:
                raise RuntimeError("문서끝 프레임 수 불일치")
            if len(frame_buffer) == 6:
                self._관계문서(frame_buffer)
            elif len(frame_buffer) == 5:
                self._행동문서(frame_buffer)
            else:
                raise RuntimeError(f"알 수 없는 문서 길이 {len(frame_buffer)}")
            after = 해시(self._상태요약())
            self.hash_chain = hashlib.sha256(
                (self.hash_chain + 해시(event) + before + after).encode("utf-8")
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

        # 체크포인트에는 조각주소, 128비트 생존판, 두 행동 literal만 남긴다.
        checkpoint = {
            "format": "GLIM3_214C_CONTEXT_FACTOR_QUOTIENT_V1",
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

        core_forbidden_containers: List[str] = []
        for slot_name in self.__slots__:
            core_forbidden_containers.extend(금지그릇(getattr(self, slot_name)))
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
            "core_forbidden_containers": core_forbidden_containers,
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
    seen_zero = False
    seen_one = False
    for candidate in range(후보수):
        if not (alive & (1 << candidate)):
            continue
        value = 후보예측(candidate, left_slot, right_slot)
        seen_zero |= value == 0
        seen_one |= value == 1
        if seen_zero and seen_one:
            return None
    return 1 if seen_one else 0


def canonical_prediction_table(
    checkpoint: Dict[str, Any], left_cues: Sequence[int], right_cues: Sequence[int]
) -> List[Optional[int]]:
    return [
        checkpoint_predict_z(checkpoint, left_cues[i], right_cues[j])
        for i in range(4)
        for j in range(4)
    ]


def score_prediction_table(
    prediction_table: Sequence[Optional[int]], hidden_table: Sequence[int]
) -> Dict[str, Any]:
    rows = []
    correct = 0
    answered = 0
    class_total = [0, 0]
    class_correct = [0, 0]
    for coord in 시험좌표:
        expected = 표값(hidden_table, coord)
        predicted = prediction_table[coord[0] * 4 + coord[1]]
        class_total[expected] += 1
        answered += int(predicted is not None)
        ok = predicted == expected
        correct += int(ok)
        class_correct[expected] += int(ok)
        rows.append({"coord": list(coord), "predicted": predicted, "expected": expected, "correct": ok})
    recalls = [
        class_correct[k] / class_total[k] if class_total[k] else 0.0 for k in (0, 1)
    ]
    return {
        "correct": correct,
        "total": len(시험좌표),
        "answered": answered,
        "abstained": len(시험좌표) - answered,
        "accuracy": correct / len(시험좌표),
        "balanced_accuracy": sum(recalls) / 2.0,
        "class_total": class_total,
        "class_correct": class_correct,
        "rows": rows,
    }


def score_test_queries(
    checkpoint: Dict[str, Any], test_public: Sequence[Dict[str, Any]], test_hidden: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    hidden_by_id = {str(row["query_id"]): row for row in test_hidden}
    action_literals = list(checkpoint["action_literals"])
    if len(action_literals) != 2:
        raise RuntimeError("checkpoint 행동 literal 수 불일치")
    rows = []
    correct = 0
    answered = 0
    before = 해시(checkpoint)
    for query in test_public:
        relation = [int(x) for x in query["relation_frames"]]
        root_behavior = [int(x) for x in query["root_behavior_frames"]]
        predicted_z = checkpoint_predict_z(checkpoint, relation[2], relation[3])
        root_literal = root_behavior[3]
        predicted_literal: Optional[int]
        if predicted_z is None:
            predicted_literal = None
        elif predicted_z == 0:
            predicted_literal = root_literal
        else:
            if exact_글몸(root_literal, action_literals[0]):
                predicted_literal = action_literals[1]
            elif exact_글몸(root_literal, action_literals[1]):
                predicted_literal = action_literals[0]
            else:
                predicted_literal = None
        hidden = hidden_by_id[str(query["query_id"])]
        expected = int(hidden["expected"])
        ok = predicted_literal == expected
        correct += int(ok)
        answered += int(predicted_literal is not None)
        rows.append(
            {
                "query_id": query["query_id"],
                "predicted_z": predicted_z,
                "expected_z": int(hidden["z"]),
                "predicted": predicted_literal,
                "expected": expected,
                "correct": ok,
            }
        )
    after = 해시(checkpoint)
    return {
        "correct": correct,
        "total": len(test_public),
        "answered": answered,
        "abstained": len(test_public) - answered,
        "state_updates": int(before != after),
        "rows": rows,
    }


def train_one(
    public_train: Dict[str, Any], mode: str, seed: int, flip_all_training_z: bool = False
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # 봉인답·시험답·행렬번호가 물리적으로 없는 공개 훈련 묶음만 받는다.
    if set(public_train) != {"relation_docs", "behavior_docs"}:
        raise RuntimeError("학습 API 공개경계 위반")
    docs = 문서배열(public_train, mode, seed)
    stream = 한번흐름(docs)
    learner = 문맥인수학습기(flip_all_training_z=flip_all_training_z)
    return learner.학습(stream)


def 공개훈련관측(
    public_train: Dict[str, Any], surface: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """공개 raw 문서만으로 batch oracle/control용 z를 독립 재구성한다."""
    behavior: Dict[int, int] = {}
    for doc in public_train["behavior_docs"]:
        frames = [int(x) for x in doc["frames"]]
        entity, literal = frames[0], frames[3]
        old = behavior.get(entity)
        if old is not None and not exact_글몸(old, literal):
            raise RuntimeError("공개 행동문서 충돌")
        behavior[entity] = literal
    by_coord: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for doc in public_train["relation_docs"]:
        frames = [int(x) for x in doc["frames"]]
        i = cue_index(surface["left_cues"], frames[2])
        j = cue_index(surface["right_cues"], frames[3])
        if i is None or j is None:
            raise RuntimeError("공개 관계조각 등록 실패")
        if frames[0] not in behavior or frames[5] not in behavior:
            raise RuntimeError("공개 양끝 행동 누락")
        z = 0 if exact_글몸(behavior[frames[0]], behavior[frames[5]]) else 1
        coord = (i, j)
        row = by_coord.setdefault(coord, {"coord": [i, j], "z": z, "support": 0})
        if int(row["z"]) != z:
            raise RuntimeError("같은 공개 조합의 z 충돌")
        row["support"] = int(row["support"]) + 1
    rows = [by_coord[coord] for coord in 훈련좌표]
    if len(by_coord) != 8 or any(int(row["support"]) != 2 for row in rows):
        raise RuntimeError("공개 훈련관측 support 불일치")
    return rows


def 관측사전(observations: Sequence[Dict[str, Any]]) -> Dict[Tuple[int, int], int]:
    return {tuple(int(x) for x in row["coord"]): int(row["z"]) for row in observations}


def 좌우예측표(observations: Sequence[Dict[str, Any]], side: str) -> List[Optional[int]]:
    votes: List[List[int]] = [[] for _ in range(4)]
    for row in observations:
        i, j = [int(x) for x in row["coord"]]
        votes[i if side == "L" else j].append(int(row["z"]))
    predictions: List[Optional[int]] = [None] * 16
    for i in range(4):
        for j in range(4):
            values = votes[i if side == "L" else j]
            zeros, ones = values.count(0), values.count(1)
            predictions[i * 4 + j] = 0 if zeros > ones else 1 if ones > zeros else None
    return predictions


def 훈련다수예측표(observations: Sequence[Dict[str, Any]]) -> List[int]:
    values = [int(row["z"]) for row in observations]
    guess = 0 if values.count(0) >= values.count(1) else 1
    return [guess] * 16


def 최근성예측표(observations: Sequence[Dict[str, Any]]) -> List[int]:
    by_coord = 관측사전(observations)
    return [by_coord[훈련좌표[-1]]] * 16


def batch_oracle_table(observations: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    constraints = [
        (int(row["coord"][0]), int(row["coord"][1]), int(row["z"]))
        for row in observations
    ]
    survivors = compatible_candidates(constraints)
    predictions: List[Optional[int]] = []
    for i in range(4):
        for j in range(4):
            values = sorted({후보예측(h, i, j) for h in survivors})
            predictions.append(values[0] if len(values) == 1 else None)
    return {"survivors": len(survivors), "prediction_table": predictions}


def raw_pair_action_table(public_train: Dict[str, Any]) -> Dict[Tuple[int, int], int]:
    behavior: Dict[int, int] = {
        int(doc["frames"][0]): int(doc["frames"][3])
        for doc in public_train["behavior_docs"]
    }
    table: Dict[Tuple[int, int], int] = {}
    for doc in public_train["relation_docs"]:
        frames = [int(x) for x in doc["frames"]]
        pair = (frames[2], frames[3])
        if frames[0] not in behavior or frames[5] not in behavior:
            raise RuntimeError("직접표 양끝 행동 누락")
        z = 0 if exact_글몸(behavior[frames[0]], behavior[frames[5]]) else 1
        old = table.get(pair)
        if old is not None and old != z:
            raise RuntimeError("직접표 같은 raw pair 행동 충돌")
        table[pair] = z
    return table


def raw_pair_lookup_table(
    pair_table: Dict[Tuple[int, int], int],
    public_test: Dict[str, Any],
    surface: Dict[str, Any],
) -> Tuple[List[Optional[int]], Dict[str, Any]]:
    predictions: List[Optional[int]] = [None] * 16
    query_lookups = 0
    hits = 0
    conflicts = 0
    for query in public_test["queries"]:
        frames = [int(x) for x in query["relation_frames"]]
        i = cue_index(surface["left_cues"], frames[2])
        j = cue_index(surface["right_cues"], frames[3])
        if i is None or j is None:
            raise RuntimeError("직접표 시험좌표 복원 실패")
        query_lookups += 1
        value = pair_table.get((frames[2], frames[3]))
        hits += int(value is not None)
        index = i * 4 + j
        old = predictions[index]
        if old is not None and value is not None and old != value:
            conflicts += 1
        if old is None:
            predictions[index] = value
    return predictions, {"query_lookups": query_lookups, "hits": hits, "conflicts": conflicts}


def direct_pair_control(
    public_train: Dict[str, Any],
    public_test: Dict[str, Any],
    surface: Dict[str, Any],
    hidden_table: Sequence[int],
) -> Dict[str, Any]:
    pair_table = raw_pair_action_table(public_train)
    predictions, lookup_audit = raw_pair_lookup_table(pair_table, public_test, surface)
    test_pairs = {
        (int(q["relation_frames"][2]), int(q["relation_frames"][3]))
        for q in public_test["queries"]
    }
    overlap = set(pair_table).intersection(test_pairs)
    score = score_prediction_table(predictions, hidden_table)
    return {
        **score,
        "train_pairs": len(pair_table),
        "test_pairs": len(test_pairs),
        "overlap": len(overlap),
        "lookup_audit": lookup_audit,
        "table_hash": 해시([[a, b, z] for (a, b), z in sorted(pair_table.items())]),
    }


def topology_one_z_control(
    observations: Sequence[Dict[str, Any]], hidden_table: Sequence[int]
) -> Dict[str, Any]:
    first = next(row for row in observations if tuple(row["coord"]) == 훈련좌표[0])
    pool = [
        table
        for table in 균형미래표
        if 표값(table, 훈련좌표[0]) == int(first["z"])
    ]
    predictions: List[Optional[int]] = []
    ambiguity: List[List[int]] = []
    for i in range(4):
        for j in range(4):
            values = sorted({표값(table, (i, j)) for table in pool})
            ambiguity.append(values)
            predictions.append(values[0] if len(values) == 1 else None)
    score = score_prediction_table(predictions, hidden_table)
    return {**score, "candidate_worlds": len(pool), "ambiguity": ambiguity}


def unfactored_control(hidden_table: Sequence[int]) -> Dict[str, Any]:
    # 훈련 8칸은 고정됐고 시험 8칸은 0..255 모든 완성을 실제 열거한다.
    completions = range(1 << len(시험좌표))
    predictions: List[Optional[int]] = [None] * 16
    ambiguity: List[List[int]] = []
    for test_index, coord in enumerate(시험좌표):
        values = sorted({(completion >> test_index) & 1 for completion in completions})
        ambiguity.append(values)
        predictions[coord[0] * 4 + coord[1]] = values[0] if len(values) == 1 else None
    score = score_prediction_table(predictions, hidden_table)
    return {**score, "candidate_completions": 256, "ambiguity": ambiguity}


def occurrence_rename_control(
    seed: int,
    public_train: Dict[str, Any],
    public_test: Dict[str, Any],
    surface: Dict[str, Any],
    hidden_table: Sequence[int],
) -> Dict[str, Any]:
    reserved = {
        int(x)
        for doc in public_train["relation_docs"] + public_train["behavior_docs"]
        for x in doc["frames"]
    }
    reserved.update(
        int(x)
        for q in public_test["queries"]
        for key in ("relation_frames", "root_behavior_frames")
        for x in q[key]
    )
    generator = 독립표면세계(int(seed) ^ 0x214C0CC)
    renamed: List[int] = []
    while len(renamed) < 32:
        value = generator.새글몸()
        if value in reserved or value in renamed:
            continue
        renamed.append(value)
    renamed_train = {
        "relation_docs": [],
        "behavior_docs": [
            dict(doc, frames=list(doc["frames"])) for doc in public_train["behavior_docs"]
        ],
    }
    for mention_index, doc in enumerate(public_train["relation_docs"]):
        frames = list(doc["frames"])
        frames[2] = renamed[mention_index * 2]
        frames[3] = renamed[mention_index * 2 + 1]
        renamed_train["relation_docs"].append({"doc_id": doc["doc_id"], "frames": frames})
    test_cues = {
        int(q["relation_frames"][2]) for q in public_test["queries"]
    } | {int(q["relation_frames"][3]) for q in public_test["queries"]}
    cue_overlap = len(set(renamed).intersection(test_cues))
    pair_table = raw_pair_action_table(renamed_train)
    predictions, lookup_audit = raw_pair_lookup_table(pair_table, public_test, surface)
    score = score_prediction_table(predictions, hidden_table)
    return {
        **score,
        "unique_training_mentions": len(set(renamed)),
        "unique_training_pairs": len(pair_table),
        "test_cue_overlap": cue_overlap,
        "lookup_audit": lookup_audit,
        "renamed_public_hash": 해시(renamed_train),
    }


def bit_permute(value: int, permutation: Sequence[int]) -> int:
    result = 0
    for output_bit, input_bit in enumerate(permutation):
        result |= ((int(value) >> int(input_bit)) & 1) << output_bit
    return result


def inverse_permutation(permutation: Sequence[int]) -> List[int]:
    inverse = [0] * len(permutation)
    for output_bit, input_bit in enumerate(permutation):
        inverse[input_bit] = output_bit
    return inverse


def transform_frames(frames: Sequence[int], permutation: Sequence[int]) -> List[int]:
    return [bit_permute(int(x), permutation) for x in frames]


def transform_public_train(
    public_train: Dict[str, Any], permutation: Sequence[int]
) -> Dict[str, Any]:
    return {
        "relation_docs": [
            {"doc_id": d["doc_id"], "frames": transform_frames(d["frames"], permutation)}
            for d in public_train["relation_docs"]
        ],
        "behavior_docs": [
            {"doc_id": d["doc_id"], "frames": transform_frames(d["frames"], permutation)}
            for d in public_train["behavior_docs"]
        ],
    }


def contradiction_public_train(
    public_train: Dict[str, Any], surface: Dict[str, Any]
) -> Dict[str, Any]:
    result = {
        "relation_docs": [dict(d, frames=list(d["frames"])) for d in public_train["relation_docs"]],
        "behavior_docs": [dict(d, frames=list(d["frames"])) for d in public_train["behavior_docs"]],
    }
    matching_right_entities: List[int] = []
    for doc in result["relation_docs"]:
        frames = [int(x) for x in doc["frames"]]
        i = cue_index(surface["left_cues"], frames[2])
        j = cue_index(surface["right_cues"], frames[3])
        if (i, j) == 훈련좌표[0]:
            matching_right_entities.append(frames[5])
    if len(matching_right_entities) != 2:
        raise RuntimeError("모순판 exact 주소 사례 수 불일치")
    target_entity = matching_right_entities[1]
    changed = 0
    for doc in result["behavior_docs"]:
        frames = doc["frames"]
        if not exact_글몸(int(frames[0]), target_entity):
            continue
        literal = int(frames[3])
        frames[3] = (
            surface["grammar"]["OFF"]
            if exact_글몸(literal, surface["grammar"]["ON"])
            else surface["grammar"]["ON"]
        )
        changed += 1
    if changed != 1:
        raise RuntimeError("모순판 행동 exact 주소 변경 수 불일치")
    return result


def disconnected_public_train(
    public_train: Dict[str, Any], surface: Dict[str, Any]
) -> Dict[str, Any]:
    removed_entities: List[int] = []
    kept_relation_docs: List[Dict[str, Any]] = []
    for doc in public_train["relation_docs"]:
        frames = [int(x) for x in doc["frames"]]
        i = cue_index(surface["left_cues"], frames[2])
        j = cue_index(surface["right_cues"], frames[3])
        coord = (i, j)
        if coord in 단절제거좌표:
            removed_entities.extend((int(frames[0]), int(frames[5])))
        else:
            kept_relation_docs.append(dict(doc, frames=list(frames)))
    kept_behavior_docs = [
        dict(doc, frames=list(doc["frames"]))
        for doc in public_train["behavior_docs"]
        if int(doc["frames"][0]) not in removed_entities
    ]
    return {"relation_docs": kept_relation_docs, "behavior_docs": kept_behavior_docs}


def checkpoint_schema_audit(
    checkpoint: Dict[str, Any], public_train: Dict[str, Any]
) -> Dict[str, Any]:
    expected_keys = {"format", "left_cues", "right_cues", "alive", "action_literals", "core_bits"}
    train_entities = {
        int(doc["frames"][0]) for doc in public_train["behavior_docs"]
    }
    checkpoint_frames = {
        int(x)
        for key in ("left_cues", "right_cues", "action_literals")
        for x in checkpoint[key]
    }
    entity_overlap = train_entities.intersection(checkpoint_frames)
    return {
        "schema_exact": set(checkpoint) == expected_keys,
        "keys": sorted(checkpoint),
        "full_pair_action_keys": sum("pair" in str(key).lower() or "조합" in str(key) for key in checkpoint),
        "train_entity_overlap": len(entity_overlap),
        "checkpoint_frame_count": len(checkpoint_frames),
    }


def skeleton_signature(public_train: Dict[str, Any], public_test: Dict[str, Any]) -> Dict[str, Any]:
    # 행동 literal만 0으로 가려 18세계의 무대·배우·문법·문서순서 동일성을 본다.
    relation = [list(doc["frames"]) for doc in public_train["relation_docs"]]
    behavior = []
    for doc in public_train["behavior_docs"]:
        frames = list(doc["frames"])
        frames[3] = 0
        behavior.append(frames)
    tests = [
        {"relation": list(q["relation_frames"]), "root": list(q["root_behavior_frames"][:3]) + [0, q["root_behavior_frames"][4]]}
        for q in public_test["queries"]
    ]
    return {
        "skeleton_hash": 해시({"relation": relation, "behavior": behavior, "tests": tests}),
        "doc_id_hash": 해시(
            {
                mode: [doc["doc_id"] for doc in 문서배열(public_train, mode, 0)]
                for mode in 문서순서들
            }
        ),
    }


def run_matrix(
    seed: int,
    surface: Dict[str, Any],
    data: Dict[str, Any],
    permutation: Sequence[int],
) -> Dict[str, Any]:
    public_train = data["public_train"]
    public_test = data["public_test"]
    observations = 공개훈련관측(public_train, surface)
    oracle = batch_oracle_table(observations)
    order_rows: Dict[str, Any] = {}
    checkpoints_by_mode: Dict[str, Dict[str, Any]] = {}
    canonical_tables: List[List[Optional[int]]] = []
    primary_checkpoint: Optional[Dict[str, Any]] = None
    primary_audit: Optional[Dict[str, Any]] = None
    for mode in 문서순서들:
        checkpoint, audit = train_one(public_train, mode, seed)
        prediction_table = canonical_prediction_table(
            checkpoint, surface["left_cues"], surface["right_cues"]
        )
        order_rows[mode] = {
            "checkpoint_hash": 해시(checkpoint),
            "prediction_table": prediction_table,
            "audit": audit,
            "schema_audit": checkpoint_schema_audit(checkpoint, public_train),
        }
        checkpoints_by_mode[mode] = checkpoint
        canonical_tables.append(prediction_table)
        if mode == "공동뒤섞기":
            primary_checkpoint, primary_audit = checkpoint, audit
    if primary_checkpoint is None or primary_audit is None:
        raise AssertionError("주 배열 누락")

    # 전부반전 대조
    flipped_checkpoint, flipped_audit = train_one(
        public_train, "관계먼저", seed, flip_all_training_z=True
    )
    flipped_table = canonical_prediction_table(
        flipped_checkpoint, surface["left_cues"], surface["right_cues"]
    )
    # U58 전단사 대조
    transformed_train = transform_public_train(public_train, permutation)
    transformed_surface = {
        "left_cues": transform_frames(surface["left_cues"], permutation),
        "right_cues": transform_frames(surface["right_cues"], permutation),
    }
    u_checkpoint, u_audit = train_one(transformed_train, "공동뒤섞기", seed)
    u_table = canonical_prediction_table(
        u_checkpoint, transformed_surface["left_cues"], transformed_surface["right_cues"]
    )
    # 단절판과 모순판
    cut_train = disconnected_public_train(public_train, surface)
    cut_checkpoint, cut_audit = train_one(cut_train, "관계먼저", seed)
    cut_table = canonical_prediction_table(
        cut_checkpoint, surface["left_cues"], surface["right_cues"]
    )
    components = 성분들([c for c in 훈련좌표 if c not in 단절제거좌표])
    component_of: Dict[int, int] = {}
    for component_index, component in enumerate(components):
        for node in component:
            component_of[node] = component_index
    cross_coords = [
        (i, j)
        for i in range(4)
        for j in range(4)
        if component_of[i] != component_of[4 + j]
    ]
    cut_cross_false_confidence = sum(
        int(cut_table[i * 4 + j] is not None) for i, j in cross_coords
    )
    within_coords = [
        (i, j)
        for i in range(4)
        for j in range(4)
        if component_of[i] == component_of[4 + j]
    ]

    conflict_train = contradiction_public_train(public_train, surface)
    conflict_checkpoint, conflict_audit = train_one(conflict_train, "관계먼저", seed)
    conflict_table = canonical_prediction_table(
        conflict_checkpoint, surface["left_cues"], surface["right_cues"]
    )
    conflict_false_confidence = sum(value is not None for value in conflict_table)

    # 미등록 조각은 반드시 보류한다.
    unknown_generator = 독립표면세계(seed ^ 0x55AA)
    unknown_left = unknown_generator.새글몸()
    while any(exact_글몸(unknown_left, cue) for cue in surface["left_cues"]):
        unknown_left = unknown_generator.새글몸()
    unknown_prediction = checkpoint_predict_z(
        primary_checkpoint, unknown_left, surface["right_cues"][0]
    )

    # 여기까지 sealed_hidden을 한 번도 열지 않았다. 이제 봉인답을 개봉해 점수만 낸다.
    sealed_hidden = data["sealed_hidden"]
    hidden_table = list(sealed_hidden["hidden_table"])
    test_hidden = list(sealed_hidden["test_hidden"])
    for mode in 문서순서들:
        order_rows[mode]["action_score"] = score_prediction_table(
            order_rows[mode]["prediction_table"], hidden_table
        )
        # 질의 출력은 checkpoint가 완성된 뒤에만 봉인답과 맞댄다.
        order_rows[mode]["leaf_score"] = score_test_queries(
            checkpoints_by_mode[mode], public_test["queries"], test_hidden
        )

    direct_control = direct_pair_control(public_train, public_test, surface, hidden_table)
    topology_one_z = topology_one_z_control(observations, hidden_table)
    unfactored = unfactored_control(hidden_table)
    occurrence_rename = occurrence_rename_control(
        seed, public_train, public_test, surface, hidden_table
    )
    left_only = score_prediction_table(좌우예측표(observations, "L"), hidden_table)
    right_only = score_prediction_table(좌우예측표(observations, "R"), hidden_table)
    fixed_preserve = score_prediction_table([0] * 16, hidden_table)
    fixed_flip = score_prediction_table([1] * 16, hidden_table)
    train_majority = score_prediction_table(훈련다수예측표(observations), hidden_table)
    recent = score_prediction_table(최근성예측표(observations), hidden_table)
    flipped_score = score_prediction_table(flipped_table, hidden_table)
    u_score = score_prediction_table(u_table, hidden_table)
    full_hamming = sum(int(flipped_table[k] != hidden_table[k]) for k in range(16))
    train_hamming = sum(
        int(flipped_table[i * 4 + j] != 표값(hidden_table, (i, j))) for i, j in 훈련좌표
    )
    test_hamming = sum(
        int(flipped_table[i * 4 + j] != 표값(hidden_table, (i, j))) for i, j in 시험좌표
    )
    cut_within_answered = sum(
        int(cut_table[i * 4 + j] is not None) for i, j in within_coords
    )
    cut_within_correct = sum(
        int(cut_table[i * 4 + j] == 표값(hidden_table, (i, j))) for i, j in within_coords
    )

    primary_table = order_rows["공동뒤섞기"]["prediction_table"]
    order_equal = all(table == canonical_tables[0] for table in canonical_tables[1:])
    skeleton = skeleton_signature(public_train, public_test)
    world_pass = all(
        [
            data["integrity"]["participant_disjoint"],
            data["integrity"]["complete_pair_support_overlap"] == 0,
            data["integrity"]["roundtrip"]["exact"],
            primary_table == hidden_table,
            primary_table == oracle["prediction_table"],
            oracle["survivors"] == 1,
            order_equal,
            all(order_rows[m]["action_score"]["correct"] == 8 for m in 문서순서들),
            all(order_rows[m]["leaf_score"]["correct"] == 16 for m in 문서순서들),
            all(order_rows[m]["leaf_score"]["state_updates"] == 0 for m in 문서순서들),
            all(order_rows[m]["audit"]["alive_candidates"] == 1 for m in 문서순서들),
            all(order_rows[m]["audit"]["candidate_checks"] == 후보검사상한 for m in 문서순서들),
            all(order_rows[m]["audit"]["local_updates"] == 훈련사례수 for m in 문서순서들),
            all(order_rows[m]["audit"]["semantic_updates_before_document_end"] == 0 for m in 문서순서들),
            all(order_rows[m]["audit"]["max_document_reads"] == 1 for m in 문서순서들),
            all(order_rows[m]["audit"]["max_frame_reads"] == 1 for m in 문서순서들),
            all(not order_rows[m]["audit"]["core_forbidden_containers"] for m in 문서순서들),
            all(order_rows[m]["audit"]["after_erase"] == {"pending": 0, "behaviors": 0} for m in 문서순서들),
            all(order_rows[m]["schema_audit"]["schema_exact"] for m in 문서순서들),
            all(order_rows[m]["schema_audit"]["full_pair_action_keys"] == 0 for m in 문서순서들),
            all(order_rows[m]["schema_audit"]["train_entity_overlap"] == 0 for m in 문서순서들),
            flipped_score["correct"] == 0,
            train_hamming == 8,
            full_hamming == 16,
            test_hamming == 8,
            flipped_audit["candidate_checks"] == 후보검사상한,
            u_table == hidden_table,
            u_score["correct"] == 8,
            u_audit["candidate_checks"] == 후보검사상한,
            cut_cross_false_confidence == 0,
            cut_within_answered == len(within_coords),
            cut_within_correct == len(within_coords),
            cut_audit["alive_candidates"] == 2,
            conflict_audit["alive_candidates"] == 0,
            conflict_false_confidence == 0,
            unknown_prediction is None,
            direct_control["answered"] == 0,
            direct_control["overlap"] == 0,
            direct_control["lookup_audit"]["query_lookups"] == 16,
            direct_control["lookup_audit"]["hits"] == 0,
            topology_one_z["answered"] == 0,
            unfactored["answered"] == 0,
            all(values == [0, 1] for values in unfactored["ambiguity"]),
            occurrence_rename["answered"] == 0,
            occurrence_rename["test_cue_overlap"] == 0,
            occurrence_rename["unique_training_pairs"] == 16,
            occurrence_rename["lookup_audit"]["query_lookups"] == 16,
            occurrence_rename["lookup_audit"]["hits"] == 0,
        ]
    )

    return {
        "matrix_index": data["matrix_index"],
        "public_hash": 해시({"public_train": public_train, "public_test": public_test}),
        "hidden_hash": 해시(sealed_hidden),
        "skeleton": skeleton,
        "sealed_open_after_checkpoint": True,
        "integrity": data["integrity"],
        "orders": order_rows,
        "public_observations": observations,
        "batch_oracle": oracle,
        "controls": {
            "direct_complete_pair": direct_control,
            "left_only": left_only,
            "right_only": right_only,
            "fixed_preserve": fixed_preserve,
            "fixed_flip": fixed_flip,
            "train_majority_constant": train_majority,
            "recent": recent,
            "topology_one_z": topology_one_z,
            "unfactored": unfactored,
            "occurrence_rename": occurrence_rename,
            "flip_all": {
                "score": flipped_score,
                "train_hamming": train_hamming,
                "full_hamming": full_hamming,
                "test_hamming": test_hamming,
                "audit": flipped_audit,
            },
            "u58": {
                "score": u_score,
                "prediction_table": u_table,
                "audit": u_audit,
            },
            "disconnected": {
                "components": components,
                "cross_coords": [list(x) for x in cross_coords],
                "within_coords": [list(x) for x in within_coords],
                "prediction_table": cut_table,
                "cross_false_confidence": cut_cross_false_confidence,
                "within_answered": cut_within_answered,
                "within_correct": cut_within_correct,
                "audit": cut_audit,
            },
            "contradiction": {
                "prediction_table": conflict_table,
                "false_confidence": conflict_false_confidence,
                "audit": conflict_audit,
            },
            "unknown_cue_prediction": unknown_prediction,
        },
        "checkpoint": primary_checkpoint,
        "primary_audit": primary_audit,
        "pass": world_pass,
    }


def run_seed(seed: int, artifact_dir: Path) -> Dict[str, Any]:
    started = time.time()
    surface_world = 독립표면세계(seed)
    surface = surface_world.표면()
    skeleton = surface_world.골격()
    permutation = list(range(TOTAL_BITS))
    random.Random(int(seed) ^ 0x214C58).shuffle(permutation)
    inverse = inverse_permutation(permutation)
    roundtrip_samples = list(surface["left_cues"]) + list(surface["right_cues"]) + list(surface["grammar"].values())
    u58_roundtrip = all(
        bit_permute(bit_permute(value, permutation), inverse) == value
        for value in roundtrip_samples
    )
    rows: List[Dict[str, Any]] = []
    for matrix_index in range(len(균형미래표)):
        data = surface_world.행렬자료(surface, skeleton, matrix_index)
        rows.append(run_matrix(seed, surface, data, permutation))

    primary_action_correct = sum(
        row["orders"]["공동뒤섞기"]["action_score"]["correct"] for row in rows
    )
    primary_leaf_correct = sum(
        row["orders"]["공동뒤섞기"]["leaf_score"]["correct"] for row in rows
    )
    left_answered = sum(row["controls"]["left_only"]["answered"] for row in rows)
    left_correct = sum(row["controls"]["left_only"]["correct"] for row in rows)
    right_answered = sum(row["controls"]["right_only"]["answered"] for row in rows)
    right_correct = sum(row["controls"]["right_only"]["correct"] for row in rows)
    fixed_preserve_correct = sum(row["controls"]["fixed_preserve"]["correct"] for row in rows)
    fixed_flip_correct = sum(row["controls"]["fixed_flip"]["correct"] for row in rows)
    train_majority_constant_correct = sum(
        row["controls"]["train_majority_constant"]["correct"] for row in rows
    )
    recent_correct = sum(row["controls"]["recent"]["correct"] for row in rows)
    all_pass = all(row["pass"] for row in rows)
    skeleton_hashes = {row["skeleton"]["skeleton_hash"] for row in rows}
    order_id_hashes = {row["skeleton"]["doc_id_hash"] for row in rows}
    aggregate_gates = {
        "eighteen_independent_subruns": len(rows) == 18,
        "same_public_skeleton_all_18": len(skeleton_hashes) == 1,
        "same_document_ids_and_orders_all_18": len(order_id_hashes) == 1,
        "all_subruns_pass": all_pass,
        "primary_action_144_of_144": primary_action_correct == 18 * 8,
        "primary_leaf_288_of_288": primary_leaf_correct == 18 * 16,
        "left_only_no_exact_world": all(row["controls"]["left_only"]["correct"] < 8 for row in rows),
        "right_only_no_exact_world": all(row["controls"]["right_only"]["correct"] < 8 for row in rows),
        "left_right_answered_all_wrong": left_correct == 0 and right_correct == 0,
        "fixed_preserve_72_of_144": fixed_preserve_correct == 72,
        "fixed_flip_72_of_144": fixed_flip_correct == 72,
        "train_majority_constant_56_of_144": train_majority_constant_correct == 56,
        "recent_64_of_144": recent_correct == 64,
        "fixed_preserve_each_world_le_6": all(
            row["controls"]["fixed_preserve"]["correct"] <= 6 for row in rows
        ),
        "fixed_flip_each_world_le_6": all(
            row["controls"]["fixed_flip"]["correct"] <= 6 for row in rows
        ),
        "train_majority_each_world_le_6": all(
            row["controls"]["train_majority_constant"]["correct"] <= 6 for row in rows
        ),
        "recent_each_world_le_6": all(
            row["controls"]["recent"]["correct"] <= 6 for row in rows
        ),
        "u58_roundtrip": u58_roundtrip,
    }
    verdict = (
        "GLIM3_214C_CONTEXT_FACTOR_QUOTIENT_PASS"
        if all(aggregate_gates.values())
        else "GLIM3_214C_CONTEXT_FACTOR_QUOTIENT_VALID_FAIL__PRINCIPLE_STOP"
    )
    result = {
        "experiment": 실험번호,
        "seed": int(seed),
        "surface_hash": 해시(surface),
        "permutation_hash": 해시(permutation),
        "u58_roundtrip": u58_roundtrip,
        "matrices": rows,
        "aggregate": {
            "primary_action_correct": primary_action_correct,
            "primary_action_total": 18 * 8,
            "primary_leaf_correct": primary_leaf_correct,
            "primary_leaf_total": 18 * 16,
            "left_only_answered": left_answered,
            "left_only_correct": left_correct,
            "right_only_answered": right_answered,
            "right_only_correct": right_correct,
            "fixed_preserve_correct": fixed_preserve_correct,
            "fixed_flip_correct": fixed_flip_correct,
            "train_majority_constant_correct": train_majority_constant_correct,
            "constant_total": 18 * 8,
            "recent_correct": recent_correct,
            "recent_total": 18 * 8,
        },
        "gates": aggregate_gates,
        "verdict": verdict,
        "elapsed_seconds": time.time() - started,
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    path = artifact_dir / f"seed_{seed}_results.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["result_path"] = str(path.resolve())
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--official", action="store_true", help="공식 8씨앗 실행")
    parser.add_argument("--seed", type=int, default=희생씨앗, help="단일 씨앗")
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path(__file__).with_name("GLIM3_214C_ARTIFACTS"),
    )
    args = parser.parse_args()
    code_hash = 파일해시(Path(__file__))
    preflight = 식별성_사전검사()
    print(
        "[PREFLIGHT] "
        + 안정_json(
            {
                "pass": preflight["pass"],
                "candidate_count": preflight["candidate_count"],
                "balanced_hidden_tables": preflight["balanced_hidden_tables"],
                "unfactored_completions": preflight["unfactored_completions_after_8_cells"],
            }
        ),
        flush=True,
    )
    if not preflight["pass"]:
        verdict = "GLIM3_214C_CONTEXT_FACTOR_QUOTIENT_NO_SCORE"
        print(f"[VERDICT] {verdict}", flush=True)
        return 2

    seeds = 공식씨앗 if args.official else (int(args.seed),)
    results = []
    for seed in seeds:
        result = run_seed(seed, args.artifact_dir)
        results.append(result)
        print(
            "[SEED] "
            + 안정_json(
                {
                    "seed": seed,
                    "verdict": result["verdict"],
                    "action": [
                        result["aggregate"]["primary_action_correct"],
                        result["aggregate"]["primary_action_total"],
                    ],
                    "leaf": [
                        result["aggregate"]["primary_leaf_correct"],
                        result["aggregate"]["primary_leaf_total"],
                    ],
                    "fixed_preserve": result["aggregate"]["fixed_preserve_correct"],
                    "fixed_flip": result["aggregate"]["fixed_flip_correct"],
                    "train_majority_constant": result["aggregate"]["train_majority_constant_correct"],
                    "recent": result["aggregate"]["recent_correct"],
                    "elapsed_seconds": round(result["elapsed_seconds"], 6),
                }
            ),
            flush=True,
        )

    official_pass = all(
        row["verdict"] == "GLIM3_214C_CONTEXT_FACTOR_QUOTIENT_PASS" for row in results
    )
    verdict = (
        "GLIM3_214C_CONTEXT_FACTOR_QUOTIENT_PASS"
        if official_pass
        else "GLIM3_214C_CONTEXT_FACTOR_QUOTIENT_VALID_FAIL__PRINCIPLE_STOP"
    )
    summary = {
        "experiment": 실험번호,
        "official": bool(args.official),
        "code_sha256": code_hash,
        "preflight": preflight,
        "seeds": [row["seed"] for row in results],
        "seed_verdicts": [row["verdict"] for row in results],
        "aggregate": {
            "action_correct": sum(row["aggregate"]["primary_action_correct"] for row in results),
            "action_total": sum(row["aggregate"]["primary_action_total"] for row in results),
            "leaf_correct": sum(row["aggregate"]["primary_leaf_correct"] for row in results),
            "leaf_total": sum(row["aggregate"]["primary_leaf_total"] for row in results),
            "fixed_preserve_correct": sum(row["aggregate"]["fixed_preserve_correct"] for row in results),
            "fixed_flip_correct": sum(row["aggregate"]["fixed_flip_correct"] for row in results),
            "train_majority_constant_correct": sum(
                row["aggregate"]["train_majority_constant_correct"] for row in results
            ),
            "recent_correct": sum(row["aggregate"]["recent_correct"] for row in results),
        },
        "verdict": verdict,
    }
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    summary_name = "official_results.json" if args.official else f"sacrifice_{seeds[0]}_results.json"
    summary_path = args.artifact_dir / summary_name
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[CODE-SHA256] {code_hash}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)
    print(f"[RESULTS] {summary_path.resolve()}", flush=True)
    return 0 if official_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
