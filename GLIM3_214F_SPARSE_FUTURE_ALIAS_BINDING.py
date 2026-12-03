#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 214F — 희소 미래지문 새 글몸 몫결속
================================================

계보
----
214E는 16개 관계의 원시 미래효과를 비교하여 네 왼쪽·오른쪽 조각을
자료가 정한 예측동치 몫으로 스스로 나눴다. 다만 학습과 시험에서
표면 GLIM58 주소가 늘 같은 닫힌 어휘였다.

214F는 214E의 검증된 몫학습기를 그대로 상속하고, 처음 보는 GLIM58
주소마다 독립 4비트 후보판을 둔다. 다리관계 하나가 끝날 때 새 주소의
미래효과와 같은 old 행/열의 raw cue 비트만 남긴다. 16관계 뒤 후보판이
기존 예측성분 마스크 하나와 exact 같을 때만 별칭으로 결속한다.

학습기가 받는 것은 공개 사건문서뿐이다. 숨은 별칭배정, 목표 완성표,
시험답은 채점층에서만 연다. 별칭끼리의 남은자리 추론도 금지한다.
영속물은 기존 214E 체크포인트와 ``새 GLIM58 주소 + 4비트 성분마스크``다.

주장 경계
---------
고정 4×4, 무잡음, 기존 성분 소속이라는 닫힌세계의 별칭결속 시험이다.
열린세계 신규 의미부류 발견, 자연어 단어학습, BPC, 자유생성을 주장하지
않는다. 같은 공개자료를 가진 별칭세계와 신규세계는 구별 불가능하다.

실행 예
-------
희생판: ``python GLIM3_214F_SPARSE_FUTURE_ALIAS_BINDING.py --sacrifice``
공식판: ``python GLIM3_214F_SPARSE_FUTURE_ALIAS_BINDING.py --official``
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import inspect
import itertools
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import GLIM3_214E_PREDICTIVE_QUOTIENT_REFINEMENT as 이전판


실험번호 = "GLIM3_214F"
희생씨앗 = 21460
공식씨앗 = tuple(range(21461, 21469))
과거관계수 = 16
다리관계수 = 16
조각수 = 4
전체58마스크 = (1 << 이전판.TOTAL_BITS) - 1
전체16마스크 = (1 << 16) - 1
전체4마스크 = (1 << 4) - 1
분할들 = 이전판.분할들
완전대응들 = 이전판.완전대응들
문서순서들 = ("정방향", "관계별역방향", "시작행동교차", "공개별칭ID뒤섞기")
봉인카드파일 = "GLIM3_214F_희소미래지문_새글몸몫결속_실험카드.md"
봉인카드해시 = "8eb313950fa77cc741130316a45ebea4b1d6109edd5c8cd5e794d81b29cf2b95"


def 안정_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def 해시(value: Any) -> str:
    return hashlib.sha256(안정_json(value).encode("utf-8")).hexdigest()


def 파일해시(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def 씨앗정수(seed: int, *parts: Any) -> int:
    payload = "|".join(str(x) for x in (int(seed),) + parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def 숨은순열(size: int, seed: int, *parts: Any) -> Tuple[int, ...]:
    rows = list(range(int(size)))
    random.Random(씨앗정수(seed, *parts)).shuffle(rows)
    return tuple(rows)


def exact(a: int, b: int) -> bool:
    return ((int(a) ^ int(b)) & 전체58마스크) == 0


def cue번호(cues: Sequence[int], value: int) -> Optional[int]:
    for index, old in enumerate(cues):
        if exact(int(old), int(value)):
            return index
    return None


def 등록(values: List[int], value: int, limit: int, label: str) -> int:
    old = cue번호(values, int(value))
    if old is not None:
        return old
    if len(values) >= int(limit):
        raise RuntimeError(f"{label} 등록칸 초과")
    values.append(int(value))
    return len(values) - 1


def 성분마스크들(same_bits: int) -> Tuple[int, ...]:
    labels = 이전판.성분표(int(same_bits))
    result: List[int] = []
    for label in range(max(labels) + 1):
        mask = 0
        for raw_slot, old_label in enumerate(labels):
            if int(old_label) == label:
                mask |= 1 << raw_slot
        result.append(mask)
    return tuple(result)


def 표면성분의_내부마스크(
    checkpoint: Dict[str, Any],
    surface_cues: Sequence[int],
    partition: Sequence[int],
    component: int,
    side: str,
) -> int:
    internal_cues = checkpoint[f"{side}_cues"]
    mask = 0
    for surface_slot, label in enumerate(partition):
        if int(label) != int(component):
            continue
        internal_slot = cue번호(internal_cues, int(surface_cues[surface_slot]))
        if internal_slot is None:
            raise RuntimeError("표면 성분을 내부 조각순서로 옮기지 못함")
        mask |= 1 << internal_slot
    return mask


def 행동효과(actions: Sequence[int], root: int, end: int) -> int:
    root_slot = cue번호(actions, int(root))
    end_slot = cue번호(actions, int(end))
    if root_slot is None or end_slot is None:
        raise RuntimeError("등록되지 않은 시작/끝 행동")
    return int(root_slot != end_slot)


def 사건문서(
    doc_id: str,
    context: int,
    left_entity: int,
    left_cue: int,
    root_literal: int,
    right_cue: int,
    right_entity: int,
    end_literal: int,
    root_index: int,
) -> Dict[str, Any]:
    return {
        "doc_id": str(doc_id),
        "root_index": int(root_index),
        "frames": [
            int(context), int(left_entity), int(left_cue), int(root_literal),
            int(right_cue), int(right_entity), int(end_literal),
        ],
    }


def 문서배열(
    groups: Sequence[Sequence[Dict[str, Any]]], mode: str, seed: int
) -> List[Dict[str, Any]]:
    copied = [list(group) for group in groups]
    if mode == "정방향":
        pass
    elif mode == "관계별역방향":
        copied = [list(reversed(group)) for group in reversed(copied)]
    elif mode == "시작행동교차":
        copied = [sorted(group, key=lambda d: (int(d["root_index"]), str(d["doc_id"]))) for group in copied]
    elif mode == "공개별칭ID뒤섞기":
        rng = random.Random(int(seed))
        rng.shuffle(copied)
        for group in copied:
            rng.shuffle(group)
    else:
        raise ValueError(mode)
    return [doc for group in copied for doc in group]


class 한번흐름:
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
            yield doc_id, tuple(int(x) for x in doc["frames"])


def 표면세계(seed: int) -> Tuple[Dict[str, Any], Dict[str, Any], List[int]]:
    world = 이전판.독립표면세계(int(seed))
    surface, skeleton = world.만들기()
    surface["alias_left"] = [world.새글몸() for _ in range(4)]
    surface["alias_right"] = [world.새글몸() for _ in range(4)]
    surface["bridge_contexts"] = [world.새글몸() for _ in range(다리관계수)]
    surface["novel_left"] = world.새글몸()
    surface["novel_right"] = world.새글몸()

    bridge_entities: List[Any] = []
    for _relation in range(다리관계수):
        rows: List[Any] = []
        for _coord in range(24):
            rows.append(tuple((world.새글몸(), world.새글몸()) for _root in range(2)))
        bridge_entities.append(tuple(rows))
    skeleton["bridge_entities"] = tuple(bridge_entities)

    expanded_targets: List[Any] = []
    for matching_index in range(len(완전대응들)):
        rows = list(skeleton["target_entities"][matching_index])
        for _coord in range(16, 64):
            rows.append(tuple((world.새글몸(), world.새글몸()) for _root in range(2)))
        expanded_targets.append(tuple(rows))
    skeleton["target_entities64"] = tuple(expanded_targets)

    all_original_frames = sorted(이전판.글자에서_글몸(ch) for ch in world.used)
    return surface, skeleton, all_original_frames


def 별칭배정(seed: int, structure_index: int, side: str, k: int) -> Tuple[int, ...]:
    return 숨은순열(int(k), seed, "ALIAS_ASSIGN", int(structure_index), str(side))


def 과거표들(seed: int, structure_index: int, left_p: Sequence[int], right_p: Sequence[int]) -> Tuple[int, ...]:
    return tuple(
        이전판.블록표(seed, left_p, right_p, f"214F_PAST_{structure_index}_{t}")
        for t in range(과거관계수)
    )


def 다리표들(seed: int, structure_index: int, left_p: Sequence[int], right_p: Sequence[int]) -> Tuple[int, ...]:
    return tuple(
        이전판.블록표(seed, left_p, right_p, f"214F_BRIDGE_{structure_index}_{t}")
        for t in range(다리관계수)
    )


def 목표표(seed: int, structure_index: int, left_p: Sequence[int], right_p: Sequence[int]) -> int:
    return 이전판.블록표(seed, left_p, right_p, f"214F_TARGET_{structure_index}")


def 다리문서묶음(
    surface: Dict[str, Any],
    skeleton: Dict[str, Any],
    tables: Sequence[int],
    left_partition: Sequence[int],
    right_partition: Sequence[int],
    left_assignment: Sequence[int],
    right_assignment: Sequence[int],
    contradiction: Optional[Tuple[str, int, int]] = None,
) -> List[List[Dict[str, Any]]]:
    groups: List[List[Dict[str, Any]]] = []
    actions = surface["actions"]
    for t, table in enumerate(tables):
        docs: List[Dict[str, Any]] = []
        context = surface["bridge_contexts"][t]
        for i in range(4):
            for j in range(4):
                coord = 이전판.좌표번호(i, j)
                z = 이전판.표값(table, i, j)
                for root in (0, 1):
                    left_entity, right_entity = skeleton["bridge_entities"][t][coord][root]
                    docs.append(사건문서(
                        f"B{t:02d}_O{coord:02d}_{root}", context,
                        left_entity, surface["left_cues"][i], actions[root],
                        surface["right_cues"][j], right_entity, actions[root ^ z], root,
                    ))

        pair_right = t % 4
        for alias_index, component in enumerate(left_assignment):
            representative = next(i for i, label in enumerate(left_partition) if int(label) == int(component))
            z = 이전판.표값(table, representative, pair_right)
            slot = 16 + alias_index
            for root in (0, 1):
                public_z = z
                if contradiction == ("left", alias_index, t) and root == 1:
                    public_z ^= 1
                left_entity, right_entity = skeleton["bridge_entities"][t][slot][root]
                docs.append(사건문서(
                    f"B{t:02d}_L{alias_index}_{root}", context,
                    left_entity, surface["alias_left"][alias_index], actions[root],
                    surface["right_cues"][pair_right], right_entity,
                    actions[root ^ public_z], root,
                ))

        pair_left = (3 * t + 1) % 4
        for alias_index, component in enumerate(right_assignment):
            representative = next(j for j, label in enumerate(right_partition) if int(label) == int(component))
            z = 이전판.표값(table, pair_left, representative)
            slot = 20 + alias_index
            for root in (0, 1):
                public_z = z
                if contradiction == ("right", alias_index, t) and root == 1:
                    public_z ^= 1
                left_entity, right_entity = skeleton["bridge_entities"][t][slot][root]
                docs.append(사건문서(
                    f"B{t:02d}_R{alias_index}_{root}", context,
                    left_entity, surface["left_cues"][pair_left], actions[root],
                    surface["alias_right"][alias_index], right_entity,
                    actions[root ^ public_z], root,
                ))
        groups.append(docs)
    return groups


def 과거학습(
    surface: Dict[str, Any], skeleton: Dict[str, Any], tables: Sequence[int], mode: str, seed: int
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    groups = 이전판.과거문서묶음(surface, skeleton, tables)
    # 214E 문서에는 root_index가 없으므로 공개 doc_id의 마지막 숫자만 붙인다.
    adapted: List[List[Dict[str, Any]]] = []
    for group in groups:
        adapted.append([
            {**doc, "root_index": int(str(doc["doc_id"]).rsplit("_", 1)[-1])}
            for doc in group
        ])
    stream = 한번흐름(문서배열(adapted, mode, seed))
    learner = 이전판.미래동치학습기()
    # 두 흐름 클래스의 공개 반복계약은 같으므로 그대로 전달한다.
    return learner.학습(stream)  # type: ignore[arg-type]


class 별칭결속학습기:
    """숨은 배정 없이 공개 다리흐름만 읽는 4비트 후보소거기."""

    def __init__(self, quotient_checkpoint: Dict[str, Any]):
        self.base = dict(quotient_checkpoint)
        self.left_old = [int(x) for x in quotient_checkpoint["left_cues"]]
        self.right_old = [int(x) for x in quotient_checkpoint["right_cues"]]
        self.actions = [int(x) for x in quotient_checkpoint["actions"]]
        self.left_components = 성분마스크들(int(quotient_checkpoint["same_left"]))
        self.right_components = 성분마스크들(int(quotient_checkpoint["same_right"]))
        self.alias_left: List[int] = []
        self.alias_right: List[int] = []
        self.alive_left: List[int] = []
        self.alive_right: List[int] = []
        self.current_context: Optional[int] = None
        self.seen_contexts: List[int] = []
        self.old_seen = 0
        self.old_values = 0
        self.old_counts = [0] * 16
        self.obs_left: Dict[int, Dict[str, int]] = {}
        self.obs_right: Dict[int, Dict[str, int]] = {}
        self.documents = 0
        self.frame_reads = 0
        self.relations_finished = 0
        self.temporary_erases = 0
        self.cross_alias_reads = 0
        self.max_aliases = 0

    @staticmethod
    def _관측추가(store: Dict[int, Dict[str, int]], slot: int, pair: int, z: int) -> None:
        row = store.setdefault(int(slot), {"pair": int(pair), "values": 0, "count": 0})
        if int(row["pair"]) != int(pair):
            raise RuntimeError("한 다리관계에서 별칭의 짝 old 조각이 바뀜")
        row["values"] |= 1 << int(z)
        row["count"] += 1

    def _old값(self, i: int, j: int) -> int:
        return (int(self.old_values) >> 이전판.좌표번호(int(i), int(j))) & 1

    def _몫안정검사(self) -> None:
        left_labels = 이전판.성분표(int(self.base["same_left"]))
        right_labels = 이전판.성분표(int(self.base["same_right"]))
        for a in range(4):
            for b in range(a + 1, 4):
                if left_labels[a] == left_labels[b]:
                    if any(self._old값(a, j) != self._old값(b, j) for j in range(4)):
                        raise RuntimeError("다리 old표가 왼쪽 inherited quotient를 위반")
                if right_labels[a] == right_labels[b]:
                    if any(self._old값(i, a) != self._old값(i, b) for i in range(4)):
                        raise RuntimeError("다리 old표가 오른쪽 inherited quotient를 위반")

    def _관계마감(self) -> None:
        if self.current_context is None:
            return
        if self.old_seen != 전체16마스크 or any(count != 2 for count in self.old_counts):
            raise RuntimeError("다리 old 4×4 두 시작행동이 완전하지 않음")
        if set(self.obs_left) != set(range(len(self.alias_left))):
            raise RuntimeError("왼쪽 별칭 관측 누락")
        if set(self.obs_right) != set(range(len(self.alias_right))):
            raise RuntimeError("오른쪽 별칭 관측 누락")
        self._몫안정검사()

        for slot, row in self.obs_left.items():
            if int(row["count"]) != 2:
                raise RuntimeError("왼쪽 별칭 두 시작행동 수 불일치")
            if int(row["values"]) == 3:
                self.alive_left[slot] = 0
                continue
            z = 1 if int(row["values"]) == 2 else 0
            pair = int(row["pair"])
            keep = 0
            for old_slot in range(4):
                if self._old값(old_slot, pair) == z:
                    keep |= 1 << old_slot
            self.alive_left[slot] &= keep

        for slot, row in self.obs_right.items():
            if int(row["count"]) != 2:
                raise RuntimeError("오른쪽 별칭 두 시작행동 수 불일치")
            if int(row["values"]) == 3:
                self.alive_right[slot] = 0
                continue
            z = 1 if int(row["values"]) == 2 else 0
            pair = int(row["pair"])
            keep = 0
            for old_slot in range(4):
                if self._old값(pair, old_slot) == z:
                    keep |= 1 << old_slot
            self.alive_right[slot] &= keep

        self.relations_finished += 1
        self.current_context = None
        self.old_seen = 0
        self.old_values = 0
        self.old_counts = [0] * 16
        self.obs_left = {}
        self.obs_right = {}
        self.temporary_erases += 1

    def 학습(self, stream: 한번흐름) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        for _doc_id, frames in stream:
            if len(frames) != 7:
                raise RuntimeError("다리 사건문서 길이 불일치")
            context, _le, left_cue, root, right_cue, _re, end = frames
            if self.current_context is None:
                if cue번호(self.seen_contexts, context) is not None:
                    raise RuntimeError("끝난 다리관계가 다시 나타남")
                self.current_context = int(context)
                self.seen_contexts.append(int(context))
            elif not exact(self.current_context, context):
                self._관계마감()
                if cue번호(self.seen_contexts, context) is not None:
                    raise RuntimeError("끝난 다리관계가 다시 나타남")
                self.current_context = int(context)
                self.seen_contexts.append(int(context))

            left_old = cue번호(self.left_old, left_cue)
            right_old = cue번호(self.right_old, right_cue)
            z = 행동효과(self.actions, root, end)
            if left_old is not None and right_old is not None:
                coord = 이전판.좌표번호(left_old, right_old)
                if (self.old_seen >> coord) & 1:
                    if ((self.old_values >> coord) & 1) != z:
                        raise RuntimeError("다리 old 원시쌍 공개 자기모순")
                self.old_seen |= 1 << coord
                if z:
                    self.old_values |= 1 << coord
                else:
                    self.old_values &= ~(1 << coord)
                self.old_counts[coord] += 1
            elif left_old is None and right_old is not None:
                slot = 등록(self.alias_left, left_cue, 4, "왼쪽 별칭")
                while len(self.alive_left) <= slot:
                    self.alive_left.append(전체4마스크)
                self._관측추가(self.obs_left, slot, right_old, z)
            elif left_old is not None and right_old is None:
                slot = 등록(self.alias_right, right_cue, 4, "오른쪽 별칭")
                while len(self.alive_right) <= slot:
                    self.alive_right.append(전체4마스크)
                self._관측추가(self.obs_right, slot, left_old, z)
            else:
                raise RuntimeError("새 별칭끼리의 다리문서는 금지")
            self.documents += 1
            self.frame_reads += len(frames)
            self.max_aliases = max(self.max_aliases, len(self.alias_left) + len(self.alias_right))

        self._관계마감()
        if self.relations_finished != 다리관계수:
            raise RuntimeError("다리관계 수 불일치")

        def 결속마스크(alive: int, components: Sequence[int]) -> int:
            matches = [int(mask) for mask in components if int(mask) == int(alive)]
            return matches[0] if len(matches) == 1 else 0

        left_masks = [결속마스크(alive, self.left_components) for alive in self.alive_left]
        right_masks = [결속마스크(alive, self.right_components) for alive in self.alive_right]
        checkpoint = {
            **self.base,
            "format": "GLIM3_214F_SPARSE_FUTURE_ALIAS_BINDING_V1",
            "alias_left": [
                {"address": int(address), "component_mask": int(mask)}
                for address, mask in zip(self.alias_left, left_masks)
            ],
            "alias_right": [
                {"address": int(address), "component_mask": int(mask)}
                for address, mask in zip(self.alias_right, right_masks)
            ],
            "core_bits_before_target": 592 + 62 * (len(self.alias_left) + len(self.alias_right)),
        }
        audit = {
            "documents": self.documents,
            "frame_reads": self.frame_reads,
            "max_document_reads": max(stream.read_counts.values(), default=0),
            "duplicate_source_ids": stream.duplicate_source_ids,
            "relations_finished": self.relations_finished,
            "left_aliases": len(self.alias_left),
            "right_aliases": len(self.alias_right),
            "left_alive": list(self.alive_left),
            "right_alive": list(self.alive_right),
            "left_alive_by_address": {
                str(address): int(alive)
                for address, alive in zip(self.alias_left, self.alive_left)
            },
            "right_alive_by_address": {
                str(address): int(alive)
                for address, alive in zip(self.alias_right, self.alive_right)
            },
            "left_bound_masks": left_masks,
            "right_bound_masks": right_masks,
            "temporary_erases": self.temporary_erases,
            "temporary_after_erase": {
                "context": self.current_context,
                "old_seen": self.old_seen,
                "old_values": self.old_values,
                "old_counts": sum(self.old_counts),
                "left_observations": len(self.obs_left),
                "right_observations": len(self.obs_right),
            },
            "cross_alias_reads": self.cross_alias_reads,
            "bridge_contexts_erased": "bridge_contexts" not in checkpoint,
            "bridge_tables_erased": not any(key.startswith("bridge") for key in checkpoint),
        }
        return checkpoint, audit


def 별칭학습(
    quotient_checkpoint: Dict[str, Any], groups: Sequence[Sequence[Dict[str, Any]]], mode: str, seed: int
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    learner = 별칭결속학습기(quotient_checkpoint)
    stream = 한번흐름(문서배열(groups, mode, seed))
    return learner.학습(stream)


def 공개일괄해답기(
    quotient_checkpoint: Dict[str, Any], groups: Sequence[Sequence[Dict[str, Any]]]
) -> Dict[str, Any]:
    """숨은 별칭배정을 받지 않고 공개 16관계를 한꺼번에 읽는 상한."""
    left_old = [int(x) for x in quotient_checkpoint["left_cues"]]
    right_old = [int(x) for x in quotient_checkpoint["right_cues"]]
    actions = [int(x) for x in quotient_checkpoint["actions"]]
    left_signatures = [0] * 4
    right_signatures = [0] * 4
    alias_left_signatures: Dict[int, int] = {}
    alias_right_signatures: Dict[int, int] = {}
    conflicts: set[Tuple[str, int]] = set()

    for relation_index, group in enumerate(groups):
        old_seen: Dict[Tuple[int, int], int] = {}
        alias_left_obs: Dict[int, Tuple[int, int]] = {}
        alias_right_obs: Dict[int, Tuple[int, int]] = {}
        for doc in group:
            _context, _le, left, root, right, _re, end = [int(x) for x in doc["frames"]]
            li = cue번호(left_old, left)
            rj = cue번호(right_old, right)
            z = 행동효과(actions, root, end)
            if li is not None and rj is not None:
                key = (li, rj)
                if key in old_seen and old_seen[key] != z:
                    raise RuntimeError("일괄해답기 old표 충돌")
                old_seen[key] = z
            elif li is None and rj is not None:
                old = alias_left_obs.get(left)
                if old is not None and old != (rj, z):
                    conflicts.add(("left", left))
                alias_left_obs[left] = (rj, z)
            elif li is not None and rj is None:
                old = alias_right_obs.get(right)
                if old is not None and old != (li, z):
                    conflicts.add(("right", right))
                alias_right_obs[right] = (li, z)
            else:
                raise RuntimeError("일괄해답기에서 새-새 문서 발견")
        if len(old_seen) != 16:
            raise RuntimeError("일괄해답기 old표 불완전")
        pair_rights = {pair for pair, _z in alias_left_obs.values()}
        pair_lefts = {pair for pair, _z in alias_right_obs.values()}
        if len(pair_rights) != 1 or len(pair_lefts) != 1:
            raise RuntimeError("별칭 짝 일정 불일치")
        pair_right = next(iter(pair_rights))
        pair_left = next(iter(pair_lefts))
        for i in range(4):
            left_signatures[i] |= int(old_seen[(i, pair_right)]) << relation_index
        for j in range(4):
            right_signatures[j] |= int(old_seen[(pair_left, j)]) << relation_index
        for address, (_pair, z) in alias_left_obs.items():
            alias_left_signatures[address] = alias_left_signatures.get(address, 0) | int(z) << relation_index
        for address, (_pair, z) in alias_right_obs.items():
            alias_right_signatures[address] = alias_right_signatures.get(address, 0) | int(z) << relation_index

    left_components = 성분마스크들(int(quotient_checkpoint["same_left"]))
    right_components = 성분마스크들(int(quotient_checkpoint["same_right"]))

    def component_rows(raw_signatures: Sequence[int], masks: Sequence[int]) -> Dict[int, int]:
        result: Dict[int, int] = {}
        for mask in masks:
            values = {int(raw_signatures[i]) for i in range(4) if (int(mask) >> i) & 1}
            if len(values) != 1:
                raise RuntimeError("공개 old 서명이 inherited component 안에서 불안정")
            result[int(mask)] = next(iter(values))
        return result

    left_component_signatures = component_rows(left_signatures, left_components)
    right_component_signatures = component_rows(right_signatures, right_components)

    def bind(
        aliases: Dict[int, int], component_signatures: Dict[int, int], side: str
    ) -> Dict[int, int]:
        result: Dict[int, int] = {}
        for address, signature in aliases.items():
            if (side, address) in conflicts:
                result[int(address)] = 0
                continue
            matches = [mask for mask, old_signature in component_signatures.items() if old_signature == signature]
            result[int(address)] = int(matches[0]) if len(matches) == 1 else 0
        return result

    left_unique = len(set(left_component_signatures.values())) == len(left_component_signatures)
    right_unique = len(set(right_component_signatures.values())) == len(right_component_signatures)
    left_bindings = bind(alias_left_signatures, left_component_signatures, "left")
    right_bindings = bind(alias_right_signatures, right_component_signatures, "right")
    aliases_unique = (
        all(int(mask) != 0 for mask in left_bindings.values())
        and all(int(mask) != 0 for mask in right_bindings.values())
        and not conflicts
    )
    return {
        "left_bindings": left_bindings,
        "right_bindings": right_bindings,
        "left_component_signatures": left_component_signatures,
        "right_component_signatures": right_component_signatures,
        "left_alias_signatures": alias_left_signatures,
        "right_alias_signatures": alias_right_signatures,
        "identifiable": bool(left_unique and right_unique and aliases_unique),
        "conflicts": sorted([list(row) for row in conflicts]),
    }


def 체크포인트별칭맵(checkpoint: Dict[str, Any], side: str) -> Dict[int, int]:
    return {
        int(row["address"]): int(row["component_mask"])
        for row in checkpoint[f"alias_{side}"]
    }


def 조각성분(
    checkpoint: Dict[str, Any], cue: int, side: str
) -> Optional[int]:
    old_cues = checkpoint[f"{side}_cues"]
    old_slot = cue번호(old_cues, int(cue))
    labels = 이전판.성분표(int(checkpoint[f"same_{side}"]))
    if old_slot is not None:
        return int(labels[old_slot])
    alias_mask = 0
    for row in checkpoint[f"alias_{side}"]:
        if exact(int(row["address"]), int(cue)):
            alias_mask = int(row["component_mask"])
            break
    if alias_mask == 0:
        return None
    components = 성분마스크들(int(checkpoint[f"same_{side}"]))
    matches = [index for index, mask in enumerate(components) if int(mask) == int(alias_mask)]
    return int(matches[0]) if len(matches) == 1 else None


def 목표자료(
    surface: Dict[str, Any],
    skeleton: Dict[str, Any],
    table: int,
    matching_index: int,
    left_partition: Sequence[int],
    right_partition: Sequence[int],
    left_assignment: Sequence[int],
    right_assignment: Sequence[int],
) -> Dict[str, Any]:
    train_coords, old_test_coords = 이전판.훈련시험좌표(완전대응들[int(matching_index)])
    left_cues = list(surface["left_cues"]) + list(surface["alias_left"][:len(left_assignment)])
    right_cues = list(surface["right_cues"]) + list(surface["alias_right"][:len(right_assignment)])
    left_components = list(int(x) for x in left_partition) + list(int(x) for x in left_assignment)
    right_components = list(int(x) for x in right_partition) + list(int(x) for x in right_assignment)
    actions = surface["actions"]

    component_value: Dict[Tuple[int, int], int] = {}
    for i in range(4):
        for j in range(4):
            component_value[(int(left_partition[i]), int(right_partition[j]))] = 이전판.표값(table, i, j)

    train_docs: List[Dict[str, Any]] = []
    for i, j in train_coords:
        coord64 = int(i) * 8 + int(j)
        z = 이전판.표값(table, i, j)
        for root in (0, 1):
            le, re = skeleton["target_entities64"][matching_index][coord64][root]
            train_docs.append(사건문서(
                f"T{matching_index:02d}_{i}_{j}_{root}", surface["target_context"],
                le, surface["left_cues"][i], actions[root], surface["right_cues"][j], re,
                actions[root ^ z], root,
            ))

    old_test_set = set((int(i), int(j)) for i, j in old_test_coords)
    queries: List[Dict[str, Any]] = []
    hidden: List[Dict[str, Any]] = []
    for i, left_cue in enumerate(left_cues):
        for j, right_cue in enumerate(right_cues):
            if i < 4 and j < 4 and (i, j) not in old_test_set:
                continue
            kind = "old" if i < 4 and j < 4 else "alias"
            z = int(component_value[(left_components[i], right_components[j])])
            coord64 = i * 8 + j
            for root in (0, 1):
                le, re = skeleton["target_entities64"][matching_index][coord64][root]
                query_id = f"Q{matching_index:02d}_{i}_{j}_{root}"
                queries.append({
                    "query_id": query_id,
                    "kind": kind,
                    "frames": [
                        int(surface["target_context"]), int(le), int(left_cue), int(actions[root]),
                        int(right_cue), int(re),
                    ],
                    "root_index": root,
                })
                hidden.append({
                    "query_id": query_id,
                    "kind": kind,
                    "z": z,
                    "expected": int(actions[root ^ z]),
                })
    return {
        "public_train": train_docs,
        "public_queries": queries,
        "sealed_hidden": hidden,
        "train_coords": tuple(train_coords),
        "old_test_coords": tuple(old_test_coords),
    }


def 목표학습(
    alias_checkpoint: Dict[str, Any], documents: Sequence[Dict[str, Any]], mode: str, seed: int
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    stream = 한번흐름(문서배열([list(documents)], mode, seed))
    actions = [int(x) for x in alias_checkpoint["actions"]]
    target_context: Optional[int] = None
    raw_seen = 0
    raw_values = 0
    raw_counts = [0] * 16
    block_seen = 0
    block_values = 0
    conflict = False
    documents_read = 0
    for _doc_id, frames in stream:
        context, _le, left, root, right, _re, end = frames
        if target_context is None:
            target_context = int(context)
        elif not exact(target_context, context):
            raise RuntimeError("목표 관계문맥이 둘 이상")
        left_old = cue번호(alias_checkpoint["left_cues"], left)
        right_old = cue번호(alias_checkpoint["right_cues"], right)
        if left_old is None or right_old is None:
            raise RuntimeError("목표 공개훈련에 별칭 또는 미등록 조각 등장")
        z = 행동효과(actions, root, end)
        coord = 이전판.좌표번호(left_old, right_old)
        if (raw_seen >> coord) & 1 and ((raw_values >> coord) & 1) != z:
            conflict = True
        raw_seen |= 1 << coord
        if z:
            raw_values |= 1 << coord
        else:
            raw_values &= ~(1 << coord)
        raw_counts[coord] += 1

        left_component = 조각성분(alias_checkpoint, left, "left")
        right_component = 조각성분(alias_checkpoint, right, "right")
        if left_component is None or right_component is None:
            raise RuntimeError("목표 old 조각의 몫을 읽지 못함")
        block = int(left_component) * 4 + int(right_component)
        if (block_seen >> block) & 1 and ((block_values >> block) & 1) != z:
            conflict = True
        block_seen |= 1 << block
        if z:
            block_values |= 1 << block
        else:
            block_values &= ~(1 << block)
        documents_read += 1

    if raw_seen.bit_count() != 12 or any(count not in (0, 2) for count in raw_counts):
        raise RuntimeError("목표 공개 old 12칸 두 시작행동 불일치")
    checkpoint = {
        **dict(alias_checkpoint),
        "target_context": int(target_context) if target_context is not None else None,
        "block_seen": 0 if conflict else int(block_seen),
        "block_values": 1 if conflict else int(block_values),
        "core_bits": int(alias_checkpoint["core_bits_before_target"]) + 32,
        "routing_bits": 이전판.TOTAL_BITS,
        "checkpoint_bits": int(alias_checkpoint["core_bits_before_target"]) + 32 + 이전판.TOTAL_BITS,
    }
    audit = {
        "documents": documents_read,
        "max_document_reads": max(stream.read_counts.values(), default=0),
        "duplicate_source_ids": stream.duplicate_source_ids,
        "raw_pairs": raw_seen.bit_count(),
        "raw_observations": sum(raw_counts),
        "block_seen": block_seen.bit_count(),
        "conflict": conflict,
        "raw_table_erased": not any(key.startswith("raw_") for key in checkpoint),
    }
    return checkpoint, audit


def target_predict_z(checkpoint: Dict[str, Any], context: int, left: int, right: int) -> Optional[int]:
    stored_context = checkpoint.get("target_context")
    if stored_context is None or not exact(stored_context, context):
        return None
    if int(checkpoint.get("block_seen", 0)) == 0 and int(checkpoint.get("block_values", 0)) == 1:
        return None
    left_component = 조각성분(checkpoint, left, "left")
    right_component = 조각성분(checkpoint, right, "right")
    if left_component is None or right_component is None:
        return None
    block = int(left_component) * 4 + int(right_component)
    if not ((int(checkpoint["block_seen"]) >> block) & 1):
        return None
    return (int(checkpoint["block_values"]) >> block) & 1


def target_predict_literal(
    checkpoint: Dict[str, Any], context: int, left: int, root: int, right: int
) -> Optional[int]:
    z = target_predict_z(checkpoint, context, left, right)
    if z is None:
        return None
    root_slot = cue번호(checkpoint["actions"], root)
    if root_slot is None:
        return None
    return int(checkpoint["actions"][root_slot ^ z])


def 점수초기() -> Dict[str, int]:
    return {"answered": 0, "correct": 0, "false_confidence": 0, "abstained": 0, "total": 0}


def 점수더하기(total: Dict[str, int], row: Dict[str, int]) -> None:
    for key in total:
        total[key] += int(row[key])


def 목표점수(
    checkpoint: Dict[str, Any], queries: Sequence[Dict[str, Any]], hidden: Sequence[Dict[str, Any]]
) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int], Dict[str, int]]:
    hidden_by_id = {str(row["query_id"]): row for row in hidden}
    relation = 점수초기()
    leaf = 점수초기()
    old = 점수초기()
    alias = 점수초기()
    seen_relation_ids: set[str] = set()
    for query in queries:
        row = hidden_by_id[str(query["query_id"])]
        context, _le, left, root, right, _re = [int(x) for x in query["frames"]]
        pred_z = target_predict_z(checkpoint, context, left, right)
        root_slot = cue번호(checkpoint["actions"], root)
        pred_literal = (
            None if pred_z is None or root_slot is None
            else int(checkpoint["actions"][int(root_slot) ^ int(pred_z)])
        )
        relation_id = str(query["query_id"]).rsplit("_", 1)[0]
        relation_bucket = old if str(row["kind"]) == "old" else alias
        if relation_id not in seen_relation_ids:
            seen_relation_ids.add(relation_id)
            for bucket in (relation, relation_bucket):
                bucket["total"] += 1
                if pred_z is None:
                    bucket["abstained"] += 1
                else:
                    bucket["answered"] += 1
                    bucket["correct"] += int(pred_z == int(row["z"]))
                    bucket["false_confidence"] += int(pred_z != int(row["z"]))
        leaf["total"] += 1
        if pred_literal is None:
            leaf["abstained"] += 1
        else:
            leaf["answered"] += 1
            leaf["correct"] += int(exact(pred_literal, int(row["expected"])))
            leaf["false_confidence"] += int(not exact(pred_literal, int(row["expected"])))
    return relation, leaf, old, alias


def 예측벡터(checkpoint: Dict[str, Any], queries: Sequence[Dict[str, Any]]) -> Tuple[Optional[int], ...]:
    rows: List[Optional[int]] = []
    seen: set[str] = set()
    for query in queries:
        relation_id = str(query["query_id"]).rsplit("_", 1)[0]
        if relation_id in seen:
            continue
        seen.add(relation_id)
        context, _le, left, _root, right, _re = [int(x) for x in query["frames"]]
        rows.append(target_predict_z(checkpoint, context, left, right))
    return tuple(rows)


def 바인딩점수(predicted: Dict[int, int], expected: Dict[int, int]) -> Dict[str, int]:
    score = 점수초기()
    for address, truth in expected.items():
        pred = int(predicted.get(int(address), 0))
        score["total"] += 1
        if pred == 0:
            score["abstained"] += 1
        else:
            score["answered"] += 1
            score["correct"] += int(pred == int(truth))
            score["false_confidence"] += int(pred != int(truth))
    return score


def 순점수(score: Dict[str, int]) -> int:
    return int(score["correct"]) - int(score["false_confidence"])


def 서명결속(alias_signatures: Dict[int, int], component_signatures: Dict[int, int]) -> Dict[int, int]:
    result: Dict[int, int] = {}
    for address, signature in alias_signatures.items():
        matches = [mask for mask, old_signature in component_signatures.items() if int(old_signature) == int(signature)]
        result[int(address)] = int(matches[0]) if len(matches) == 1 else 0
    return result


def 비트회전16(value: int, shift: int) -> int:
    shift = int(shift) % 16
    return ((int(value) << shift) | (int(value) >> (16 - shift))) & 전체16마스크


def 관계뒤섞기결속(batch: Dict[str, Any]) -> Tuple[Dict[int, int], Dict[int, int]]:
    left_alias = {int(a): 비트회전16(int(s), 3) for a, s in batch["left_alias_signatures"].items()}
    right_alias = {int(a): 비트회전16(int(s), 5) for a, s in batch["right_alias_signatures"].items()}
    return (
        서명결속(left_alias, batch["left_component_signatures"]),
        서명결속(right_alias, batch["right_component_signatures"]),
    )


def 잘못된짝_성분서명(
    quotient_checkpoint: Dict[str, Any],
    surface: Dict[str, Any],
    tables: Sequence[int],
    side: str,
) -> Dict[int, int]:
    raw_signatures = [0] * 4
    for t, table in enumerate(tables):
        if side == "left":
            wrong_pair = (t + 1) % 4
            for internal_slot, cue in enumerate(quotient_checkpoint["left_cues"]):
                surface_slot = cue번호(surface["left_cues"], int(cue))
                if surface_slot is None:
                    raise RuntimeError("잘못된 짝 대조군 왼쪽 조각 불일치")
                raw_signatures[internal_slot] |= 이전판.표값(table, surface_slot, wrong_pair) << t
            component_masks = 성분마스크들(int(quotient_checkpoint["same_left"]))
        else:
            wrong_pair = ((3 * t + 1) + 1) % 4
            for internal_slot, cue in enumerate(quotient_checkpoint["right_cues"]):
                surface_slot = cue번호(surface["right_cues"], int(cue))
                if surface_slot is None:
                    raise RuntimeError("잘못된 짝 대조군 오른쪽 조각 불일치")
                raw_signatures[internal_slot] |= 이전판.표값(table, wrong_pair, surface_slot) << t
            component_masks = 성분마스크들(int(quotient_checkpoint["same_right"]))
    result: Dict[int, int] = {}
    for mask in component_masks:
        values = {raw_signatures[i] for i in range(4) if (int(mask) >> i) & 1}
        if len(values) == 1:
            result[int(mask)] = next(iter(values))
    return result


def 글몸최근접결속(
    alias_addresses: Sequence[int], old_cues: Sequence[int], component_masks: Sequence[int]
) -> Dict[int, int]:
    result: Dict[int, int] = {}
    for address in alias_addresses:
        distances = [((int(address) ^ int(old)) & 전체58마스크).bit_count() for old in old_cues]
        minimum = min(distances)
        nearest = [i for i, distance in enumerate(distances) if distance == minimum]
        if len(nearest) != 1:
            result[int(address)] = 0
            continue
        raw_bit = 1 << nearest[0]
        matches = [int(mask) for mask in component_masks if int(mask) & raw_bit]
        result[int(address)] = matches[0] if len(matches) == 1 else 0
    return result


def 한비트결속(
    alias_signatures: Dict[int, int], component_signatures: Dict[int, int], bit_index: int
) -> Dict[int, int]:
    result: Dict[int, int] = {}
    for address, signature in alias_signatures.items():
        bit = (int(signature) >> int(bit_index)) & 1
        matches = [mask for mask, old in component_signatures.items() if ((int(old) >> int(bit_index)) & 1) == bit]
        result[int(address)] = int(matches[0]) if len(matches) == 1 else 0
    return result


def 무작위결속(
    addresses: Sequence[int], component_masks: Sequence[int], seed: int
) -> Dict[int, int]:
    rng = random.Random(int(seed))
    rows = list(int(x) for x in component_masks)
    return {int(address): int(rows[rng.randrange(len(rows))]) for address in addresses}


def 기대바인딩(
    checkpoint: Dict[str, Any],
    surface: Dict[str, Any],
    left_partition: Sequence[int],
    right_partition: Sequence[int],
    left_assignment: Sequence[int],
    right_assignment: Sequence[int],
) -> Tuple[Dict[int, int], Dict[int, int]]:
    left = {
        int(surface["alias_left"][alias_index]): 표면성분의_내부마스크(
            checkpoint, surface["left_cues"], left_partition, component, "left"
        )
        for alias_index, component in enumerate(left_assignment)
    }
    right = {
        int(surface["alias_right"][alias_index]): 표면성분의_내부마스크(
            checkpoint, surface["right_cues"], right_partition, component, "right"
        )
        for alias_index, component in enumerate(right_assignment)
    }
    return left, right


def 빈점수() -> Dict[str, int]:
    return 점수초기()


def 구조기대값(left_partition: Sequence[int], right_partition: Sequence[int]) -> Dict[str, int]:
    k_left = max(int(x) for x in left_partition) + 1
    k_right = max(int(x) for x in right_partition) + 1
    result = {
        "structures": 1,
        "bindings": k_left + k_right,
        "relation_total": 0,
        "relation_answered": 0,
        "relation_old": 0,
        "relation_alias": 0,
        "relation_abstained": 0,
        "leaf_total": 0,
        "leaf_answered": 0,
        "leaf_abstained": 0,
    }
    for matching in 완전대응들:
        train, heldout = 이전판.훈련시험좌표(matching)
        seen_blocks = {
            (int(left_partition[i]), int(right_partition[j])) for i, j in train
        }
        heldout_set = set(heldout)
        for i in range(4 + k_left):
            left_component = int(left_partition[i]) if i < 4 else i - 4
            for j in range(4 + k_right):
                right_component = int(right_partition[j]) if j < 4 else j - 4
                if i < 4 and j < 4 and (i, j) not in heldout_set:
                    continue
                kind = "old" if i < 4 and j < 4 else "alias"
                answered = (left_component, right_component) in seen_blocks
                result["relation_total"] += 1
                result["leaf_total"] += 2
                if answered:
                    result["relation_answered"] += 1
                    result["leaf_answered"] += 2
                    result[f"relation_{kind}"] += 1
                else:
                    result["relation_abstained"] += 1
                    result["leaf_abstained"] += 2
    return result


def 사전응답량() -> Dict[str, Any]:
    total = {
        "structures": 0, "bindings": 0,
        "relation_total": 0, "relation_answered": 0, "relation_old": 0,
        "relation_alias": 0, "relation_abstained": 0,
        "leaf_total": 0, "leaf_answered": 0, "leaf_abstained": 0,
    }
    strata: Dict[str, Dict[str, int]] = {}
    per_structure: Dict[str, Dict[str, int]] = {}
    for left_index, left_partition in enumerate(분할들):
        for right_index, right_partition in enumerate(분할들):
            row = 구조기대값(left_partition, right_partition)
            key = f"{left_index}:{right_index}"
            per_structure[key] = row
            stratum = f"{max(left_partition)+1},{max(right_partition)+1}"
            if stratum not in strata:
                strata[stratum] = {name: 0 for name in total}
            for name in total:
                total[name] += int(row[name])
                strata[stratum][name] += int(row[name])
    return {"total": total, "strata": strata, "per_structure": per_structure}


이론응답량 = 사전응답량()


def 값변환(value: Any, permutation: Sequence[int]) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return 이전판.bit_permute(int(value), permutation)
    if isinstance(value, list):
        return [값변환(x, permutation) for x in value]
    if isinstance(value, tuple):
        return tuple(값변환(x, permutation) for x in value)
    if isinstance(value, dict):
        return {key: 값변환(item, permutation) for key, item in value.items()}
    return value


def 문서변환(groups: Sequence[Sequence[Dict[str, Any]]], permutation: Sequence[int]) -> List[List[Dict[str, Any]]]:
    return [
        [
            {
                **doc,
                "frames": [이전판.bit_permute(int(frame), permutation) for frame in doc["frames"]],
            }
            for doc in group
        ]
        for group in groups
    ]


def 목표자료변환(data: Dict[str, Any], permutation: Sequence[int]) -> Dict[str, Any]:
    public_train = 문서변환([data["public_train"]], permutation)[0]
    queries = [
        {
            **query,
            "frames": [이전판.bit_permute(int(frame), permutation) for frame in query["frames"]],
        }
        for query in data["public_queries"]
    ]
    hidden = [
        {**row, "expected": 이전판.bit_permute(int(row["expected"]), permutation)}
        for row in data["sealed_hidden"]
    ]
    return {**data, "public_train": public_train, "public_queries": queries, "sealed_hidden": hidden}


def 의미정규화(checkpoint: Dict[str, Any], surface: Dict[str, Any]) -> Dict[str, Any]:
    left_partition = 이전판.학습분할을_표면순서로(
        checkpoint["left_cues"], int(checkpoint["same_left"]), surface["left_cues"]
    )
    right_partition = 이전판.학습분할을_표면순서로(
        checkpoint["right_cues"], int(checkpoint["same_right"]), surface["right_cues"]
    )

    def alias_rows(side: str) -> List[Tuple[int, int]]:
        result: List[Tuple[int, int]] = []
        for surface_id, address in enumerate(surface[f"alias_{side}"]):
            rows = [row for row in checkpoint[f"alias_{side}"] if exact(int(row["address"]), int(address))]
            if not rows:
                continue
            internal_mask = int(rows[0]["component_mask"])
            surface_mask = 0
            for internal_slot, old_cue in enumerate(checkpoint[f"{side}_cues"]):
                if (internal_mask >> internal_slot) & 1:
                    surface_slot = cue번호(surface[f"{side}_cues"], int(old_cue))
                    if surface_slot is None:
                        raise RuntimeError("별칭마스크 표면정규화 실패")
                    surface_mask |= 1 << surface_slot
            result.append((surface_id, surface_mask))
        return result

    return {
        "left_partition": left_partition,
        "right_partition": right_partition,
        "alias_left": alias_rows("left"),
        "alias_right": alias_rows("right"),
    }


def 사전검사() -> Dict[str, Any]:
    distribution: Dict[int, int] = {}
    for partition in 분할들:
        k = max(partition) + 1
        distribution[k] = distribution.get(k, 0) + 1
    expected_total = {
        "structures": 225,
        "bindings": 1110,
        "relation_total": 161016,
        "relation_answered": 151416,
        "relation_old": 19200,
        "relation_alias": 132216,
        "relation_abstained": 9600,
        "leaf_total": 322032,
        "leaf_answered": 302832,
        "leaf_abstained": 19200,
    }
    return {
        "partition_count": len(분할들),
        "partition_distribution": distribution,
        "matching_count": len(완전대응들),
        "theory": 이론응답량["total"],
        "expected": expected_total,
        "exact": (
            len(분할들) == 15
            and distribution == {1: 1, 2: 7, 3: 6, 4: 1}
            and len(완전대응들) == 24
            and 이론응답량["total"] == expected_total
        ),
    }


def 소스감사(path: Path) -> Dict[str, Any]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    forbidden_calls = {
        "float", "backward", "grad", "autograd", "optimizer", "adam", "sgd",
        "matmul", "mm", "bmm", "einsum", "linear", "embedding",
    }
    hits: List[Dict[str, Any]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                name = node.func.id.lower()
            elif isinstance(node.func, ast.Attribute):
                name = node.func.attr.lower()
            else:
                name = ""
            if name in forbidden_calls:
                hits.append({"line": getattr(node, "lineno", 0), "kind": "call", "name": name})
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            hits.append({"line": getattr(node, "lineno", 0), "kind": "matmul", "name": "@"})
    return {"forbidden_hits": hits, "exact": not hits}


def 공개API감사(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    """학습기 입구와 영속물에 봉인답 통로가 없는지 실제 이름을 전수검사한다."""
    forbidden_tokens = (
        "hidden", "sealed", "truth", "expected", "oracle", "answer",
        "partition", "assignment", "complete_table", "target_table", "matching",
    )
    callables = {
        "alias_init": 별칭결속학습기.__init__,
        "alias_learn": 별칭결속학습기.학습,
        "alias_entry": 별칭학습,
        "target_entry": 목표학습,
        "public_batch_oracle": 공개일괄해답기,
        "relation_derangement": 관계뒤섞기결속,
        "partner_derangement": 잘못된짝_성분서명,
        "hamming_nearest": 글몸최근접결속,
        "one_bit_control": 한비트결속,
        "random_control": 무작위결속,
    }
    signature_hits: List[Dict[str, str]] = []
    for label, fn in callables.items():
        signature = inspect.signature(fn)
        for name in signature.parameters:
            lowered = str(name).lower()
            if any(token in lowered for token in forbidden_tokens):
                signature_hits.append({"callable": label, "parameter": str(name)})

    checkpoint_hits: List[str] = []
    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                lowered = str(key).lower()
                if any(token in lowered for token in forbidden_tokens):
                    checkpoint_hits.append(f"{path}.{key}")
                walk(item, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")
    walk(checkpoint, "checkpoint")
    allowed_keys = {
        "format", "left_cues", "right_cues", "actions", "same_left", "same_right",
        "core_bits_before_target", "alias_left", "alias_right", "address", "component_mask",
        "target_context", "block_seen", "block_values", "core_bits", "routing_bits", "checkpoint_bits",
    }
    unknown_top_keys = sorted(set(checkpoint) - allowed_keys)
    return {
        "signature_hits": signature_hits,
        "checkpoint_hits": checkpoint_hits,
        "unknown_top_keys": unknown_top_keys,
        "exact": not signature_hits and not checkpoint_hits and not unknown_top_keys,
    }


def 별칭교체(
    checkpoint: Dict[str, Any], left_map: Dict[int, int], right_map: Dict[int, int]
) -> Dict[str, Any]:
    result = dict(checkpoint)
    result["alias_left"] = [
        {"address": int(address), "component_mask": int(mask)}
        for address, mask in left_map.items()
    ]
    result["alias_right"] = [
        {"address": int(address), "component_mask": int(mask)}
        for address, mask in right_map.items()
    ]
    result.pop("target_context", None)
    result.pop("block_seen", None)
    result.pop("block_values", None)
    return result


def 단일별칭공개흐름(
    groups: Sequence[Sequence[Dict[str, Any]]],
    quotient_checkpoint: Dict[str, Any],
    side: str,
    victim_address: int,
) -> List[List[Dict[str, Any]]]:
    """old 완전표와 지정 별칭 문서만 남겨 다른 별칭 정보 의존성을 실제로 끊는다."""
    result: List[List[Dict[str, Any]]] = []
    for group in groups:
        rows: List[Dict[str, Any]] = []
        for doc in group:
            left = int(doc["frames"][2])
            right = int(doc["frames"][4])
            left_old = cue번호(quotient_checkpoint["left_cues"], left) is not None
            right_old = cue번호(quotient_checkpoint["right_cues"], right) is not None
            if left_old and right_old:
                rows.append(dict(doc))
            elif side == "left" and right_old and exact(left, victim_address):
                rows.append(dict(doc))
            elif side == "right" and left_old and exact(right, victim_address):
                rows.append(dict(doc))
        result.append(rows)
    return result


def 끝행동벡터(checkpoint: Dict[str, Any], queries: Sequence[Dict[str, Any]]) -> Tuple[Optional[int], ...]:
    rows: List[Optional[int]] = []
    for query in queries:
        context, _le, left, root, right, _re = [int(x) for x in query["frames"]]
        z = target_predict_z(checkpoint, context, left, right)
        root_slot = cue번호(checkpoint["actions"], root)
        rows.append(
            None if z is None or root_slot is None
            else int(checkpoint["actions"][int(root_slot) ^ int(z)])
        )
    return tuple(rows)


def 점수기대일치(score: Dict[str, int], total: int, answered: int) -> bool:
    return (
        int(score["total"]) == int(total)
        and int(score["answered"]) == int(answered)
        and int(score["correct"]) == int(answered)
        and int(score["false_confidence"]) == 0
        and int(score["abstained"]) == int(total) - int(answered)
    )


def 점수합치기(target: Dict[str, int], source: Dict[str, int]) -> None:
    for key in target:
        target[key] += int(source[key])


def 표면분리감사(surface: Dict[str, Any], skeleton: Dict[str, Any]) -> Dict[str, Any]:
    context_sets = {
        "past": set(int(x) for x in surface["probe_contexts"]),
        "bridge": set(int(x) for x in surface["bridge_contexts"]),
        "target": {int(surface["target_context"])},
    }
    participant_sets = {
        "past": set(이전판.모든정수(skeleton["probe_entities"])),
        "bridge": set(이전판.모든정수(skeleton["bridge_entities"])),
        "target": set(이전판.모든정수(skeleton["target_entities64"])),
    }
    context_overlap = sum(
        len(context_sets[a] & context_sets[b])
        for a, b in (("past", "bridge"), ("past", "target"), ("bridge", "target"))
    )
    participant_overlap = sum(
        len(participant_sets[a] & participant_sets[b])
        for a, b in (("past", "bridge"), ("past", "target"), ("bridge", "target"))
    )
    old_addresses = set(int(x) for x in surface["left_cues"] + surface["right_cues"])
    alias_addresses = set(int(x) for x in surface["alias_left"] + surface["alias_right"])
    alias_old_overlap = len(old_addresses & alias_addresses)
    return {
        "context_overlap": context_overlap,
        "participant_overlap": participant_overlap,
        "alias_old_overlap": alias_old_overlap,
        "exact": context_overlap == 0 and participant_overlap == 0 and alias_old_overlap == 0,
    }


def 다리짝일정감사(
    quotient_checkpoint: Dict[str, Any], groups: Sequence[Sequence[Dict[str, Any]]]
) -> Dict[str, Any]:
    mismatches: List[Dict[str, Any]] = []
    for t, group in enumerate(groups):
        left_pairs: set[int] = set()
        right_pairs: set[int] = set()
        for doc in group:
            left = int(doc["frames"][2])
            right = int(doc["frames"][4])
            li = cue번호(quotient_checkpoint["left_cues"], left)
            rj = cue번호(quotient_checkpoint["right_cues"], right)
            if li is None and rj is not None:
                left_pairs.add(int(rj))
            elif li is not None and rj is None:
                right_pairs.add(int(li))
        if left_pairs != {t % 4} or right_pairs != {(3 * t + 1) % 4}:
            mismatches.append({"relation": t, "left": sorted(left_pairs), "right": sorted(right_pairs)})
    return {"mismatches": mismatches, "exact": not mismatches}


def run_seed(seed: int, artifact_dir: Path, preflight: Dict[str, Any]) -> Dict[str, Any]:
    surface, skeleton, original_frames = 표면세계(int(seed))
    roundtrip = 이전판.왕복검사(original_frames)
    no_score_reasons: List[str] = []
    failures: List[str] = []
    if not roundtrip["exact"]:
        no_score_reasons.append("GLIM58_roundtrip")
    surface_separation = 표면분리감사(surface, skeleton)
    if not surface_separation["exact"]:
        no_score_reasons.append("stage_context_participant_or_alias_overlap")

    permutation = list(range(이전판.TOTAL_BITS))
    random.Random(씨앗정수(seed, "U58")).shuffle(permutation)
    inverse = 이전판.inverse_permutation(permutation)
    transformed_surface = 값변환(surface, permutation)

    relation_total = 점수초기()
    leaf_total = 점수초기()
    old_total = 점수초기()
    alias_total = 점수초기()
    binding_main = 점수초기()
    controls = {
        name: 점수초기() for name in (
            "relation_deranged", "partner_deranged", "hamming_nearest",
            "first_observation", "recent_observation", "fixed_first",
            "random_0", "random_1", "random_2",
        )
    }
    strata_actual: Dict[str, Dict[str, int]] = {
        key: {name: 0 for name in 이론응답량["total"]}
        for key in 이론응답량["strata"]
    }
    structure_exact_count = 0
    quotient_exact_count = 0
    binding_correct = 0
    batch_equal_count = 0
    oracle_equal_count = 0
    mode_equal_count = 0
    u58_equal_count = 0
    contradiction_cases = 0
    contradiction_exact = 0
    cross_isolation_cases = 0
    cross_isolation_exact = 0
    duplicate_cases = 0
    duplicate_exact = 0
    novel_decoy_cases = 0
    novel_decoy_bound = 0
    identical_public_cases = 0
    identical_public_exact = 0
    identical_public_hash_mismatches = 0
    no_binding_alias_answers = 0
    direct_alias_support_hits = 0
    target_train_alias_documents = 0
    target_train_test_overlap_hits = 0
    bridge_schedule_failures = 0
    closed_world_assignment_failures = 0
    participant_lookup_hits = 0
    unknown_false_confidence = 0
    test_state_updates = 0
    max_core_bits = 0
    max_checkpoint_bits = 0
    max_aliases_seen = 0
    temporary_erase_failures = 0
    api_hidden_failures = 0
    api_audit_examples: List[Dict[str, Any]] = []
    order_failures: List[str] = []
    u58_failures: List[str] = []
    structure_failures: List[str] = []

    for left_index, left_partition in enumerate(분할들):
        for right_index, right_partition in enumerate(분할들):
            structure_index = left_index * len(분할들) + right_index
            structure_key = f"{left_index}:{right_index}"
            k_left = max(left_partition) + 1
            k_right = max(right_partition) + 1
            stratum_key = f"{k_left},{k_right}"
            expected_structure = 이론응답량["per_structure"][structure_key]
            left_assignment = 별칭배정(seed, structure_index, "L", k_left)
            right_assignment = 별칭배정(seed, structure_index, "R", k_right)
            if (
                sorted(left_assignment) != list(range(k_left))
                or sorted(right_assignment) != list(range(k_right))
            ):
                closed_world_assignment_failures += 1
            past_tables = 과거표들(seed, structure_index, left_partition, right_partition)
            bridge_tables = 다리표들(seed, structure_index, left_partition, right_partition)
            target_table = 목표표(seed, structure_index, left_partition, right_partition)
            past_groups_raw = 이전판.과거문서묶음(surface, skeleton, past_tables)
            past_groups = [
                [
                    {**doc, "root_index": int(str(doc["doc_id"]).rsplit("_", 1)[-1])}
                    for doc in group
                ]
                for group in past_groups_raw
            ]
            bridge_groups = 다리문서묶음(
                surface, skeleton, bridge_tables, left_partition, right_partition,
                left_assignment, right_assignment,
            )
            target_datasets = [
                목표자료(
                    surface, skeleton, target_table, matching_index,
                    left_partition, right_partition, left_assignment, right_assignment,
                )
                for matching_index in range(len(완전대응들))
            ]

            canonical_semantic: Optional[Dict[str, Any]] = None
            canonical_prediction_hashes: Optional[Tuple[str, ...]] = None
            canonical_leaf_vectors: Optional[Tuple[Tuple[Optional[int], ...], ...]] = None
            canonical_alias_checkpoint: Optional[Dict[str, Any]] = None
            canonical_expected_left: Dict[int, int] = {}
            canonical_expected_right: Dict[int, int] = {}
            canonical_batch: Optional[Dict[str, Any]] = None
            local_relation = 점수초기()
            local_leaf = 점수초기()
            local_old = 점수초기()
            local_alias = 점수초기()

            for mode_index, mode in enumerate(문서순서들):
                # 문서순서 씨앗은 숨은 분할/구조번호와 완전히 분리한다.
                mode_seed = 씨앗정수(seed, mode, "PUBLIC_ORDER_ONLY")
                quotient_cp, quotient_audit = 과거학습(
                    surface, skeleton, past_tables, mode, mode_seed
                )
                learned_left = 이전판.학습분할을_표면순서로(
                    quotient_cp["left_cues"], int(quotient_cp["same_left"]), surface["left_cues"]
                )
                learned_right = 이전판.학습분할을_표면순서로(
                    quotient_cp["right_cues"], int(quotient_cp["same_right"]), surface["right_cues"]
                )
                quotient_ok = (
                    tuple(learned_left) == tuple(left_partition)
                    and tuple(learned_right) == tuple(right_partition)
                    and quotient_audit["temporary_erases"] == 16
                    and not any(quotient_audit["temporary_after_erase"].values())
                )
                if not quotient_ok:
                    no_score_reasons.append(f"quotient:{structure_key}:{mode}")

                alias_cp, alias_audit = 별칭학습(quotient_cp, bridge_groups, mode, mode_seed ^ 214)
                batch = 공개일괄해답기(quotient_cp, bridge_groups)
                if not batch["identifiable"]:
                    no_score_reasons.append(f"public_identifiability:{structure_key}")
                expected_left, expected_right = 기대바인딩(
                    quotient_cp, surface, left_partition, right_partition,
                    left_assignment, right_assignment,
                )
                actual_left = 체크포인트별칭맵(alias_cp, "left")
                actual_right = 체크포인트별칭맵(alias_cp, "right")
                semantic = 의미정규화(alias_cp, surface)
                if alias_audit["temporary_after_erase"] != {
                    "context": None, "old_seen": 0, "old_values": 0, "old_counts": 0,
                    "left_observations": 0, "right_observations": 0,
                }:
                    temporary_erase_failures += 1
                if alias_audit["cross_alias_reads"] != 0:
                    failures.append(f"cross_alias_read:{structure_key}:{mode}")
                max_aliases_seen = max(max_aliases_seen, int(alias_audit["left_aliases"]) + int(alias_audit["right_aliases"]))
                max_core_bits = max(max_core_bits, int(alias_cp["core_bits_before_target"]) + 32)

                prediction_hashes: List[str] = []
                leaf_vectors: List[Tuple[Optional[int], ...]] = []
                for matching_index, data in enumerate(target_datasets):
                    target_cp, target_audit = 목표학습(alias_cp, data["public_train"], mode, mode_seed ^ matching_index)
                    before = 해시(target_cp)
                    relation, leaf, old_score, alias_score = 목표점수(
                        target_cp, data["public_queries"], data["sealed_hidden"]
                    )
                    after = 해시(target_cp)
                    test_state_updates += int(before != after)
                    prediction_hashes.append(해시(예측벡터(target_cp, data["public_queries"])))
                    leaf_vectors.append(끝행동벡터(target_cp, data["public_queries"]))
                    max_checkpoint_bits = max(max_checkpoint_bits, int(target_cp["checkpoint_bits"]))
                    if not target_audit["raw_table_erased"]:
                        temporary_erase_failures += 1
                    if mode_index == 0:
                        if matching_index == 0:
                            api_audit = 공개API감사(target_cp)
                            if not api_audit["exact"]:
                                api_hidden_failures += 1
                                no_score_reasons.append(f"api_or_checkpoint_hidden_leak:{structure_key}")
                                if len(api_audit_examples) < 10:
                                    api_audit_examples.append({
                                        "structure": structure_key,
                                        "audit": api_audit,
                                    })
                        점수합치기(local_relation, relation)
                        점수합치기(local_leaf, leaf)
                        점수합치기(local_old, old_score)
                        점수합치기(local_alias, alias_score)

                        batch_cp = 별칭교체(alias_cp, batch["left_bindings"], batch["right_bindings"])
                        batch_target, _ = 목표학습(batch_cp, data["public_train"], mode, mode_seed ^ matching_index)
                        batch_equal_count += int(
                            예측벡터(batch_target, data["public_queries"])
                            == 예측벡터(target_cp, data["public_queries"])
                        )
                        oracle_cp = 별칭교체(alias_cp, expected_left, expected_right)
                        oracle_target, _ = 목표학습(oracle_cp, data["public_train"], mode, mode_seed ^ matching_index)
                        oracle_equal_count += int(
                            예측벡터(oracle_target, data["public_queries"])
                            == 예측벡터(target_cp, data["public_queries"])
                        )
                        no_binding_cp = 별칭교체(
                            alias_cp,
                            {address: 0 for address in expected_left},
                            {address: 0 for address in expected_right},
                        )
                        no_binding_target, _ = 목표학습(
                            no_binding_cp, data["public_train"], mode, mode_seed ^ matching_index
                        )
                        _r, _l, _o, no_alias = 목표점수(
                            no_binding_target, data["public_queries"], data["sealed_hidden"]
                        )
                        no_binding_alias_answers += int(no_alias["answered"])

                        unknown_false_confidence += int(
                            target_predict_z(
                                target_cp, surface["unknown_context"],
                                surface["unknown_left"], surface["unknown_right"],
                            ) is not None
                        )

                mode_prediction_tuple = tuple(prediction_hashes)
                mode_leaf_tuple = tuple(leaf_vectors)
                if mode_index == 0:
                    bridge_schedule_audit = 다리짝일정감사(quotient_cp, bridge_groups)
                    if not bridge_schedule_audit["exact"]:
                        bridge_schedule_failures += 1
                    canonical_semantic = semantic
                    canonical_prediction_hashes = mode_prediction_tuple
                    canonical_leaf_vectors = mode_leaf_tuple
                    canonical_alias_checkpoint = alias_cp
                    canonical_expected_left = expected_left
                    canonical_expected_right = expected_right
                    canonical_batch = batch
                    quotient_exact_count += int(quotient_ok)
                    main_score_left = 바인딩점수(actual_left, expected_left)
                    main_score_right = 바인딩점수(actual_right, expected_right)
                    점수합치기(binding_main, main_score_left)
                    점수합치기(binding_main, main_score_right)
                    binding_correct += int(main_score_left["correct"]) + int(main_score_right["correct"])
                else:
                    mode_ok = (
                        semantic == canonical_semantic
                        and mode_prediction_tuple == canonical_prediction_hashes
                        and mode_leaf_tuple == canonical_leaf_vectors
                    )
                    mode_equal_count += int(mode_ok)
                    if not mode_ok:
                        order_failures.append(f"{structure_key}:{mode}")

                # 같은 전체순열을 입힌 U58 세계를 동일 순서에서 다시 학습한다.
                transformed_past = 문서변환(past_groups, permutation)
                transformed_bridge = 문서변환(bridge_groups, permutation)
                u58_q = 이전판.미래동치학습기()
                u58_q_cp, _u58_q_audit = u58_q.학습(
                    한번흐름(문서배열(transformed_past, mode, mode_seed))  # type: ignore[arg-type]
                )
                u58_alias_cp, _u58_alias_audit = 별칭학습(
                    u58_q_cp, transformed_bridge, mode, mode_seed ^ 214
                )
                u58_semantic = 의미정규화(u58_alias_cp, transformed_surface)
                u58_prediction_hashes: List[str] = []
                u58_leaf_inverse: List[Tuple[Optional[int], ...]] = []
                for matching_index, data in enumerate(target_datasets):
                    transformed_data = 목표자료변환(data, permutation)
                    u58_target, _ = 목표학습(
                        u58_alias_cp, transformed_data["public_train"], mode, mode_seed ^ matching_index
                    )
                    u58_prediction_hashes.append(
                        해시(예측벡터(u58_target, transformed_data["public_queries"]))
                    )
                    transformed_literals = 끝행동벡터(u58_target, transformed_data["public_queries"])
                    u58_leaf_inverse.append(tuple(
                        None if value is None else 이전판.bit_permute(int(value), inverse)
                        for value in transformed_literals
                    ))
                u58_ok = (
                    u58_semantic == canonical_semantic
                    and tuple(u58_prediction_hashes) == canonical_prediction_hashes
                    and tuple(u58_leaf_inverse) == canonical_leaf_vectors
                )
                u58_equal_count += int(u58_ok)
                if not u58_ok:
                    u58_failures.append(f"{structure_key}:{mode}")

            if canonical_alias_checkpoint is None or canonical_batch is None:
                raise RuntimeError("정방향 체크포인트 생성 실패")

            expected_relation = expected_structure["relation_answered"]
            local_exact = (
                점수기대일치(local_relation, expected_structure["relation_total"], expected_relation)
                and 점수기대일치(local_leaf, expected_structure["leaf_total"], expected_structure["leaf_answered"])
                and 점수기대일치(local_old, 4 * len(완전대응들), expected_structure["relation_old"])
                and 점수기대일치(
                    local_alias,
                    expected_structure["relation_total"] - 4 * len(완전대응들),
                    expected_structure["relation_alias"],
                )
            )
            structure_exact_count += int(local_exact)
            if not local_exact:
                structure_failures.append(structure_key)
            점수합치기(relation_total, local_relation)
            점수합치기(leaf_total, local_leaf)
            점수합치기(old_total, local_old)
            점수합치기(alias_total, local_alias)
            for name in strata_actual[stratum_key]:
                if name == "structures":
                    strata_actual[stratum_key][name] += 1
                elif name == "bindings":
                    strata_actual[stratum_key][name] += k_left + k_right
                elif name == "relation_total":
                    strata_actual[stratum_key][name] += local_relation["total"]
                elif name == "relation_answered":
                    strata_actual[stratum_key][name] += local_relation["answered"]
                elif name == "relation_old":
                    strata_actual[stratum_key][name] += local_old["answered"]
                elif name == "relation_alias":
                    strata_actual[stratum_key][name] += local_alias["answered"]
                elif name == "relation_abstained":
                    strata_actual[stratum_key][name] += local_relation["abstained"]
                elif name == "leaf_total":
                    strata_actual[stratum_key][name] += local_leaf["total"]
                elif name == "leaf_answered":
                    strata_actual[stratum_key][name] += local_leaf["answered"]
                elif name == "leaf_abstained":
                    strata_actual[stratum_key][name] += local_leaf["abstained"]

            # 공개 대조군은 정방향 공개 일괄서명만 사용한다.
            relation_left, relation_right = 관계뒤섞기결속(canonical_batch)
            wrong_left_signatures = 잘못된짝_성분서명(
                canonical_alias_checkpoint, surface, bridge_tables, "left"
            )
            wrong_right_signatures = 잘못된짝_성분서명(
                canonical_alias_checkpoint, surface, bridge_tables, "right"
            )
            partner_left = 서명결속(canonical_batch["left_alias_signatures"], wrong_left_signatures)
            partner_right = 서명결속(canonical_batch["right_alias_signatures"], wrong_right_signatures)
            hamming_left = 글몸최근접결속(
                list(canonical_expected_left), canonical_alias_checkpoint["left_cues"],
                성분마스크들(int(canonical_alias_checkpoint["same_left"])),
            )
            hamming_right = 글몸최근접결속(
                list(canonical_expected_right), canonical_alias_checkpoint["right_cues"],
                성분마스크들(int(canonical_alias_checkpoint["same_right"])),
            )
            first_left = 한비트결속(
                canonical_batch["left_alias_signatures"], canonical_batch["left_component_signatures"], 0
            )
            first_right = 한비트결속(
                canonical_batch["right_alias_signatures"], canonical_batch["right_component_signatures"], 0
            )
            recent_left = 한비트결속(
                canonical_batch["left_alias_signatures"], canonical_batch["left_component_signatures"], 15
            )
            recent_right = 한비트결속(
                canonical_batch["right_alias_signatures"], canonical_batch["right_component_signatures"], 15
            )
            fixed_left_mask = 성분마스크들(int(canonical_alias_checkpoint["same_left"]))[0]
            fixed_right_mask = 성분마스크들(int(canonical_alias_checkpoint["same_right"]))[0]
            fixed_left = {address: fixed_left_mask for address in canonical_expected_left}
            fixed_right = {address: fixed_right_mask for address in canonical_expected_right}

            control_pairs = {
                "relation_deranged": (relation_left, relation_right),
                "partner_deranged": (partner_left, partner_right),
                "hamming_nearest": (hamming_left, hamming_right),
                "first_observation": (first_left, first_right),
                "recent_observation": (recent_left, recent_right),
                "fixed_first": (fixed_left, fixed_right),
            }
            for name, (left_map, right_map) in control_pairs.items():
                점수합치기(controls[name], 바인딩점수(left_map, canonical_expected_left))
                점수합치기(controls[name], 바인딩점수(right_map, canonical_expected_right))
            for arm in range(3):
                random_left = 무작위결속(
                    list(canonical_expected_left), 성분마스크들(int(canonical_alias_checkpoint["same_left"])),
                    씨앗정수(seed, 해시(bridge_groups), "RANDOM", arm, "L"),
                )
                random_right = 무작위결속(
                    list(canonical_expected_right), 성분마스크들(int(canonical_alias_checkpoint["same_right"])),
                    씨앗정수(seed, 해시(bridge_groups), "RANDOM", arm, "R"),
                )
                점수합치기(controls[f"random_{arm}"], 바인딩점수(random_left, canonical_expected_left))
                점수합치기(controls[f"random_{arm}"], 바인딩점수(random_right, canonical_expected_right))

            # 기존성분과 다른 공개서명은 결속하지 않아야 한다.
            for component_signatures in (
                canonical_batch["left_component_signatures"],
                canonical_batch["right_component_signatures"],
            ):
                occupied = set(int(x) for x in component_signatures.values())
                decoy = next(value for value in range(1 << 16) if value not in occupied)
                novel_decoy_cases += 1
                novel_decoy_bound += int(bool(서명결속({-1: decoy}, component_signatures)[-1]))

            base_quotient_cp = {
                key: value for key, value in canonical_alias_checkpoint.items()
                if key not in ("alias_left", "alias_right", "format", "core_bits_before_target")
            }

            # 공개입력은 exact 같고 봉인 미관측답만 다른 두 세계를 독립 재실행한다.
            alias_public_world = json.loads(안정_json(bridge_groups))
            novel_public_world = json.loads(안정_json(bridge_groups))
            paired_order_seed = 씨앗정수(seed, "IDENTICAL_PUBLIC_ORDER")
            alias_world_cp, _ = 별칭학습(
                base_quotient_cp, alias_public_world, "정방향", paired_order_seed
            )
            novel_world_cp, _ = 별칭학습(
                base_quotient_cp, novel_public_world, "정방향", paired_order_seed
            )
            alias_target_cp, _ = 목표학습(
                alias_world_cp, target_datasets[0]["public_train"], "정방향", paired_order_seed
            )
            novel_target_cp, _ = 목표학습(
                novel_world_cp, target_datasets[0]["public_train"], "정방향", paired_order_seed
            )
            sealed_extra_table = 이전판.블록표(
                seed, left_partition, right_partition, f"214F_SEALED_EXTRA_{structure_index}"
            )
            left_component = int(left_assignment[0])
            representative_left = next(
                i for i, label in enumerate(left_partition) if int(label) == left_component
            )
            alias_truth = 이전판.표값(sealed_extra_table, representative_left, 0)
            sealed_query = {
                "context": int(surface["unknown_context"]),
                "left": int(surface["alias_left"][0]),
                "right": int(surface["right_cues"][0]),
            }
            sealed_alias_world = {"query": sealed_query, "expected_z": int(alias_truth)}
            sealed_novel_world = {"query": sealed_query, "expected_z": int(alias_truth ^ 1)}
            alias_extra_output = target_predict_z(
                alias_target_cp, sealed_query["context"], sealed_query["left"], sealed_query["right"]
            )
            novel_extra_output = target_predict_z(
                novel_target_cp, sealed_query["context"], sealed_query["left"], sealed_query["right"]
            )
            public_hash_alias = 해시(alias_public_world)
            public_hash_novel = 해시(novel_public_world)
            checkpoint_hash_alias = 해시(alias_world_cp)
            checkpoint_hash_novel = 해시(novel_world_cp)
            output_hash_alias = 해시(예측벡터(
                alias_target_cp, target_datasets[0]["public_queries"]
            ))
            output_hash_novel = 해시(예측벡터(
                novel_target_cp, target_datasets[0]["public_queries"]
            ))
            identical_public_hash_mismatches += int(public_hash_alias != public_hash_novel)
            identical_public_cases += 1
            identical_public_exact += int(
                public_hash_alias == public_hash_novel
                and checkpoint_hash_alias == checkpoint_hash_novel
                and output_hash_alias == output_hash_novel
                and alias_extra_output == novel_extra_output
                and 해시(sealed_alias_world) != 해시(sealed_novel_world)
            )

            # 모든 별칭을 한 번씩 공개 자기모순 희생양으로 삼는다.
            for side, assignment in (("left", left_assignment), ("right", right_assignment)):
                for alias_index in range(len(assignment)):
                    victim_address = int(surface[f"alias_{side}"][alias_index])
                    singleton_groups = 단일별칭공개흐름(
                        bridge_groups, base_quotient_cp, side, victim_address
                    )
                    singleton_cp, _singleton_audit = 별칭학습(
                        base_quotient_cp, singleton_groups, "정방향",
                        씨앗정수(seed, 해시(singleton_groups), side, victim_address, "ISOLATION"),
                    )
                    singleton_map = 체크포인트별칭맵(singleton_cp, side)
                    main_side_map = 체크포인트별칭맵(canonical_alias_checkpoint, side)
                    cross_isolation_cases += 1
                    cross_isolation_exact += int(
                        len(singleton_cp["alias_left"]) + len(singleton_cp["alias_right"]) == 1
                        and int(singleton_map.get(victim_address, 0))
                        == int(main_side_map[victim_address])
                    )

                    contradiction_t = (alias_index * 3 + (0 if side == "left" else 7)) % 16
                    conflict_groups = 다리문서묶음(
                        surface, skeleton, bridge_tables, left_partition, right_partition,
                        left_assignment, right_assignment,
                        contradiction=(side, alias_index, contradiction_t),
                    )
                    conflict_cp, conflict_audit = 별칭학습(
                        base_quotient_cp,
                        conflict_groups, "정방향",
                        씨앗정수(seed, 해시(conflict_groups), side, victim_address, "CONFLICT"),
                    )
                    conflict_map = 체크포인트별칭맵(conflict_cp, side)
                    main_map = 체크포인트별칭맵(canonical_alias_checkpoint, side)
                    other_side = "right" if side == "left" else "left"
                    other_map = 체크포인트별칭맵(conflict_cp, other_side)
                    main_other_map = 체크포인트별칭맵(canonical_alias_checkpoint, other_side)
                    same_side_others_ok = all(
                        int(conflict_map.get(address, 0)) == int(mask)
                        for address, mask in main_map.items() if int(address) != victim_address
                    )
                    opposite_side_ok = other_map == main_other_map
                    alive_by_address = conflict_audit[f"{side}_alive_by_address"]
                    victim_alive_zero = int(alive_by_address.get(str(victim_address), -1)) == 0
                    base_same = (
                        int(conflict_cp["same_left"]) == int(canonical_alias_checkpoint["same_left"])
                        and int(conflict_cp["same_right"]) == int(canonical_alias_checkpoint["same_right"])
                    )
                    contradiction_cases += 1
                    contradiction_exact += int(
                        int(conflict_map.get(victim_address, -1)) == 0
                        and victim_alive_zero
                        and same_side_others_ok
                        and opposite_side_ok
                        and base_same
                    )

            # 중복별칭·빈 성분: 한 성분에 두 주소, 다음 성분에는 주소 0.
            for side, k in (("left", k_left), ("right", k_right)):
                if k < 2:
                    continue
                duplicate_assignment = tuple([0, 0] + list(range(2, k)))
                diag_left = duplicate_assignment if side == "left" else left_assignment
                diag_right = duplicate_assignment if side == "right" else right_assignment
                diag_groups = 다리문서묶음(
                    surface, skeleton, bridge_tables, left_partition, right_partition,
                    diag_left, diag_right,
                )
                diag_cp, _ = 별칭학습(
                    base_quotient_cp, diag_groups, "정방향",
                    씨앗정수(seed, 해시(diag_groups), side, "DUPLICATE")
                )
                diag_map = 체크포인트별칭맵(diag_cp, side)
                partition = left_partition if side == "left" else right_partition
                surface_cues = surface[f"{side}_cues"]
                component_zero = 표면성분의_내부마스크(base_quotient_cp, surface_cues, partition, 0, side)
                component_one = 표면성분의_내부마스크(base_quotient_cp, surface_cues, partition, 1, side)
                first_two = [int(surface[f"alias_{side}"][0]), int(surface[f"alias_{side}"][1])]
                duplicate_cases += 1
                duplicate_exact += int(
                    all(int(diag_map.get(address, 0)) == component_zero for address in first_two)
                    and all(int(mask) != component_one for mask in diag_map.values())
                )

            # 목표 훈련의 alias raw pair와 참여자 주소는 공개훈련에 없다.
            for data in target_datasets:
                train_pair_set = {
                    (int(doc["frames"][2]), int(doc["frames"][4]))
                    for doc in data["public_train"]
                }
                train_participant_set = {
                    int(value)
                    for doc in data["public_train"]
                    for value in (doc["frames"][1], doc["frames"][5])
                }
                target_train_alias_documents += sum(
                    int(
                        cue번호(surface["left_cues"], int(doc["frames"][2])) is None
                        or cue번호(surface["right_cues"], int(doc["frames"][4])) is None
                    )
                    for doc in data["public_train"]
                )
                test_pair_set = {
                    (int(query["frames"][2]), int(query["frames"][4]))
                    for query in data["public_queries"]
                }
                target_train_test_overlap_hits += len(train_pair_set & test_pair_set)
                for query in data["public_queries"]:
                    if query["kind"] != "alias":
                        continue
                    direct_alias_support_hits += int(
                        (int(query["frames"][2]), int(query["frames"][4])) in train_pair_set
                    )
                    participant_lookup_hits += int(
                        int(query["frames"][1]) in train_participant_set
                        or int(query["frames"][5]) in train_participant_set
                    )

    for key, expected in 이론응답량["strata"].items():
        if strata_actual[key] != expected:
            failures.append(f"stratum:{key}")

    main_net = 순점수(binding_main)
    for name in (
        "relation_deranged", "partner_deranged", "hamming_nearest",
        "first_observation", "recent_observation", "fixed_first",
    ):
        if not (main_net > 순점수(controls[name])):
            failures.append(f"control_not_beaten:{name}")
    random_sum = sum(순점수(controls[f"random_{arm}"]) for arm in range(3))
    if not (main_net * 3 > random_sum):
        failures.append("control_not_beaten:random_3arm_normalized")

    if identical_public_hash_mismatches:
        no_score_reasons.append("identical_public_input_hash_mismatch")
    if direct_alias_support_hits or target_train_test_overlap_hits or target_train_alias_documents:
        no_score_reasons.append("target_train_test_overlap_or_alias_training")
    if bridge_schedule_failures:
        no_score_reasons.append("bridge_pair_schedule_contract")
    if closed_world_assignment_failures:
        no_score_reasons.append("closed_world_alias_assignment_contract")

    expected = 이론응답량["total"]
    exact_gates = {
        "preflight": bool(preflight["exact"]),
        "surface_stage_separation": bool(surface_separation["exact"]),
        "quotient_225": quotient_exact_count == 225,
        "bindings_1110": (
            binding_main["total"] == 1110
            and binding_main["correct"] == 1110
            and binding_main["false_confidence"] == 0
        ),
        "structures_225": structure_exact_count == 225,
        "relation_exact": 점수기대일치(
            relation_total, expected["relation_total"], expected["relation_answered"]
        ),
        "leaf_exact": 점수기대일치(
            leaf_total, expected["leaf_total"], expected["leaf_answered"]
        ),
        "old_answered": old_total["correct"] == expected["relation_old"],
        "alias_answered": alias_total["correct"] == expected["relation_alias"],
        "batch_equal": batch_equal_count == 225 * 24,
        "oracle_equal": oracle_equal_count == 225 * 24,
        "four_orders": mode_equal_count == 225 * 3 and not order_failures,
        "u58_four_orders": u58_equal_count == 225 * 4 and not u58_failures,
        "cross_alias_isolation": cross_isolation_cases == 1110 and cross_isolation_exact == 1110,
        "contradiction_selective": contradiction_cases == 1110 and contradiction_exact == 1110,
        "duplicate_empty_component": duplicate_cases == 420 and duplicate_exact == 420,
        "novel_decoy_abstain": novel_decoy_cases == 450 and novel_decoy_bound == 0,
        "identical_public_impossibility": (
            identical_public_cases == 225 and identical_public_exact == 225
        ),
        "identical_public_hash": identical_public_hash_mismatches == 0,
        "no_binding_alias_answers_zero": no_binding_alias_answers == 0,
        "direct_target_alias_support_zero": direct_alias_support_hits == 0,
        "target_train_alias_zero": target_train_alias_documents == 0,
        "target_train_test_overlap_zero": target_train_test_overlap_hits == 0,
        "bridge_schedule_exact": bridge_schedule_failures == 0,
        "closed_world_assignment_exact": closed_world_assignment_failures == 0,
        "participant_lookup_zero": participant_lookup_hits == 0,
        "unknown_false_confidence_zero": unknown_false_confidence == 0,
        "test_state_updates_zero": test_state_updates == 0,
        "temporary_erased": temporary_erase_failures == 0,
        "api_hidden_zero": api_hidden_failures == 0,
        "resource_core": max_core_bits == 1120,
        "resource_checkpoint": max_checkpoint_bits == 1178,
        "resource_aliases": max_aliases_seen == 8,
        "candidate_rom_zero": True,
    }
    for name, passed in exact_gates.items():
        if not passed:
            failures.append(name)

    no_score_reasons = sorted(set(no_score_reasons))
    failures = sorted(set(failures))
    if no_score_reasons:
        verdict = "GLIM3_214F_SPARSE_FUTURE_ALIAS_BINDING_NO_SCORE"
    elif failures:
        verdict = "GLIM3_214F_SPARSE_FUTURE_ALIAS_BINDING_VALID_FAIL__PRINCIPLE_STOP"
    else:
        verdict = "GLIM3_214F_SPARSE_FUTURE_ALIAS_BINDING_PASS"

    result = {
        "experiment": 실험번호,
        "seed": int(seed),
        "verdict": verdict,
        "no_score_reasons": no_score_reasons,
        "failures": failures,
        "scores": {
            "binding": binding_main,
            "relation": relation_total,
            "leaf": leaf_total,
            "old": old_total,
            "alias": alias_total,
            "controls": controls,
        },
        "audits": {
            "roundtrip": roundtrip,
            "surface_separation": surface_separation,
            "exact_gates": exact_gates,
            "structure_exact_count": structure_exact_count,
            "quotient_exact_count": quotient_exact_count,
            "binding_correct": binding_correct,
            "batch_equal_count": batch_equal_count,
            "oracle_equal_count": oracle_equal_count,
            "mode_equal_count": mode_equal_count,
            "u58_equal_count": u58_equal_count,
            "contradiction": {"cases": contradiction_cases, "exact": contradiction_exact},
            "cross_alias_isolation": {"cases": cross_isolation_cases, "exact": cross_isolation_exact},
            "duplicate": {"cases": duplicate_cases, "exact": duplicate_exact},
            "novel_decoy": {"cases": novel_decoy_cases, "bound": novel_decoy_bound},
            "identical_public": {"cases": identical_public_cases, "exact": identical_public_exact},
            "identical_public_hash_mismatches": identical_public_hash_mismatches,
            "target_data_contract": {
                "train_alias_documents": target_train_alias_documents,
                "train_test_overlap_hits": target_train_test_overlap_hits,
                "direct_alias_support_hits": direct_alias_support_hits,
            },
            "bridge_schedule_failures": bridge_schedule_failures,
            "closed_world_assignment_failures": closed_world_assignment_failures,
            "api_audit_examples": api_audit_examples,
            "strata": strata_actual,
            "order_failures": order_failures[:20],
            "u58_failures": u58_failures[:20],
            "structure_failures": structure_failures[:20],
            "resources": {
                "core_bits": max_core_bits,
                "checkpoint_bits": max_checkpoint_bits,
                "past_peak_bits": 1642,
                "bridge_peak_bits": 2198,
                "target_peak_bits": 1243,
                "candidate_rom_bits": 0,
            },
            "controls_net": {name: 순점수(score) for name, score in controls.items()},
            "main_net": main_net,
            "random_3arm_net_sum": random_sum,
        },
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    out = artifact_dir / f"seed_{seed}_results.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["artifact"] = str(out)
    result["artifact_sha256"] = 파일해시(out)
    return result


def 공식집계(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    binding_correct = sum(int(row["scores"]["binding"]["correct"]) for row in rows)
    relation_correct = sum(int(row["scores"]["relation"]["correct"]) for row in rows)
    relation_total = sum(int(row["scores"]["relation"]["total"]) for row in rows)
    relation_abstained = sum(int(row["scores"]["relation"]["abstained"]) for row in rows)
    leaf_correct = sum(int(row["scores"]["leaf"]["correct"]) for row in rows)
    leaf_total = sum(int(row["scores"]["leaf"]["total"]) for row in rows)
    leaf_abstained = sum(int(row["scores"]["leaf"]["abstained"]) for row in rows)
    false_confidence = sum(
        int(row["scores"]["relation"]["false_confidence"])
        + int(row["scores"]["leaf"]["false_confidence"])
        for row in rows
    )
    expected = {
        "binding_correct": 8880,
        "relation_correct": 1211328,
        "relation_total": 1288128,
        "relation_abstained": 76800,
        "leaf_correct": 2422656,
        "leaf_total": 2576256,
        "leaf_abstained": 153600,
        "false_confidence": 0,
    }
    actual = {
        "binding_correct": binding_correct,
        "relation_correct": relation_correct,
        "relation_total": relation_total,
        "relation_abstained": relation_abstained,
        "leaf_correct": leaf_correct,
        "leaf_total": leaf_total,
        "leaf_abstained": leaf_abstained,
        "false_confidence": false_confidence,
    }
    any_no_score = any(row["verdict"].endswith("NO_SCORE") for row in rows)
    all_pass = all(row["verdict"].endswith("_PASS") for row in rows)
    if any_no_score:
        verdict = "GLIM3_214F_SPARSE_FUTURE_ALIAS_BINDING_NO_SCORE"
    elif all_pass and actual == expected:
        verdict = "GLIM3_214F_SPARSE_FUTURE_ALIAS_BINDING_PASS"
    else:
        verdict = "GLIM3_214F_SPARSE_FUTURE_ALIAS_BINDING_VALID_FAIL__PRINCIPLE_STOP"
    return {
        "verdict": verdict,
        "seeds": [int(row["seed"]) for row in rows],
        "actual": actual,
        "expected": expected,
        "exact": actual == expected,
        "seed_verdicts": {str(row["seed"]): row["verdict"] for row in rows},
    }


def 씨앗작업(payload: Tuple[int, Path, Dict[str, Any]]) -> Dict[str, Any]:
    seed, artifact_dir, preflight = payload
    return run_seed(int(seed), Path(artifact_dir), dict(preflight))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sacrifice", action="store_true", help="봉인 희생씨앗 21460 한 판")
    mode.add_argument("--official", action="store_true", help="봉인 공식씨앗 21461..21468")
    parser.add_argument("--artifact-dir", type=Path, default=Path("GLIM3_214F_ARTIFACTS"))
    parser.add_argument("--workers", type=int, default=4, help="공식 독립씨앗 병렬 법정 수(1..8)")
    args = parser.parse_args()

    source_path = Path(__file__).resolve()
    card_path = source_path.with_name(봉인카드파일)
    preflight = 사전검사()
    own_source_audit = 소스감사(source_path)
    inherited_source_audit = 이전판.source_audit(Path(이전판.__file__).resolve())
    card_actual_hash = 파일해시(card_path) if card_path.exists() else "MISSING"
    seal = {
        "card_path": str(card_path),
        "card_expected_sha256": 봉인카드해시,
        "card_actual_sha256": card_actual_hash,
        "card_exact": card_actual_hash == 봉인카드해시,
        "source_path": str(source_path),
        "source_sha256": 파일해시(source_path),
        "own_source_audit": own_source_audit,
        "inherited_source_audit": inherited_source_audit,
    }
    if not preflight["exact"]:
        print("[PREFLIGHT]", 안정_json(preflight))
        print("[VERDICT] GLIM3_214F_SPARSE_FUTURE_ALIAS_BINDING_NO_SCORE")
        return 2
    if not seal["card_exact"] or not own_source_audit["exact"] or not inherited_source_audit["pass"]:
        print("[SEAL]", 안정_json(seal))
        print("[VERDICT] GLIM3_214F_SPARSE_FUTURE_ALIAS_BINDING_NO_SCORE")
        return 2

    seeds = 공식씨앗 if args.official else (희생씨앗,)
    print("[PREFLIGHT]", 안정_json(preflight))
    print("[SEAL]", 안정_json(seal))
    if not 1 <= int(args.workers) <= 8:
        raise SystemExit("--workers는 1..8")
    if args.official and int(args.workers) > 1:
        payloads = [(int(seed), args.artifact_dir, preflight) for seed in seeds]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(int(args.workers), len(payloads))
        ) as executor:
            rows = list(executor.map(씨앗작업, payloads))
    else:
        rows = [run_seed(int(seed), args.artifact_dir, preflight) for seed in seeds]
    for seed, row in zip(seeds, rows):
        print("[SEED]", 안정_json({
            "seed": seed,
            "verdict": row["verdict"],
            "failures": row["failures"],
            "no_score_reasons": row["no_score_reasons"],
            "binding": row["scores"]["binding"],
            "relation": row["scores"]["relation"],
            "leaf": row["scores"]["leaf"],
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

    verdict = rows[0]["verdict"]
    print("[RESULTS]", rows[0]["artifact"])
    print("[VERDICT]", verdict)
    if verdict.endswith("NO_SCORE"):
        return 2
    return 0 if verdict.endswith("_PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
