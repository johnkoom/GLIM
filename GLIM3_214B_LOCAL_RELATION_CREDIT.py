#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 214B — 관계종류 국소 신용학습
====================================

214A 예행판은 모든 연결을 같은 가족으로 합치는 법과 복사기를 선천적으로
받아 PROFILE_NO_SCORE에 머물렀다. 214B는 출력을 떼고 학습 질문 하나만 묻는다.

    관계종류가 한 칸 뜻을 보존하는가, 뒤집는가?

배우는 값은 관계종류별 signed 1-bit action이다. 각 보정 간선의 양끝에서
뒤늦게 관측된 행동 literal이 같은지/다른지만 국소 정수 신용에 더한다.
역전파, float, union-find, 전체 연결요소 폐쇄는 없다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from glim_encoder import TOTAL_BITS, decode_syllable, encode_syllable


실험번호 = "GLIM3_214B"
공식씨앗 = tuple(range(21421, 21429))
관계종류수 = 4
보정쌍수 = 8
시험사슬수 = 32
신용문턱 = 4
신용상한 = 127


def 안정_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def 해시(value: Any) -> str:
    return hashlib.sha256(안정_json(value).encode("utf-8")).hexdigest()


def 글자에서_글몸(ch: str) -> int:
    bits = encode_syllable(ch)
    if bits is None or len(bits) != TOTAL_BITS:
        raise ValueError(ch)
    return int(bits, 2)


def 글몸에서_글자(frame: int) -> str:
    return decode_syllable(format(int(frame), f"0{TOTAL_BITS}b"))


def 왕복검사(frames: Iterable[int]) -> Dict[str, Any]:
    errors = []
    values = sorted(set(int(x) for x in frames))
    for value in values:
        try:
            if 글자에서_글몸(글몸에서_글자(value)) != value:
                errors.append(value)
        except Exception as exc:
            errors.append({"frame": value, "error": repr(exc)})
    return {"checked": len(values), "errors": errors, "exact": not errors}


def 포화(value: int, lo: int = -신용상한, hi: int = 신용상한) -> int:
    return min(hi, max(lo, int(value)))


class 독립세계:
    def __init__(self, seed: int):
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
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

    def 만들기(self) -> Dict[str, Any]:
        relation_types = [self.새글몸() for _ in range(관계종류수)]
        grammar = {name: self.새글몸() for name in ("A", "Q", "ON", "OFF", "Y")}
        actions = [1, 1, -1, -1]
        self.rng.shuffle(actions)
        hidden_action = {r: a for r, a in zip(relation_types, actions)}

        relation_docs: List[Dict[str, Any]] = []
        behavior_docs: List[Dict[str, Any]] = []
        test_queries: List[Dict[str, Any]] = []
        hidden_test: List[Dict[str, Any]] = []
        all_entities: set[int] = set()
        serial = 0

        def behavior_doc(entity: int, sign: int, tag: str) -> Dict[str, Any]:
            literal = grammar["ON"] if sign > 0 else grammar["OFF"]
            return {
                "doc_id": f"behavior-{tag}",
                "frames": [entity, grammar["A"], grammar["Q"], literal, grammar["Y"]],
            }

        # 보정쌍: 양끝 행동이 모두 보인다. 네 관계종류의 원자료 지지는 exact 같다.
        calibration_pairs = []
        for type_index, relation in enumerate(relation_types):
            left_signs = [1, -1] * (보정쌍수 // 2)
            self.rng.shuffle(left_signs)
            for pair_index, left_sign in enumerate(left_signs):
                left, right = self.새글몸(), self.새글몸()
                all_entities.update((left, right))
                right_sign = left_sign * hidden_action[relation]
                edge_id = f"cal-{type_index}-{pair_index}"
                repeats = 1
                for repeat in range(repeats):
                    relation_docs.append(
                        {
                            "doc_id": f"relation-{edge_id}-{repeat}",
                            "frames": [left, relation, right],
                        }
                    )
                    serial += 1
                behavior_docs.append(behavior_doc(left, left_sign, f"{edge_id}-L"))
                behavior_docs.append(behavior_doc(right, right_sign, f"{edge_id}-R"))
                calibration_pairs.append(
                    {
                        "edge_id": edge_id,
                        "relation": relation,
                        "left": left,
                        "right": right,
                    }
                )

        # 16조합을 숨은 작용과 무관하게 모두 정확히 두 번 쓴다.
        # 쌍 빈도·관계 등장수·합성작용(+/-)이 동시에 균형이다.
        combos = [(a, b) for a in range(관계종류수) for b in range(관계종류수)]
        chain_combos = combos * 2
        self.rng.shuffle(chain_combos)
        root_signs = [1, -1] * (시험사슬수 // 2)
        self.rng.shuffle(root_signs)
        for chain_index, ((ia, ib), root_sign) in enumerate(zip(chain_combos, root_signs)):
            root, middle, leaf = self.새글몸(), self.새글몸(), self.새글몸()
            all_entities.update((root, middle, leaf))
            ra, rb = relation_types[ia], relation_types[ib]
            relation_docs.extend(
                [
                    {
                        "doc_id": f"relation-chain-{chain_index}-0",
                        "frames": [root, ra, middle],
                    },
                    {
                        "doc_id": f"relation-chain-{chain_index}-1",
                        "frames": [middle, rb, leaf],
                    },
                ]
            )
            behavior_docs.append(behavior_doc(root, root_sign, f"chain-{chain_index}-root"))
            leaf_sign = root_sign * hidden_action[ra] * hidden_action[rb]
            composition_action = hidden_action[ra] * hidden_action[rb]
            expected = grammar["ON"] if leaf_sign > 0 else grammar["OFF"]
            query_id = f"query-{chain_index}"
            test_queries.append({"query_id": query_id, "entity": leaf})
            hidden_test.append(
                {
                    "query_id": query_id,
                    "expected": expected,
                    "relation_pair": [ra, rb],
                    "relation_pair_index": [ia, ib],
                    "root_sign": root_sign,
                    "composition_action": composition_action,
                }
            )

        train_documents = relation_docs + behavior_docs
        self.rng.shuffle(train_documents)
        unknown_relation = self.새글몸()
        all_frames = [x for d in train_documents for x in d["frames"]]
        relation_counts = {
            str(r): sum(int(d["frames"][1]) == r for d in relation_docs)
            for r in relation_types
        }
        composition_counts = {
            str(sign): sum(int(h["composition_action"]) == sign for h in hidden_test)
            for sign in (-1, 1)
        }
        return {
            "seed": self.seed,
            "train_public": {"documents": train_documents, "reset": True},
            "test_public": {"queries": test_queries, "reset": True},
            "test_hidden": hidden_test,
            "gold": {
                "relation_types": relation_types,
                "relation_action": {str(k): v for k, v in hidden_action.items()},
                "grammar": grammar,
                "unknown_relation": unknown_relation,
            },
            "integrity": {
                "relation_types": len(relation_types),
                "calibration_pairs": len(calibration_pairs),
                "test_chains": len(test_queries),
                "combos_covered": len(set(tuple(x["relation_pair_index"]) for x in hidden_test)),
                "unique_doc_ids": len({d["doc_id"] for d in train_documents}),
                "documents": len(train_documents),
                "entity_count": len(all_entities),
                "all_frame_count": len(all_frames),
                "relation_counts": relation_counts,
                "composition_counts": composition_counts,
            },
        }


class 한번흐름:
    def __init__(self, documents: Iterable[Dict[str, Any]]):
        self._documents = documents
        self._used = False
        self.read_counts: Dict[str, int] = {}
        self.frame_read_counts: Dict[Tuple[str, int], int] = {}

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        if self._used:
            raise RuntimeError("학습 스트림 재시작 금지")
        self._used = True
        for doc in self._documents:
            doc_id = str(doc["doc_id"])
            self.read_counts[doc_id] = self.read_counts.get(doc_id, 0) + 1
            frames = [int(x) for x in doc["frames"]]
            for frame_index, frame in enumerate(frames):
                key = (doc_id, frame_index)
                self.frame_read_counts[key] = self.frame_read_counts.get(key, 0) + 1
                yield {
                    "doc_id": doc_id,
                    "doc_len": len(frames),
                    "frame_index": frame_index,
                    "frame": frame,
                    "document_end": frame_index == len(frames) - 1,
                }


@dataclass(frozen=True)
class 간선:
    left: int
    relation: int
    right: int

    def key(self) -> Tuple[int, int, int]:
        return (self.left, self.relation, self.right)


def 상태요약(
    edge_counts: Dict[Tuple[int, int, int], int],
    direct: Dict[int, int],
    credit: Dict[int, int],
    credited: set[Tuple[int, int, int]],
) -> Dict[str, Any]:
    return {
        "edges": [[*k, v] for k, v in sorted(edge_counts.items())],
        "direct": [[k, v] for k, v in sorted(direct.items())],
        "credit": [[k, v] for k, v in sorted(credit.items())],
        "credited": [list(k) for k in sorted(credited)],
    }


def 두파동(
    edges: Sequence[Tuple[int, int, int]],
    direct: Dict[int, int],
    relation_action: Dict[int, Optional[int]],
    waves: int = 2,
) -> Tuple[Dict[int, Optional[int]], Dict[str, Any]]:
    action_literals = sorted(set(direct.values()))
    if len(action_literals) != 2:
        raise ValueError("행동 literal이 정확히 두 개가 아님")
    other = {action_literals[0]: action_literals[1], action_literals[1]: action_literals[0]}
    adjacency: Dict[int, List[Tuple[int, int]]] = {}
    for left, relation, right in edges:
        adjacency.setdefault(left, []).append((relation, right))
        adjacency.setdefault(right, []).append((relation, left))
    belief: Dict[int, Optional[int]] = {int(k): int(v) for k, v in direct.items()}
    frontier = set(direct)
    seen = set(direct)
    node_hop = {int(node): 0 for node in direct}
    wave_log = []
    max_hop = 0
    updates_beyond_2hop = 0
    for wave_index in range(waves):
        messages: Dict[int, List[Tuple[int, int, int]]] = {}
        for node in sorted(frontier):
            source = belief.get(node)
            if source is None:
                continue
            for relation, neighbor in adjacency.get(node, []):
                if neighbor in seen:
                    continue
                action = relation_action.get(relation)
                if action is None:
                    continue
                value = source if action > 0 else other[source]
                target_hop = node_hop[node] + 1
                messages.setdefault(neighbor, []).append((value, node_hop[node], target_hop))
        next_frontier = set()
        updates = []
        for node, message_rows in sorted(messages.items()):
            values = [row[0] for row in message_rows]
            unique = sorted(set(values))
            target_hops = [row[2] for row in message_rows]
            target_hop = min(target_hops)
            belief[node] = unique[0] if len(unique) == 1 else None
            node_hop[node] = target_hop
            max_hop = max(max_hop, target_hop)
            updates_beyond_2hop += int(target_hop > 2)
            seen.add(node)
            next_frontier.add(node)
            updates.append(
                {
                    "node": node,
                    "belief": belief[node],
                    "message_count": len(values),
                    "source_hops": sorted(set(row[1] for row in message_rows)),
                    "target_hop": target_hop,
                }
            )
        wave_log.append({"wave": wave_index + 1, "updates": updates})
        frontier = next_frontier
    return belief, {
        "waves": waves,
        "wave_log": wave_log,
        "max_hop": max_hop,
        "updates_beyond_2hop": updates_beyond_2hop,
    }


def 학습(stream: 한번흐름, waves: int = 2) -> Dict[str, Any]:
    edge_counts: Dict[Tuple[int, int, int], int] = {}
    adjacency: Dict[int, set[Tuple[int, int, int]]] = {}
    direct: Dict[int, int] = {}
    credit: Dict[int, int] = {}
    credited: set[Tuple[int, int, int]] = set()
    grammar_columns: Dict[int, set[int]] = {1: set(), 2: set(), 4: set()}
    action_literals: set[int] = set()
    hash_chain = "0" * 64
    duplicate_ids = 0
    seen_ids: set[str] = set()
    local_update_count = 0
    semantic_updates_before_document_end = 0
    frame_events = 0
    current_doc_id: Optional[str] = None
    current_doc_len = 0
    frame_buffer: List[int] = []

    def 국소신용시도(edge: Tuple[int, int, int], updates: List[Any]) -> None:
        nonlocal local_update_count
        if edge in credited:
            return
        left, relation, right = edge
        if left not in direct or right not in direct:
            return
        delta = 1 if direct[left] == direct[right] else -1
        credit[relation] = 포화(credit.get(relation, 0) + delta)
        credited.add(edge)
        local_update_count += 1
        updates.append(["credit", relation, delta, credit[relation]])

    for event in stream:
        frame_events += 1
        doc_id = str(event["doc_id"])
        frame_index = int(event["frame_index"])
        document_end = bool(event["document_end"])
        if frame_index == 0:
            if current_doc_id is not None:
                raise ValueError("앞 문서가 끝나기 전에 새 문서가 시작됨")
            current_doc_id = doc_id
            current_doc_len = int(event["doc_len"])
            frame_buffer = []
            if doc_id in seen_ids:
                duplicate_ids += 1
            seen_ids.add(doc_id)
        if current_doc_id != doc_id or frame_index != len(frame_buffer):
            raise ValueError("프레임 흐름 순서 불일치")
        frame_buffer.append(int(event["frame"]))
        before = 해시(상태요약(edge_counts, direct, credit, credited))
        updates: List[Any] = []
        if not document_end:
            # 문서끝(Y 포함)이 오기 전에는 의미상태를 절대 갱신하지 않는다.
            after = 해시(상태요약(edge_counts, direct, credit, credited))
            semantic_updates_before_document_end += int(before != after)
            hash_chain = hashlib.sha256(
                (hash_chain + 해시(event) + before + 해시(updates) + after).encode("utf-8")
            ).hexdigest()
            continue
        if len(frame_buffer) != current_doc_len:
            raise ValueError("문서끝 프레임 수 불일치")
        frames = list(frame_buffer)
        if len(frames) == 3:
            edge = (frames[0], frames[1], frames[2])
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
            adjacency.setdefault(edge[0], set()).add(edge)
            adjacency.setdefault(edge[2], set()).add(edge)
            credit.setdefault(edge[1], 0)
            updates.append(["edge", *edge, edge_counts[edge]])
            # 행동자국이 먼저 왔어도 관계가 도착한 바로 그 국소 자리에서 한 번 갱신한다.
            국소신용시도(edge, updates)
        elif len(frames) == 5:
            entity, A, Q, action_literal, Y = frames
            grammar_columns[1].add(A)
            grammar_columns[2].add(Q)
            grammar_columns[4].add(Y)
            action_literals.add(action_literal)
            old = direct.get(entity)
            if old is not None and old != action_literal:
                raise ValueError("한 참여자에서 행동답 충돌")
            direct[entity] = action_literal
            updates.append(["direct", entity, action_literal])
            # 현재 활성 참여자와 맞닿은 간선만 본다. 반대끝 direct가 생긴 순간 딱 한 번 신용을 준다.
            for edge in sorted(adjacency.get(entity, set())):
                국소신용시도(edge, updates)
        else:
            raise ValueError(f"알 수 없는 문서 길이 {len(frames)}")
        after = 해시(상태요약(edge_counts, direct, credit, credited))
        hash_chain = hashlib.sha256(
            (hash_chain + 해시(event) + before + 해시(updates) + after).encode("utf-8")
        ).hexdigest()
        current_doc_id = None
        current_doc_len = 0
        frame_buffer = []

    if current_doc_id is not None:
        raise ValueError("끝나지 않은 마지막 문서")

    if any(len(values) != 1 for values in grammar_columns.values()):
        raise ValueError("행동 문법열 불일치")
    if len(action_literals) != 2:
        raise ValueError("행동 literal 수 불일치")
    relation_action = {
        relation: (1 if value >= 신용문턱 else -1 if value <= -신용문턱 else None)
        for relation, value in credit.items()
    }
    unique_edges = sorted(edge_counts)
    belief, wave_audit = 두파동(unique_edges, direct, relation_action, waves=waves)
    checkpoint = {
        "format": "GLIM3_214B_LOCAL_RELATION_CREDIT_V1",
        "relation_action": {str(k): v for k, v in sorted(relation_action.items())},
        "credit": {str(k): v for k, v in sorted(credit.items())},
        "direct": {str(k): v for k, v in sorted(direct.items())},
        "belief": {str(k): v for k, v in sorted(belief.items())},
        "edges": [list(e) for e in unique_edges],
        "action_literals": sorted(action_literals),
        "grammar": {str(k): next(iter(v)) for k, v in grammar_columns.items()},
        "waves": waves,
    }
    audit = {
        "max_document_reads": max(stream.read_counts.values(), default=0),
        "max_frame_reads": max(stream.frame_read_counts.values(), default=0),
        "duplicate_doc_ids": duplicate_ids,
        "documents_read": len(stream.read_counts),
        "frame_events": frame_events,
        "semantic_updates_before_document_end": semantic_updates_before_document_end,
        "credited_edges": len(credited),
        "local_credit_updates": local_update_count,
        "hash_chain": hash_chain,
        "updates_beyond_2hop": wave_audit["updates_beyond_2hop"],
        "max_hop": wave_audit["max_hop"],
        "wave_count": len(wave_audit["wave_log"]),
        "wave_log": wave_audit["wave_log"],
        "integer_only_declared": True,
        "backprop_calls": 0,
        "test_updates": 0,
    }
    return {"checkpoint": checkpoint, "audit": audit}


def 점수(checkpoint: Dict[str, Any], test_public: Dict[str, Any], hidden: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    gold = {h["query_id"]: h for h in hidden}
    belief = {int(k): v for k, v in checkpoint["belief"].items()}
    rows = []
    for query in test_public["queries"]:
        h = gold[query["query_id"]]
        actual = belief.get(int(query["entity"]))
        rows.append(
            {
                "query_id": query["query_id"],
                "actual": actual,
                "expected": int(h["expected"]),
                "exact": actual == int(h["expected"]),
                "relation_pair_index": h["relation_pair_index"],
            }
        )
    combos = {tuple(r["relation_pair_index"]) for r in rows if r["exact"]}
    return {
        "queries": len(rows),
        "exact": sum(r["exact"] for r in rows),
        "accuracy": sum(r["exact"] for r in rows) / len(rows),
        "exact_combo_count": len(combos),
        "rows": rows,
    }


def 위상눈치_점수(
    checkpoint: Dict[str, Any],
    test_public: Dict[str, Any],
    hidden: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """관계신용 없이 공개 그래프의 자기쌍/쌍중복만 읽는 누출 감시 대조군."""
    gold = {h["query_id"]: h for h in hidden}
    direct = {int(k): int(v) for k, v in checkpoint["direct"].items()}
    action_literals = sorted(int(x) for x in checkpoint["action_literals"])
    other = {action_literals[0]: action_literals[1], action_literals[1]: action_literals[0]}
    adjacency: Dict[int, List[Tuple[int, int]]] = {}
    for left, relation, right in checkpoint["edges"]:
        left, relation, right = int(left), int(relation), int(right)
        adjacency.setdefault(left, []).append((relation, right))
        adjacency.setdefault(right, []).append((relation, left))
    recovered = []
    for query in test_public["queries"]:
        leaf = int(query["entity"])
        leaf_edges = adjacency.get(leaf, [])
        if len(leaf_edges) != 1:
            recovered.append({"query_id": query["query_id"], "status": "ABSTAIN"})
            continue
        rb, middle = leaf_edges[0]
        root_candidates = [
            (relation, node)
            for relation, node in adjacency.get(middle, [])
            if node != leaf and node in direct
        ]
        if len(root_candidates) != 1:
            recovered.append({"query_id": query["query_id"], "status": "ABSTAIN"})
            continue
        ra, root = root_candidates[0]
        recovered.append(
            {
                "query_id": query["query_id"],
                "status": "OK",
                "pair": (ra, rb),
                "root_literal": direct[root],
            }
        )
    pair_counts: Dict[Tuple[int, int], int] = {}
    for row in recovered:
        if row["status"] == "OK":
            pair_counts[row["pair"]] = pair_counts.get(row["pair"], 0) + 1
    rows = []
    for row in recovered:
        expected = int(gold[row["query_id"]]["expected"])
        if row["status"] != "OK":
            actual = None
        else:
            ra, rb = row["pair"]
            guessed_action = 1 if ra == rb else (-1 if pair_counts[row["pair"]] > 1 else 1)
            actual = row["root_literal"] if guessed_action > 0 else other[row["root_literal"]]
        rows.append(
            {
                "query_id": row["query_id"],
                "actual": actual,
                "expected": expected,
                "exact": actual == expected,
            }
        )
    return {
        "queries": len(rows),
        "exact": sum(r["exact"] for r in rows),
        "accuracy": sum(r["exact"] for r in rows) / len(rows),
        "pair_multiplicities": {f"{a}:{b}": n for (a, b), n in sorted(pair_counts.items())},
        "rows": rows,
    }


def 체크포인트_파동대조(base: Dict[str, Any], relation_action: Dict[int, Optional[int]], waves: int) -> Dict[str, Any]:
    direct = {int(k): int(v) for k, v in base["direct"].items()}
    edges = [tuple(int(x) for x in e) for e in base["edges"]]
    belief, _ = 두파동(edges, direct, relation_action, waves=waves)
    result = json.loads(json.dumps(base))
    result["belief"] = {str(k): v for k, v in sorted(belief.items())}
    result["relation_action"] = {str(k): v for k, v in sorted(relation_action.items())}
    result["waves"] = waves
    return result


def 배치_oracle(train_public: Dict[str, Any]) -> Dict[int, Optional[int]]:
    edges = []
    direct: Dict[int, int] = {}
    for doc in train_public["documents"]:
        frames = [int(x) for x in doc["frames"]]
        if len(frames) == 3:
            edges.append(tuple(frames))
        elif len(frames) == 5:
            direct[frames[0]] = frames[3]
    scores: Dict[int, int] = {}
    for left, relation, right in set(edges):
        if left in direct and right in direct:
            scores[relation] = scores.get(relation, 0) + (1 if direct[left] == direct[right] else -1)
    return {
        r: (1 if s >= 신용문턱 else -1 if s <= -신용문턱 else None)
        for r, s in scores.items()
    }


def 보상뒤섞기(train_public: Dict[str, Any], seed: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    result = json.loads(json.dumps(train_public))
    behavior_by_entity = {
        int(d["frames"][0]): d for d in result["documents"] if len(d["frames"]) == 5
    }
    relation_docs = [d for d in result["documents"] if len(d["frames"]) == 3]
    calibration_by_relation: Dict[int, List[int]] = {}
    for doc in relation_docs:
        left, relation, right = [int(x) for x in doc["frames"]]
        # 양끝 행동이 모두 있는 간선만 보정쌍이다. 시험 root의 답은 건드리지 않는다.
        if left in behavior_by_entity and right in behavior_by_entity:
            calibration_by_relation.setdefault(relation, []).append(right)
    selected_relations = sorted(calibration_by_relation)[:2]
    action_literals = sorted({int(d["frames"][3]) for d in behavior_by_entity.values()})
    if len(action_literals) != 2:
        raise ValueError("보상뒤섞기 행동 literal 불일치")
    other = {action_literals[0]: action_literals[1], action_literals[1]: action_literals[0]}
    changed_entities = []
    before_counts: Dict[str, Dict[str, int]] = {}
    after_counts: Dict[str, Dict[str, int]] = {}
    for relation in selected_relations:
        entities = sorted(set(calibration_by_relation[relation]))
        before_counts[str(relation)] = {
            str(lit): sum(int(behavior_by_entity[e]["frames"][3]) == lit for e in entities)
            for lit in action_literals
        }
        for entity in entities:
            doc = behavior_by_entity[entity]
            doc["frames"][3] = other[int(doc["frames"][3])]
            changed_entities.append(entity)
        after_counts[str(relation)] = {
            str(lit): sum(int(behavior_by_entity[e]["frames"][3]) == lit for e in entities)
            for lit in action_literals
        }
    audit = {
        "selected_relations": selected_relations,
        "changed_right_endpoints": len(changed_entities),
        "relationwise_counts_preserved": before_counts == after_counts,
        "test_root_entities_unchanged": all(
            int(d["frames"][3]) == int(next(x for x in train_public["documents"] if x["doc_id"] == d["doc_id"])["frames"][3])
            for d in result["documents"]
            if len(d["frames"]) == 5 and int(d["frames"][0]) not in set(changed_entities)
        ),
    }
    return result, audit


def bit_permute(value: int, permutation: Sequence[int]) -> int:
    bits = format(int(value), f"0{TOTAL_BITS}b")
    return int("".join(bits[i] for i in permutation), 2)


def transform_public(data: Dict[str, Any], permutation: Sequence[int]) -> Dict[str, Any]:
    result = json.loads(json.dumps(data))
    if "documents" in result:
        for doc in result["documents"]:
            doc["frames"] = [bit_permute(x, permutation) for x in doc["frames"]]
    if "queries" in result:
        for query in result["queries"]:
            query["entity"] = bit_permute(query["entity"], permutation)
    return result


def transform_hidden(hidden: Sequence[Dict[str, Any]], permutation: Sequence[int]) -> List[Dict[str, Any]]:
    rows = []
    for item in hidden:
        row = dict(item)
        row["expected"] = bit_permute(row["expected"], permutation)
        row["relation_pair"] = [bit_permute(x, permutation) for x in row["relation_pair"]]
        rows.append(row)
    return rows


def relation_table(checkpoint: Dict[str, Any]) -> Dict[int, Optional[int]]:
    return {int(k): v for k, v in checkpoint["relation_action"].items()}


def run_seed(seed: int, artifact_dir: Path) -> Dict[str, Any]:
    started = time.time()
    world = 독립세계(seed).만들기()
    train_sha = 해시(world["train_public"])
    hidden_commit = 해시({"test": world["test_public"], "hidden": world["test_hidden"], "gold": world["gold"]})

    stream = 한번흐름(world["train_public"]["documents"])
    learned = 학습(stream, waves=2)
    checkpoint = json.loads(안정_json(learned["checkpoint"]))
    checkpoint_serialization_exact = 해시(checkpoint) == 해시(learned["checkpoint"])
    checkpoint_before_test = 해시(checkpoint)
    main_score = 점수(checkpoint, world["test_public"], world["test_hidden"])
    checkpoint_unchanged_after_test = 해시(checkpoint) == checkpoint_before_test
    topology_only_score = 위상눈치_점수(
        checkpoint, world["test_public"], world["test_hidden"]
    )

    learned_actions = relation_table(checkpoint)
    gold_actions = {int(k): int(v) for k, v in world["gold"]["relation_action"].items()}
    oracle_actions = 배치_oracle(world["train_public"])
    relation_types = [int(x) for x in world["gold"]["relation_types"]]

    # 같은 raw 문서의 순서만 세 방식으로 바꿔 한 번통과 국소학습의 순서불변을 잰다.
    order_controls = {}
    source_documents = list(world["train_public"]["documents"])
    ordered_sets = {
        "relation_first": sorted(source_documents, key=lambda d: 0 if len(d["frames"]) == 3 else 1),
        "behavior_first": sorted(source_documents, key=lambda d: 0 if len(d["frames"]) == 5 else 1),
        "reshuffled": list(source_documents),
    }
    random.Random(seed + 313_131).shuffle(ordered_sets["reshuffled"])
    for order_name, documents in ordered_sets.items():
        order_learned = 학습(한번흐름(iter(documents)), waves=2)
        order_checkpoint = order_learned["checkpoint"]
        order_controls[order_name] = {
            "relation_action": {str(k): v for k, v in sorted(relation_table(order_checkpoint).items())},
            "score": 점수(order_checkpoint, world["test_public"], world["test_hidden"]),
            "max_document_reads": order_learned["audit"]["max_document_reads"],
            "max_frame_reads": order_learned["audit"]["max_frame_reads"],
        }

    direct_ckpt = 체크포인트_파동대조(checkpoint, learned_actions, waves=0)
    direct_score = 점수(direct_ckpt, world["test_public"], world["test_hidden"])
    one_hop_ckpt = 체크포인트_파동대조(checkpoint, learned_actions, waves=1)
    one_hop_score = 점수(one_hop_ckpt, world["test_public"], world["test_hidden"])
    frequency_scores = {}
    for constant_action in (1, -1):
        constant_actions = {r: constant_action for r in relation_types}
        frequency_scores[str(constant_action)] = 점수(
            체크포인트_파동대조(checkpoint, constant_actions, waves=2),
            world["test_public"],
            world["test_hidden"],
        )
    frequency_best = max(score["exact"] for score in frequency_scores.values())

    # 학습된 부호 중 +와 - 하나를 맞바꿔 관계종류-신용 결합을 끊는다.
    shuffled_actions = dict(learned_actions)
    positives = sorted(r for r, a in shuffled_actions.items() if a == 1)
    negatives = sorted(r for r, a in shuffled_actions.items() if a == -1)
    if positives and negatives:
        rp, rn = positives[0], negatives[0]
        shuffled_actions[rp], shuffled_actions[rn] = shuffled_actions[rn], shuffled_actions[rp]
    credit_shuffle_score = 점수(
        체크포인트_파동대조(checkpoint, shuffled_actions, waves=2),
        world["test_public"],
        world["test_hidden"],
    )

    reward_public, reward_shuffle_audit = 보상뒤섞기(world["train_public"], seed)
    reward_learned = 학습(한번흐름(reward_public["documents"]), waves=2)
    reward_shuffle_score = 점수(
        reward_learned["checkpoint"], world["test_public"], world["test_hidden"]
    )

    behavior_docs = [d for d in world["train_public"]["documents"] if len(d["frames"]) == 5]
    recent_literal = int(behavior_docs[-1]["frames"][3])
    recent_ckpt = json.loads(json.dumps(checkpoint))
    recent_ckpt["belief"] = {
        str(q["entity"]): recent_literal for q in world["test_public"]["queries"]
    }
    recent_score = 점수(recent_ckpt, world["test_public"], world["test_hidden"])

    permutation = list(range(TOTAL_BITS))
    random.Random(seed + 999_983).shuffle(permutation)
    perm_train = transform_public(world["train_public"], permutation)
    perm_test = transform_public(world["test_public"], permutation)
    perm_hidden = transform_hidden(world["test_hidden"], permutation)
    perm_learned = 학습(한번흐름(perm_train["documents"]), waves=2)
    perm_score = 점수(perm_learned["checkpoint"], perm_test, perm_hidden)
    perm_actions = relation_table(perm_learned["checkpoint"])
    expected_perm_actions = {bit_permute(r, permutation): a for r, a in learned_actions.items()}

    all_frames = [
        int(x)
        for doc in world["train_public"]["documents"]
        for x in doc["frames"]
    ] + [int(q["entity"]) for q in world["test_public"]["queries"]]
    roundtrip = 왕복검사(all_frames)
    integrity = world["integrity"]
    audit = learned["audit"]
    source_text = Path(__file__).read_text(encoding="utf-8").lower()
    forbidden_markers = (
        "import " + "torch",
        "." + "backward(",
        "torch" + ".optim",
        "optimizer" + ".step(",
    )
    forbidden_ops_absent = all(
        marker not in source_text for marker in forbidden_markers
    )

    no_score_gates = {
        "unique_doc_ids": integrity["unique_doc_ids"] == integrity["documents"],
        "all_16_combos_present": integrity["combos_covered"] == 16,
        "composition_balance_16_16": all(
            int(v) == 시험사슬수 // 2 for v in integrity["composition_counts"].values()
        ),
        "relation_support_equal": len(set(int(v) for v in integrity["relation_counts"].values())) == 1,
        "max_document_reads_one": audit["max_document_reads"] == 1,
        "max_frame_reads_one": audit["max_frame_reads"] == 1,
        "duplicate_doc_ids_zero": audit["duplicate_doc_ids"] == 0,
        "semantic_updates_before_document_end_zero": audit["semantic_updates_before_document_end"] == 0,
        "updates_beyond_2hop_zero": audit["updates_beyond_2hop"] == 0,
        "measured_max_hop_two": audit["max_hop"] == 2 and audit["wave_count"] == 2,
        "test_updates_zero": checkpoint_unchanged_after_test,
        "forbidden_gradient_ops_absent": forbidden_ops_absent,
        "reward_shuffle_marginals_preserved": reward_shuffle_audit["relationwise_counts_preserved"],
        "reward_shuffle_roots_unchanged": reward_shuffle_audit["test_root_entities_unchanged"],
        "checkpoint_serialization_exact": checkpoint_serialization_exact,
        "glim_roundtrip_exact": roundtrip["exact"],
    }
    science_gates = {
        "four_relation_actions_exact": all(learned_actions.get(r) == gold_actions[r] for r in relation_types),
        "local_equals_batch_oracle": all(learned_actions.get(r) == oracle_actions.get(r) for r in relation_types),
        "three_orderings_relation_table_exact": all(
            {int(k): v for k, v in row["relation_action"].items()} == learned_actions
            for row in order_controls.values()
        ),
        "three_orderings_test_exact": all(
            row["score"]["exact"] == 시험사슬수 for row in order_controls.values()
        ),
        "test_all_32_exact": main_score["exact"] == 시험사슬수,
        "all_16_combos_exact": main_score["exact_combo_count"] == 16,
        "unknown_relation_abstains": learned_actions.get(int(world["gold"]["unknown_relation"])) is None,
        "direct_control_fails": direct_score["exact"] < 시험사슬수,
        "one_hop_control_fails": one_hop_score["exact"] < 시험사슬수,
        "frequency_control_fails": frequency_best < 시험사슬수,
        "credit_shuffle_fails": credit_shuffle_score["exact"] < 시험사슬수,
        "reward_shuffle_fails": reward_shuffle_score["exact"] < 시험사슬수,
        "recent_control_fails": recent_score["exact"] < 시험사슬수,
        "topology_only_control_fails": topology_only_score["exact"] < 시험사슬수,
        "u58_accuracy_tied": perm_score["exact"] == main_score["exact"],
        "u58_relation_table_isomorphic": perm_actions == expected_perm_actions,
    }
    if not all(no_score_gates.values()):
        verdict = "GLIM3_214B_LOCAL_RELATION_CREDIT_NO_SCORE"
    elif all(science_gates.values()):
        verdict = "GLIM3_214B_LOCAL_RELATION_CREDIT_PASS"
    else:
        verdict = "GLIM3_214B_LOCAL_RELATION_CREDIT_VALID_FAIL__PRINCIPLE_STOP"

    result = {
        "experiment": 실험번호,
        "seed": seed,
        "verdict": verdict,
        "train_sha256": train_sha,
        "hidden_commitment_sha256": hidden_commit,
        "checkpoint_sha256": 해시(checkpoint),
        "integrity": integrity,
        "audit": audit,
        "learned_relation_action": {str(k): v for k, v in sorted(learned_actions.items())},
        "gold_relation_action": {str(k): v for k, v in sorted(gold_actions.items())},
        "batch_oracle_action": {str(k): v for k, v in sorted(oracle_actions.items())},
        "main": main_score,
        "controls": {
            "document_order": order_controls,
            "direct": direct_score,
            "one_hop": one_hop_score,
            "frequency_all_preserve": frequency_scores["1"],
            "frequency_all_flip": frequency_scores["-1"],
            "frequency_best_exact": frequency_best,
            "credit_shuffle": credit_shuffle_score,
            "reward_shuffle": reward_shuffle_score,
            "reward_shuffle_audit": reward_shuffle_audit,
            "recent": recent_score,
            "topology_only": topology_only_score,
            "u58_permutation": perm_score,
        },
        "no_score_gates": no_score_gates,
        "science_gates": science_gates,
        "roundtrip": roundtrip,
        "seconds": time.time() - started,
    }
    seed_dir = artifact_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "checkpoint.json").write_text(
        json.dumps(checkpoint, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (seed_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[SEED] {seed} {verdict} relation={sum(science_gates[k] for k in ('four_relation_actions_exact',))}/1 "
        f"test={main_score['exact']}/{시험사슬수} controls="
        f"{direct_score['exact']},{one_hop_score['exact']},{frequency_best},"
        f"{credit_shuffle_score['exact']},{reward_shuffle_score['exact']},{recent_score['exact']},"
        f"{topology_only_score['exact']}",
        flush=True,
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path(__file__).with_name("GLIM3_214B_ARTIFACTS"),
    )
    args = parser.parse_args()
    seeds = args.seed or list(공식씨앗)
    if args.profile:
        seeds = [21997]
        print("[PROFILE] 희생씨앗·공식판정 금지", flush=True)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(f"[{실험번호}] script_sha={script_sha} seeds={seeds}", flush=True)
    results = [run_seed(seed, args.artifact_dir) for seed in seeds]
    if args.profile:
        verdict = "PROFILE_NO_SCORE"
    elif any(r["verdict"] == "GLIM3_214B_LOCAL_RELATION_CREDIT_NO_SCORE" for r in results):
        verdict = "GLIM3_214B_LOCAL_RELATION_CREDIT_NO_SCORE"
    elif all(r["verdict"] == "GLIM3_214B_LOCAL_RELATION_CREDIT_PASS" for r in results):
        verdict = "GLIM3_214B_LOCAL_RELATION_CREDIT_PASS"
    else:
        verdict = "GLIM3_214B_LOCAL_RELATION_CREDIT_VALID_FAIL__PRINCIPLE_STOP"
    aggregate = {
        "experiment": 실험번호,
        "script_sha256": script_sha,
        "profile": args.profile,
        "seeds": seeds,
        "verdict": verdict,
        "seed_results": results,
        "official_percent_before": {"학습": 14, "추론": 41, "출력": 30},
        "official_percent_after_if_pass": {"학습": 17, "추론": 42, "출력": 30},
    }
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    path = args.artifact_dir / ("profile_results.json" if args.profile else "official_results.json")
    path.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)
    print(f"[RESULTS] {path}", flush=True)
    return 0 if args.profile or verdict.endswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
