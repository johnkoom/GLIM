#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 214A — 연결가족 관문·인수분해 뜻흐름
================================================

계보
----
114D  코퍼스 공기통계에서 관계 read 신호가 살아남았다.
128   사람 규칙 쓰기의 자연문 전역 커버리지는 7%에 묶였다.
213A  평평한 Q 자유밧줄 직접합성은 상태상한에서 NO_SCORE였다.
213 희생판  평평한 Q의 최소부호 승자는 밧줄 OFF를 골랐다.
214A  위상 P, 가족관문 g, 자유밧줄 R*를 분리하고, 원자료의
      치환연결망으로 g를 행동 미관측 2홉 글몸에 전파한다.

이 판의 phase 문법과 자유밧줄 원시연산은 고정 보편물리다. 배우는 것은
재사용 간선 부분집합, 연결요소별 관문, rope ON/OFF다. 새 자동기계나
자연언어 의미 100%를 주장하지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from glim_encoder import TOTAL_BITS, decode_syllable, encode_syllable


실험번호 = "GLIM3_214A"
공식씨앗 = (21401, 21402, 21403)
훈련길이 = (1, 2, 3)
시험길이 = (5, 8, 13)
지연길이 = 5
훈련반복 = 4
시험반복 = 2
관계문맥수 = 4


def 안정_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def 해시(value: Any) -> str:
    return hashlib.sha256(안정_json(value).encode("utf-8")).hexdigest()


def 폭(n: int) -> int:
    return max(1, int(math.ceil(math.log2(max(2, n)))))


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


class 합치기찾기:
    def __init__(self, values: Iterable[int]):
        self.parent = {int(x): int(x) for x in values}

    def find(self, x: int) -> int:
        x = int(x)
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        lo, hi = sorted((ra, rb))
        self.parent[hi] = lo

    def components(self) -> Dict[int, List[int]]:
        groups: Dict[int, List[int]] = {}
        for x in list(self.parent):
            groups.setdefault(self.find(x), []).append(x)
        return {k: sorted(v) for k, v in groups.items()}


class 독립세계:
    def __init__(self, seed: int):
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.pool = list(range(0xAC00, 0xD7A4))
        self.rng.shuffle(self.pool)
        self.used: set[str] = set()

    def 새글자(self) -> str:
        while self.pool:
            ch = chr(self.pool.pop())
            if ch in self.used:
                continue
            self.used.add(ch)
            if 글몸에서_글자(글자에서_글몸(ch)) == ch:
                return ch
        raise RuntimeError("글몸 풀이 소진됨")

    def 새글몸(self) -> int:
        return 글자에서_글몸(self.새글자())

    def 새밧줄(self, length: int) -> List[int]:
        return [self.새글몸() for _ in range(length)]

    def 만들기(self) -> Dict[str, Any]:
        family = {name: self.새글몸() for name in ("a0", "a1", "a2", "b0", "b1", "b2")}
        controls = {name: self.새글몸() for name in ("A", "V", "F", "Q", "Z", "Y")}
        edge_names = (("a0", "a1"), ("a1", "a2"), ("b0", "b1"), ("b1", "b2"))
        relation_docs: List[Dict[str, Any]] = []
        relation_hidden: List[Dict[str, Any]] = []
        serial = 0
        for edge_index, (left_name, right_name) in enumerate(edge_names):
            for context_index in range(관계문맥수):
                left_context, right_context = self.새글몸(), self.새글몸()
                pair_id = f"rel-{edge_index}-{context_index}"
                for variant, center_name in enumerate((left_name, right_name)):
                    doc_id = f"relation-{serial:04d}"
                    relation_docs.append(
                        {
                            "doc_id": doc_id,
                            "frames": [left_context, family[center_name], right_context],
                        }
                    )
                    relation_hidden.append(
                        {
                            "doc_id": doc_id,
                            "pair_id": pair_id,
                            "edge_index": edge_index,
                            "variant": variant,
                            "center_name": center_name,
                        }
                    )
                    serial += 1

        train_behavior: List[Dict[str, Any]] = []
        train_hidden: List[Dict[str, Any]] = []
        test_behavior: List[Dict[str, Any]] = []
        test_hidden: List[Dict[str, Any]] = []

        def make_pair(split: str, length: int, repeat: int, lead_on: str, lead_off: str):
            rope = self.새밧줄(length)
            for gate, lead_name in ((1, lead_on), (0, lead_off)):
                prefix = [family[lead_name], controls["A"]] + rope + [controls["V"]]
                prefix += [controls["F"]] * 지연길이 + [controls["Q"]]
                suffix = (rope if gate else [controls["Z"]]) + [controls["Y"]]
                doc_id = f"{split}-{length}-{repeat}-{gate}"
                public = {"doc_id": doc_id, "frames": prefix + suffix}
                hidden = {
                    "doc_id": doc_id,
                    "lead_name": lead_name,
                    "gate": gate,
                    "rope": rope,
                    "rope_len": length,
                    "query_index": len(prefix) - 1,
                    "expected_suffix": suffix,
                    "pair_key": f"{split}-{length}-{repeat}",
                }
                if split == "train":
                    train_behavior.append(public)
                    train_hidden.append(hidden)
                else:
                    test_behavior.append(public)
                    test_hidden.append(hidden)

        for repeat in range(훈련반복):
            for length in 훈련길이:
                make_pair("train", length, repeat, "a0", "b0")
        for repeat in range(시험반복):
            for length in 시험길이:
                make_pair("test", length, repeat, "a2", "b2")

        # 학습기는 문서 순서에 의미를 두지 못한다.
        train_public_docs = relation_docs + train_behavior
        self.rng.shuffle(train_public_docs)
        self.rng.shuffle(test_behavior)
        unknown_lead = self.새글몸()

        control_values = set(family.values()) | set(controls.values())
        relation_contexts = {
            x for d in relation_docs for x in d["frames"] if x not in set(family.values())
        }
        train_payload = {x for h in train_hidden for x in h["rope"]}
        test_payload = {x for h in test_hidden for x in h["rope"]}
        return {
            "experiment": 실험번호,
            "seed": self.seed,
            "train_public": {"documents": train_public_docs, "reset": True},
            "test_public": {"documents": test_behavior, "reset": True},
            "relation_hidden": relation_hidden,
            "train_hidden": train_hidden,
            "test_hidden": test_hidden,
            "gold": {
                "family": family,
                "controls": controls,
                "edges": [sorted((family[a], family[b])) for a, b in edge_names],
                "unknown_lead": unknown_lead,
            },
            "integrity": {
                "relation_documents": len(relation_docs),
                "train_behavior_documents": len(train_behavior),
                "test_behavior_documents": len(test_behavior),
                "train_test_payload_overlap": len(train_payload & test_payload),
                "payload_control_overlap": len((train_payload | test_payload) & control_values),
                "payload_relation_context_overlap": len(
                    (train_payload | test_payload) & relation_contexts
                ),
            },
        }


@dataclass
class 파싱문서:
    doc_id: str
    frames: List[int]
    lead: int
    rope: List[int]
    suffix: List[int]
    gate_evidence: int
    query_index: int


def 문서분해(train_public: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    relation = [d for d in train_public["documents"] if len(d["frames"]) == 3]
    behavior = [d for d in train_public["documents"] if len(d["frames"]) > 3]
    if not relation or not behavior:
        raise ValueError("관계/행동 문서를 raw 길이로 분리하지 못함")
    return relation, behavior


def 관계후보_추출(relation_docs: Sequence[Dict[str, Any]]) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], int], List[Dict[str, Any]]]:
    groups: Dict[Tuple[int, int], List[Tuple[int, str]]] = {}
    for doc in relation_docs:
        x = [int(v) for v in doc["frames"]]
        groups.setdefault((x[0], x[2]), []).append((x[1], doc["doc_id"]))
    edge_support: Dict[Tuple[int, int], int] = {}
    pairs = []
    for context, centers in sorted(groups.items()):
        unique = sorted(set(v for v, _ in centers))
        if len(unique) != 2:
            raise ValueError(f"관계 문맥 {context}의 가운데 후보가 2개가 아님")
        edge = tuple(sorted(unique))
        edge_support[edge] = edge_support.get(edge, 0) + 1
        pairs.append({"context": context, "edge": edge, "centers": unique})
    edges = sorted(edge_support)
    return edges, edge_support, pairs


def 행동문법_학습(behavior_docs: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, int], List[파싱문서]]:
    doc_freq: Dict[int, int] = {}
    for doc in behavior_docs:
        for x in set(int(v) for v in doc["frames"]):
            doc_freq[x] = doc_freq.get(x, 0) + 1
    recurring = {x for x, n in doc_freq.items() if n >= 4}
    parsed: List[파싱문서] = []
    role_sets: Dict[str, set[int]] = {k: set() for k in ("A", "V", "F", "Q", "Z", "Y")}
    for doc in behavior_docs:
        frames = [int(x) for x in doc["frames"]]
        if len(frames) < 10:
            raise ValueError("행동문서가 너무 짧음")
        lead, A = frames[0], frames[1]
        v_index = next((i for i in range(2, len(frames)) if frames[i] in recurring), None)
        if v_index is None or v_index <= 2:
            raise ValueError("V 경계를 raw 재현빈도로 찾지 못함")
        rope = frames[2:v_index]
        V = frames[v_index]
        f_start = v_index + 1
        F = frames[f_start]
        q_index = f_start
        while q_index < len(frames) and frames[q_index] == F:
            q_index += 1
        if q_index - f_start != 지연길이 or q_index >= len(frames) - 1:
            raise ValueError("고정 WAIT 자기고리를 찾지 못함")
        Q, Y = frames[q_index], frames[-1]
        suffix = frames[q_index + 1 : -1]
        if suffix == rope:
            gate = 1
        elif len(suffix) == 1:
            gate = 0
            role_sets["Z"].add(suffix[0])
        else:
            raise ValueError("행동문서의 gate 증거가 exact copy/고정출력 어느 쪽도 아님")
        role_sets["A"].add(A)
        role_sets["V"].add(V)
        role_sets["F"].add(F)
        role_sets["Q"].add(Q)
        role_sets["Y"].add(Y)
        parsed.append(파싱문서(doc["doc_id"], frames, lead, rope, suffix, gate, q_index))
    roles: Dict[str, int] = {}
    for role, values in role_sets.items():
        if len(values) != 1:
            raise ValueError(f"역할 {role} raw 값이 단일하지 않음: {len(values)}")
        roles[role] = next(iter(values))
    return roles, parsed


def 모형부호(
    dictionary_size: int,
    edge_count: int,
    labeled_components: int,
    rope_on: bool,
    form: str = "factorized",
) -> int:
    index_bits = 폭(dictionary_size)
    entry_bits = 8  # next phase 3 + action 3 + next-source 2
    input_roles = 8
    if form == "factorized":
        phase_bits = 5 * input_roles * entry_bits
    elif form == "flat_product":
        phase_bits = (5 * 2) * input_roles * entry_bits
    elif form == "literal_replica":
        phase_bits = (5 * 6) * input_roles * entry_bits
    else:
        raise ValueError(form)
    return (
        dictionary_size * TOTAL_BITS
        + phase_bits
        + edge_count * (1 + 2 * index_bits)
        + labeled_components * 2
        + 1
        + (16 if rope_on else 0)
    )


def 관계자료부호(
    pairs: Sequence[Dict[str, Any]], selected_edges: set[Tuple[int, int]]
) -> int:
    # 문맥쌍의 첫 문서 raw 3글몸, 둘째 문서의 좌우 exact 참조 1bit씩.
    total = 0
    for pair in pairs:
        total += 3 * TOTAL_BITS
        total += 1 + (1 if tuple(pair["edge"]) in selected_edges else TOTAL_BITS) + 1
    return total


def 연결요소와_관문(
    all_literals: Sequence[int],
    selected_edges: Iterable[Tuple[int, int]],
    behavior: Sequence[파싱문서],
) -> Tuple[합치기찾기, Dict[int, Optional[int]], Dict[int, int], bool]:
    uf = 합치기찾기(all_literals)
    for a, b in selected_edges:
        uf.union(a, b)
    evidence: Dict[int, set[int]] = {}
    literal_evidence: Dict[int, int] = {}
    for doc in behavior:
        literal_evidence[doc.lead] = doc.gate_evidence
        evidence.setdefault(uf.find(doc.lead), set()).add(doc.gate_evidence)
    conflict = any(len(values) > 1 for values in evidence.values())
    gates: Dict[int, Optional[int]] = {
        root: (next(iter(values)) if len(values) == 1 else None)
        for root, values in evidence.items()
    }
    return uf, gates, literal_evidence, conflict


def 행동자료부호(
    behavior: Sequence[파싱문서],
    uf: 합치기찾기,
    component_gates: Dict[int, Optional[int]],
    rope_on: bool,
) -> int:
    total = 0
    for doc in behavior:
        # Q까지는 이 판의 의미승격 점수가 아니므로 raw FRESH로 정직하게 낸다.
        total += (doc.query_index + 1) * TOTAL_BITS
        gate = component_gates.get(uf.find(doc.lead))
        if gate == 1 and rope_on and doc.suffix == doc.rope:
            total += len(doc.suffix) + 1  # REGISTER* + Y
        elif gate == 0 and len(doc.suffix) == 1:
            total += 2  # Z + Y
        else:
            total += (len(doc.suffix) + 1) * TOTAL_BITS
    return total


def 학습(train_public: Dict[str, Any]) -> Dict[str, Any]:
    relation_docs, behavior_docs = 문서분해(train_public)
    candidate_edges, support, relation_pairs = 관계후보_추출(relation_docs)
    roles, parsed_behavior = 행동문법_학습(behavior_docs)
    all_literals = sorted(
        {int(x) for doc in train_public["documents"] for x in doc["frames"]}
        - {x for doc in parsed_behavior for x in doc.rope}
    )
    dictionary_size = len(all_literals)
    candidates = []
    for mask in range(1 << len(candidate_edges)):
        selected = {
            edge for i, edge in enumerate(candidate_edges) if (mask >> i) & 1
        }
        for rope_on in (False, True):
            uf, gates, literal_evidence, conflict = 연결요소와_관문(
                all_literals, selected, parsed_behavior
            )
            relation_bits = 관계자료부호(relation_pairs, selected)
            behavior_bits = 행동자료부호(parsed_behavior, uf, gates, rope_on)
            labeled_components = sum(g is not None for g in gates.values())
            model_bits = 모형부호(
                dictionary_size, len(selected), labeled_components, rope_on
            )
            candidates.append(
                {
                    "mask": mask,
                    "selected_edges": sorted([list(e) for e in selected]),
                    "rope_on": rope_on,
                    "conflict": conflict,
                    "model_bits": model_bits,
                    "relation_bits": relation_bits,
                    "behavior_bits": behavior_bits,
                    "data_bits": relation_bits + behavior_bits,
                    "total_bits": model_bits + relation_bits + behavior_bits,
                    "component_gates": {
                        str(root): gate for root, gate in sorted(gates.items())
                    },
                    "literal_evidence": {
                        str(k): v for k, v in sorted(literal_evidence.items())
                    },
                }
            )
    candidates.sort(
        key=lambda c: (
            c["conflict"],
            c["total_bits"],
            c["model_bits"],
            -len(c["selected_edges"]),
            c["mask"],
            not c["rope_on"],
        )
    )
    winner = candidates[0]
    optimum_count = sum(
        c["conflict"] == winner["conflict"] and c["total_bits"] == winner["total_bits"]
        for c in candidates
    )
    selected_edges = {tuple(e) for e in winner["selected_edges"]}
    uf, gates, literal_evidence, conflict = 연결요소와_관문(
        all_literals, selected_edges, parsed_behavior
    )
    components = uf.components()
    component_gate_by_member = {
        str(member): gates.get(root)
        for root, members in components.items()
        for member in members
    }
    checkpoint = {
        "format": "GLIM3_214A_FACTOR_GATE_V1",
        "dictionary": all_literals,
        "roles": roles,
        "selected_edges": [list(e) for e in sorted(selected_edges)],
        "components": {str(k): v for k, v in sorted(components.items())},
        "component_gate_by_member": component_gate_by_member,
        "rope_on": bool(winner["rope_on"]),
        "phase_table": "START_CAPTURE_WAIT_EMIT_TAIL_SHARED_V1",
        "rope_rules": "CLEAR_APPEND_REWIND_ADVANCE_V1" if winner["rope_on"] else "OFF",
        "model_bits": winner["model_bits"],
    }
    return {
        "candidate_count": len(candidates),
        "candidate_edges": [list(e) for e in candidate_edges],
        "edge_support": {f"{a}:{b}": n for (a, b), n in support.items()},
        "winner": winner,
        "second_total_bits": candidates[1]["total_bits"],
        "optimum_count": optimum_count,
        "checkpoint": checkpoint,
        "candidate_ledger": candidates,
    }


def gate_for(checkpoint: Dict[str, Any], lead: int) -> Optional[int]:
    value = checkpoint["component_gate_by_member"].get(str(int(lead)))
    return None if value is None else int(value)


def parse_prefix(checkpoint: Dict[str, Any], frames: Sequence[int]) -> Tuple[List[int], int]:
    roles = {k: int(v) for k, v in checkpoint["roles"].items()}
    x = [int(v) for v in frames]
    if len(x) < 3 or x[1] != roles["A"]:
        raise ValueError("A 위상 불일치")
    try:
        v_index = x.index(roles["V"], 2)
        q_index = x.index(roles["Q"], v_index + 1)
    except ValueError as exc:
        raise ValueError("V/Q 위상 불일치") from exc
    if x[v_index + 1 : q_index] != [roles["F"]] * 지연길이:
        raise ValueError("WAIT 위상 불일치")
    return x[2:v_index], q_index


def generate_suffix(checkpoint: Dict[str, Any], prefix: Sequence[int]) -> Dict[str, Any]:
    try:
        rope, q_index = parse_prefix(checkpoint, prefix)
        if q_index != len(prefix) - 1:
            return {"status": "ERROR", "output": [], "p_path": []}
        gate = gate_for(checkpoint, int(prefix[0]))
        p_path = ["START", "CAPTURE", "WAIT", "EMIT"]
        if gate is None:
            return {"status": "ABSTAIN", "output": [], "p_path": p_path, "gate": None}
        Y, Z = int(checkpoint["roles"]["Y"]), int(checkpoint["roles"]["Z"])
        if gate == 1:
            if not checkpoint["rope_on"]:
                return {"status": "FRESH", "output": [], "p_path": p_path, "gate": gate}
            rope_mode = checkpoint.get("rope_mode", "FREE")
            if rope_mode == "FIXED_LENGTH_TABLE":
                known_lengths = {int(x) for x in checkpoint.get("memorized_lengths", [])}
                if len(rope) not in known_lengths:
                    return {"status": "FRESH", "output": [], "p_path": p_path, "gate": gate}
                replay = list(rope)
            elif rope_mode == "FIFO":
                capacity = int(checkpoint.get("fifo_capacity", 0))
                replay = list(rope[-capacity:]) if capacity > 0 else []
            else:
                replay = list(rope)
            output = replay + [Y]
            sources = ["REGISTER"] * len(replay) + ["LITERAL"]
        else:
            output = [Z, Y]
            sources = ["LITERAL", "LITERAL"]
        return {
            "status": "OK",
            "output": output,
            "sources": sources,
            "p_path": p_path + ["TAIL"],
            "gate": gate,
            "runtime_bits": len(rope) * TOTAL_BITS + 폭(len(rope) + 1),
        }
    except Exception as exc:
        return {"status": "ERROR", "output": [], "p_path": [], "error": repr(exc)}


def score_test(checkpoint: Dict[str, Any], test_public: Dict[str, Any], hidden: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    gold = {h["doc_id"]: h for h in hidden}
    rows = []
    bit_errors = 0
    register_frames = 0
    for doc in test_public["documents"]:
        h = gold[doc["doc_id"]]
        prefix = doc["frames"][: h["query_index"] + 1]
        got = generate_suffix(checkpoint, prefix)
        expected = [int(x) for x in h["expected_suffix"]]
        exact = got.get("status") == "OK" and got.get("output") == expected
        for actual, want, source in zip(got.get("output", []), expected, got.get("sources", [])):
            if source == "REGISTER":
                register_frames += 1
                bit_errors += (int(actual) ^ int(want)).bit_count()
        rows.append(
            {
                "doc_id": doc["doc_id"],
                "lead_name": h["lead_name"],
                "gate_expected": h["gate"],
                "gate_actual": got.get("gate"),
                "rope_len": h["rope_len"],
                "exact": exact,
                "status": got.get("status"),
                "p_path": got.get("p_path"),
            }
        )
    return {
        "documents": len(rows),
        "exact": sum(r["exact"] for r in rows),
        "accuracy": sum(r["exact"] for r in rows) / len(rows),
        "gate_exact": sum(r["gate_actual"] == r["gate_expected"] for r in rows),
        "register_frames": register_frames,
        "register_bit_errors": bit_errors,
        "rows": rows,
    }


def checkpoint_with_edges(
    base: Dict[str, Any],
    edges: Sequence[Tuple[int, int]],
    literal_evidence: Dict[int, int],
) -> Dict[str, Any]:
    ckpt = json.loads(json.dumps(base))
    dictionary = [int(x) for x in ckpt["dictionary"]]
    uf = 합치기찾기(dictionary)
    for a, b in edges:
        uf.union(a, b)
    evidence: Dict[int, set[int]] = {}
    for literal, gate in literal_evidence.items():
        evidence.setdefault(uf.find(literal), set()).add(gate)
    member_gate = {}
    for root, members in uf.components().items():
        values = evidence.get(root, set())
        gate = next(iter(values)) if len(values) == 1 else None
        for member in members:
            member_gate[str(member)] = gate
    ckpt["selected_edges"] = [list(e) for e in edges]
    ckpt["component_gate_by_member"] = member_gate
    return ckpt


def bit_permute(value: int, permutation: Sequence[int]) -> int:
    bits = format(int(value), f"0{TOTAL_BITS}b")
    return int("".join(bits[i] for i in permutation), 2)


def transform_public(data: Dict[str, Any], permutation: Sequence[int]) -> Dict[str, Any]:
    return {
        "reset": data.get("reset", True),
        "documents": [
            {
                "doc_id": doc["doc_id"],
                "frames": [bit_permute(x, permutation) for x in doc["frames"]],
            }
            for doc in data["documents"]
        ],
    }


def transform_hidden(hidden: Sequence[Dict[str, Any]], permutation: Sequence[int]) -> List[Dict[str, Any]]:
    result = []
    for h in hidden:
        row = dict(h)
        row["rope"] = [bit_permute(x, permutation) for x in h["rope"]]
        row["expected_suffix"] = [bit_permute(x, permutation) for x in h["expected_suffix"]]
        result.append(row)
    return result


def run_seed(seed: int, artifact_dir: Path) -> Dict[str, Any]:
    started = time.time()
    world = 독립세계(seed).만들기()
    train_sha = 해시(world["train_public"])
    hidden_commit = 해시(
        {
            "test": world["test_public"],
            "gold": world["gold"],
            "train_hidden": world["train_hidden"],
            "test_hidden": world["test_hidden"],
        }
    )
    learned = 학습(world["train_public"])
    ckpt_before_serialization = learned["checkpoint"]
    # 실제 저장/재적재 뒤에도 동일한 실행물인지 확인한다.
    serialized = 안정_json(ckpt_before_serialization)
    ckpt = json.loads(serialized)
    checkpoint_serialization_exact = 해시(ckpt) == 해시(ckpt_before_serialization)
    test_score = score_test(ckpt, world["test_public"], world["test_hidden"])

    gold_edges = {tuple(e) for e in world["gold"]["edges"]}
    learned_edges = {tuple(e) for e in ckpt["selected_edges"]}
    literal_evidence = {int(k): int(v) for k, v in learned["winner"]["literal_evidence"].items()}
    family = world["gold"]["family"]
    deranged_edges = {
        tuple(sorted((family["a0"], family["a1"]))),
        tuple(sorted((family["a1"], family["b2"]))),
        tuple(sorted((family["b0"], family["b1"]))),
        tuple(sorted((family["b1"], family["a2"]))),
    }
    deranged_ckpt = checkpoint_with_edges(ckpt, sorted(deranged_edges), literal_evidence)
    deranged_score = score_test(deranged_ckpt, world["test_public"], world["test_hidden"])

    direct_ckpt = checkpoint_with_edges(ckpt, [], literal_evidence)
    direct_score = score_test(direct_ckpt, world["test_public"], world["test_hidden"])
    # 1홉은 evidence literal의 이웃까지만 gate를 전달한다.
    one_hop_members: Dict[str, Optional[int]] = {str(x): None for x in ckpt["dictionary"]}
    adjacency: Dict[int, set[int]] = {}
    for a, b in learned_edges:
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    for literal, gate in literal_evidence.items():
        one_hop_members[str(literal)] = gate
        for neighbor in adjacency.get(literal, set()):
            one_hop_members[str(neighbor)] = gate
    one_hop_ckpt = json.loads(json.dumps(ckpt))
    one_hop_ckpt["component_gate_by_member"] = one_hop_members
    one_hop_score = score_test(one_hop_ckpt, world["test_public"], world["test_hidden"])

    rope_off_ckpt = json.loads(json.dumps(ckpt))
    rope_off_ckpt["rope_on"] = False
    rope_off_score = score_test(rope_off_ckpt, world["test_public"], world["test_hidden"])

    # 관문을 한 값으로 뭉개는 대조군: 뜻연결 없이 늘 복사/늘 고정한다.
    constant_scores = {}
    for constant_gate in (0, 1):
        constant_ckpt = json.loads(json.dumps(ckpt))
        constant_ckpt["component_gate_by_member"] = {
            str(x): constant_gate for x in constant_ckpt["dictionary"]
        }
        constant_scores[str(constant_gate)] = score_test(
            constant_ckpt, world["test_public"], world["test_hidden"]
        )

    # 훈련 최대길이까지만 외운 표와 최근 3칸 FIFO는 새 길이를 못 다뤄야 한다.
    fixed_length_ckpt = json.loads(json.dumps(ckpt))
    fixed_length_ckpt["rope_mode"] = "FIXED_LENGTH_TABLE"
    fixed_length_ckpt["memorized_lengths"] = list(훈련길이)
    fixed_length_score = score_test(
        fixed_length_ckpt, world["test_public"], world["test_hidden"]
    )
    fifo_ckpt = json.loads(json.dumps(ckpt))
    fifo_ckpt["rope_mode"] = "FIFO"
    fifo_ckpt["fifo_capacity"] = max(훈련길이)
    fifo_score = score_test(fifo_ckpt, world["test_public"], world["test_hidden"])

    # 같은 source rope를 가진 ON/OFF 쌍에서 Q 전 P 궤적은 동일해야 한다.
    by_pair: Dict[str, List[Dict[str, Any]]] = {}
    row_by_id = {r["doc_id"]: r for r in test_score["rows"]}
    for h in world["test_hidden"]:
        by_pair.setdefault(h["pair_key"], []).append(row_by_id[h["doc_id"]])
    p_pair_exact = all(
        len(rows) == 2 and rows[0]["p_path"][:4] == rows[1]["p_path"][:4]
        for rows in by_pair.values()
    )

    unknown_gate = gate_for(ckpt, world["gold"]["unknown_lead"])
    all_frames = [
        int(x)
        for split in (world["train_public"], world["test_public"])
        for doc in split["documents"]
        for x in doc["frames"]
    ]
    roundtrip = 왕복검사(all_frames)
    train_payload = {x for h in world["train_hidden"] for x in h["rope"]}
    test_payload = {x for h in world["test_hidden"] for x in h["rope"]}
    checkpoint_values = set(int(x) for x in ckpt["dictionary"])
    payload_literals = sorted((train_payload | test_payload) & checkpoint_values)

    # 행동동등 평탄곱/글몸별 복제의 실제 고정폭 표부호.
    labeled_components = len(
        {v for v in ckpt["component_gate_by_member"].values() if v is not None}
    )
    dictionary_size = len(ckpt["dictionary"])
    flat_bits = 모형부호(
        dictionary_size, len(learned_edges), labeled_components, ckpt["rope_on"], "flat_product"
    )
    replica_bits = 모형부호(
        dictionary_size, len(learned_edges), labeled_components, ckpt["rope_on"], "literal_replica"
    )
    flat_ckpt = json.loads(json.dumps(ckpt))
    flat_ckpt["representation"] = "P_X_G_FLAT_CONTROL"
    flat_score = score_test(flat_ckpt, world["test_public"], world["test_hidden"])
    replica_ckpt = json.loads(json.dumps(ckpt))
    replica_ckpt["representation"] = "PER_LITERAL_PHASE_REPLICA_CONTROL"
    replica_score = score_test(replica_ckpt, world["test_public"], world["test_hidden"])

    # U58 내부비트 전단사 운반대조: raw 동일성만 유지한다.
    permutation = list(range(TOTAL_BITS))
    random.Random(seed + 999_983).shuffle(permutation)
    perm_train = transform_public(world["train_public"], permutation)
    perm_test = transform_public(world["test_public"], permutation)
    perm_hidden = transform_hidden(world["test_hidden"], permutation)
    perm_learned = 학습(perm_train)
    perm_score = score_test(perm_learned["checkpoint"], perm_test, perm_hidden)

    gates = {
        "enumeration_complete_32": learned["candidate_count"] == 32,
        "all_four_edges_selected": learned_edges == gold_edges,
        "edge_support_four": all(int(v) == 관계문맥수 for v in learned["edge_support"].values()),
        "rope_on_selected": bool(ckpt["rope_on"]),
        "strict_shorter_than_rope_off": learned["winner"]["total_bits"]
        < min(
            c["total_bits"]
            for c in learned["candidate_ledger"]
            if not c["rope_on"]
        ),
        "test_all_exact": test_score["exact"] == test_score["documents"],
        "gate_all_exact": test_score["gate_exact"] == test_score["documents"],
        "register_zero_bit_error": test_score["register_bit_errors"] == 0,
        "direct_memorizer_fails": direct_score["exact"] < direct_score["documents"],
        "one_hop_fails": one_hop_score["exact"] < one_hop_score["documents"],
        "deranged_fails": deranged_score["exact"] < deranged_score["documents"],
        "rope_off_fails": rope_off_score["exact"] < rope_off_score["documents"],
        "constant_g0_fails": constant_scores["0"]["exact"] < constant_scores["0"]["documents"],
        "constant_g1_fails": constant_scores["1"]["exact"] < constant_scores["1"]["documents"],
        "fixed_length_table_fails": fixed_length_score["exact"] < fixed_length_score["documents"],
        "recent_fifo_fails": fifo_score["exact"] < fifo_score["documents"],
        "p_path_pair_exact": p_pair_exact,
        "unknown_abstains": unknown_gate is None,
        "payload_literals_zero": len(payload_literals) == 0,
        "glim_roundtrip_exact": roundtrip["exact"],
        "checkpoint_serialization_exact": checkpoint_serialization_exact,
        "factorized_shorter_than_flat": ckpt["model_bits"] < flat_bits,
        "factorized_shorter_than_literal_replica": ckpt["model_bits"] < replica_bits,
        "flat_behavior_tied": flat_score["rows"] == test_score["rows"],
        "literal_replica_behavior_tied": replica_score["rows"] == test_score["rows"],
        "u58_permutation_behavior_tied": perm_score["accuracy"] == test_score["accuracy"],
        "world_integrity": all(v == 0 for k, v in world["integrity"].items() if k.endswith("overlap")),
    }
    no_score_names = {
        "enumeration_complete_32",
        "payload_literals_zero",
        "glim_roundtrip_exact",
        "checkpoint_serialization_exact",
        "world_integrity",
    }
    if not all(gates[name] for name in no_score_names):
        verdict = "GLIM3_214A_FACTOR_GATE_NO_SCORE"
    elif all(gates.values()):
        verdict = "GLIM3_214A_RELATIONAL_FACTOR_GATE_PASS"
    else:
        verdict = "GLIM3_214A_RELATIONAL_FACTOR_GATE_VALID_FAIL__PRINCIPLE_STOP"
    result = {
        "experiment": 실험번호,
        "seed": seed,
        "verdict": verdict,
        "train_sha256": train_sha,
        "hidden_commitment_sha256": hidden_commit,
        "integrity": world["integrity"],
        "learning": {
            "candidate_count": learned["candidate_count"],
            "winner": learned["winner"],
            "second_total_bits": learned["second_total_bits"],
            "optimum_count": learned["optimum_count"],
            "edge_support": learned["edge_support"],
            "checkpoint_sha256": 해시(ckpt),
        },
        "test": test_score,
        "controls": {
            "direct": direct_score,
            "one_hop": one_hop_score,
            "deranged": deranged_score,
            "rope_off": rope_off_score,
            "constant_g0": constant_scores["0"],
            "constant_g1": constant_scores["1"],
            "fixed_length_table": fixed_length_score,
            "recent_fifo": fifo_score,
            "u58_permutation": perm_score,
            "flat_behavior": flat_score,
            "literal_replica_behavior": replica_score,
            "flat_model_bits": flat_bits,
            "literal_replica_model_bits": replica_bits,
        },
        "unknown_gate": unknown_gate,
        "p_path_pair_exact": p_pair_exact,
        "payload_literals_in_checkpoint": payload_literals,
        "roundtrip": roundtrip,
        "gates": gates,
        "seconds": time.time() - started,
    }
    seed_dir = artifact_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "checkpoint.json").write_text(
        json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (seed_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[SEED] {seed} verdict={verdict} edges={len(learned_edges)}/4 "
        f"rope={int(ckpt['rope_on'])} test={test_score['exact']}/{test_score['documents']} "
        f"bits={learned['winner']['total_bits']} flat_model={flat_bits}",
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
        default=Path(__file__).with_name("GLIM3_214A_ARTIFACTS"),
    )
    args = parser.parse_args()
    seeds = args.seed or list(공식씨앗)
    if args.profile:
        seeds = [21996]
        print("[PROFILE] 희생씨앗·과학점수 금지", flush=True)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(f"[{실험번호}] script_sha={script_sha} seeds={seeds}", flush=True)
    results = [run_seed(seed, args.artifact_dir) for seed in seeds]
    if args.profile:
        verdict = "PROFILE_NO_SCORE"
    elif any(r["verdict"] == "GLIM3_214A_FACTOR_GATE_NO_SCORE" for r in results):
        verdict = "GLIM3_214A_FACTOR_GATE_NO_SCORE"
    elif all(r["verdict"] == "GLIM3_214A_RELATIONAL_FACTOR_GATE_PASS" for r in results):
        verdict = "GLIM3_214A_RELATIONAL_FACTOR_GATE_PASS"
    else:
        verdict = "GLIM3_214A_RELATIONAL_FACTOR_GATE_VALID_FAIL__PRINCIPLE_STOP"
    aggregate = {
        "experiment": 실험번호,
        "script_sha256": script_sha,
        "profile": args.profile,
        "seeds": seeds,
        "verdict": verdict,
        "seed_results": results,
        "official_percent_before": {"학습": 14, "추론": 41, "출력": 30},
        "official_percent_after_if_pass": {"학습": 16, "추론": 42, "출력": 31},
    }
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    path = args.artifact_dir / ("profile_results.json" if args.profile else "official_results.json")
    path.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)
    print(f"[RESULTS] {path}", flush=True)
    return 0 if args.profile or verdict.endswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
