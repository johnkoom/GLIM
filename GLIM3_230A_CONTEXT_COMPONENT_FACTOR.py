#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 230A 다리별 문맥성분 자연 직접발동 정찰기.

자연 삼항 u-b-v가 만든 다리별 이분 그래프의 연결성분으로 221B exact C²를
가린다. 정답과 정확도는 읽지 않고 후보행 순서·동점 구조만 감사한다.
"""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Counter, Mapping, Sequence

import numpy as np

import GLIM3_221B_NATURAL_TWOHOP as v221
import GLIM3_225A_SHARED_FACTOR_NATURAL_SMOKE as v225
import GLIM3_226A_JOINT_FUTURE_GLIM_STATE_TREE as v226
import GLIM3_229A_OVERLAP_BRIDGE_RELIABILITY as v229


실험명 = "GLIM3_230A_CONTEXT_COMPONENT_FACTOR"
카드이름 = "GLIM3_230A_다리별문맥성분_자연직접발동_개발카드.md"
스모크영수증 = "GLIM3_230A_CONTEXT_COMPONENT_SMOKE.json"
정찰영수증 = "GLIM3_230A_CONTEXT_COMPONENT_RECON.json"

스모크나눗수 = 100
최대시간초 = 1_200.0
최대RSS바이트 = 3_000_000_000
최소삼항 = 1_024
최소분리다리 = 32
최소낱말 = 128
최소실마리 = 128


class 개발오류(RuntimeError):
    pass


class 자원지킴이:
    def __init__(self) -> None:
        self.started = time.monotonic()
        self.peak_rss = 0
        self.checks = 0
        self.last_stage = "START"

    def check(self, stage: str) -> None:
        self.checks += 1
        self.last_stage = stage
        rss = int(v221.frozen.process_rss_bytes())
        self.peak_rss = max(self.peak_rss, rss)
        elapsed = time.monotonic() - self.started
        if elapsed > 최대시간초:
            raise 개발오류(f"NOT_TESTED_RESOURCE 시간초과 stage={stage}")
        if rss > 최대RSS바이트:
            raise 개발오류(f"NOT_TESTED_RESOURCE RSS초과 stage={stage} rss={rss}")

    def snapshot(self) -> Mapping[str, Any]:
        self.check("RECEIPT")
        return {
            "elapsed_seconds": time.monotonic() - self.started,
            "peak_rss_bytes": self.peak_rss,
            "time_limit_seconds": 최대시간초,
            "memory_limit_bytes": 최대RSS바이트,
            "checks": self.checks,
            "last_stage": self.last_stage,
        }


class 합집합찾기:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}
        self.size: dict[int, int] = {}

    def add(self, node: int) -> None:
        if node not in self.parent:
            self.parent[node] = node
            self.size[node] = 1

    def find(self, node: int) -> int:
        parent = self.parent[node]
        while parent != self.parent[parent]:
            parent = self.parent[parent]
        while node != parent:
            next_node = self.parent[node]
            self.parent[node] = parent
            node = next_node
        return parent

    def union(self, left: int, right: int) -> None:
        self.add(left)
        self.add(right)
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.size[a] < self.size[b] or (self.size[a] == self.size[b] and a > b):
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def 셔플씨앗(label: str, bridge: int, side: str) -> int:
    payload = f"GLIM3_230A_COMPONENT_SHUFFLE|{label}|{bridge}|{side}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def 성분표만들기(
    triple_edges: Mapping[int, set[int]], label: str
) -> tuple[
    dict[int, tuple[dict[int, int], dict[int, int]]],
    dict[int, tuple[dict[int, int], dict[int, int]]],
    Mapping[str, Any],
]:
    real: dict[int, tuple[dict[int, int], dict[int, int]]] = {}
    deranged: dict[int, tuple[dict[int, int], dict[int, int]]] = {}
    component_counts: list[int] = []
    split_bridges = 0
    left_words: set[int] = set()
    right_words: set[int] = set()
    total_nodes = 0
    shuffle_multiset_errors = 0

    for bridge in sorted(triple_edges):
        dsu = 합집합찾기()
        edges = triple_edges[bridge]
        for packed in edges:
            left, right = v229.pair_unpack(packed)
            dsu.union(left << 1, (right << 1) | 1)
        left_map: dict[int, int] = {}
        right_map: dict[int, int] = {}
        for node in dsu.parent:
            root = dsu.find(node)
            word = node >> 1
            if node & 1:
                right_map[word] = root
                right_words.add(word)
            else:
                left_map[word] = root
                left_words.add(word)
        roots = set(left_map.values()) | set(right_map.values())
        component_counts.append(len(roots))
        split_bridges += int(len(roots) >= 2)
        total_nodes += len(left_map) + len(right_map)
        real[bridge] = (left_map, right_map)

        shuffled_sides: list[dict[int, int]] = []
        for side, mapping in (("L", left_map), ("R", right_map)):
            words = sorted(mapping)
            before = [mapping[word] for word in words]
            after = before[:]
            random.Random(셔플씨앗(label, bridge, side)).shuffle(after)
            if collections.Counter(before) != collections.Counter(after):
                shuffle_multiset_errors += 1
            shuffled_sides.append(dict(zip(words, after)))
        deranged[bridge] = (shuffled_sides[0], shuffled_sides[1])

    audit = {
        "bridges": len(real),
        "split_bridges": split_bridges,
        "single_component_bridges": sum(value == 1 for value in component_counts),
        "components_total": sum(component_counts),
        "components_max_per_bridge": max(component_counts, default=0),
        "nodes_total": total_nodes,
        "covered_left_words": len(left_words),
        "covered_right_words": len(right_words),
        "shuffle_component_multiset_errors": shuffle_multiset_errors,
    }
    return real, deranged, audit


def 고정행(rows: Sequence[v221.계보], smoke: bool) -> tuple[list[v221.계보], Mapping[str, Any]]:
    return v229.fixed_rows(rows, smoke)


def 자료수집(
    rows: Sequence[v221.계보],
    d_rows: Sequence[v221.계보],
    e_rows: Sequence[v221.계보],
    registry: v229.주소표,
    valid_chars: set[str],
    guard: 자원지킴이,
    label: str,
) -> tuple[
    Counter[int],
    Counter[int],
    dict[int, set[int]],
    Mapping[str, Any],
]:
    d_ordinals = {row.ordinal for row in d_rows}
    e_ordinals = {row.ordinal for row in e_rows}
    selected = [row for row in rows if row.ordinal in d_ordinals or row.ordinal in e_ordinals]
    d_edges: Counter[int] = collections.Counter()
    e_edges: Counter[int] = collections.Counter()
    triple_edges: dict[int, set[int]] = collections.defaultdict(set)
    triple_occurrences = 0
    triple_types_seen: set[tuple[int, int]] = set()
    records = collections.Counter()
    invalid_breaks = 0

    for record_index, (record, text) in enumerate(v221.선택본문(selected, "train"), 1):
        group = "D" if record.ordinal in d_ordinals else "E"
        records[group] += 1
        for _sentence, _sentence_hash, tokens in v221.문장들(text):
            ids: list[int | None] = []
            for word in tokens:
                if v221.적격(word, valid_chars):
                    ids.append(registry.intern_word(word))
                else:
                    ids.append(None)
            for position in range(len(ids) - 1):
                left, right = ids[position], ids[position + 1]
                if left is None or right is None:
                    invalid_breaks += 1
                    continue
                packed = v229.pair_key(left, right)
                if group == "D":
                    d_edges[packed] += 1
                else:
                    e_edges[packed] += 1
            if group == "D":
                for position in range(len(ids) - 2):
                    left, bridge, right = ids[position : position + 3]
                    if left is None or bridge is None or right is None:
                        continue
                    triple_occurrences += 1
                    packed = v229.pair_key(left, right)
                    triple_edges[bridge].add(packed)
                    triple_types_seen.add((bridge, packed))
        if record_index % 128 == 0:
            guard.check(f"{label}_READ_NATURAL")
    guard.check(f"{label}_COLLECT_COMPLETE")
    return d_edges, e_edges, dict(triple_edges), {
        "records": dict(records),
        "D_edge_occurrences": int(sum(d_edges.values())),
        "D_edge_types": len(d_edges),
        "E_edge_occurrences": int(sum(e_edges.values())),
        "E_edge_types": len(e_edges),
        "D_triple_occurrences": triple_occurrences,
        "D_triple_types": len(triple_types_seen),
        "D_triple_bridges": len(triple_edges),
        "noneligible_adjacent_pairs": invalid_breaks,
    }


def 인접표(edge_counts: Mapping[int, int]) -> tuple[dict[int, dict[int, int]], dict[int, set[int]]]:
    outgoing: dict[int, dict[int, int]] = collections.defaultdict(dict)
    incoming: dict[int, set[int]] = collections.defaultdict(set)
    for packed, count in edge_counts.items():
        left, right = v229.pair_unpack(packed)
        outgoing[left][right] = int(count)
        incoming[right].add(left)
    return dict(outgoing), dict(incoming)


def 같은성분(
    table: Mapping[int, tuple[Mapping[int, int], Mapping[int, int]]],
    bridge: int,
    left: int,
    right: int,
) -> bool:
    pair = table.get(bridge)
    if pair is None:
        return False
    left_component = pair[0].get(left)
    return left_component is not None and left_component == pair[1].get(right)


def 문항점수(
    questions: Sequence[Mapping[str, Any]],
    edge_counts: Mapping[int, int],
    real: Mapping[int, tuple[Mapping[int, int], Mapping[int, int]]],
    deranged: Mapping[int, tuple[Mapping[int, int], Mapping[int, int]]],
    triple_edges: Mapping[int, set[int]],
) -> dict[str, np.ndarray]:
    outgoing, incoming = 인접표(edge_counts)
    shape = (len(questions), 8)
    main = np.zeros(shape, dtype=np.int64)
    broken = np.zeros(shape, dtype=np.int64)
    exact_c2 = np.zeros(shape, dtype=np.int64)
    exact_triple = np.zeros(shape, dtype=np.int64)
    for qi, question in enumerate(questions):
        cue = int(question["cue"])
        left = outgoing.get(cue, {})
        for ci, candidate_value in enumerate(question["candidates"]):
            candidate = int(candidate_value)
            bridges = left.keys() & incoming.get(candidate, set())
            pair = v229.pair_key(cue, candidate)
            for bridge in bridges:
                contribution = int(left[bridge]) * int(outgoing[bridge][candidate])
                exact_c2[qi, ci] += contribution
                if 같은성분(real, bridge, cue, candidate):
                    main[qi, ci] += contribution
                if 같은성분(deranged, bridge, cue, candidate):
                    broken[qi, ci] += contribution
                if pair in triple_edges.get(bridge, set()):
                    exact_triple[qi, ci] += contribution
    return {
        "main": main,
        "component_deranged": broken,
        "raw_C2": exact_c2,
        "exact_triple_only": exact_triple,
    }


def 직접지지(
    questions: Sequence[Mapping[str, Any]], edge_counts: Mapping[int, int]
) -> int:
    return sum(
        int(edge_counts.get(v229.pair_key(int(q["cue"]), int(candidate)), 0))
        for q in questions
        for candidate in q["candidates"]
    )


def 직접발동(
    main: np.ndarray,
    controls: Mapping[str, np.ndarray],
    questions: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    main_signature = v226.행서명(main)
    differences: dict[str, float] = {}
    cues: dict[str, int] = {}
    for name, control in controls.items():
        changed = np.any(main_signature != v226.행서명(control), axis=1)
        differences[name] = float(np.mean(changed))
        cues[name] = len(
            {
                str(question["cue_text"])
                for question, flag in zip(questions, changed.tolist())
                if flag
            }
        )
    return {
        "definition": "row-centered 28 candidate-pair order/tie structure",
        "row_difference_fraction": differences,
        "changed_unique_cues": cues,
        "main_nonzero_candidate_cells": int(np.count_nonzero(main)),
        "performance_opened": False,
    }


def 한방향(
    label: str,
    rows: Sequence[v221.계보],
    d_rows: Sequence[v221.계보],
    e_rows: Sequence[v221.계보],
    registry: v229.주소표,
    valid_chars: set[str],
    questions: Sequence[Mapping[str, Any]],
    guard: 자원지킴이,
) -> tuple[Mapping[str, Any], dict[str, np.ndarray]]:
    d_edges, e_edges, triples, collection = 자료수집(
        rows, d_rows, e_rows, registry, valid_chars, guard, label
    )
    real, deranged, component_audit = 성분표만들기(triples, label)
    guard.check(f"{label}_COMPONENTS_READY")
    scores = 문항점수(questions, e_edges, real, deranged, triples)
    activation = 직접발동(
        scores["main"],
        {name: value for name, value in scores.items() if name != "main"},
        questions,
    )
    d_support = 직접지지(questions, d_edges)
    e_support = 직접지지(questions, e_edges)
    if d_support or e_support:
        raise 개발오류(f"{label} support-0 위반 D={d_support} E={e_support}")
    body = {
        "documents": {"D": len(d_rows), "E": len(e_rows)},
        "collection": collection,
        "components": component_audit,
        "activation": activation,
        "score_audits": {name: v226.점수감사(value) for name, value in scores.items()},
        "direct_support": {"D": d_support, "E": e_support},
        "answer_fields_used": 0,
    }
    del real, deranged, triples, d_edges, e_edges
    gc.collect()
    guard.check(f"{label}_RELEASED")
    return body, scores


def 합의(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(v226.행서명(left) == v226.행서명(right)))


def 판정(
    bodies: Mapping[str, Mapping[str, Any]],
    scores: Mapping[str, Mapping[str, np.ndarray]],
    smoke: bool,
    peak_rss: int,
) -> tuple[str, Mapping[str, Any]]:
    main_agreement = 합의(scores["R"]["main"], scores["W"]["main"])
    broken_agreement = 합의(
        scores["R"]["component_deranged"], scores["W"]["component_deranged"]
    )
    agreement = {
        "main": main_agreement,
        "component_deranged": broken_agreement,
        "gain_over_structure_breaking_control": main_agreement - broken_agreement,
    }
    if smoke:
        checks = {}
        for label, body in bodies.items():
            checks[label] = {
                "triples_ge_128": int(body["collection"]["D_triple_occurrences"]) >= 128,
                "split_bridges_ge_8": int(body["components"]["split_bridges"]) >= 8,
                "support0_exact": body["direct_support"] == {"D": 0, "E": 0},
            }
        resource_ok = peak_rss <= 750 * (1 << 20)
        passed = all(all(values.values()) for values in checks.values()) and resource_ok
        return (
            "GLIM3_230A_SMOKE_PASS" if passed else "GLIM3_230A_NOT_TESTED_BASE_RATE",
            {
                "directions": checks,
                "smoke_peak_rss_le_750MiB": resource_ok,
                "agreement": agreement,
                "full_recon_allowed": passed,
                "performance_opened": False,
            },
        )

    directions: dict[str, Any] = {}
    all_pass = True
    gain = agreement["gain_over_structure_breaking_control"]
    for label, body in bodies.items():
        diff = body["activation"]["row_difference_fraction"]
        cues = body["activation"]["changed_unique_cues"]
        checks = {
            "triples_ge_1024": int(body["collection"]["D_triple_occurrences"]) >= 최소삼항,
            "split_bridges_ge_32": int(body["components"]["split_bridges"]) >= 최소분리다리,
            "covered_left_words_ge_128": int(body["components"]["covered_left_words"]) >= 최소낱말,
            "covered_right_words_ge_128": int(body["components"]["covered_right_words"]) >= 최소낱말,
            "C2_row_diff_ge_30pct": float(diff["raw_C2"]) >= 0.30,
            "C2_changed_cues_ge_128": int(cues["raw_C2"]) >= 최소실마리,
            "deranged_row_diff_ge_30pct": float(diff["component_deranged"]) >= 0.30,
            "deranged_changed_cues_ge_128": int(cues["component_deranged"]) >= 최소실마리,
            "triple_only_row_diff_ge_10pct": float(diff["exact_triple_only"]) >= 0.10,
            "triple_only_changed_cues_ge_128": int(cues["exact_triple_only"]) >= 최소실마리,
            "agreement_gain_ge_5pct": gain >= 0.05,
            "support0_exact": body["direct_support"] == {"D": 0, "E": 0},
            "shuffle_multiset_exact": int(body["components"]["shuffle_component_multiset_errors"]) == 0,
        }
        passed = all(checks.values())
        all_pass &= passed
        directions[label] = {"checks": checks, "pass": passed}
    return (
        (
            "GLIM3_230A_CONTEXT_COMPONENT_DIRECT_ACTIVATION_PASS"
            if all_pass
            else "GLIM3_230A_CLOSE_CONTEXT_COMPONENT_FACTOR"
        ),
        {
            "directions": directions,
            "agreement": agreement,
            "performance_opened": False,
            "answer_fields_used": 0,
            "retuning_allowed": False,
        },
    )


def 자기시험() -> Mapping[str, Any]:
    bridge = 10
    triples = {
        bridge: {
            v229.pair_key(1, 4),
            v229.pair_key(3, 4),
            v229.pair_key(3, 5),
            v229.pair_key(6, 7),
        }
    }
    real, broken, audit = 성분표만들기(triples, "TOY")
    if not 같은성분(real, bridge, 1, 5):
        raise 개발오류("SELFTEST 교대경로 미본결속 실패")
    if 같은성분(real, bridge, 1, 7):
        raise 개발오류("SELFTEST 분리성분 오결속")
    if audit["split_bridges"] != 1 or audit["components_total"] != 2:
        raise 개발오류("SELFTEST 성분수 실패")
    if collections.Counter(real[bridge][0].values()) != collections.Counter(
        broken[bridge][0].values()
    ):
        raise 개발오류("SELFTEST 왼성분 다중집합 보존 실패")
    return {
        "status": "SELF_TEST_PASS",
        "unseen_alternating_path_connected": True,
        "separate_component_rejected": True,
        "component_multiset_preserved": True,
    }


def 실행(root: Path, smoke: bool) -> Mapping[str, Any]:
    guard = 자원지킴이()
    card = root / 카드이름
    if not card.is_file():
        raise 개발오류(f"카드 없음: {card}")
    source_questions, manifest_audit = v225.매니페스트열기(root)
    question_text, question_audit = v226.가린문항들(source_questions, False)
    dictionary, codec_audit = v226.글몸사전열기(root, guard)  # type: ignore[arg-type]
    addressed_questions, address_audit = v226.문항주소(question_text, dictionary)
    registry = v229.주소표(dictionary)
    questions = v229.query_ids(addressed_questions, registry)
    codec, _ = v221.frozen.load_codec(root, guard)  # type: ignore[arg-type]
    valid_chars = set(codec.chars[1:])
    all_rows, provenance = v221.계보읽기(guard)  # type: ignore[arg-type]
    selected, sample_audit = 고정행(all_rows, smoke)
    left, right, rw_audit = v226.절반나누기(selected, v229.분할표지)
    left_d, left_e, left_de = v226.절반나누기(left, v229.증거표지 + b"_R")
    right_d, right_e, right_de = v226.절반나누기(right, v229.증거표지 + b"_W")

    bodies: dict[str, Mapping[str, Any]] = {}
    score_sets: dict[str, Mapping[str, np.ndarray]] = {}
    for label, direction_rows, d_rows, e_rows in (
        ("R", left, left_d, left_e),
        ("W", right, right_d, right_e),
    ):
        body, score_set = 한방향(
            label,
            direction_rows,
            d_rows,
            e_rows,
            registry,
            valid_chars,
            questions,
            guard,
        )
        bodies[label] = body
        score_sets[label] = score_set
    verdict, gate = 판정(bodies, score_sets, smoke, guard.peak_rss)
    return {
        "experiment": 실험명,
        "mode": "smoke_1_over_100" if smoke else "full_train_direct_recon",
        "verdict": verdict,
        "performance_opened": False,
        "answer_fields_used": 0,
        "files": {
            "source": Path(__file__).name,
            "source_sha256": v226.파일SHA(Path(__file__).resolve()),
            "card": card.name,
            "card_sha256": v226.파일SHA(card),
        },
        "manifest": manifest_audit,
        "questions": {**question_audit, **address_audit},
        "corpus": {
            "provenance": provenance,
            "sample": sample_audit,
            "rw_split": rw_audit,
            "R_de_split": left_de,
            "W_de_split": right_de,
        },
        "codec": {**dict(codec_audit), **dict(registry.audit())},
        "algorithm": {
            "factor": "bridge-specific connected components of natural u-b-v triples",
            "score": "E exact C2 filtered by D component membership",
            "fixed_K": False,
            "threshold": False,
            "backprop": False,
            "float_learning": False,
            "hamming_semantics": False,
        },
        "bodies": bodies,
        "gate": gate,
        "resources": guard.snapshot(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--recon", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(자기시험(), ensure_ascii=False, sort_keys=True))
        return 0
    root = args.root.resolve()
    output = root / (스모크영수증 if args.smoke else 정찰영수증)
    try:
        result = 실행(root, args.smoke)
        v226.원자JSON(output, result)
        print(json.dumps({"verdict": result["verdict"], "receipt": str(output)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        failure = {
            "experiment": 실험명,
            "verdict": "NOT_TESTED_EXECUTION_ERROR",
            "performance_opened": False,
            "answer_fields_used": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "source_sha256": v226.파일SHA(Path(__file__).resolve()),
        }
        v226.원자JSON(output, failure)
        print(json.dumps(failure, ensure_ascii=False, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
