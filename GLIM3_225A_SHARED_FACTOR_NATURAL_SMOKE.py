#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 225A: 208 공유 운반대 × 221B 자연 support-0 끝단 스모크.

`--smoke`는 1/1000 자연 훈련문서와 정답을 가린 4개 문항으로 자료형과 배선을
끝까지 통과시킨다. `--recon`은 최대 1%와 고정 4,096문항으로 직접발동만 잰다.
두 모드 모두 정확도, 정답순위, 신뢰구간, 공식 승격판정은 계산하지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Counter, Iterable, Mapping, Sequence

import numpy as np

import GLIM3_209_NATURAL_STRICT_UNSEEN_SHARED_FLOW as v209
import GLIM3_221B_NATURAL_TWOHOP as v221


실험명 = "GLIM3_225A_SHARED_FACTOR_NATURAL_SMOKE"
카드이름 = "GLIM3_225A_공유관계인자망_자연미본_직접발동_개발카드.md"
매니페스트이름 = "GLIM3_221B_NATURAL_TWOHOP_MANIFEST.json"
사전점검이름 = "GLIM3_221B_NATURAL_TWOHOP_PREFLIGHT.json"
기본영수증이름 = "GLIM3_225A_SHARED_FACTOR_NATURAL_RW_SMOKE.json"
정찰영수증이름 = "GLIM3_225A_SHARED_FACTOR_NATURAL_DIRECT_RECON.json"

훈련나눗수 = 1000
정찰훈련나눗수 = 100
스모크문항수 = 4
시간상한초 = 600.0
메모리상한바이트 = 3_000_000_000
차수뒤섞기씨앗 = 0x225A2026
문항선택표지 = b"GLIM3_225A_SMOKE_QUERY"
훈련선택표지 = b"GLIM3_225A_SMOKE_TRAIN"
절반분할표지 = b"GLIM3_225A_REPRESENTATION_WRITE_SPLIT"


class 개발오류(RuntimeError):
    """성능점수를 열지 않고 끝내야 하는 입력·실행 계약 위반."""


def 파일SHA(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def 바이트SHA(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest().upper()


def 정규JSON(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def 원자JSON(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(정규JSON(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class 스모크지킴이:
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
        if elapsed > 시간상한초:
            raise 개발오류(f"NOT_TESTED_RESOURCE 시간초과 stage={stage}")
        if rss > 메모리상한바이트:
            raise 개발오류(
                f"NOT_TESTED_RESOURCE 메모리초과 stage={stage} rss={rss}"
            )

    def receipt(self) -> Mapping[str, Any]:
        self.check("RECEIPT")
        return self.snapshot()

    def snapshot(self) -> Mapping[str, Any]:
        return {
            "elapsed_seconds": time.monotonic() - self.started,
            "checks": self.checks,
            "last_stage": self.last_stage,
            "peak_rss_bytes": self.peak_rss,
            "time_limit_seconds": 시간상한초,
            "memory_limit_bytes": 메모리상한바이트,
        }


def 배열SHA(value: np.ndarray) -> str:
    header = f"{value.dtype.str}|{value.shape}".encode("ascii")
    return 바이트SHA(header + np.ascontiguousarray(value).tobytes())


def 배열감사(value: np.ndarray) -> Mapping[str, Any]:
    if not np.issubdtype(value.dtype, np.integer):
        raise 개발오류(f"SMOKE_NON_INTEGER_SCORE dtype={value.dtype}")
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "minimum": int(value.min(initial=0)),
        "maximum": int(value.max(initial=0)),
        "nonzero_cells": int(np.count_nonzero(value)),
        "sha256": 배열SHA(value),
    }


def 매니페스트열기(root: Path) -> tuple[list[Mapping[str, Any]], Mapping[str, Any]]:
    manifest_path = root / 매니페스트이름
    preflight_path = root / 사전점검이름
    if not manifest_path.is_file() or not preflight_path.is_file():
        raise 개발오류("NOT_TESTED_INPUT 221B 매니페스트/사전점검 없음")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight.get("verdict") != "GLIM3_221B_PREFLIGHT_PASS":
        raise 개발오류("NOT_TESTED_INPUT 221B 사전점검 PASS 아님")
    actual_sha = 파일SHA(manifest_path)
    if actual_sha != preflight.get("manifest_sha256"):
        raise 개발오류("NOT_TESTED_INPUT 221B 매니페스트 SHA 불일치")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    questions = manifest.get("questions")
    if not isinstance(questions, list) or len(questions) != 4096:
        raise 개발오류("NOT_TESTED_INPUT 221B 4096문항 계약 위반")
    malformed = 0
    for q in questions:
        required = {
            "cue",
            "candidates",
            "recent",
            "record_hash",
            "sentence_hash",
            "source",
            "answer",
            "answer_position",
        }
        malformed += int(not isinstance(q, Mapping) or not required.issubset(q))
        malformed += int(isinstance(q, Mapping) and len(q.get("candidates", ())) != 8)
    if malformed:
        raise 개발오류(f"NOT_TESTED_INPUT 221B 문항 모양 위반={malformed}")
    stats = manifest.get("audit", {}).get("stats", {})
    support_contract = {
        "edge_leak": int(stats.get("edge_leak", -1)),
        "query_candidate_edge_leak": int(
            stats.get("query_candidate_edge_leak", -1)
        ),
        "path_fail": int(stats.get("path_fail", -1)),
    }
    if any(value != 0 for value in support_contract.values()):
        raise 개발오류(
            f"NOT_TESTED_INPUT 221B support-0/두홉 계약 위반={support_contract}"
        )
    return questions, {
        "manifest_sha256": actual_sha,
        "preflight_sha256": 파일SHA(preflight_path),
        "questions": len(questions),
        "answers_present_in_source_manifest": len(questions),
        "answer_fields_used_by_smoke": 0,
        "support0_contract": support_contract,
    }


def 해시정렬값(person: bytes, *values: str) -> bytes:
    digest = hashlib.sha256()
    digest.update(person)
    for value in values:
        digest.update(b"\x00")
        digest.update(value.encode("utf-8"))
    return digest.digest()


def 훈련행비율(
    rows: Sequence[v221.계보], divisor: int, label: str
) -> tuple[list[v221.계보], Mapping[str, Any]]:
    if divisor < 1:
        raise 개발오류("TRAIN_SAMPLE divisor < 1")
    train_rows = [row for row in rows if row.split == "train"]
    wanted = max(1, len(train_rows) // divisor)
    ordered = sorted(
        train_rows,
        key=lambda row: 해시정렬값(
            훈련선택표지, row.source, row.record_id, row.text_hash
        ),
    )
    selected = ordered[:wanted]
    return selected, {
        "selected_train_rows_full": len(train_rows),
        f"{label}_train_rows": len(selected),
        "fraction": len(selected) / max(1, len(train_rows)),
        "divisor": divisor,
        "selector": "SHA256(source,record_id,text_hash) ascending",
    }


def 훈련행1천분의1(rows: Sequence[v221.계보]) -> tuple[list[v221.계보], Mapping[str, Any]]:
    return 훈련행비율(rows, 훈련나눗수, "smoke")


def 표현장절반나누기(
    rows: Sequence[v221.계보],
) -> tuple[list[v221.계보], list[v221.계보], Mapping[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda row: 해시정렬값(
            절반분할표지, row.source, row.record_id, row.text_hash
        ),
    )
    midpoint = len(ordered) // 2
    representation_rows = ordered[:midpoint]
    write_rows = ordered[midpoint:]
    if not representation_rows or not write_rows:
        raise 개발오류("SMOKE_SPLIT 표현/쓰기 절반이 비어 있음")
    if {row.ordinal for row in representation_rows} & {row.ordinal for row in write_rows}:
        raise 개발오류("SMOKE_SPLIT 표현/쓰기 문서 겹침")
    return representation_rows, write_rows, {
        "representation_rows": len(representation_rows),
        "write_rows": len(write_rows),
        "overlap": 0,
        "selector": "SHA256 split; first half representation, second half write",
    }


def 자연표본읽기(
    rows: Sequence[v221.계보], valid_chars: set[str], guard: 스모크지킴이
) -> tuple[
    list[list[str]],
    Counter[tuple[str, str]],
    Counter[str],
    Counter[str],
    Counter[str],
    Mapping[str, Any],
]:
    profile_docs: list[list[str]] = []
    edges: Counter[tuple[str, str]] = collections.Counter()
    exact_frequency: Counter[str] = collections.Counter()
    indegree: Counter[str] = collections.Counter()
    profile_frequency: Counter[str] = collections.Counter()
    records = 0
    sentences = 0
    tokens_seen = 0
    for record, text in v221.선택본문(rows, "train"):
        records += 1
        for _sentence, _sentence_hash, tokens in v221.문장들(text):
            sentences += 1
            tokens_seen += len(tokens)
            # 209의 자연어절 계약(1~8자)을 유지하되 문장경계는 보존한다.
            profile = [word for word in tokens if 1 <= len(word) <= 8]
            if profile:
                profile_docs.append(profile)
                profile_frequency.update(profile)
            for token in tokens:
                if v221.적격(token, valid_chars):
                    exact_frequency[token] += 1
            for _position, source, target in v221.문장간선(tokens, valid_chars):
                edges[(source, target)] += 1
                indegree[target] += 1
        if records % 16 == 0:
            guard.check("SMOKE_NATURAL_ROWS")
    guard.check("SMOKE_NATURAL_SAMPLE_COMPLETE")
    if records != len(rows):
        raise 개발오류(f"SMOKE_TRAIN_ROWS_MISSING expected={len(rows)} actual={records}")
    if not profile_docs or not edges:
        raise 개발오류("SMOKE_BASE_RATE profile_docs 또는 edges가 0")
    return profile_docs, edges, exact_frequency, indegree, profile_frequency, {
        "records": records,
        "sentences": sentences,
        "tokens_seen": tokens_seen,
        "profile_docs": len(profile_docs),
        "profile_tokens": int(sum(profile_frequency.values())),
        "profile_vocabulary": len(profile_frequency),
        "edge_occurrences": int(sum(edges.values())),
        "edge_types": len(edges),
        "exact_words": len(exact_frequency),
    }


def 공유운반대만들기(
    profile_docs: Sequence[Sequence[str]], profile_frequency: Counter[str]
) -> tuple[
    dict[str, tuple[int, ...]],
    list[dict[str, tuple[int, ...]]],
    Mapping[str, Any],
]:
    words = sorted(profile_frequency)
    word_index = {word: index for index, word in enumerate(words)}
    docs_ids = [
        np.asarray([word_index[word] for word in doc], dtype=np.int32)
        for doc in profile_docs
    ]
    profile_rows = v209.space_saving_candidates(docs_ids, len(words))
    shared, repeat_count, buckets, profile_audit = v209.compile_shared_carriers(
        profile_rows, words, profile_frequency
    )
    if not shared:
        raise 개발오류("SMOKE_DIRECT_ACTIVATION raw4 공유 운반대 0")
    representation_controls, control_audit = v209.make_representation_controls(
        shared, buckets
    )
    if len(representation_controls) != len(v209.CONTROL_SEEDS):
        raise 개발오류("SMOKE_CONTROL 표현뒤섞기 팔 수 위반")
    shared_health = v209.carrier_audit(shared)
    if shared_health["active_errors"] or shared_health["lane_errors"]:
        raise 개발오류(f"SMOKE_CARRIER 공유 운반대 모양 위반={shared_health}")
    if any(control_audit["carrier_multiset_mismatches"]):
        raise 개발오류("SMOKE_CONTROL 표현 운반대 다중집합 불보존")
    if any(control_audit["fixed_points"]):
        raise 개발오류("SMOKE_CONTROL 표현뒤섞기 고정점")
    return shared, representation_controls, {
        "profile": profile_audit,
        "shared_carrier": shared_health,
        "repeat_count_sha256": 바이트SHA(정규JSON(sorted(repeat_count.items()))),
        "representation_controls": control_audit,
    }


def 정답가린문항(q: Mapping[str, Any], index: int) -> Mapping[str, Any]:
    # answer와 answer_position은 의도적으로 읽지 않고 새 객체에 넣지 않는다.
    return {
        "manifest_index": int(index),
        "cue": str(q["cue"]),
        "candidates": tuple(str(word) for word in q["candidates"]),
        "recent": tuple(str(word) for word in q["recent"]),
        "record_hash": str(q["record_hash"]),
        "sentence_hash": str(q["sentence_hash"]),
        "source": str(q["source"]),
    }


def 스모크문항고르기(
    questions: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], Mapping[str, Any]]:
    ordered: list[tuple[bytes, Mapping[str, Any]]] = []
    for index, q in enumerate(questions):
        view = 정답가린문항(q, index)
        key = 해시정렬값(
            문항선택표지,
            str(view["record_hash"]),
            str(view["sentence_hash"]),
            str(view["cue"]),
            *[str(word) for word in view["candidates"]],
        )
        ordered.append((key, view))
    ordered.sort(key=lambda item: item[0])
    chosen = [item[1] for item in ordered[:스모크문항수]]
    if len(chosen) != 스모크문항수:
        raise 개발오류(
            f"SMOKE_DIRECT_ACTIVATION 적격문항 부족={len(chosen)}/{스모크문항수}"
        )
    if any("answer" in q or "answer_position" in q for q in chosen):
        raise 개발오류("SMOKE_SCORE_LEAK 정답 필드가 가린 문항에 남음")
    return chosen, {
        "fixed_manifest_questions": len(questions),
        "smoke_questions": len(chosen),
        "smoke_unique_cues": len({str(q["cue"]) for q in chosen}),
        "selection_uses_answer": False,
        "selection_uses_carrier_eligibility": False,
        "selected_manifest_indices": [int(q["manifest_index"]) for q in chosen],
    }


def 장누산(
    edges: Mapping[tuple[str, str], int],
    source_carriers: Mapping[str, tuple[int, ...]],
    output_carriers: Mapping[str, tuple[int, ...]],
    reverse_order: bool = False,
) -> np.ndarray:
    field = np.zeros((v209.FIELD_DIM, v209.FIELD_DIM), dtype=np.int64)
    flat = field.reshape(-1)
    for (source, target), count in sorted(edges.items(), reverse=reverse_order):
        if source not in source_carriers:
            continue
        state = v209.flow_state((source,), source_carriers)  # type: ignore[arg-type]
        output = output_carriers[target]
        rows = np.fromiter(state, dtype=np.int64)
        cols = np.fromiter(output, dtype=np.int64)
        indices = (rows[:, None] * v209.FIELD_DIM + cols[None, :]).ravel()
        # 한 상태와 한 출력은 차선마다 한 비트라 이 사건 안에서 index가 겹치지 않는다.
        flat[indices] += int(count)
    return field


def 가중차수뒤섞기(
    edges: Mapping[tuple[str, str], int]
) -> tuple[Counter[tuple[str, str]], Mapping[str, Any]]:
    items = sorted((edge, int(count)) for edge, count in edges.items() if count > 0)
    if not items:
        return collections.Counter(), {
            "occurrences": 0,
            "original_edge_types": 0,
            "shuffled_edge_types": 0,
            "outgoing_weight_mismatches": 0,
            "incoming_weight_mismatches": 0,
            "unchanged_occurrence_fraction": 0.0,
            "shuffled_sha256": 바이트SHA(정규JSON([])),
        }
    words = sorted({word for edge, _count in items for word in edge})
    word_index = {word: index for index, word in enumerate(words)}
    counts = np.asarray([count for _edge, count in items], dtype=np.int64)
    sources = np.repeat(
        np.asarray([word_index[edge[0]] for edge, _count in items], dtype=np.int32),
        counts,
    )
    targets = np.repeat(
        np.asarray([word_index[edge[1]] for edge, _count in items], dtype=np.int32),
        counts,
    )
    rng = np.random.default_rng(차수뒤섞기씨앗)
    shuffled_targets = targets[rng.permutation(len(targets))]
    shuffled: Counter[tuple[str, str]] = collections.Counter(
        (words[int(source)], words[int(target)])
        for source, target in zip(sources.tolist(), shuffled_targets.tolist())
    )

    def margins(value: Mapping[tuple[str, str], int]):
        outgoing: Counter[str] = collections.Counter()
        incoming: Counter[str] = collections.Counter()
        for (source, target), count in value.items():
            outgoing[source] += int(count)
            incoming[target] += int(count)
        return outgoing, incoming

    original_out, original_in = margins(edges)
    shuffled_out, shuffled_in = margins(shuffled)
    return shuffled, {
        "occurrences": int(len(sources)),
        "original_edge_types": len(edges),
        "shuffled_edge_types": len(shuffled),
        "outgoing_weight_mismatches": int(original_out != shuffled_out),
        "incoming_weight_mismatches": int(original_in != shuffled_in),
        "unchanged_occurrence_fraction": float(np.mean(targets == shuffled_targets)),
        "shuffled_sha256": 바이트SHA(
            정규JSON([[list(edge), int(count)] for edge, count in sorted(shuffled.items())])
        ),
    }


def 장점수(
    field: np.ndarray,
    questions: Sequence[Mapping[str, Any]],
    source_carriers: Mapping[str, tuple[int, ...]],
    output_carriers: Mapping[str, tuple[int, ...]],
) -> np.ndarray:
    result = np.zeros((len(questions), 8), dtype=np.int64)
    carriers = dict(source_carriers)
    for qi, q in enumerate(questions):
        cue = str(q["cue"])
        # 공식판도 4,096문항을 고정한다. 운반대가 없는 실마리는 제외하지 않고
        # 정보 없음(전 후보 0점)으로 남긴다.
        if cue not in carriers:
            continue
        state = v209.flow_state((cue,), carriers)
        candidates = q["candidates"]
        if len(candidates) != 8:
            raise 개발오류("SMOKE_QUERY 후보 수 8 아님")
        for ci, candidate in enumerate(candidates):
            result[qi, ci] = v209.score(
                field, state, output_carriers[str(candidate)]
            )
    return result


def 원시C2점수(
    edges: Mapping[tuple[str, str], int], questions: Sequence[Mapping[str, Any]]
) -> np.ndarray:
    # 221B 구현을 그대로 거쳐 경로만 검사한다. 정답필드는 필요하지 않다.
    return v221.raw_c2점수(edges, questions)


def 행중심순서서명(scores: np.ndarray) -> np.ndarray:
    """행 평균을 정수식으로 뺀 뒤 28 후보쌍의 <,=,> 구조를 기록한다."""
    if scores.ndim != 2 or scores.shape[1] != 8:
        raise 개발오류(f"SMOKE_ACTIVATION 점수 모양 위반={scores.shape}")
    centered = scores * scores.shape[1] - scores.sum(axis=1, keepdims=True)
    pairs = []
    for left in range(8):
        for right in range(left + 1, 8):
            pairs.append(np.sign(centered[:, left] - centered[:, right]).astype(np.int8))
    return np.stack(pairs, axis=1)


def 직접발동감사(
    main: np.ndarray,
    controls: Mapping[str, np.ndarray],
    questions: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    main_signature = 행중심순서서명(main)
    differences: dict[str, float] = {}
    changed_by_name: dict[str, np.ndarray] = {}
    for name, control in controls.items():
        changed = np.any(main_signature != 행중심순서서명(control), axis=1)
        changed_by_name[name] = changed
        differences[name] = float(np.mean(changed))
    changed_all = np.logical_and.reduce(list(changed_by_name.values()))
    changed_union = np.logical_or.reduce(list(changed_by_name.values()))
    cues_all = {str(q["cue"]) for q in questions}
    cues_changed_all = {
        str(q["cue"]) for q, changed in zip(questions, changed_all.tolist()) if changed
    }
    return {
        "definition": "row-centered 28-pair order/tie structure change",
        "row_structure_difference_vs_each": differences,
        "minimum_fraction": min(differences.values()),
        "all_controls_fraction": float(np.mean(changed_all)),
        "union_fraction": float(np.mean(changed_union)),
        "unique_cues_total": len(cues_all),
        "unique_cues_changed_against_all": len(cues_changed_all),
        "official_future_gate": {
            "minimum_fraction_ge": 0.30,
            "unique_cues_changed_against_all_ge": 128,
            "must_pass_both_RW_directions": True,
        },
        "performance_interpretation_allowed": False,
    }


def 한절방향실행(
    name: str,
    profile_docs: Sequence[Sequence[str]],
    profile_frequency: Counter[str],
    field_edges: Mapping[tuple[str, str], int],
    frequency: Mapping[str, int],
    indegree: Mapping[str, int],
    questions: Sequence[Mapping[str, Any]],
    guard: 스모크지킴이,
) -> Mapping[str, Any]:
    shared, representation_controls, carrier_audit = 공유운반대만들기(
        profile_docs, profile_frequency
    )
    guard.check(f"{name}_SHARED_CARRIERS")
    eligible_edges: Counter[tuple[str, str]] = collections.Counter(
        {
            (source, target): int(count)
            for (source, target), count in field_edges.items()
            if source in shared
        }
    )
    # 1/1000의 절반은 매우 얇다. 공유 출발연결 0은 실행오류가 아니라
    # 기저율 진단이며, 빈 장과 0증거가 모든 끝단을 그대로 지나가야 한다.
    output_words = {
        target for (_source, target) in eligible_edges
    } | {
        str(candidate) for q in questions for candidate in q["candidates"]
    }
    output_carriers = v209.make_output_carriers(output_words)
    random_carriers = v209.make_random_carriers(shared)
    random_health = v209.carrier_audit(random_carriers)
    output_health = v209.carrier_audit(output_carriers)
    if any(random_health.values()) or any(output_health.values()):
        raise 개발오류(
            f"SMOKE_CARRIER {name} 정체성 운반대 위반 "
            f"random={random_health} output={output_health}"
        )

    main_field = 장누산(eligible_edges, shared, output_carriers)
    order_field = 장누산(eligible_edges, shared, output_carriers, True)
    order_exact = bool(np.array_equal(main_field, order_field))
    if not order_exact:
        raise 개발오류(f"SMOKE_ORDER {name} 누산 열거순서 불일치")
    random_field = 장누산(eligible_edges, random_carriers, output_carriers)
    representation_fields = [
        장누산(eligible_edges, carriers, output_carriers)
        for carriers in representation_controls
    ]
    shuffled_edges, degree_audit = 가중차수뒤섞기(eligible_edges)
    if degree_audit["outgoing_weight_mismatches"] or degree_audit["incoming_weight_mismatches"]:
        raise 개발오류(f"SMOKE_CONTROL {name} 가중차수 불보존")
    degree_field = 장누산(shuffled_edges, shared, output_carriers)
    guard.check(f"{name}_FIELDS")

    scores: dict[str, np.ndarray] = {
        "shared_raw": 장점수(main_field, questions, shared, output_carriers),
        "random_carrier": 장점수(
            random_field, questions, random_carriers, output_carriers
        ),
        "degree_preserving_shuffle": 장점수(
            degree_field, questions, shared, output_carriers
        ),
        "frequency": np.asarray(
            [[frequency.get(str(c), 0) for c in q["candidates"]] for q in questions],
            dtype=np.int64,
        ),
        "indegree": np.asarray(
            [[indegree.get(str(c), 0) for c in q["candidates"]] for q in questions],
            dtype=np.int64,
        ),
        "recency": np.asarray(
            [
                [
                    max(
                        (i + 1 for i, word in enumerate(q["recent"]) if word == candidate),
                        default=0,
                    )
                    for candidate in q["candidates"]
                ]
                for q in questions
            ],
            dtype=np.int64,
        ),
        "raw_C2_upper_reference": 원시C2점수(field_edges, questions),
    }
    representation_scores: dict[str, np.ndarray] = {}
    for index, (field, carriers) in enumerate(
        zip(representation_fields, representation_controls), 1
    ):
        control_name = f"representation_destination_shuffle_{index}"
        representation_scores[control_name] = 장점수(
            field, questions, carriers, output_carriers
        )
    scores.update(representation_scores)
    guard.check(f"{name}_SCORE_PATHS")
    expected_shape = (len(questions), 8)
    if any(value.shape != expected_shape for value in scores.values()):
        raise 개발오류(f"SMOKE_SCORE {name} 점수배열 모양 불일치")

    activation = 직접발동감사(
        scores["shared_raw"], representation_scores, questions
    )
    return {
        "carrier_audit": {
            **carrier_audit,
            "random": random_health,
            "output": output_health,
        },
        "training": {
            "field_edge_occurrences_all": int(sum(field_edges.values())),
            "field_edge_types_all": len(field_edges),
            "eligible_edge_occurrences": int(sum(eligible_edges.values())),
            "eligible_edge_types": len(eligible_edges),
            "eligible_source_words": len({a for a, _b in eligible_edges}),
            "output_words": len(output_words),
            "field_order_bit_exact": order_exact,
            "main_field_sha256": 배열SHA(main_field),
        },
        "query_coverage": {
            "fixed_questions": len(questions),
            "cue_has_carrier": sum(str(q["cue"]) in shared for q in questions),
            "cue_missing_carrier_zero_evidence": sum(
                str(q["cue"]) not in shared for q in questions
            ),
        },
        "degree_preserving_shuffle": degree_audit,
        "score_paths": {key: 배열감사(value) for key, value in scores.items()},
        "direct_activation": activation,
    }


def 자기시험() -> Mapping[str, Any]:
    words = ["가가", "나나", "다다", "라라"]
    carriers = {
        word: tuple(lane * v209.LANE_WIDTH + offset for lane in range(v209.LANES))
        for word, offset in zip(words, (1, 7, 13, 21))
    }
    outputs = v209.make_output_carriers(words)
    edges: Counter[tuple[str, str]] = collections.Counter(
        {("가가", "나나"): 2, ("나나", "다다"): 3, ("라라", "다다"): 1}
    )
    field = 장누산(edges, carriers, outputs, False)
    field_reverse = 장누산(edges, carriers, outputs, True)
    if not np.array_equal(field, field_reverse):
        raise 개발오류("SELFTEST enumeration order")
    shuffled, audit = 가중차수뒤섞기(edges)
    if audit["outgoing_weight_mismatches"] or audit["incoming_weight_mismatches"]:
        raise 개발오류("SELFTEST degree margins")
    q = {
        "manifest_index": 0,
        "cue": "가가",
        "candidates": ("다다", "라라", "가가", "나나", "다다", "라라", "가가", "나나"),
        "recent": (),
        "record_hash": "R",
        "sentence_hash": "S",
        "source": "fixture",
    }
    scores = 장점수(field, [q], carriers, outputs)
    raw = 원시C2점수(edges, [q])
    if scores.shape != (1, 8) or raw.shape != (1, 8):
        raise 개발오류("SELFTEST score shape")
    if int(raw[0, 0]) != 6:
        raise 개발오류(f"SELFTEST raw C2 expected=6 actual={raw[0, 0]}")
    if not shuffled:
        raise 개발오류("SELFTEST shuffled empty")
    return {
        "verdict": "GLIM3_225A_SELFTEST_PASS",
        "field_order_bit_exact": True,
        "degree_margins_exact": True,
        "raw_C2_expected": 6,
        "performance_opened": False,
    }


def _구스모크실행_사용금지(root: Path) -> Mapping[str, Any]:
    guard = 스모크지킴이()
    card_path = root / 카드이름
    if not card_path.is_file():
        raise 개발오류(f"NOT_TESTED_INPUT 카드 없음: {card_path}")
    questions, manifest_audit = 매니페스트열기(root)
    guard.check("MANIFEST_REUSED")

    codec, codec_receipt = v221.frozen.load_codec(root, guard)  # type: ignore[arg-type]
    valid_chars = set(codec.chars[1:])
    rows, provenance = v221.계보읽기(guard)  # type: ignore[arg-type]
    smoke_rows, sampling = 훈련행1천분의1(rows)
    (
        profile_docs,
        edges,
        frequency,
        indegree,
        profile_frequency,
        sample_audit,
    ) = 자연표본읽기(smoke_rows, valid_chars, guard)

    shared, representation_controls, carrier_audit = 공유운반대만들기(
        profile_docs, profile_frequency
    )
    guard.check("SHARED_CARRIERS_COMPILED")
    smoke_questions, query_audit = 스모크문항고르기(questions, shared)

    eligible_edges: Counter[tuple[str, str]] = collections.Counter(
        {
            (source, target): int(count)
            for (source, target), count in edges.items()
            if source in shared
        }
    )
    if not eligible_edges:
        raise 개발오류("SMOKE_DIRECT_ACTIVATION 공유 출발연결 0")
    output_words = {
        target for (_source, target) in eligible_edges
    } | {
        str(candidate)
        for q in smoke_questions
        for candidate in q["candidates"]
    }
    output_carriers = v209.make_output_carriers(output_words)
    random_carriers = v209.make_random_carriers(shared)
    random_health = v209.carrier_audit(random_carriers)
    output_health = v209.carrier_audit(output_carriers)
    if any(random_health.values()) or any(output_health.values()):
        raise 개발오류(
            f"SMOKE_CARRIER 정체성 운반대 위반 random={random_health} output={output_health}"
        )

    main_field = 장누산(eligible_edges, shared, output_carriers)
    order_field = 장누산(eligible_edges, shared, output_carriers, True)
    order_exact = bool(np.array_equal(main_field, order_field))
    if not order_exact:
        raise 개발오류("SMOKE_ORDER 누산 열거순서 불일치")
    random_field = 장누산(eligible_edges, random_carriers, output_carriers)
    representation_fields = [
        장누산(eligible_edges, carriers, output_carriers)
        for carriers in representation_controls
    ]
    shuffled_edges, degree_audit = 가중차수뒤섞기(eligible_edges)
    if degree_audit["outgoing_weight_mismatches"] or degree_audit["incoming_weight_mismatches"]:
        raise 개발오류("SMOKE_CONTROL 가중차수 불보존")
    degree_field = 장누산(shuffled_edges, shared, output_carriers)
    guard.check("ALL_FIELDS_COMPILED")

    scores: dict[str, np.ndarray] = {
        "shared_raw": 장점수(main_field, smoke_questions, shared, output_carriers),
        "random_carrier": 장점수(
            random_field, smoke_questions, random_carriers, output_carriers
        ),
        "degree_preserving_shuffle": 장점수(
            degree_field, smoke_questions, shared, output_carriers
        ),
        "frequency": np.asarray(
            [[frequency[str(c)] for c in q["candidates"]] for q in smoke_questions],
            dtype=np.int64,
        ),
        "indegree": np.asarray(
            [[indegree[str(c)] for c in q["candidates"]] for q in smoke_questions],
            dtype=np.int64,
        ),
        "recency": np.asarray(
            [
                [
                    max(
                        (
                            i + 1
                            for i, word in enumerate(q["recent"])
                            if word == candidate
                        ),
                        default=0,
                    )
                    for candidate in q["candidates"]
                ]
                for q in smoke_questions
            ],
            dtype=np.int64,
        ),
        # raw C2는 손실 없는 상한참조이므로 공유운반대 자격으로 간선을 자르지 않는다.
        "raw_C2_upper_reference": 원시C2점수(edges, smoke_questions),
    }
    for index, (field, carriers) in enumerate(
        zip(representation_fields, representation_controls), 1
    ):
        scores[f"representation_destination_shuffle_{index}"] = 장점수(
            field, smoke_questions, carriers, output_carriers
        )
    guard.check("ALL_SCORE_PATHS_EXECUTED")

    expected_shape = (스모크문항수, 8)
    if any(value.shape != expected_shape for value in scores.values()):
        raise 개발오류("SMOKE_SCORE 점수배열 모양 불일치")
    main_score = scores["shared_raw"]
    representation_names = [
        f"representation_destination_shuffle_{index}"
        for index in range(1, len(representation_controls) + 1)
    ]
    row_differences = {
        name: float(np.mean(np.any(main_score != scores[name], axis=1)))
        for name in representation_names
    }
    union_difference = float(
        np.mean(
            np.any(
                np.stack(
                    [main_score != scores[name] for name in representation_names],
                    axis=0,
                ),
                axis=(0, 2),
            )
        )
    )
    direct_activation = {
        "row_difference_vs_each_representation_shuffle": row_differences,
        "minimum_fraction": min(row_differences.values()),
        "union_fraction": union_difference,
        "shared_nonzero_row_fraction": float(
            np.mean(np.any(main_score != 0, axis=1))
        ),
        "performance_interpretation_allowed": False,
    }
    branch_status = (
        "RETURN_TO_HYPOTHESIS_DIRECT_ACTIVATION_ZERO"
        if union_difference == 0.0
        else "SMOKE_ONLY_AWAIT_SEPARATE_DIRECT_ACTIVATION_RECON"
    )

    return {
        "experiment": 실험명,
        "verdict": "GLIM3_225A_1_PER_1000_SMOKE_EXECUTION_PASS",
        "branch_status": branch_status,
        "performance_opened": False,
        "accuracy_computed": False,
        "answer_fields_used": 0,
        "official_run_available": False,
        "claim_boundary": "실행과 직접발동 진단경로만 유효; 성능·승격 증거 아님",
        "input": {
            "card_sha256": 파일SHA(card_path),
            "runner_sha256": 파일SHA(Path(__file__).resolve()),
            "manifest": manifest_audit,
            "codec": codec_receipt,
            "provenance": provenance,
        },
        "sampling": sampling,
        "natural_sample": sample_audit,
        "query_audit": query_audit,
        "carrier_audit": {
            **carrier_audit,
            "random": random_health,
            "output": output_health,
        },
        "training": {
            "eligible_edge_occurrences": int(sum(eligible_edges.values())),
            "eligible_edge_types": len(eligible_edges),
            "eligible_source_words": len({a for a, _b in eligible_edges}),
            "output_words": len(output_words),
            "field_order_bit_exact": order_exact,
            "main_field_sha256": 배열SHA(main_field),
        },
        "degree_preserving_shuffle": degree_audit,
        "score_paths": {name: 배열감사(value) for name, value in scores.items()},
        "direct_activation": direct_activation,
        "resource": guard.receipt(),
        "cost_classification": {
            "required_search": "1/1000 natural end-to-end smoke",
            "valid_negative_result": branch_status
            == "RETURN_TO_HYPOTHESIS_DIRECT_ACTIVATION_ZERO",
            "reusable_asset": "221B manifest adapter + 209 carrier + matched controls",
            "preventable_error": 0,
            "goal_drift": 0,
        },
    }


def 스모크실행(root: Path) -> Mapping[str, Any]:
    guard = 스모크지킴이()
    card_path = root / 카드이름
    if not card_path.is_file():
        raise 개발오류(f"NOT_TESTED_INPUT 카드 없음: {card_path}")
    questions, manifest_audit = 매니페스트열기(root)
    guard.check("MANIFEST_REUSED")

    codec, codec_receipt = v221.frozen.load_codec(root, guard)  # type: ignore[arg-type]
    valid_chars = set(codec.chars[1:])
    rows, provenance = v221.계보읽기(guard)  # type: ignore[arg-type]
    smoke_rows, sampling = 훈련행1천분의1(rows)
    representation_rows, write_rows, split_audit = 표현장절반나누기(smoke_rows)
    smoke_questions, query_audit = 스모크문항고르기(questions)

    (
        r_profile_docs,
        r_edges,
        r_frequency,
        r_indegree,
        r_profile_frequency,
        r_sample_audit,
    ) = 자연표본읽기(representation_rows, valid_chars, guard)
    (
        w_profile_docs,
        w_edges,
        w_frequency,
        w_indegree,
        w_profile_frequency,
        w_sample_audit,
    ) = 자연표본읽기(write_rows, valid_chars, guard)
    guard.check("RW_NATURAL_HALVES_READY")

    directions = {
        "R_representation__W_field": 한절방향실행(
            "R_TO_W",
            r_profile_docs,
            r_profile_frequency,
            w_edges,
            w_frequency,
            w_indegree,
            smoke_questions,
            guard,
        ),
        "W_representation__R_field": 한절방향실행(
            "W_TO_R",
            w_profile_docs,
            w_profile_frequency,
            r_edges,
            r_frequency,
            r_indegree,
            smoke_questions,
            guard,
        ),
    }
    cue_coverage = [
        int(value["query_coverage"]["cue_has_carrier"])
        for value in directions.values()
    ]
    activation_union = [
        float(value["direct_activation"]["union_fraction"])
        for value in directions.values()
    ]
    if any(value == 0 for value in cue_coverage):
        branch_status = "SMOKE_ONLY_ZERO_CUE_COVERAGE_NO_MECHANISM_VERDICT"
    elif any(value == 0.0 for value in activation_union):
        branch_status = "RETURN_TO_HYPOTHESIS_DIRECT_ACTIVATION_ZERO_IN_COVERED_SMOKE"
    else:
        branch_status = "SMOKE_ONLY_AWAIT_1PCT_DIRECT_ACTIVATION_RECON"

    return {
        "experiment": 실험명,
        "verdict": "GLIM3_225A_1_PER_1000_RW_SMOKE_EXECUTION_PASS",
        "branch_status": branch_status,
        "performance_opened": False,
        "accuracy_computed": False,
        "answer_fields_used": 0,
        "official_run_available": False,
        "claim_boundary": (
            "R/W 양방향 실행과 행중심 순서구조 직접발동 경로만 유효; "
            "성능·승격 증거 아님"
        ),
        "input": {
            "card_sha256": 파일SHA(card_path),
            "runner_sha256": 파일SHA(Path(__file__).resolve()),
            "manifest": manifest_audit,
            "codec": codec_receipt,
            "provenance": provenance,
        },
        "sampling": {**sampling, "RW_split": split_audit},
        "natural_sample": {
            "R_representation_half": r_sample_audit,
            "W_write_half": w_sample_audit,
        },
        "query_audit": query_audit,
        "directions": directions,
        "cross_direction_direct_activation": {
            "cue_coverage_each": cue_coverage,
            "union_fraction_each": activation_union,
            "both_directions_have_nonzero_cue_coverage": all(
                value > 0 for value in cue_coverage
            ),
            "both_directions_have_nonzero_structure_activation": all(
                value > 0.0 for value in activation_union
            ),
            "performance_interpretation_allowed": False,
        },
        "resource": guard.receipt(),
        "cost_classification": {
            "required_search": "1/1000 natural R/W cross-fit end-to-end smoke",
            "valid_negative_result": branch_status
            == "RETURN_TO_HYPOTHESIS_DIRECT_ACTIVATION_ZERO_IN_COVERED_SMOKE",
            "reusable_asset": (
                "221B fixed-manifest adapter + 209 carrier + R/W cross-fit + matched controls"
            ),
            "preventable_error": 0,
            "goal_drift": 0,
        },
    }


def 직접발동정찰(root: Path) -> Mapping[str, Any]:
    guard = 스모크지킴이()
    card_path = root / 카드이름
    if not card_path.is_file():
        raise 개발오류(f"NOT_TESTED_INPUT 카드 없음: {card_path}")
    source_questions, manifest_audit = 매니페스트열기(root)
    questions = [정답가린문항(q, index) for index, q in enumerate(source_questions)]
    if len(questions) != 4096 or any(
        "answer" in q or "answer_position" in q for q in questions
    ):
        raise 개발오류("RECON_SCORE_LEAK 4096 고정/정답가림 계약 위반")
    guard.check("RECON_MANIFEST_FIXED_AND_BLINDED")

    codec, codec_receipt = v221.frozen.load_codec(root, guard)  # type: ignore[arg-type]
    valid_chars = set(codec.chars[1:])
    rows, provenance = v221.계보읽기(guard)  # type: ignore[arg-type]
    recon_rows, sampling = 훈련행비율(rows, 정찰훈련나눗수, "recon")
    representation_rows, write_rows, split_audit = 표현장절반나누기(recon_rows)
    (
        r_profile_docs,
        r_edges,
        r_frequency,
        r_indegree,
        r_profile_frequency,
        r_sample_audit,
    ) = 자연표본읽기(representation_rows, valid_chars, guard)
    (
        w_profile_docs,
        w_edges,
        w_frequency,
        w_indegree,
        w_profile_frequency,
        w_sample_audit,
    ) = 자연표본읽기(write_rows, valid_chars, guard)
    guard.check("RECON_RW_HALVES_READY")

    directions = {
        "R_representation__W_field": 한절방향실행(
            "RECON_R_TO_W",
            r_profile_docs,
            r_profile_frequency,
            w_edges,
            w_frequency,
            w_indegree,
            questions,
            guard,
        ),
        "W_representation__R_field": 한절방향실행(
            "RECON_W_TO_R",
            w_profile_docs,
            w_profile_frequency,
            r_edges,
            r_frequency,
            r_indegree,
            questions,
            guard,
        ),
    }

    direction_gate: dict[str, Mapping[str, Any]] = {}
    matched_control_failures: list[str] = []
    for name, value in directions.items():
        activation = value["direct_activation"]
        fraction_ok = float(activation["minimum_fraction"]) >= 0.30
        cues_ok = int(activation["unique_cues_changed_against_all"]) >= 128
        direction_gate[name] = {
            "structure_difference_minimum": float(activation["minimum_fraction"]),
            "structure_difference_ge_030": fraction_ok,
            "unique_cues_changed_against_all": int(
                activation["unique_cues_changed_against_all"]
            ),
            "unique_cues_ge_128": cues_ok,
            "pass": fraction_ok and cues_ok,
        }
        representation_audit = value["carrier_audit"]["representation_controls"]
        if any(representation_audit["carrier_multiset_mismatches"]):
            matched_control_failures.append(f"{name}:representation_multiset")
        if any(representation_audit["fixed_points"]):
            matched_control_failures.append(f"{name}:representation_fixed_points")
        degree = value["degree_preserving_shuffle"]
        if degree["outgoing_weight_mismatches"] or degree["incoming_weight_mismatches"]:
            matched_control_failures.append(f"{name}:degree_margins")
        if value["query_coverage"]["fixed_questions"] != 4096:
            matched_control_failures.append(f"{name}:fixed_questions")
        if any(
            path["shape"] != [4096, 8]
            for path in value["score_paths"].values()
        ):
            matched_control_failures.append(f"{name}:score_shapes")

    both_directions_pass = all(bool(gate["pass"]) for gate in direction_gate.values())
    support0_ok = all(
        value == 0 for value in manifest_audit["support0_contract"].values()
    )
    integrity_pass = not matched_control_failures and support0_ok
    passed = both_directions_pass and integrity_pass
    verdict = (
        "GLIM3_225A_DIRECT_SEMANTIC_PATH_PASS__PERFORMANCE_STILL_CLOSED"
        if passed
        else "NOT_TESTED_DIRECT_SEMANTIC_PATH"
    )
    branch_status = (
        "READY_FOR_SEPARATE_LOW_SEAL_DEVELOPMENT_SCORE"
        if passed
        else "CLOSE_208_SHARED_CARRIER_X_221B_COMBINATION"
    )
    return {
        "experiment": "GLIM3_225A_SHARED_FACTOR_NATURAL_DIRECT_RECON",
        "verdict": verdict,
        "branch_status": branch_status,
        "failed": [
            name for name, gate in direction_gate.items() if not gate["pass"]
        ]
        + matched_control_failures
        + ([] if support0_ok else ["support0_contract"]),
        "performance_opened": False,
        "accuracy_computed": False,
        "answer_fields_used": 0,
        "official_run_available": False,
        "claim_boundary": (
            "직접 의미경로 존재여부만 판정; 정답률·승격·BPC·출력은 전혀 안 엶"
        ),
        "input": {
            "card_sha256": 파일SHA(card_path),
            "runner_sha256": 파일SHA(Path(__file__).resolve()),
            "manifest": manifest_audit,
            "codec": codec_receipt,
            "provenance": provenance,
        },
        "sampling": {**sampling, "RW_split": split_audit},
        "natural_sample": {
            "R_representation_half": r_sample_audit,
            "W_write_half": w_sample_audit,
        },
        "query_audit": {
            "fixed_manifest_questions": len(questions),
            "selection_uses_answer": False,
            "selection_uses_carrier_eligibility": False,
            "missing_carrier_policy": "zero evidence; never exclude",
        },
        "directions": directions,
        "direction_gate": direction_gate,
        "cross_direction_direct_activation": {
            "both_directions_pass": both_directions_pass,
            "matched_controls_pass": not matched_control_failures,
            "support0_manifest_contract_pass": support0_ok,
            "performance_interpretation_allowed": False,
        },
        "resource": guard.receipt(),
        "cost_classification": {
            "required_search": "1% natural R/W direct semantic-path reconnaissance",
            "valid_negative_result": not passed,
            "reusable_asset": (
                "fixed 4096 support-0 adapter + blinded row-structure activation audit"
            ),
            "preventable_error": 0,
            "goal_drift": 0,
        },
    }


def 요약출력(result: Mapping[str, Any]) -> None:
    print("[VERDICT]", result["verdict"])
    print("[BRANCH]", result["branch_status"])
    print("[PERFORMANCE_OPENED]", result["performance_opened"])
    print("[SAMPLING]", json.dumps(result["sampling"], ensure_ascii=False))
    print("[QUERY]", json.dumps(result["query_audit"], ensure_ascii=False))
    print(
        "[DIRECT_ACTIVATION]",
        json.dumps(result["cross_direction_direct_activation"], ensure_ascii=False),
    )
    print("[RESOURCE]", json.dumps(result["resource"], ensure_ascii=False))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--recon", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--receipt", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.selftest:
        print(json.dumps(자기시험(), ensure_ascii=False, sort_keys=True))
        return 0

    root = args.root.resolve()
    receipt_path = (
        args.receipt.resolve()
        if args.receipt is not None
        else root / (정찰영수증이름 if args.recon else 기본영수증이름)
    )
    try:
        result = 직접발동정찰(root) if args.recon else 스모크실행(root)
        원자JSON(receipt_path, result)
        요약출력(result)
        print("[RECEIPT]", receipt_path)
        return 0
    except Exception as exc:
        failure = {
            "experiment": 실험명,
            "verdict": "NOT_TESTED_EXECUTION_ERROR",
            "performance_opened": False,
            "accuracy_computed": False,
            "official_run_available": False,
            "error": f"{type(exc).__name__}: {exc}",
            "runner_sha256": 파일SHA(Path(__file__).resolve()),
        }
        원자JSON(receipt_path, failure)
        print(json.dumps(failure, ensure_ascii=False, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
