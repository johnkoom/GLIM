#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 235A: 독립 문서 8차선 exact C² 순위합의의 자연 직접발동."""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Counter, Mapping, Sequence

import numpy as np

import GLIM3_221B_NATURAL_TWOHOP as v221
import GLIM3_225A_SHARED_FACTOR_NATURAL_SMOKE as v225
import GLIM3_226A_JOINT_FUTURE_GLIM_STATE_TREE as v226
import GLIM3_229A_OVERLAP_BRIDGE_RELIABILITY as v229
import GLIM3_231A_TWO_STEP_MASS_FLOW as v231


실험명 = "GLIM3_235A_EIGHT_WAVE_CONSENSUS"
카드이름 = "GLIM3_235A_여덟물결합의잇셈_자연직접발동_개발카드.md"
스모크영수증 = "GLIM3_235A_EIGHT_WAVE_SMOKE.json"
정찰영수증 = "GLIM3_235A_EIGHT_WAVE_RECON.json"
점수캐시 = "GLIM3_235A_EIGHT_WAVE_SCORES.npz"

차선수 = 8
최대시간초 = 1_200.0
최대RSS바이트 = 3_000_000_000
최소실마리 = 128


class 개발오류(RuntimeError):
    pass


class 자원지킴이(v231.자원지킴이):
    def check(self, stage: str) -> None:
        self.checks += 1
        self.last_stage = stage
        rss = int(v221.frozen.process_rss_bytes())
        self.peak_rss = max(self.peak_rss, rss)
        elapsed = __import__("time").monotonic() - self.started
        if elapsed > 최대시간초:
            raise 개발오류(f"NOT_TESTED_RESOURCE 시간초과 stage={stage}")
        if rss > 최대RSS바이트:
            raise 개발오류(f"NOT_TESTED_RESOURCE RSS초과 stage={stage} rss={rss}")


def 안정차선(person: bytes, *values: str) -> int:
    digest = hashlib.blake2b(digest_size=8, person=person)
    for value in values:
        digest.update(b"\x00")
        digest.update(value.encode("utf-8"))
    return int.from_bytes(digest.digest(), "little") % 차선수


def 차선간선수집(
    rows: Sequence[v221.계보],
    registry: v229.주소표,
    valid_chars: set[str],
    guard: 자원지킴이,
    label: str,
) -> tuple[list[Counter[int]], list[Counter[int]], Counter[int], Mapping[str, Any]]:
    document_lanes: list[Counter[int]] = [collections.Counter() for _ in range(차선수)]
    event_lanes: list[Counter[int]] = [collections.Counter() for _ in range(차선수)]
    global_edges: Counter[int] = collections.Counter()
    document_counts = [0] * 차선수
    event_counts = [0] * 차선수
    records = 0
    sentences = 0
    invalid = 0
    for record_index, (record, text) in enumerate(v221.선택본문(rows, "train"), 1):
        records += 1
        doc_lane = 안정차선(
            b"GLIM235DOCLANE",
            str(record.source),
            str(record.record_id),
            str(record.text_hash),
        )
        document_counts[doc_lane] += 1
        for _sentence, sentence_hash, tokens in v221.문장들(text):
            sentences += 1
            for position in range(len(tokens) - 1):
                left_word, right_word = tokens[position], tokens[position + 1]
                if not (
                    v221.적격(left_word, valid_chars)
                    and v221.적격(right_word, valid_chars)
                ):
                    invalid += 1
                    continue
                left = registry.intern_word(left_word)
                right = registry.intern_word(right_word)
                packed = v229.pair_key(left, right)
                event_lane = 안정차선(
                    b"GLIM235EVENTLN",
                    str(record.text_hash),
                    str(sentence_hash),
                    str(position),
                    left_word,
                    right_word,
                )
                document_lanes[doc_lane][packed] += 1
                event_lanes[event_lane][packed] += 1
                global_edges[packed] += 1
                event_counts[event_lane] += 1
        if record_index % 128 == 0:
            guard.check(f"{label}_COLLECT")
    guard.check(f"{label}_COLLECT_COMPLETE")
    doc_sum: Counter[int] = collections.Counter()
    event_sum: Counter[int] = collections.Counter()
    for lane in document_lanes:
        doc_sum.update(lane)
    for lane in event_lanes:
        event_sum.update(lane)
    if doc_sum != global_edges or event_sum != global_edges:
        raise 개발오류(f"{label} 전역 연결합 불보존")
    return document_lanes, event_lanes, global_edges, {
        "records": records,
        "sentences": sentences,
        "invalid_adjacent_pairs": invalid,
        "edge_occurrences": int(sum(global_edges.values())),
        "edge_types": len(global_edges),
        "document_counts_by_lane": document_counts,
        "event_counts_by_lane": event_counts,
        "document_lane_global_exact": True,
        "event_lane_global_exact": True,
    }


def 한장C2(
    edges: Mapping[int, int], questions: Sequence[Mapping[str, Any]]
) -> tuple[np.ndarray, Mapping[str, Any], Mapping[int, int], Mapping[int, int]]:
    outgoing, incoming, _out_total, frequency, indegree = v231.인접표(edges)
    scores = np.zeros((len(questions), 8), dtype=np.int64)
    maximum = 0
    for qi, question in enumerate(questions):
        left = outgoing.get(int(question["cue"]), {})
        for ci, candidate_value in enumerate(question["candidates"]):
            candidate = int(candidate_value)
            value = sum(
                int(left[bridge]) * int(outgoing[bridge][candidate])
                for bridge in left.keys() & incoming.get(candidate, set())
            )
            if value > np.iinfo(np.int64).max:
                raise 개발오류(f"C2 int64 넘침={value}")
            scores[qi, ci] = value
            maximum = max(maximum, value)
    return scores, {
        "nonzero_cells": int(np.count_nonzero(scores)),
        "maximum": maximum,
        "edge_occurrences": int(sum(edges.values())),
        "edge_types": len(edges),
    }, frequency, indegree


def 차선C2(
    lanes: Sequence[Mapping[int, int]], questions: Sequence[Mapping[str, Any]]
) -> tuple[np.ndarray, list[Mapping[str, Any]]]:
    result = np.zeros((len(questions), 8, 차선수), dtype=np.int64)
    audits = []
    for lane_index, edges in enumerate(lanes):
        scores, audit, _frequency, _indegree = 한장C2(edges, questions)
        result[:, :, lane_index] = scores
        audits.append(audit)
    return result, audits


def 합의점수(lane_scores: np.ndarray) -> np.ndarray:
    if lane_scores.ndim != 3 or lane_scores.shape[1:] != (8, 차선수):
        raise 개발오류(f"합의점수 모양 위반={lane_scores.shape}")
    output = np.zeros(lane_scores.shape[:2], dtype=np.int64)
    for left in range(8):
        for right in range(left + 1, 8):
            votes = np.sign(lane_scores[:, left, :] - lane_scores[:, right, :]).sum(axis=1)
            result = np.sign(votes).astype(np.int64)
            output[:, left] += result
            output[:, right] -= result
    return output


def 위상뒤섞기(
    lane_scores: np.ndarray, questions: Sequence[Mapping[str, Any]]
) -> tuple[np.ndarray, Mapping[str, Any]]:
    shifted = np.empty_like(lane_scores)
    shifts = collections.Counter()
    multiset_errors = 0
    fixed = 0
    for qi, question in enumerate(questions):
        for ci, candidate in enumerate(question["candidates"]):
            digest = hashlib.blake2b(
                int(candidate).to_bytes(8, "little", signed=False),
                digest_size=8,
                person=b"GLIM235PHASE",
            ).digest()
            shift = 1 + int.from_bytes(digest, "little") % (차선수 - 1)
            shifts[shift] += 1
            fixed += int(shift == 0)
            shifted[qi, ci] = np.roll(lane_scores[qi, ci], shift)
            multiset_errors += int(
                not np.array_equal(
                    np.sort(shifted[qi, ci]), np.sort(lane_scores[qi, ci])
                )
            )
    if fixed or multiset_errors:
        raise 개발오류(
            f"위상뒤섞기 계약 위반 fixed={fixed} multiset={multiset_errors}"
        )
    return shifted, {
        "shift_histogram": {str(key): value for key, value in sorted(shifts.items())},
        "fixed_rotations": fixed,
        "multiset_errors": multiset_errors,
    }


def 직접발동(
    main: np.ndarray,
    controls: Mapping[str, np.ndarray],
    questions: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    signature = v226.행서명(main)
    fractions = {}
    cues = {}
    for name, control in controls.items():
        changed = np.any(signature != v226.행서명(control), axis=1)
        fractions[name] = float(np.mean(changed))
        cues[name] = len(
            {
                str(question["cue_text"])
                for question, flag in zip(questions, changed.tolist())
                if flag
            }
        )
    return {
        "row_difference_fraction": fractions,
        "changed_unique_cues": cues,
        "main_nonzero_cells": int(np.count_nonzero(main)),
        "performance_opened": False,
    }


def 직접지지(questions: Sequence[Mapping[str, Any]], edges: Mapping[int, int]) -> int:
    return sum(
        int(edges.get(v229.pair_key(int(question["cue"]), int(candidate)), 0))
        for question in questions
        for candidate in question["candidates"]
    )


def 한방향(
    label: str,
    rows: Sequence[v221.계보],
    registry: v229.주소표,
    valid_chars: set[str],
    questions: Sequence[Mapping[str, Any]],
    guard: 자원지킴이,
) -> tuple[Mapping[str, Any], dict[str, np.ndarray]]:
    doc_lanes, event_lanes, global_edges, collection = 차선간선수집(
        rows, registry, valid_chars, guard, label
    )
    doc_scores, doc_audits = 차선C2(doc_lanes, questions)
    event_scores, event_audits = 차선C2(event_lanes, questions)
    global_c2, global_audit, frequency, indegree = 한장C2(global_edges, questions)
    phase_scores, phase_audit = 위상뒤섞기(doc_scores, questions)
    scores = {
        "main_consensus": 합의점수(doc_scores),
        "lane_sum": doc_scores.sum(axis=2),
        "global_C2": global_c2,
        "phase_deranged_consensus": 합의점수(phase_scores),
        "event_lane_consensus": 합의점수(event_scores),
    }
    scores.update(v226.단순대조점수(questions, frequency, indegree))
    activation = 직접발동(
        scores["main_consensus"],
        {
            name: scores[name]
            for name in (
                "lane_sum",
                "global_C2",
                "phase_deranged_consensus",
                "event_lane_consensus",
            )
        },
        questions,
    )
    support = 직접지지(questions, global_edges)
    if support:
        raise 개발오류(f"{label} support-0 위반={support}")
    body = {
        "documents": len(rows),
        "collection": collection,
        "document_lane_audits": doc_audits,
        "event_lane_audits": event_audits,
        "global_audit": global_audit,
        "phase_control": phase_audit,
        "activation": activation,
        "direct_support": support,
        "score_audits": {name: v226.점수감사(value) for name, value in scores.items()},
        "answer_fields_used": 0,
    }
    del doc_lanes, event_lanes, global_edges, doc_scores, event_scores, phase_scores
    gc.collect()
    guard.check(f"{label}_COMPLETE")
    return body, scores


def 쌍부호합의(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(v226.행서명(left) == v226.행서명(right)))


def 판정(
    bodies: Mapping[str, Mapping[str, Any]],
    score_sets: Mapping[str, Mapping[str, np.ndarray]],
    smoke: bool,
) -> tuple[str, Mapping[str, Any]]:
    if smoke:
        checks = {
            label: {
                "edges_ge_1024": int(body["collection"]["edge_occurrences"]) >= 1024,
                "global_sums_exact": bool(
                    body["collection"]["document_lane_global_exact"]
                    and body["collection"]["event_lane_global_exact"]
                ),
                "support0": int(body["direct_support"]) == 0,
            }
            for label, body in bodies.items()
        }
        passed = all(all(direction.values()) for direction in checks.values())
        return (
            "GLIM3_235A_SMOKE_PASS" if passed else "NOT_TESTED_SMOKE_BASE_RATE",
            {"directions": checks, "pass": passed, "performance_opened": False},
        )

    matched = (
        "lane_sum",
        "global_C2",
        "phase_deranged_consensus",
        "event_lane_consensus",
    )
    direction_checks = {}
    for label, body in bodies.items():
        activation = body["activation"]
        checks = {
            f"{name}_row_diff_ge_30pct": float(
                activation["row_difference_fraction"][name]
            )
            >= 0.30
            for name in matched
        }
        checks.update(
            {
                f"{name}_changed_cues_ge_128": int(
                    activation["changed_unique_cues"][name]
                )
                >= 최소실마리
                for name in matched
            }
        )
        checks["global_sums_exact"] = bool(
            body["collection"]["document_lane_global_exact"]
            and body["collection"]["event_lane_global_exact"]
        )
        checks["support0"] = int(body["direct_support"]) == 0
        direction_checks[label] = {"checks": checks, "pass": all(checks.values())}

    agreements = {
        name: 쌍부호합의(score_sets["R"][name], score_sets["W"][name])
        for name in (
            "main_consensus",
            "phase_deranged_consensus",
            "event_lane_consensus",
        )
    }
    strongest = max(
        agreements["phase_deranged_consensus"], agreements["event_lane_consensus"]
    )
    agreement_gain = agreements["main_consensus"] - strongest
    agreement_pass = agreement_gain >= 0.05
    passed = all(value["pass"] for value in direction_checks.values()) and agreement_pass
    return (
        "GLIM3_235A_DIRECT_PATH_PASS__PERFORMANCE_CLOSED"
        if passed
        else "GLIM3_235A_CLOSE_EIGHT_WAVE_CONSENSUS",
        {
            "directions": direction_checks,
            "agreements": agreements,
            "main_gain_over_strongest_structure_control": agreement_gain,
            "agreement_gain_ge_5pct": agreement_pass,
            "pass": passed,
            "performance_opened": False,
        },
    )


def 점수저장(root: Path, score_sets: Mapping[str, Mapping[str, np.ndarray]]) -> Mapping[str, Any]:
    arrays = {
        f"{direction}__{name}": value
        for direction, scores in score_sets.items()
        for name, value in scores.items()
    }
    path = root / 점수캐시
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)
    return {
        "file": path.name,
        "sha256": v226.파일SHA(path),
        "arrays": {name: v226.점수감사(value) for name, value in arrays.items()},
        "answer_fields_used": 0,
    }


def 자기시험() -> Mapping[str, Any]:
    lanes = np.zeros((1, 8, 차선수), dtype=np.int64)
    lanes[0, 0, :5] = 3
    lanes[0, 1, 5:] = 100
    consensus = 합의점수(lanes)
    if not consensus[0, 0] > consensus[0, 1]:
        raise 개발오류("SELFTEST 다수차선 후보가 이기지 않음")
    if int(consensus.sum()) != 0:
        raise 개발오류("SELFTEST Copeland 반대칭 위반")
    questions = [{"candidates": list(range(8))}]
    shifted, audit = 위상뒤섞기(lanes, questions)
    if audit["multiset_errors"] or audit["fixed_rotations"]:
        raise 개발오류("SELFTEST 위상대조 위반")
    if not all(
        np.array_equal(np.sort(lanes[0, i]), np.sort(shifted[0, i]))
        for i in range(8)
    ):
        raise 개발오류("SELFTEST 위상 다중집합")
    return {
        "status": "SELF_TEST_PASS",
        "copeland_antisymmetric": True,
        "majority_beats_single_large_lane": True,
        "phase_multiset_exact": True,
    }


def 실행(root: Path, smoke: bool) -> Mapping[str, Any]:
    guard = 자원지킴이()
    card = root / 카드이름
    if not card.is_file():
        raise 개발오류(f"카드 없음={card}")
    source_questions, manifest_audit = v225.매니페스트열기(root)
    question_text, question_audit = v226.가린문항들(source_questions, smoke)
    dictionary, codec_audit = v226.글몸사전열기(root, guard)
    addressed, address_audit = v226.문항주소(question_text, dictionary)
    registry = v229.주소표(dictionary)
    questions = v229.query_ids(addressed, registry)
    codec, _codec_receipt = v221.frozen.load_codec(root, guard)
    valid_chars = set(codec.chars[1:])
    all_rows, provenance = v221.계보읽기(guard)
    selected, sample_audit = v229.fixed_rows(all_rows, smoke)
    left, right, split_audit = v226.절반나누기(selected, v229.분할표지)
    bodies = {}
    scores = {}
    for label, rows in (("R", left), ("W", right)):
        body, score_set = 한방향(
            label, rows, registry, valid_chars, questions, guard
        )
        bodies[label] = body
        scores[label] = score_set
    verdict, gate = 판정(bodies, scores, smoke)
    score_cache = None if smoke else 점수저장(root, scores)
    result = {
        "experiment": 실험명,
        "mode": "smoke_1_over_100" if smoke else "full_natural_direct_recon",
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
            "rw_split": split_audit,
        },
        "codec": {**dict(codec_audit), **dict(registry.audit())},
        "algorithm": {
            "lanes": 차선수,
            "lane_score": "exact C_l squared",
            "aggregation": "pairwise lane-sign majority then Copeland sum",
            "backprop": False,
            "float_learning": False,
            "hamming_semantics": False,
        },
        "bodies": bodies,
        "gate": gate,
        "score_cache": score_cache,
        "resources": guard.snapshot(),
    }
    return result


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
