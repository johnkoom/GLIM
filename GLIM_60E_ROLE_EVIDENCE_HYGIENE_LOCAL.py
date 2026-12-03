#!/usr/bin/env python3
"""GLIM60E: 공통 역할명사 꼬리 착시를 버리고 약한 읽기는 보류한다."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import torch

import GLIM_50_COLAB as base50
import GLIM_50D_EVENT_CONDITIONED_ADDRESS_ROUTER_LOCAL as families50d
import GLIM_60_COLAB as g
import GLIM_60C_NATURAL_ROLE_WINDOW_LOCAL as c
import GLIM_60D_ROLE_QUERY_BOUNDARY_LOCAL as d


실험이름 = "GLIM60E_ROLE_EVIDENCE_HYGIENE_ABSTENTION"
역할명사 = ("사람은", "쪽은", "대상은", "상대는")
최소실질증거 = 2


def 질의행(
    groups: Iterable[Any],
) -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for family in groups:
        for query in family.agent_queries:
            rows.append((str(query), 1))
        for query in family.patient_queries:
            rows.append((str(query), 0))
    return rows


def 글림50봉인행() -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for _, agent_queries, patient_queries in base50.ROLE_SEALED_FAMILIES:
        rows.extend((str(query), 1) for query in agent_queries)
        rows.extend((str(query), 0) for query in patient_queries)
    return rows


def 역할명사시작(normalized: str) -> int | None:
    for noun in 역할명사:
        suffix = " " + noun
        if normalized.endswith(suffix):
            return len(normalized) - len(noun)
    return None


def 청결증거(
    text: str,
    ledger: dict[str, float],
    lengths: tuple[int, ...],
) -> list[tuple[str, float]]:
    normalized = g.질의_정규화(text)
    noun_start = 역할명사시작(normalized)
    evidence: dict[str, float] = {}
    for length in lengths:
        for begin in range(0, len(normalized) - length + 1):
            fragment = normalized[begin : begin + length]
            key = f"{length}\t{fragment}"
            if key not in ledger or math.isclose(ledger[key], 0.0, abs_tol=1.0e-15):
                continue
            # 역할명사 앞 한 글자에서 시작한 조각은 공통 꼬리 착시다.
            if noun_start is not None and begin >= noun_start - 2:
                continue
            evidence[key] = float(ledger[key])
    return sorted(evidence.items())


def 청결역할읽기(
    text: str,
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, float | int | bool | None | str]:
    query, boundary_found = d.역할질의분리(text)
    recent = query[-span:]
    evidence = 청결증거(recent, ledger, lengths)
    score = (
        float(sum(value for _, value in evidence) / math.sqrt(len(evidence)))
        if evidence
        else 0.0
    )
    abstained = len(evidence) < 최소실질증거
    return {
        "score": score,
        "role_bit": None if abstained else int(score >= 0.0),
        "evidence_hits": len(evidence),
        "abstained": abstained,
        "role_query": query,
        "boundary_found": boundary_found,
    }


def 선택감사(
    rows: list[tuple[str, int]],
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, Any]:
    records = []
    for text, expected in rows:
        result = 청결역할읽기(text, ledger, lengths, span)
        answered = not bool(result["abstained"])
        correct = answered and result["role_bit"] == expected
        wrong = answered and result["role_bit"] != expected
        records.append(
            {
                "text": text,
                "expected": expected,
                **result,
                "answered": answered,
                "correct": correct,
                "wrong": wrong,
            }
        )
    answered_count = sum(int(row["answered"]) for row in records)
    correct_count = sum(int(row["correct"]) for row in records)
    wrong_count = sum(int(row["wrong"]) for row in records)
    total = len(records)
    return {
        "queries": total,
        "answered": answered_count,
        "correct": correct_count,
        "wrong": wrong_count,
        "coverage": answered_count / total,
        "selective_accuracy": (
            correct_count / answered_count if answered_count else 0.0
        ),
        "total_correct_rate": correct_count / total,
        "wrong_direction_rate": wrong_count / total,
        "records": records,
    }


def 자연문행() -> list[tuple[str, int]]:
    rows: list[tuple[str, int]] = []
    for _, agent_text, patient_text in c.자연문맞짝:
        rows.extend(((agent_text, 1), (patient_text, 0)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="glim_60_role_lane_only.pt",
    )
    parser.add_argument(
        "--previous-results",
        default="glim_60d_role_query_boundary_results.json",
    )
    parser.add_argument(
        "--output",
        default="glim_60e_role_evidence_hygiene_results.json",
    )
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("experiment_name") != "glim_60_role_lane_only_exact_rolling":
        raise AssertionError("GLIM60 정식 체크포인트가 아니다")
    if payload.get("language_path") != "GLIM50_EXACT":
        raise AssertionError("언어 경로가 GLIM50 exact가 아니다")
    if int(payload["metadata"].get("persistent_addition", -1)) != 0:
        raise AssertionError("지속 덧셈 0 봉인이 깨졌다")
    previous = json.loads(
        Path(args.previous_results).read_text(encoding="utf-8")
    )
    if previous.get("verdict") != "GLIM60D_ROLE_QUERY_BOUNDARY_FAIL":
        raise AssertionError("60D 실패 판정이 봉인되지 않았다")

    ledger = {str(key): float(value) for key, value in payload["ledger"].items()}
    lengths = tuple(int(value) for value in payload["fragment_lengths"])
    span = int(payload["ledger_span"])
    deranged = c.값뒤섞기장부(ledger)

    natural_rows = 자연문행()
    dev_rows = 질의행(families50d.DEV_FAMILIES)
    sealed_rows = 질의행(families50d.SEALED_FAMILIES)
    independent_rows = 글림50봉인행()
    natural = 선택감사(natural_rows, ledger, lengths, span)
    natural_control = 선택감사(natural_rows, deranged, lengths, span)
    dev = 선택감사(dev_rows, ledger, lengths, span)
    sealed = 선택감사(sealed_rows, ledger, lengths, span)
    independent = 선택감사(independent_rows, ledger, lengths, span)
    no_evidence = 청결역할읽기(
        "앞 문장은 평범하다. 뷁쀍쀍",
        ledger,
        lengths,
        span,
    )

    gates = {
        "natural_wrong_zero": natural["wrong"] == 0,
        "natural_coverage_ge_080": natural["coverage"] >= 0.80,
        "natural_selective_accuracy_eq_1": natural["selective_accuracy"] == 1.0,
        "sealed_selective_accuracy_ge_095": (
            sealed["selective_accuracy"] >= 0.95
        ),
        "sealed_coverage_ge_075": sealed["coverage"] >= 0.75,
        "dev_selective_accuracy_ge_090": dev["selective_accuracy"] >= 0.90,
        "dev_coverage_ge_060": dev["coverage"] >= 0.60,
        "independent_selective_accuracy_ge_090": (
            independent["selective_accuracy"] >= 0.90
        ),
        "independent_coverage_ge_060": independent["coverage"] >= 0.60,
        "natural_aligned_control_gap_ge_015": (
            natural["total_correct_rate"]
            - natural_control["total_correct_rate"]
            >= 0.15
        ),
        "no_evidence_abstains": bool(no_evidence["abstained"])
        and no_evidence["role_bit"] is None,
        "language_path_unchanged": payload["language_path"] == "GLIM50_EXACT",
        "persistent_addition_zero": (
            int(payload["metadata"]["persistent_addition"]) == 0
        ),
    }
    passed = all(gates.values())
    report = {
        "experiment_name": 실험이름,
        "question": (
            "공통 역할명사 꼬리 착시를 버리고 실질 증거가 약하면 "
            "보류해 자연문 오방향 지시를 없애는가"
        ),
        "checkpoint": str(checkpoint),
        "minimum_substantive_evidence": 최소실질증거,
        "natural": natural,
        "natural_deranged_control": natural_control,
        "dev_50d": dev,
        "sealed_50d": sealed,
        "independent_glim50_sealed": independent,
        "no_evidence_probe": no_evidence,
        "new_trainable_parameters": 0,
        "new_recurrent_state": 0,
        "persistent_addition": 0,
        "gates": gates,
        "verdict": (
            "GLIM60E_ROLE_EVIDENCE_HYGIENE_PASS"
            if passed
            else "GLIM60E_ROLE_EVIDENCE_HYGIENE_FAIL"
        ),
        "claim_boundary": (
            "응답한 역할 방향의 정밀도만 판정한다. 판정 보류는 "
            "정답이 아니며 참여자 이름 반환도 주장하지 않는다."
        ),
    }
    Path(args.output).write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        "[NATURAL] "
        + json.dumps(
            {
                key: natural[key]
                for key in (
                    "queries",
                    "answered",
                    "correct",
                    "wrong",
                    "coverage",
                    "selective_accuracy",
                )
            },
            ensure_ascii=False,
        )
    )
    print(
        "[OTHER] "
        + json.dumps(
            {
                "dev": {
                    "coverage": dev["coverage"],
                    "accuracy": dev["selective_accuracy"],
                },
                "sealed": {
                    "coverage": sealed["coverage"],
                    "accuracy": sealed["selective_accuracy"],
                },
                "independent": {
                    "coverage": independent["coverage"],
                    "accuracy": independent["selective_accuracy"],
                },
            },
            ensure_ascii=False,
        )
    )
    print("[GATES] " + json.dumps(gates, ensure_ascii=False))
    print(f"[VERDICT] {report['verdict']}")
    print(f"[RESULTS] {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
