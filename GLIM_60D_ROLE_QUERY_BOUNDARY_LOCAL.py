#!/usr/bin/env python3
"""GLIM60D: 마지막 문장 경계 뒤의 역할 질의만 유한하게 읽는다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

import GLIM_60_COLAB as g
import GLIM_60C_NATURAL_ROLE_WINDOW_LOCAL as c


실험이름 = "GLIM60D_ROLE_QUERY_BOUNDARY_READ"
문장경계 = ".?!。？！\n"


def 역할질의분리(text: str) -> tuple[str, bool]:
    last = max(text.rfind(mark) for mark in 문장경계)
    if last >= 0:
        tail = text[last + 1 :].strip()
        if tail:
            return tail, True
    return text.strip(), False


def 역할질의읽기(
    text: str,
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, float | int | bool | None | str]:
    query, boundary_found = 역할질의분리(text)
    result = c.최근창읽기(query, ledger, lengths, span)
    return {
        **result,
        "role_query": query,
        "boundary_found": boundary_found,
    }


def 봉인감사(
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, Any]:
    records = []
    for text, expected in g.봉인_역할질의:
        result = 역할질의읽기(str(text), ledger, lengths, span)
        records.append(
            {
                "text": str(text),
                "expected": int(expected),
                **result,
                "correct": result["role_bit"] == int(expected),
            }
        )
    return {
        "queries": len(records),
        "accuracy": sum(int(row["correct"]) for row in records) / len(records),
        "abstentions": sum(int(row["abstained"]) for row in records),
        "records": records,
    }


def 접두부불변감사(
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, Any]:
    prefixes = (
        "짧은 사건이었다.",
        "비가 오던 오후였다. 회의가 오래 이어졌다. 전혀 다른 설명이 앞에 있었다.",
    )
    records = []
    max_abs = 0.0
    for _, agent_text, patient_text in c.자연문맞짝:
        for text in (agent_text, patient_text):
            query, _ = 역할질의분리(text)
            scores = [
                float(역할질의읽기(prefix + " " + query, ledger, lengths, span)["score"])
                for prefix in prefixes
            ]
            difference = abs(scores[0] - scores[1])
            max_abs = max(max_abs, difference)
            records.append(
                {
                    "query": query,
                    "short_prefix_score": scores[0],
                    "long_prefix_score": scores[1],
                    "absolute_difference": difference,
                }
            )
    return {"rows": len(records), "max_abs_error": max_abs, "records": records}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="glim_60_role_lane_only.pt",
    )
    parser.add_argument(
        "--previous-results",
        default="glim_60c_recent_role_window_results.json",
    )
    parser.add_argument(
        "--output",
        default="glim_60d_role_query_boundary_results.json",
    )
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("experiment_name") != "glim_60_role_lane_only_exact_rolling":
        raise AssertionError("GLIM60 정식 체크포인트가 아니다")
    if not payload["metadata"].get("completed"):
        raise AssertionError("완주 봉인이 없다")
    if payload.get("language_path") != "GLIM50_EXACT":
        raise AssertionError("언어 경로가 GLIM50 exact가 아니다")
    if int(payload["metadata"].get("persistent_addition", -1)) != 0:
        raise AssertionError("지속 덧셈 0 봉인이 깨졌다")

    previous = json.loads(
        Path(args.previous_results).read_text(encoding="utf-8")
    )
    if previous.get("verdict") != "GLIM60C_RECENT_ROLE_WINDOW_FAIL":
        raise AssertionError("60C 실패 판정이 봉인되지 않았다")

    ledger = {str(key): float(value) for key, value in payload["ledger"].items()}
    lengths = tuple(int(value) for value in payload["fragment_lengths"])
    span = int(payload["ledger_span"])
    deranged = c.값뒤섞기장부(ledger)

    candidate = c.자연문감사(ledger, lengths, span, 역할질의읽기)
    control = c.자연문감사(deranged, lengths, span, 역할질의읽기)
    sealed = 봉인감사(ledger, lengths, span)
    invariance = 접두부불변감사(ledger, lengths, span)
    no_evidence = 역할질의읽기(
        "앞 문장은 평범하다. 뷁쀍쀍",
        ledger,
        lengths,
        span,
    )
    previous_accuracy = float(previous["candidate_recent_window"]["accuracy"])

    gates = {
        "natural_accuracy_ge_095": candidate["accuracy"] >= 0.95,
        "natural_gain_over_60c_ge_004": (
            candidate["accuracy"] - previous_accuracy >= 0.04
        ),
        "natural_pair_accuracy_ge_090": candidate["pair_accuracy"] >= 0.90,
        "sealed_accuracy_ge_085": sealed["accuracy"] >= 0.85,
        "sealed_drop_le_002": sealed["accuracy"] >= 0.90625 - 0.02,
        "aligned_minus_deranged_ge_015": (
            candidate["accuracy"] - control["accuracy"] >= 0.15
        ),
        "prefix_invariance_exact": invariance["max_abs_error"] == 0.0,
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
            "마지막 문장 경계 뒤 역할 질의만 읽으면 자연 사건문 "
            "접두부 오염을 제거하면서 봉인 역할 읽기를 보존하는가"
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_experiment": payload["experiment_name"],
        "previous_60c_accuracy": previous_accuracy,
        "candidate_query_boundary": candidate,
        "control_deranged_query_boundary": control,
        "sealed_query_boundary": sealed,
        "prefix_invariance": invariance,
        "no_evidence_probe": no_evidence,
        "new_trainable_parameters": 0,
        "new_recurrent_state": 0,
        "persistent_addition": 0,
        "gates": gates,
        "verdict": (
            "GLIM60D_ROLE_QUERY_BOUNDARY_PASS"
            if passed
            else "GLIM60D_ROLE_QUERY_BOUNDARY_FAIL"
        ),
        "claim_boundary": (
            "역할 방향 질의 분리만 판정한다. 참여자 이름 반환과 "
            "자유생성 전역 논리 개선은 주장하지 않는다."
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
                "previous_60c_accuracy": previous_accuracy,
                "boundary_accuracy": candidate["accuracy"],
                "boundary_pair_accuracy": candidate["pair_accuracy"],
                "deranged_accuracy": control["accuracy"],
            },
            ensure_ascii=False,
        )
    )
    print(
        "[SEALED] "
        + json.dumps(
            {
                "accuracy": sealed["accuracy"],
                "abstentions": sealed["abstentions"],
            },
            ensure_ascii=False,
        )
    )
    print("[GATES] " + json.dumps(gates, ensure_ascii=False))
    print(f"[VERDICT] {report['verdict']}")
    print(f"[RESULTS] {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
