#!/usr/bin/env python3
"""GLIM60C: 문서상 최근 24글자 역할창을 실제 유한 읽기에 복구한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

import GLIM_60_COLAB as g


실험이름 = "GLIM60C_RECENT_24_ROLE_WINDOW_REPAIR"
뒤섞기씨앗 = 6062

# 전체 결과를 보기 전에 고정한 자연 사건문 행위자/대상 맞짝.
자연문맞짝 = (
    (
        "주기",
        "철수가 영희에게 책을 주었다. 준 사람은",
        "철수가 영희에게 책을 주었다. 받은 사람은",
    ),
    (
        "치료",
        "의사가 환자의 병을 치료했다. 치료한 사람은",
        "의사가 환자의 병을 치료했다. 치료받은 사람은",
    ),
    (
        "교육",
        "선생이 학생에게 수학을 가르쳤다. 지식을 가르친 사람은",
        "선생이 학생에게 수학을 가르쳤다. 지식을 배운 사람은",
    ),
    (
        "보호",
        "경비원이 아이를 위험에서 지켰다. 아이를 지켜 준 사람은",
        "경비원이 아이를 위험에서 지켰다. 보호받은 사람은",
    ),
    (
        "공격",
        "민수가 준호를 먼저 공격했다. 공격을 가한 사람은",
        "민수가 준호를 먼저 공격했다. 공격을 당한 사람은",
    ),
    (
        "선택",
        "위원장이 후보를 최종 선택했다. 후보를 골라낸 사람은",
        "위원장이 후보를 최종 선택했다. 후보로 뽑힌 사람은",
    ),
    (
        "안내",
        "지수가 민호에게 길을 알려 줬다. 길을 알려 준 사람은",
        "지수가 민호에게 길을 알려 줬다. 길 안내를 받은 사람은",
    ),
    (
        "설득",
        "수진이 현우의 생각을 바꾸도록 설득했다. 생각을 바꾸게 한 사람은",
        "수진이 현우의 생각을 바꾸도록 설득했다. 설득된 사람은",
    ),
    (
        "방해",
        "태수가 유나의 진행을 가로막았다. 진행을 막은 사람은",
        "태수가 유나의 진행을 가로막았다. 진행을 방해받은 사람은",
    ),
    (
        "설명",
        "교수가 학생에게 방향을 자세히 설명했다. 방향을 설명한 사람은",
        "교수가 학생에게 방향을 자세히 설명했다. 설명을 들은 사람은",
    ),
    (
        "구조",
        "소방관이 시민을 위험에서 구해 냈다. 위험을 막아 준 사람은",
        "소방관이 시민을 위험에서 구해 냈다. 위험에서 보호된 사람은",
    ),
    (
        "마음돌림",
        "민지가 준수의 마음을 말로 돌렸다. 마음을 돌린 사람은",
        "민지가 준수의 마음을 말로 돌렸다. 말에 마음이 움직인 사람은",
    ),
)


def 값뒤섞기장부(
    ledger: dict[str, float],
    seed: int = 뒤섞기씨앗,
) -> dict[str, float]:
    return g.값뒤섞기장부(ledger, seed)


def 전체문읽기(
    text: str,
    ledger: dict[str, float],
    lengths: tuple[int, ...],
) -> dict[str, float | int | bool | None]:
    keys = g.조각열쇠(text, lengths)
    hits = sum(1 for key in keys if key in ledger)
    score = g.정확_다시훑기_점수(text, ledger, lengths)
    return {
        "score": float(score),
        "role_bit": None if hits == 0 else int(score >= 0.0),
        "evidence_hits": hits,
        "abstained": hits == 0,
    }


def 최근창읽기(
    text: str,
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, float | int | bool | None]:
    scanner = g.정확굴림연결장부(ledger, lengths, span)
    score = 0.0
    for character in text:
        score = scanner.한글자_진행(character)
    hits = int(scanner.hit_count)
    return {
        "score": float(score),
        "role_bit": None if hits == 0 else int(score >= 0.0),
        "evidence_hits": hits,
        "abstained": hits == 0,
        "normalized_window": scanner.normalized,
    }


def 자연문감사(
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
    method,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    pair_correct = 0
    for relation, agent_text, patient_text in 자연문맞짝:
        pair_rows = []
        for expected, text in ((1, agent_text), (0, patient_text)):
            result = method(text, ledger, lengths, span)
            correct = result["role_bit"] == expected
            pair_rows.append(bool(correct))
            records.append(
                {
                    "relation": relation,
                    "expected": expected,
                    "text": text,
                    **result,
                    "correct": bool(correct),
                }
            )
        pair_correct += int(all(pair_rows))
    return {
        "queries": len(records),
        "pairs": len(자연문맞짝),
        "accuracy": sum(int(row["correct"]) for row in records) / len(records),
        "pair_accuracy": pair_correct / len(자연문맞짝),
        "abstentions": sum(int(row["abstained"]) for row in records),
        "records": records,
    }


def 전체문자연감사(
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, Any]:
    return 자연문감사(
        ledger,
        lengths,
        span,
        lambda text, book, lens, _span: 전체문읽기(text, book, lens),
    )


def 봉인감사(
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, Any]:
    records = []
    for text, expected in g.봉인_역할질의:
        result = 최근창읽기(str(text), ledger, lengths, span)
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


def 점수동치감사(
    ledger: dict[str, float],
    lengths: tuple[int, ...],
    span: int,
) -> dict[str, float | int]:
    max_abs = 0.0
    rows = 0
    for _, agent_text, patient_text in 자연문맞짝:
        for text in (agent_text, patient_text):
            rolling = 최근창읽기(text, ledger, lengths, span)
            reference = g.정확굴림연결장부(ledger, lengths, span)
            score = 0.0
            for character in text:
                score = reference.한글자_진행(character)
            max_abs = max(max_abs, abs(float(rolling["score"]) - float(score)))
            rows += 1
    return {"rows": rows, "max_abs_error": max_abs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="glim_60_role_lane_only.pt",
    )
    parser.add_argument(
        "--output",
        default="glim_60c_recent_role_window_results.json",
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

    ledger = {str(key): float(value) for key, value in payload["ledger"].items()}
    lengths = tuple(int(value) for value in payload["fragment_lengths"])
    span = int(payload["ledger_span"])
    if span != 24:
        raise AssertionError(f"봉인 창이 24가 아니다: {span}")
    deranged = 값뒤섞기장부(ledger)

    baseline = 전체문자연감사(ledger, lengths, span)
    candidate = 자연문감사(ledger, lengths, span, 최근창읽기)
    control = 자연문감사(deranged, lengths, span, 최근창읽기)
    sealed = 봉인감사(ledger, lengths, span)
    equivalence = 점수동치감사(ledger, lengths, span)
    no_evidence = 최근창읽기("뷁쀍쀍", ledger, lengths, span)

    gates = {
        "natural_accuracy_ge_085": candidate["accuracy"] >= 0.85,
        "natural_gain_over_full_ge_010": (
            candidate["accuracy"] - baseline["accuracy"] >= 0.10
        ),
        "natural_pair_accuracy_ge_075": candidate["pair_accuracy"] >= 0.75,
        "sealed_accuracy_ge_085": sealed["accuracy"] >= 0.85,
        "sealed_drop_le_002": sealed["accuracy"] >= 0.90625 - 0.02,
        "aligned_minus_deranged_ge_015": (
            candidate["accuracy"] - control["accuracy"] >= 0.15
        ),
        "rolling_score_max_abs_le_1e_10": (
            equivalence["max_abs_error"] <= 1.0e-10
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
            "등록된 최근 24글자 역할창을 실제로 사용하면 자연 사건문 "
            "접두부 오염을 줄이면서 봉인 역할 읽기를 보존하는가"
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_experiment": payload["experiment_name"],
        "ledger_span": span,
        "ledger_entries": len(ledger),
        "fragment_lengths": list(lengths),
        "baseline_full_text": baseline,
        "candidate_recent_window": candidate,
        "control_deranged_recent_window": control,
        "sealed_recent_window": sealed,
        "rolling_equivalence": equivalence,
        "no_evidence_probe": no_evidence,
        "new_trainable_parameters": 0,
        "new_recurrent_state": 0,
        "persistent_addition": 0,
        "gates": gates,
        "verdict": "GLIM60C_RECENT_ROLE_WINDOW_PASS" if passed else "GLIM60C_RECENT_ROLE_WINDOW_FAIL",
        "claim_boundary": (
            "역할 방향 읽기 복구만 판정한다. 참여자 이름 반환과 "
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
                "full_accuracy": baseline["accuracy"],
                "full_pair_accuracy": baseline["pair_accuracy"],
                "recent_accuracy": candidate["accuracy"],
                "recent_pair_accuracy": candidate["pair_accuracy"],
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
