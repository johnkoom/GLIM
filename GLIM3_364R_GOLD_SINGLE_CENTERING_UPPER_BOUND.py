#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 364R — 금표준 단일 담화중심 유지·이동 정보상한."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import time
from typing import Any
import zipfile

import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_363R_GOLD_ENTITY_ROLE_TRANSITION_UPPER_BOUND as g363


코드버전 = "GLIM3_364R_GOLD_SINGLE_CENTERING_UPPER_BOUND_V1"
카드경로 = Path("GLIM3_364R_단일담화중심_유지이동_금표준상한카드.md")
출력경로 = Path("_glim3_364r_local")
뒤섞기씨앗들 = (364_201, 364_202, 364_203)
주력우선순위 = (1, 2, 3)  # S > O > X
대조우선순위들 = (
    (1, 3, 2),
    (2, 1, 3),
    (2, 3, 1),
    (3, 1, 2),
    (3, 2, 1),
)
시간상한초 = 600.0


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(1 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 원자JSON(내용: Any, 경로: Path) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_suffix(경로.suffix + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    임시.replace(경로)


def 현재메모리() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def 앞보기목록(역할: dict[bytes, int], 우선순위: tuple[int, int, int]) -> list[bytes]:
    순위 = {역할값: 자리 for 자리, 역할값 in enumerate(우선순위)}
    return sorted(역할, key=lambda 주소: (순위[int(역할[주소])], 주소))


def 뒤보기중심(이전: dict[bytes, int], 현재: dict[bytes, int], 우선순위) -> bytes | None:
    현재실체 = set(현재)
    for 실체 in 앞보기목록(이전, 우선순위):
        if 실체 in 현재실체:
            return 실체
    return None


def 중심상태(
    u0: dict[bytes, int],
    u1: dict[bytes, int],
    u2: dict[bytes, int],
    우선순위: tuple[int, int, int],
) -> tuple[str, int, bytes | None, bytes | None, bytes | None]:
    cb1 = 뒤보기중심(u0, u1, 우선순위)
    cb2 = 뒤보기중심(u1, u2, 우선순위)
    cf2 = 앞보기목록(u2, 우선순위)
    cp2 = cf2[0] if cf2 else None
    if cb2 is None:
        return "NO_CB", 0, cb1, cb2, cp2
    같은중심 = cb1 is not None and cb2 == cb1
    두드러짐 = cb2 == cp2
    if 같은중심 and 두드러짐:
        return "CONTINUE", 4, cb1, cb2, cp2
    if 같은중심 and not 두드러짐:
        return "RETAIN", 3, cb1, cb2, cp2
    if not 같은중심 and 두드러짐:
        return "SMOOTH", 2, cb1, cb2, cp2
    return "ROUGH", 1, cb1, cb2, cp2


def 역할다중집합(역할: dict[bytes, int]) -> collections.Counter[int]:
    return collections.Counter(int(값) for 값 in 역할.values())


def 문서상태들(문서: dict[str, Any], 주소감사: dict[bytes, str]) -> list[g363.문장상태]:
    문서ID = str(문서.get("id", ""))
    return [
        g363.문장역할표(문서ID, 문장, 주소감사)
        for 문장 in 문서.get("sentence", [])
    ]


def 이동가능연쇄(
    연쇄들: list[tuple[g363.문장상태, g363.문장상태, g363.문장상태]],
) -> tuple[
    list[tuple[g363.문장상태, g363.문장상태, g363.문장상태]],
    dict[int, list[tuple[dict[bytes, int], dict[bytes, int]]]],
    dict[str, Any],
]:
    평가 = []
    뒤표: dict[int, list[tuple[dict[bytes, int], dict[bytes, int]]]] = {
        씨앗: [] for 씨앗 in 뒤섞기씨앗들
    }
    감사: collections.Counter[str] = collections.Counter()
    for u0, u1, u2 in 연쇄들:
        감사["시험연쇄"] += 1
        u1이동 = len(u1.역할) >= 2 and len(set(u1.역할.values())) >= 2
        u2이동 = len(u2.역할) >= 2 and len(set(u2.역할.values())) >= 2
        if not (u1이동 or u2이동):
            감사["보류_역할소유권이동불가"] += 1
            continue
        씨앗별 = {}
        무결 = True
        for 씨앗 in 뒤섞기씨앗들:
            b1, a1 = g363.역할뒤섞기(u1, 씨앗)
            b2, a2 = g363.역할뒤섞기(u2, 씨앗 + 1)
            감사[f"씨앗{씨앗}_주소고정"] += a1["address_fixed"] + a2["address_fixed"]
            if set(b1) != set(u1.역할) or set(b2) != set(u2.역할):
                무결 = False
                break
            if 역할다중집합(b1) != 역할다중집합(u1.역할):
                무결 = False
                break
            if 역할다중집합(b2) != 역할다중집합(u2.역할):
                무결 = False
                break
            씨앗별[씨앗] = (b1, b2)
        if not 무결:
            감사["무결성오류"] += 1
            continue
        평가.append((u0, u1, u2))
        for 씨앗 in 뒤섞기씨앗들:
            뒤표[씨앗].append(씨앗별[씨앗])
    감사["공통이동가능연쇄"] = len(평가)
    감사["공통이동가능덮개"] = len(평가) / max(1, 감사["시험연쇄"])
    return 평가, 뒤표, dict(감사)


def 선택요약(평가, 뒤역할들, 우선순위) -> dict[str, Any]:
    우승 = 패배 = 동점 = 상태변화 = 실제합 = 가짜합 = 0
    실제종류: collections.Counter[str] = collections.Counter()
    가짜종류: collections.Counter[str] = collections.Counter()
    for (u0, u1, u2), (b1, b2) in zip(평가, 뒤역할들):
        실제 = 중심상태(u0.역할, u1.역할, u2.역할, 우선순위)
        가짜 = 중심상태(u0.역할, b1, b2, 우선순위)
        우승 += int(실제[1] > 가짜[1])
        패배 += int(실제[1] < 가짜[1])
        동점 += int(실제[1] == 가짜[1])
        상태변화 += int(실제 != 가짜)
        실제합 += int(실제[1])
        가짜합 += int(가짜[1])
        실제종류[실제[0]] += 1
        가짜종류[가짜[0]] += 1
    전체 = max(1, len(평가))
    return {
        "triples": len(평가),
        "wins": int(우승),
        "losses": int(패배),
        "ties": int(동점),
        "center_state_change_rate": 상태변화 / 전체,
        "choice_difference": (우승 - 패배) / 전체,
        "tie_half_preference": (우승 + 0.5 * 동점) / 전체,
        "aligned_score_mean": 실제합 / 전체,
        "shuffled_score_mean": 가짜합 / 전체,
        "aligned_types": dict(실제종류),
        "shuffled_types": dict(가짜종류),
    }


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    시작 = time.perf_counter()
    마감 = 시작 + float(args.deadline_seconds)
    실제자료해시 = g138.sha256_file(g138.CORPUS_ZIP)
    if 실제자료해시 != g138.EXPECTED["corpus_zip"]:
        raise RuntimeError("말뭉치 SHA 불일치")
    with zipfile.ZipFile(g138.CORPUS_ZIP) as 압축:
        with 압축.open(g138.DISCOVERY_MEMBER) as 손잡이:
            자료 = json.load(손잡이)

    주소감사: dict[bytes, str] = {}
    학습문서: set[str] = set()
    시험문서: set[str] = set()
    시험연쇄 = []
    문서들 = list(자료.get("document", []))
    if args.smoke:
        문서들 = 문서들[:32]
    for 문서 in 문서들:
        if time.perf_counter() > 마감:
            raise TimeoutError("벽시계 상한을 넘겨 364R 실행을 중지함")
        문서ID = str(문서.get("id", ""))
        시험 = g363.안정정수(f"363R|fold|{문서ID}") % g363.겹수 == g363.시험겹
        상태들 = 문서상태들(문서, 주소감사)
        if 시험:
            시험문서.add(문서ID)
            시험연쇄.extend(zip(상태들, 상태들[1:], 상태들[2:]))
        else:
            학습문서.add(문서ID)

    평가, 뒤표, 입력감사 = 이동가능연쇄(list(시험연쇄))
    선택 = []
    for 씨앗 in 뒤섞기씨앗들:
        주력 = 선택요약(평가, 뒤표[씨앗], 주력우선순위)
        대조들 = [선택요약(평가, 뒤표[씨앗], 순위) for 순위 in 대조우선순위들]
        최강대조 = max(대조들, key=lambda 행: float(행["choice_difference"]))
        선택.append(
            {
                "seed": int(씨앗),
                "main": 주력,
                "role_priority_controls": [
                    {"priority": list(순위), "metrics": 지표}
                    for 순위, 지표 in zip(대조우선순위들, 대조들)
                ],
                "strongest_control_choice_difference": float(
                    최강대조["choice_difference"]
                ),
                "main_minus_strongest_control": float(주력["choice_difference"])
                - float(최강대조["choice_difference"]),
            }
        )

    결과: dict[str, Any] = {
        "code_version": 코드버전,
        "mode": "actual_type_smoke" if args.smoke else "gold_upper_bound",
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 파일해시(카드경로),
        "corpus_sha256": 실제자료해시,
        "data": {"path": str(g138.CORPUS_ZIP), "member": g138.DISCOVERY_MEMBER},
        "split": {
            "rule": 'SHA256("363R|fold|document_id") mod 5',
            "train_documents": len(학습문서),
            "test_documents": len(시험문서),
            "document_overlap": len(학습문서 & 시험문서),
        },
        "address_audit": {
            "unique_exact_word_addresses": len(주소감사),
            "collision_or_roundtrip_errors": 0,
        },
        "activation_audit": 입력감사,
        "selection": 선택,
        "elapsed_seconds": time.perf_counter() - 시작,
        "peak_rss_proxy_bytes": 현재메모리(),
    }

    if args.smoke:
        결과["gates"] = {"actual_types_reached_terminal_json": True}
        결과["verdict"] = "GLIM3_364R_ACTUAL_TYPE_SMOKE_NO_SCORE"
        결과["claim_boundary"] = "연기시험 수치는 과학판정에 쓰지 않는다."
        return 결과

    관문 = {
        "G1_documents_and_split": len(학습문서) >= 500
        and len(시험문서) >= 100
        and not (학습문서 & 시험문서),
        "G2_test_triples_ge_1000": int(입력감사.get("시험연쇄", 0)) >= 1_000,
        "G3_movable_triples_ge_500_and_coverage_ge_020": int(
            입력감사.get("공통이동가능연쇄", 0)
        ) >= 500
        and float(입력감사.get("공통이동가능덮개", 0.0)) >= 0.20,
        "G4_center_state_change_rate_ge_020": all(
            float(행["main"]["center_state_change_rate"]) >= 0.20 for 행 in 선택
        ),
        "G5_main_choice_difference_ge_020": all(
            float(행["main"]["choice_difference"]) >= 0.20 for 행 in 선택
        ),
        "G6_main_minus_strongest_priority_control_ge_005": all(
            float(행["main_minus_strongest_control"]) >= 0.05 for 행 in 선택
        ),
        "G7_integrity_errors_zero": int(입력감사.get("무결성오류", 0)) == 0
        and len(학습문서 & 시험문서) == 0,
    }
    결과["gates"] = 관문
    결과["failed_gates"] = [열쇠 for 열쇠, 값 in 관문.items() if not 값]
    결과["verdict"] = (
        "GLIM3_364R_GOLD_CENTERING_UPPER_BOUND_PASS"
        if all(관문.values())
        else "GLIM3_364R_GOLD_CENTERING_UPPER_BOUND_FAIL"
    )
    결과["claim_boundary"] = (
        "금표준 S/O/X exact 실체의 단일 담화중심 상한만 판정한다. 자연 훑개·공지시·"
        "엄격미본 낱말·BPC·생성·출력은 판정하지 않는다."
    )
    return 결과


def 인수() -> argparse.Namespace:
    파서 = argparse.ArgumentParser()
    파서.add_argument("--smoke", action="store_true")
    파서.add_argument("--deadline-seconds", type=float, default=시간상한초)
    파서.add_argument("--output-dir", type=Path, default=출력경로)
    return 파서.parse_args()


def main() -> None:
    args = 인수()
    결과 = 실행(args)
    이름 = (
        "glim3_364r_actual_type_smoke.json"
        if args.smoke
        else "glim3_364r_gold_single_centering_upper_bound.json"
    )
    경로 = args.output_dir / 이름
    원자JSON(결과, 경로)
    진행(
        "VERDICT",
        verdict=결과["verdict"],
        triples=결과["activation_audit"].get("공통이동가능연쇄", 0),
        elapsed=round(float(결과["elapsed_seconds"]), 3),
        path=str(경로),
    )
    if not args.smoke and 결과["failed_gates"]:
        진행("FAILED", gates=",".join(결과["failed_gates"]))


if __name__ == "__main__":
    main()
