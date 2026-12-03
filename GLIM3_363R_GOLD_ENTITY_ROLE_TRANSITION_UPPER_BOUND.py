#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 363R — 금표준 담화 실체 역할전이의 정보상한을 감사한다."""

from __future__ import annotations

import argparse
import collections
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Any
import zipfile

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138


코드버전 = "GLIM3_363R_GOLD_ENTITY_ROLE_TRANSITION_UPPER_BOUND_V1"
자료경로 = g138.CORPUS_ZIP
자료멤버 = g138.DISCOVERY_MEMBER
카드경로 = Path("GLIM3_363R_담화실체_역할전이_금표준상한카드.md")
출력경로 = Path("_glim3_363r_local")
시험겹 = 0
겹수 = 5
뒤섞기씨앗들 = (363_201, 363_202, 363_203)
학습대조씨앗 = 363_101
시간상한초 = 600.0
역할코드 = {"S": 1, "O": 2, "X": 3}
역할수 = 3


@dataclass(frozen=True)
class 문장상태:
    문서: str
    문장: str
    역할: dict[bytes, int]


@dataclass(frozen=True)
class 문장쌍:
    문서: str
    이전: 문장상태
    현재: 문장상태


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(1 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 안정정수(문자열: str) -> int:
    return int.from_bytes(hashlib.sha256(문자열.encode("utf-8")).digest()[:8], "big")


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


def 역할올리기(표: dict[str, str], 낱말: str, 역할: str) -> None:
    순위 = {"X": 0, "O": 1, "S": 2}
    이전 = 표.get(낱말)
    if 이전 is None or 순위[역할] > 순위[이전]:
        표[낱말] = 역할


def 문장역할표(문서ID: str, 문장: dict[str, Any], 주소감사: dict[bytes, str]) -> 문장상태:
    낱말역할: dict[str, str] = {}
    for 행 in 문장.get("MP", []):
        낱말 = str(행.get("form", ""))
        if 행.get("label") in g138.NOUN_TAGS and g138.is_hangul_word(낱말):
            역할올리기(낱말역할, 낱말, "X")
    for 의미역 in 문장.get("SRL", []):
        for 낱말 in g138.role_heads(문장, 의미역, "AGT"):
            역할올리기(낱말역할, 낱말, "S")
        for 낱말 in g138.role_heads(문장, 의미역, "THM"):
            역할올리기(낱말역할, 낱말, "O")

    주소역할: dict[bytes, int] = {}
    for 낱말, 역할 in 낱말역할.items():
        주소 = g137.word_address(낱말)
        앞 = 주소감사.setdefault(주소, 낱말)
        if 앞 != 낱말 or g137.restore_word(주소) != 낱말:
            raise RuntimeError("GLIM58 exact 낱말주소 충돌 또는 왕복오류")
        주소역할[주소] = 역할코드[역할]
    return 문장상태(
        문서=문서ID,
        문장=str(문장.get("id", "")),
        역할=주소역할,
    )


def 문서쌍들(문서: dict[str, Any], 주소감사: dict[bytes, str]) -> list[문장쌍]:
    문서ID = str(문서.get("id", ""))
    상태들 = [문장역할표(문서ID, 문장, 주소감사) for 문장 in 문서.get("sentence", [])]
    return [
        문장쌍(문서ID, 앞, 뒤)
        for 앞, 뒤 in zip(상태들, 상태들[1:])
        if 앞.역할 and 뒤.역할
    ]


def 사톨로(길이: int, 씨앗: int) -> list[int]:
    순서 = list(range(길이))
    난수 = random.Random(씨앗)
    for i in range(길이 - 1, 0, -1):
        j = 난수.randrange(i)
        순서[i], 순서[j] = 순서[j], 순서[i]
    return 순서


def 역할뒤섞기(상태: 문장상태, 씨앗: int) -> tuple[dict[bytes, int], dict[str, int]]:
    주소들 = sorted(상태.역할)
    if len(주소들) < 2:
        return dict(상태.역할), {"address_fixed": len(주소들), "role_fixed": len(주소들)}
    순서 = 사톨로(len(주소들), 안정정수(f"{씨앗}|{상태.문서}|{상태.문장}"))
    바뀜 = {주소들[i]: 상태.역할[주소들[순서[i]]] for i in range(len(주소들))}
    return 바뀜, {
        "address_fixed": sum(int(i == 순서[i]) for i in range(len(주소들))),
        "role_fixed": sum(int(상태.역할[주소] == 바뀜[주소]) for 주소 in 주소들),
    }


def 전이세기(쌍들: list[문장쌍], 학습대조: bool = False) -> tuple[list[list[int]], dict[str, int]]:
    횟수 = [[0 for _ in range(역할수)] for _ in range(역할수)]
    감사: collections.Counter[str] = collections.Counter()
    for 쌍 in 쌍들:
        현재역할 = 쌍.현재.역할
        if 학습대조:
            현재역할, 이동 = 역할뒤섞기(쌍.현재, 학습대조씨앗)
            감사["주소고정"] += 이동["address_fixed"]
            감사["역할고정"] += 이동["role_fixed"]
        공유 = set(쌍.이전.역할).intersection(현재역할)
        감사["공유실체발생"] += len(공유)
        감사["공유쌍"] += int(bool(공유))
        for 실체 in 공유:
            a = int(쌍.이전.역할[실체]) - 1
            b = int(현재역할[실체]) - 1
            횟수[a][b] += 1
    return 횟수, dict(감사)


def 초과표(횟수: list[list[int]]) -> list[list[int]]:
    전체 = sum(sum(행) for 행 in 횟수)
    행합 = [sum(행) for 행 in 횟수]
    열합 = [sum(횟수[a][b] for a in range(역할수)) for b in range(역할수)]
    return [
        [max(0, 전체 * 횟수[a][b] - 행합[a] * 열합[b]) for b in range(역할수)]
        for a in range(역할수)
    ]


def 점수(이전: dict[bytes, int], 현재: dict[bytes, int], 표: list[list[int]]) -> int:
    return sum(
        int(표[int(이전[실체]) - 1][int(현재[실체]) - 1])
        for 실체 in set(이전).intersection(현재)
    )


def 평가집합(시험쌍들: list[문장쌍]) -> tuple[list[문장쌍], dict[int, list[dict[bytes, int]]], dict[str, Any]]:
    후보: list[문장쌍] = []
    뒤표: dict[int, list[dict[bytes, int]]] = {씨앗: [] for 씨앗 in 뒤섞기씨앗들}
    감사: collections.Counter[str] = collections.Counter()
    for 쌍 in 시험쌍들:
        감사["시험인접쌍"] += 1
        공유 = set(쌍.이전.역할).intersection(쌍.현재.역할)
        if not 공유:
            감사["보류_공유실체없음"] += 1
            continue
        if len(쌍.현재.역할) < 2 or len(set(쌍.현재.역할.values())) < 2:
            감사["보류_역할소유권이동불가"] += 1
            continue
        씨앗별: dict[int, dict[bytes, int]] = {}
        모두변화 = True
        for 씨앗 in 뒤섞기씨앗들:
            바뀜, 이동 = 역할뒤섞기(쌍.현재, 씨앗)
            감사[f"씨앗{씨앗}_주소고정"] += 이동["address_fixed"]
            공유변화 = sum(int(쌍.현재.역할[e] != 바뀜[e]) for e in 공유)
            if 공유변화 == 0:
                모두변화 = False
                break
            씨앗별[씨앗] = 바뀜
        if not 모두변화:
            감사["보류_공유역할불변"] += 1
            continue
        후보.append(쌍)
        for 씨앗 in 뒤섞기씨앗들:
            뒤표[씨앗].append(씨앗별[씨앗])
    감사["공통이동가능쌍"] = len(후보)
    감사["공통이동가능덮개"] = len(후보) / max(1, 감사["시험인접쌍"])
    return 후보, 뒤표, dict(감사)


def 선택요약(
    쌍들: list[문장쌍],
    뒤역할들: list[dict[bytes, int]],
    표: list[list[int]],
) -> dict[str, Any]:
    우승 = 패배 = 동점 = 실제합 = 가짜합 = 0
    for 쌍, 가짜역할 in zip(쌍들, 뒤역할들):
        실제 = 점수(쌍.이전.역할, 쌍.현재.역할, 표)
        가짜 = 점수(쌍.이전.역할, 가짜역할, 표)
        우승 += int(실제 > 가짜)
        패배 += int(실제 < 가짜)
        동점 += int(실제 == 가짜)
        실제합 += 실제
        가짜합 += 가짜
    전체 = max(1, len(쌍들))
    return {
        "pairs": len(쌍들),
        "wins": int(우승),
        "losses": int(패배),
        "ties": int(동점),
        "choice_difference": (우승 - 패배) / 전체,
        "tie_half_preference": (우승 + 0.5 * 동점) / 전체,
        "aligned_score_mean": 실제합 / 전체,
        "shuffled_score_mean": 가짜합 / 전체,
    }


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    시작 = time.perf_counter()
    마감 = 시작 + float(args.deadline_seconds)
    실제자료해시 = g138.sha256_file(자료경로)
    if 실제자료해시 != g138.EXPECTED["corpus_zip"]:
        raise RuntimeError("말뭉치 SHA 불일치")

    with zipfile.ZipFile(자료경로) as 압축:
        with 압축.open(자료멤버) as 손잡이:
            자료 = json.load(손잡이)

    주소감사: dict[bytes, str] = {}
    학습쌍들: list[문장쌍] = []
    시험쌍들: list[문장쌍] = []
    학습문서: set[str] = set()
    시험문서: set[str] = set()
    문서들 = list(자료.get("document", []))
    if args.smoke:
        문서들 = 문서들[:32]
    for 문서 in 문서들:
        if time.perf_counter() > 마감:
            raise TimeoutError("문서훑기 벽시계 상한")
        문서ID = str(문서.get("id", ""))
        쌍들 = 문서쌍들(문서, 주소감사)
        시험 = 안정정수(f"363R|fold|{문서ID}") % 겹수 == 시험겹
        if 시험:
            시험문서.add(문서ID)
            시험쌍들.extend(쌍들)
        else:
            학습문서.add(문서ID)
            학습쌍들.extend(쌍들)

    횟수, 학습감사 = 전이세기(학습쌍들, 학습대조=False)
    대조횟수, 학습대조감사 = 전이세기(학습쌍들, 학습대조=True)
    표 = 초과표(횟수)
    대조표 = 초과표(대조횟수)
    평가쌍들, 뒤표, 시험감사 = 평가집합(시험쌍들)

    선택 = []
    for 씨앗 in 뒤섞기씨앗들:
        주력 = 선택요약(평가쌍들, 뒤표[씨앗], 표)
        대조 = 선택요약(평가쌍들, 뒤표[씨앗], 대조표)
        선택.append(
            {
                "seed": int(씨앗),
                "main": 주력,
                "training_role_owner_control": 대조,
                "main_minus_control_choice_difference": (
                    float(주력["choice_difference"]) - float(대조["choice_difference"])
                ),
            }
        )

    결과: dict[str, Any] = {
        "code_version": 코드버전,
        "mode": "actual_type_smoke" if args.smoke else "gold_upper_bound",
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 파일해시(카드경로),
        "corpus_sha256": 실제자료해시,
        "data": {"path": str(자료경로), "member": 자료멤버},
        "split": {
            "rule": 'SHA256("363R|fold|document_id") mod 5',
            "test_fold": 시험겹,
            "train_documents": len(학습문서),
            "test_documents": len(시험문서),
            "document_overlap": len(학습문서 & 시험문서),
            "train_sentence_pairs": len(학습쌍들),
            "test_sentence_pairs": len(시험쌍들),
        },
        "address_audit": {
            "unique_exact_word_addresses": len(주소감사),
            "collision_or_roundtrip_errors": 0,
        },
        "training_transition_counts": 횟수,
        "training_transition_excess": 표,
        "training_control_transition_counts": 대조횟수,
        "training_control_transition_excess": 대조표,
        "training_audit": 학습감사,
        "training_control_audit": 학습대조감사,
        "test_activation_audit": 시험감사,
        "selection": 선택,
        "elapsed_seconds": time.perf_counter() - 시작,
        "peak_rss_proxy_bytes": 현재메모리(),
    }

    if args.smoke:
        결과["gates"] = {"actual_types_reached_terminal_json": True}
        결과["verdict"] = "GLIM3_363R_ACTUAL_TYPE_SMOKE_NO_SCORE"
        결과["claim_boundary"] = "연기시험 수치는 과학판정에 쓰지 않는다."
        return 결과

    양의칸 = sum(int(값 > 0) for 행 in 표 for 값 in 행)
    관문 = {
        "G1_documents_and_split": len(학습문서) >= 500
        and len(시험문서) >= 100
        and not (학습문서 & 시험문서),
        "G2_test_adjacent_pairs_ge_1000": len(시험쌍들) >= 1_000,
        "G3_common_movable_pairs_ge_500_and_coverage_ge_020": int(
            시험감사.get("공통이동가능쌍", 0)
        ) >= 500
        and float(시험감사.get("공통이동가능덮개", 0.0)) >= 0.20,
        "G4_address_and_leakage_errors_zero": len(학습문서 & 시험문서) == 0,
        "G5_main_choice_difference_ge_020": all(
            float(행["main"]["choice_difference"]) >= 0.20 for 행 in 선택
        ),
        "G6_main_minus_training_control_ge_010": all(
            float(행["main_minus_control_choice_difference"]) >= 0.10 for 행 in 선택
        ),
        "G7_excess_cells_ge_2_and_not_control_equal": 양의칸 >= 2 and 표 != 대조표,
    }
    결과["gates"] = 관문
    결과["failed_gates"] = [열쇠 for 열쇠, 값 in 관문.items() if not 값]
    결과["verdict"] = (
        "GLIM3_363R_GOLD_ROLE_TRANSITION_UPPER_BOUND_PASS"
        if all(관문.values())
        else "GLIM3_363R_GOLD_ROLE_TRANSITION_UPPER_BOUND_FAIL"
    )
    결과["claim_boundary"] = (
        "금표준 의미역의 exact 실체 역할전이 정보상한만 판정한다. 자연 훑개·공지시·"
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
        "glim3_363r_actual_type_smoke.json"
        if args.smoke
        else "glim3_363r_gold_entity_role_transition_upper_bound.json"
    )
    경로 = args.output_dir / 이름
    원자JSON(결과, 경로)
    진행(
        "VERDICT",
        verdict=결과["verdict"],
        train_docs=결과["split"]["train_documents"],
        test_docs=결과["split"]["test_documents"],
        pairs=결과["test_activation_audit"].get("공통이동가능쌍", 0),
        elapsed=round(float(결과["elapsed_seconds"]), 3),
        path=str(경로),
    )
    if not args.smoke and 결과["failed_gates"]:
        진행("FAILED", gates=",".join(결과["failed_gates"]))


if __name__ == "__main__":
    main()
