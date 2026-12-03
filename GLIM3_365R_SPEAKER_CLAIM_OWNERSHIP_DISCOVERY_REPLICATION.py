#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 365R — 화자별 주장 소유권 발견상한을 exact GLIM 주소로 재현한다."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any
import zipfile

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137


코드버전 = "GLIM3_365R_SPEAKER_CLAIM_OWNERSHIP_DISCOVERY_REPLICATION_V2"
자료경로 = Path(r"D:\COPURS_말뭉치\NIKL Cooperative Dialogue Summary Corpus 2025.zip")
자료멤버 = "SDSC2502601230(구축).json"
예상자료해시 = "0864fb8771c9bcc6ab55e8ea008a12aad1e5c083ae448407aac8707d9b224eef"
카드경로 = Path("GLIM3_365R_화자별주장소유권_발견상한재현카드.md")
출력경로 = Path("_glim3_365r_local")
시간상한초 = 120.0
낱말주소캐시: dict[str, bytes] = {}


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


def 정제낱말들(문자열: str) -> list[str]:
    결과 = []
    for 토막 in str(문자열).split():
        낱말 = "".join(글자 for 글자 in 토막 if "가" <= 글자 <= "힣")
        if 낱말:
            결과.append(낱말)
    return 결과


def 주소들(
    낱말들: list[str],
    주소감사: dict[bytes, str],
) -> list[bytes]:
    결과 = []
    for 낱말 in 낱말들:
        주소 = 낱말주소캐시.get(낱말)
        if 주소 is None:
            주소 = g137.word_address(낱말)
            앞 = 주소감사.setdefault(주소, 낱말)
            if 앞 != 낱말 or g137.restore_word(주소) != 낱말:
                raise RuntimeError("GLIM exact 낱말주소 충돌 또는 왕복오류")
            낱말주소캐시[낱말] = 주소
        결과.append(주소)
    return 결과


def 입력상태만들기(
    문서들: list[dict[str, Any]],
    주소감사: dict[bytes, str],
    마감: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """사람 sentence/SC1/SC2를 전혀 읽지 않고 원발화 화자상태만 만든다."""
    상태들: dict[str, dict[str, Any]] = {}
    감사 = {
        "documents": 0,
        "state_documents": 0,
        "documents_with_at_least_two_speakers": 0,
        "documents_with_fewer_than_two_speakers": 0,
        "utterances": 0,
        "nonempty_utterances": 0,
        "raw_tokens": 0,
    }
    for 문서 in 문서들:
        if time.perf_counter() > 마감:
            raise TimeoutError("365R 입력상태 벽시계 상한 초과")
        감사["documents"] += 1
        문서ID = str(문서.get("id", ""))
        화자순서: list[str] = []
        화자집합: dict[str, set[bytes]] = {}
        화자생토큰수: dict[str, int] = {}
        for 발화 in 문서.get("utterance", []):
            감사["utterances"] += 1
            화자 = str(발화.get("sc_speaker_id", ""))
            if not 화자:
                continue
            if 화자 not in 화자집합:
                화자순서.append(화자)
                화자집합[화자] = set()
                화자생토큰수[화자] = 0
            낱말들 = 정제낱말들(str(발화.get("form", "")))
            if 낱말들:
                감사["nonempty_utterances"] += 1
            감사["raw_tokens"] += len(낱말들)
            화자생토큰수[화자] += len(낱말들)
            화자집합[화자].update(주소들(낱말들, 주소감사))
        if len(화자순서) >= 2:
            감사["documents_with_at_least_two_speakers"] += 1
        else:
            감사["documents_with_fewer_than_two_speakers"] += 1
        상태들[문서ID] = {
            "speakers": tuple(화자순서),
            "sets": 화자집합,
            "token_counts": 화자생토큰수,
        }
        감사["state_documents"] += 1
    return 상태들, 감사


def 팔채점(
    문서들: list[dict[str, Any]],
    상태들: dict[str, dict[str, Any]],
    팔이름: str,
    주소감사: dict[bytes, str],
    마감: float,
) -> dict[str, Any]:
    실제승 = 교환승 = 동점 = 발동 = 0
    길이승 = 길이패 = 길이동점 = 0
    합집합동점 = 0
    유효행 = 0
    화자불일치 = 0
    요약둘아님 = 0
    요약화자중복 = 0
    주장없음제외 = 0
    빈요약제외 = 0
    엄격바꿔말하기행 = 0
    엄격바꿔말하기요약쌍 = 0
    for 문서 in 문서들:
        if time.perf_counter() > 마감:
            raise TimeoutError("365R 채점 벽시계 상한 초과")
        상태 = 상태들.get(str(문서.get("id", "")))
        if 상태 is None:
            continue
        for 소주제 in 문서.get(팔이름, {}).get("sub_topic", []):
            요약행들 = list(소주제.get("speaker_summary", []))
            if len(요약행들) != 2:
                요약둘아님 += 1
                continue
            화자A = str(요약행들[0].get("sc_speaker_id", ""))
            화자B = str(요약행들[1].get("sc_speaker_id", ""))
            if not 화자A or not 화자B or 화자A == 화자B:
                요약화자중복 += 1
                continue
            문자열A = str(요약행들[0].get("summary", ""))
            문자열B = str(요약행들[1].get("summary", ""))
            if "(없음)" in 문자열A or "(없음)" in 문자열B:
                주장없음제외 += 1
                continue
            낱말A = 정제낱말들(문자열A)
            낱말B = 정제낱말들(문자열B)
            if not 낱말A or not 낱말B:
                빈요약제외 += 1
                continue
            if 화자A not in 상태["sets"] or 화자B not in 상태["sets"]:
                화자불일치 += 1
                continue
            집합A = 상태["sets"][화자A]
            집합B = 상태["sets"][화자B]
            대화합집합 = 집합A | 집합B
            요약A = set(주소들(낱말A, 주소감사))
            요약B = set(주소들(낱말B, 주소감사))
            실제 = len(집합A & 요약A) + len(집합B & 요약B)
            교환 = len(집합A & 요약B) + len(집합B & 요약A)
            실제승 += int(실제 > 교환)
            교환승 += int(실제 < 교환)
            동점 += int(실제 == 교환)
            발동 += int(실제 > 0)
            유효행 += 1

            길이차 = (
                int(상태["token_counts"][화자A])
                - int(상태["token_counts"][화자B])
            ) * (len(낱말A) - len(낱말B))
            길이승 += int(길이차 > 0)
            길이패 += int(길이차 < 0)
            길이동점 += int(길이차 == 0)

            # 같은 합집합을 양쪽 화자상태로 쓰면 두 배열은 정의상 동점이다.
            합실제 = len(대화합집합 & 요약A) + len(대화합집합 & 요약B)
            합교환 = len(대화합집합 & 요약B) + len(대화합집합 & 요약A)
            합집합동점 += int(합실제 == 합교환)

            남은A = 요약A - 대화합집합
            남은B = 요약B - 대화합집합
            if 남은A and 남은B:
                엄격바꿔말하기행 += 1
                엄격바꿔말하기요약쌍 += len(남은A) + len(남은B)

    분모 = max(1, 유효행)
    선택차이 = (실제승 - 교환승) / 분모
    길이선택차이 = (길이승 - 길이패) / 분모
    return {
        "arm": 팔이름,
        "valid_rows": 유효행,
        "activation_rows": 발동,
        "activation_rate": 발동 / 분모,
        "aligned_wins": 실제승,
        "swapped_wins": 교환승,
        "ties": 동점,
        "choice_difference": 선택차이,
        "length_wins": 길이승,
        "length_losses": 길이패,
        "length_ties": 길이동점,
        "length_choice_difference": 길이선택차이,
        "main_minus_length_control": 선택차이 - 길이선택차이,
        "union_ties": 합집합동점,
        "speaker_set_mismatches": 화자불일치,
        "excluded_summary_count_not_two": 요약둘아님,
        "excluded_duplicate_or_missing_summary_speaker": 요약화자중복,
        "excluded_no_claim_marker": 주장없음제외,
        "excluded_empty_summary": 빈요약제외,
        "strict_abstractive_rows": 엄격바꿔말하기행,
        "strict_abstractive_row_rate": 엄격바꿔말하기행 / 분모,
        "strict_abstractive_unique_address_total": 엄격바꿔말하기요약쌍,
    }


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    시작 = time.perf_counter()
    마감 = 시작 + float(args.deadline_seconds)
    낱말주소캐시.clear()
    실제자료해시 = 파일해시(자료경로)
    if 실제자료해시 != 예상자료해시:
        raise RuntimeError("협력대화요약 구축본 SHA 불일치")
    with zipfile.ZipFile(자료경로) as 압축:
        with 압축.open(자료멤버) as 손잡이:
            자료 = json.load(손잡이)
    문서들 = list(자료.get("document", []))
    if args.smoke:
        문서들 = 문서들[:8]

    주소감사: dict[bytes, str] = {}
    상태들, 입력감사 = 입력상태만들기(문서들, 주소감사, 마감)
    팔들 = [
        팔채점(문서들, 상태들, 팔, 주소감사, 마감)
        for 팔 in ("SC1", "SC2")
    ]
    주소오류 = sum(int(g137.restore_word(주소) != 낱말) for 주소, 낱말 in 주소감사.items())
    결과: dict[str, Any] = {
        "code_version": 코드버전,
        "mode": "actual_type_smoke" if args.smoke else "opened_discovery_replication",
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 파일해시(카드경로),
        "corpus_sha256": 실제자료해시,
        "data": {"path": str(자료경로), "member": 자료멤버},
        "input_audit": 입력감사,
        "address_audit": {
            "unique_exact_word_addresses": len(주소감사),
            "collision_or_roundtrip_errors": 주소오류,
        },
        "arms": 팔들,
        "elapsed_seconds": time.perf_counter() - 시작,
        "peak_rss_proxy_bytes": 현재메모리(),
        "backprop_used": False,
        "float_learning_used": False,
        "external_pretrained_model_used": False,
        "evaluation_zip_opened": False,
    }
    if args.smoke:
        결과["gates"] = {"actual_types_reached_terminal_json": True}
        결과["verdict"] = "GLIM3_365R_ACTUAL_TYPE_SMOKE_NO_SCORE"
        결과["failed_gates"] = []
        결과["claim_boundary"] = "연기시험 수치는 과학판정에 쓰지 않는다."
        return 결과

    팔표 = {행["arm"]: 행 for 행 in 팔들}
    관문 = {
        "G1_510_source_and_state_documents_no_address_error": (
            int(입력감사["documents"]) == 510
            and int(입력감사["state_documents"]) == 510
            and 주소오류 == 0
        ),
        "G2_each_arm_valid_rows_ge_256": all(
            int(팔표[팔]["valid_rows"]) >= 256 for 팔 in ("SC1", "SC2")
        ),
        "G3_each_arm_activation_ge_020": all(
            float(팔표[팔]["activation_rate"]) >= 0.20 for 팔 in ("SC1", "SC2")
        ),
        "G4_each_arm_choice_difference_ge_020": all(
            float(팔표[팔]["choice_difference"]) >= 0.20 for 팔 in ("SC1", "SC2")
        ),
        "G5_each_arm_main_minus_length_ge_020": all(
            float(팔표[팔]["main_minus_length_control"]) >= 0.20
            for 팔 in ("SC1", "SC2")
        ),
        "G6_union_ties_and_speaker_sets_exact": all(
            int(팔표[팔]["union_ties"]) == int(팔표[팔]["valid_rows"])
            and int(팔표[팔]["speaker_set_mismatches"]) == 0
            for 팔 in ("SC1", "SC2")
        ),
    }
    실패 = [이름 for 이름, 통과 in 관문.items() if not 통과]
    수율자격 = all(
        int(팔표[팔]["strict_abstractive_rows"]) >= 256
        and float(팔표[팔]["strict_abstractive_row_rate"]) >= 0.20
        for 팔 in ("SC1", "SC2")
    )
    결과["gates"] = 관문
    결과["failed_gates"] = 실패
    결과["strict_abstractive_followup_eligible"] = 수율자격
    결과["verdict"] = (
        "GLIM3_365R_SPEAKER_CLAIM_DISCOVERY_REPLICATION_PASS"
        if not 실패
        else "GLIM3_365R_SPEAKER_CLAIM_DISCOVERY_REPLICATION_FAIL"
    )
    결과["claim_boundary"] = (
        "전 510문서 집계가 이미 열린 발견상한 재현이다. 독립승격·미본 바꿔말하기·"
        "학습·생성·출력 향상은 판정하지 않는다."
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
        "glim3_365r_actual_type_smoke.json"
        if args.smoke
        else "glim3_365r_speaker_claim_discovery_replication.json"
    )
    경로 = args.output_dir / 이름
    원자JSON(결과, 경로)
    진행(
        "VERDICT",
        verdict=결과["verdict"],
        sc1_rows=결과["arms"][0]["valid_rows"],
        sc2_rows=결과["arms"][1]["valid_rows"],
        elapsed=round(float(결과["elapsed_seconds"]), 3),
        path=str(경로),
    )
    if not args.smoke and 결과["failed_gates"]:
        진행("FAILED", gates=",".join(결과["failed_gates"]))


if __name__ == "__main__":
    main()
