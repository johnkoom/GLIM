#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 333P — 사후 정답균형 조건부 묶음의 직접발동 정찰.

held-out 정답을 사용해 묶음을 만들지만 여덟 정답을 완전히 대칭 배치한다.
성능점수·CCTC경로·정확도는 보지 않고 수율과 누출계약만 검사한다.
"""

from __future__ import annotations

import collections
import hashlib
from pathlib import Path
import runpy
import time


코드버전 = "GLIM3_333P_POSTHOC_BALANCED_MATCHED_SET_DIRECT_V1"
시한초 = 600.0
구간별필요묶음 = 32
후보수 = 8
빈도칸폭 = 128

폴더 = Path(__file__).parent
기반경로 = 폴더 / "GLIM3_327A_1G대2G_누출없는_코랩복붙용_풀코드.py"
감사경로 = 폴더 / "GLIM3_332P_균형여덟묶음_직접발동정찰.py"
출력폴더 = Path("_glim3_333p_direct_scout")
결과경로 = 출력폴더 / "glim3_333p_posthoc_balanced_direct_scout_results.json"


def 고정해시(영역: str, *값) -> str:
    본문 = "|".join(str(x) for x in 값)
    return hashlib.sha256(f"GLIM3-333P|{영역}|{본문}".encode("utf-8")).hexdigest()


def 시한검사(시작: float, 단계: str) -> None:
    if time.perf_counter() - 시작 > 시한초:
        raise TimeoutError(단계)


def 질의풀(시험행, 낱말번호, 빈도순위, 직접쌍, 폭, 큰그래프, 시작시각):
    """자기 정답과 정·역 raw 공기가 0인 질의를 빈도칸별로 모은다."""
    풀 = {"기존": collections.defaultdict(list), "추가": collections.defaultdict(list)}
    원시 = collections.Counter()
    csr = 큰그래프["csr"]
    for 구간 in ("기존", "추가"):
        for 문서해시, 문장 in 시험행[구간]:
            시한검사(시작시각, "query_pool")
            번호열 = [낱말번호.get(낱말, -1) for 낱말 in 문장]
            for 출발, 정답 in zip(번호열, 번호열[1:]):
                if 출발 < 0 or 정답 < 0 or 출발 == 정답:
                    continue
                if csr.indptr[출발] == csr.indptr[출발 + 1]:
                    continue
                if 출발 * 폭 + 정답 in 직접쌍 or 정답 * 폭 + 출발 in 직접쌍:
                    continue
                칸 = 빈도순위[정답] // 빈도칸폭
                풀[구간][칸].append({
                    "group": 문서해시, "source": 출발, "target": 정답,
                    "segment": 구간, "frequency_bin": 칸,
                })
                원시[구간] += 1
    for 구간표 in 풀.values():
        for 칸, 행들 in 구간표.items():
            행들.sort(key=lambda 행: 고정해시(
                "질의순서", 행["group"], 행["source"], 행["target"], 칸
            ))
    return 풀, dict(원시)


def 함께미본(행, 고름, 직접쌍, 폭) -> bool:
    """새 행을 더해도 모든 source↔target 교차칸이 raw 0인지 검사한다."""
    새출발, 새정답 = 행["source"], 행["target"]
    기존출발 = {x["source"] for x in 고름}
    기존정답 = {x["target"] for x in 고름}
    if 새출발 in 기존출발 or 새정답 in 기존정답:
        return False
    if 새출발 in 기존정답 or 새정답 in 기존출발:
        return False
    for 기존 in 고름:
        for 출발, 후보 in ((새출발, 기존["target"]), (기존["source"], 새정답)):
            if 출발 * 폭 + 후보 in 직접쌍 or 후보 * 폭 + 출발 in 직접쌍:
                return False
    return True


def 첫완전묶음(행들, 쓴문서, 쓴출발, 쓴정답, 직접쌍, 폭, 시작시각):
    """고정해시 순서에서 사전식으로 가장 앞선 적격 8조합을 정확히 찾는다."""
    고름 = []
    방문 = 0

    def 찾기(시작번호):
        nonlocal 방문
        if len(고름) == 후보수:
            return 고름[:]
        남은필요 = 후보수 - len(고름)
        if len(행들) - 시작번호 < 남은필요:
            return None
        for 번호 in range(시작번호, len(행들)):
            방문 += 1
            if 방문 % 10_000 == 0:
                시한검사(시작시각, "matched_set_backtracking")
            행 = 행들[번호]
            if 행["group"] in 쓴문서:
                continue
            if 행["source"] in 쓴출발 or 행["target"] in 쓴정답:
                continue
            if 행["source"] in 쓴정답 or 행["target"] in 쓴출발:
                continue
            if any(행["group"] == x["group"] for x in 고름):
                continue
            if not 함께미본(행, 고름, 직접쌍, 폭):
                continue
            고름.append(행)
            답 = 찾기(번호 + 1)
            if 답 is not None:
                return 답
            고름.pop()
        return None

    return 찾기(0)


def 묶음고정(풀, 직접쌍, 폭, 시작시각):
    """모델점수 없이 고정해시 첫 적격 8개를 반복 채택한다."""
    선택 = {"기존": [], "추가": []}
    쓴문서 = set(); 쓴출발 = set(); 쓴정답 = set()
    칸별완성 = {"기존": collections.Counter(), "추가": collections.Counter()}
    for 구간 in ("기존", "추가"):
        칸순서 = sorted(풀[구간], key=lambda 칸: 고정해시("칸순서", 구간, 칸))
        for 칸 in 칸순서:
            남음 = 풀[구간][칸]
            while len(선택[구간]) < 구간별필요묶음:
                시한검사(시작시각, "matched_set_build")
                고름 = 첫완전묶음(
                    남음, 쓴문서, 쓴출발, 쓴정답, 직접쌍, 폭, 시작시각
                )
                if 고름 is None:
                    break
                블록번호 = len(선택["기존"]) + len(선택["추가"])
                후보들 = [행["target"] for 행 in 고름]
                선택[구간].append({
                    "block_id": 블록번호, "frequency_bin": 칸,
                    "candidates": 후보들, "queries": 고름,
                })
                칸별완성[구간][str(칸)] += 1
                쓴문서.update(행["group"] for 행 in 고름)
                쓴출발.update(행["source"] for 행 in 고름)
                쓴정답.update(행["target"] for 행 in 고름)
                if len(선택[구간]) >= 구간별필요묶음:
                    break
            if len(선택[구간]) >= 구간별필요묶음:
                break
    return 선택, {구간: dict(값) for 구간, 값 in 칸별완성.items()}


def 실행():
    시작 = time.perf_counter()
    출력폴더.mkdir(parents=True, exist_ok=True)
    기반 = runpy.run_path(str(기반경로), run_name="glim3_327a_library")
    감사기 = runpy.run_path(str(감사경로), run_name="glim3_332p_library")
    기반["원자JSON쓰기"](결과경로, {
        "code_version": 코드버전, "verdict": "GLIM3_333P_RUNNING",
        "performance_opened": False, "labels_scored": 0,
    })
    낱말들, 주소들, 큰그래프, 자산 = 기반["저장자산읽기"](기반["로컬자산"])
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    빈도, 시험행, 직접쌍, 작은재료, 훑기 = 기반["한통과스캔"](
        기반["로컬말뭉치"], 20_000_000, 10_000_000, 낱말번호,
        lambda 단계, **값: 시한검사(시작, 단계), None,
    )
    del 작은재료
    해시통과 = (
        훑기["full_sha256"] == 기반["스모크전체해시"]
        and 훑기["base_prefix_sha256"] == 기반["스모크기존해시"]
        and 훑기["append_sha256"] == 기반["스모크추가해시"]
        and 자산["csr_sha256"] == 기반["스모크CSR해시"]
        and 자산["vocab_sha256"] == 기반["스모크어휘해시"]
        and len(주소들) == len(낱말들) == 30_000
    )
    빈도순 = sorted(낱말들, key=lambda 낱말: (-빈도[낱말], 낱말))
    빈도순위 = {낱말번호[낱말]: 번호 for 번호, 낱말 in enumerate(빈도순)}
    풀, 원시후보수 = 질의풀(
        시험행, 낱말번호, 빈도순위, 직접쌍, len(낱말들), 큰그래프, 시작
    )
    선택, 칸별완성 = 묶음고정(풀, 직접쌍, len(낱말들), 시작)
    감사 = 감사기["균형감사"](
        선택, 빈도, 낱말들, 직접쌍, len(낱말들), 시작
    )
    전체출발 = {행["source"] for 구간 in 선택.values() for 묶음 in 구간 for 행 in 묶음["queries"]}
    전체정답 = {행["target"] for 구간 in 선택.values() for 묶음 in 구간 for 행 in 묶음["queries"]}
    전역출발정답겹침 = len(전체출발 & 전체정답)
    수율통과 = all(len(선택[구간]) >= 구간별필요묶음 for 구간 in ("기존", "추가"))
    후보통과 = bool(감사["candidate_only_accuracy_percent"]) and all(
        값 <= 12.5 + 1e-12 for 값 in 감사["candidate_only_accuracy_percent"].values()
    )
    구조통과 = (
        해시통과 and 수율통과 and 후보통과 and 감사["position_balance_pass"]
        and 감사["document_duplicates"] == 0
        and 감사["source_duplicates_within_blocks"] == 0
        and 감사["target_duplicates_within_blocks"] == 0
        and 감사["source_candidate_overlaps"] == 0
        and 전역출발정답겹침 == 0
        and 감사["direct_leaks"] == 0 and 감사["reverse_direct_leaks"] == 0
        and 감사["row_ordinal_control_pass"]
    )
    판정 = (
        "GLIM3_333P_POSTHOC_BALANCED_DIRECT_READY" if 구조통과
        else "GLIM3_333P_NOT_TESTED_LOW_YIELD" if 해시통과 and not 수율통과
        else "GLIM3_333P_INVALID_DIRECT_CONTRACT"
    )
    결과 = {
        "code_version": 코드버전, "verdict": 판정,
        "performance_opened": False, "labels_scored": 0,
        "configuration": {"max_bytes": 20_000_000, "base_bytes": 10_000_000,
                          "frequency_bin_width": 빈도칸폭, "block_size": 후보수,
                          "required_blocks_per_segment": 구간별필요묶음,
                          "deadline_seconds": 시한초},
        "scan_audit": 훑기, "asset_audit": 자산, "hashes_pass": 해시통과,
        "raw_query_candidates": 원시후보수,
        "selected_blocks": {구간: len(선택[구간]) for 구간 in 선택},
        "selected_queries": {구간: 후보수 * len(선택[구간]) for 구간 in 선택},
        "completed_bins": 칸별완성, "balance_audit": 감사,
        "global_source_target_overlap": 전역출발정답겹침,
        "gates": {"G1_hashes": 해시통과, "G2_yield": 수율통과,
                  "G3_candidate_only_exact": 후보통과,
                  "G4_position_balance": 감사["position_balance_pass"],
                  "G5_row_ordinal": 감사["row_ordinal_control_pass"],
                  "G6_unique_and_disjoint": (
                      감사["document_duplicates"] == 0
                      and 감사["source_duplicates_within_blocks"] == 0
                      and 감사["target_duplicates_within_blocks"] == 0
                      and 감사["source_candidate_overlaps"] == 0
                      and 전역출발정답겹침 == 0
                  ),
                  "G7_bidirectional_raw_zero": (
                      감사["direct_leaks"] == 0 and 감사["reverse_direct_leaks"] == 0
                  )},
        "elapsed_seconds": time.perf_counter() - 시작,
        "claim_boundary": (
            "후보집합은 held-out 정답으로 구성했지만 묶음 안 정답을 대칭 소거했다. "
            "조건부 후보판 직접발동만 판정했고 CCTC 성능은 열지 않았다."
        ),
    }
    기반["원자JSON쓰기"](결과경로, 결과)
    print(f"[VERDICT] verdict={판정} blocks={결과['selected_blocks']} "
          f"elapsed={결과['elapsed_seconds']:.2f}")
    print(f"[RESULTS] path={결과경로}")


def main():
    try:
        실행()
    except TimeoutError as 오류:
        출력폴더.mkdir(parents=True, exist_ok=True)
        기반 = runpy.run_path(str(기반경로), run_name="glim3_327a_budget")
        결과 = {"code_version": 코드버전,
                "verdict": "GLIM3_333P_NOT_TESTED_BUDGET",
                "stage": str(오류), "deadline_seconds": 시한초,
                "performance_opened": False, "labels_scored": 0}
        기반["원자JSON쓰기"](결과경로, 결과)
        print(f"[VERDICT] verdict={결과['verdict']} stage={결과['stage']}")


if __name__ == "__main__":
    main()
