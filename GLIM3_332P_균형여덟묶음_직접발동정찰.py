#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 332P — 균형 여덟묶음 후보판의 직접발동만 검사한다.

정답 정확도와 CCTC 성능점수는 열지 않는다. 327A 실제 스캔 자료형을 그대로
재사용해 후보블록 수율, 원시 정·역 직접쌍 0, 균형 후보계약만 판정한다.
"""

from __future__ import annotations

import collections
import hashlib
from pathlib import Path
import random
import runpy
import time


코드버전 = "GLIM3_332P_BALANCED_OCTET_DIRECT_SCOUT_V1"
시한초 = 600.0
구간별필요묶음 = 32
후보수 = 8
빈도칸폭 = 128
후보순열씨앗들 = (332_101, 332_102, 332_103)

기반경로 = Path(__file__).with_name("GLIM3_327A_1G대2G_누출없는_코랩복붙용_풀코드.py")
출력폴더 = Path("_glim3_332p_direct_scout")
결과경로 = 출력폴더 / "glim3_332p_balanced_octet_direct_scout_results.json"


def 고정해시(영역: str, 값: str) -> str:
    return hashlib.sha256(f"GLIM3-332P|{영역}|{값}".encode("utf-8")).hexdigest()


def 시한검사(시작: float, 단계: str) -> None:
    if time.perf_counter() - 시작 > 시한초:
        raise TimeoutError(단계)


def 후보블록고정(낱말들, 빈도, 낱말번호):
    """시험문항을 보기 전 학습빈도칸 안에서 SHA 순서로 8개씩 봉인한다."""
    빈도순 = sorted(낱말들, key=lambda 낱말: (-빈도[낱말], 낱말))
    블록들 = []
    for 칸시작 in range(0, len(빈도순), 빈도칸폭):
        칸 = 빈도순[칸시작:칸시작 + 빈도칸폭]
        칸 = sorted(칸, key=lambda 낱말: 고정해시("후보블록", 낱말))
        for 시작 in range(0, len(칸) - 후보수 + 1, 후보수):
            블록들.append(tuple(낱말번호[낱말] for 낱말 in 칸[시작:시작 + 후보수]))
    블록들.sort(key=lambda 블록: 고정해시("블록순서", ",".join(map(str, 블록))))
    소속 = {낱말: 번호 for 번호, 블록 in enumerate(블록들) for 낱말 in 블록}
    return 블록들, 소속


def 질의후보모으기(시험행, 블록들, 소속, 낱말번호, 직접쌍, 폭, 큰그래프, 시작시각):
    """점수 없이 원시 strict-unseen 계약을 통과한 질의만 target별로 모은다."""
    모음 = {"기존": collections.defaultdict(lambda: collections.defaultdict(list)),
          "추가": collections.defaultdict(lambda: collections.defaultdict(list))}
    원시후보수 = collections.Counter()
    csr = 큰그래프["csr"]
    for 구간 in ("기존", "추가"):
        for 문서해시, 문장 in 시험행[구간]:
            시한검사(시작시각, "query_collection")
            번호열 = [낱말번호.get(낱말, -1) for 낱말 in 문장]
            for 출발, 정답 in zip(번호열, 번호열[1:]):
                if 출발 < 0 or 정답 < 0 or 정답 not in 소속:
                    continue
                블록번호 = 소속[정답]
                블록 = 블록들[블록번호]
                원시후보수[구간] += 1
                if 출발 in 블록:
                    continue
                if csr.indptr[출발] == csr.indptr[출발 + 1]:
                    continue
                # 양성 PPMI가 아니라 원시 학습 공기 자체가 정·역 모두 0이어야 한다.
                if any(
                    출발 * 폭 + 후보 in 직접쌍 or 후보 * 폭 + 출발 in 직접쌍
                    for 후보 in 블록
                ):
                    continue
                모음[구간][블록번호][정답].append({
                    "group": 문서해시, "source": 출발, "target": 정답,
                    "segment": 구간, "block_id": 블록번호,
                })
    for 구간표 in 모음.values():
        for 목표표 in 구간표.values():
            for 행들 in 목표표.values():
                행들.sort(key=lambda 행: (행["group"], 행["source"], 행["target"]))
    return 모음, dict(원시후보수)


def 한블록고르기(블록, 목표표, 이미쓴문서):
    """8개 target 각각 한 행, 문서·source 고유인 첫 SHA 해를 찾는다."""
    if any(목표 not in 목표표 or not 목표표[목표] for 목표 in 블록):
        return None
    순서 = sorted(블록, key=lambda 목표: (len(목표표[목표]), 목표))
    고름 = []
    쓴문서 = set(이미쓴문서)
    쓴출발 = set()

    def 찾기(깊이):
        if 깊이 == len(순서):
            return True
        목표 = 순서[깊이]
        for 행 in 목표표[목표]:
            if 행["group"] in 쓴문서 or 행["source"] in 쓴출발:
                continue
            쓴문서.add(행["group"]); 쓴출발.add(행["source"]); 고름.append(행)
            if 찾기(깊이 + 1):
                return True
            고름.pop(); 쓴출발.remove(행["source"]); 쓴문서.remove(행["group"])
        return False

    if not 찾기(0):
        return None
    정답순 = {행["target"]: 행 for 행 in 고름}
    return [정답순[목표] for 목표 in 블록]


def 완전블록고정(모음, 블록들, 시작시각):
    선택 = {"기존": [], "추가": []}
    쓴문서 = set()
    쓴블록 = set()
    자격완전블록 = {}
    for 구간 in ("기존", "추가"):
        완전수 = 0
        for 블록번호, 블록 in enumerate(블록들):
            시한검사(시작시각, "block_matching")
            if 블록번호 in 쓴블록:
                continue
            목표표 = 모음[구간].get(블록번호, {})
            if all(목표 in 목표표 and 목표표[목표] for 목표 in 블록):
                완전수 += 1
            고름 = 한블록고르기(블록, 목표표, 쓴문서)
            if 고름 is None:
                continue
            선택[구간].append({"block_id": 블록번호, "candidates": list(블록),
                            "queries": 고름})
            쓴블록.add(블록번호)
            쓴문서.update(행["group"] for 행 in 고름)
            if len(선택[구간]) >= 구간별필요묶음:
                break
        자격완전블록[구간] = 완전수
    return 선택, 자격완전블록


def 균형감사(선택, 빈도, 낱말들, 직접쌍, 폭, 시작시각):
    위치감사 = []
    후보전용 = collections.Counter()
    후보전용분모 = 0
    행자리맞음 = collections.Counter()
    직접누출 = 역직접누출 = 0
    전체문서 = []
    출발중복 = 정답중복 = 출발후보겹침 = 0

    for 씨앗 in 후보순열씨앗들:
        자리 = collections.Counter()
        for 구간 in ("기존", "추가"):
            for 묶음 in 선택[구간]:
                시한검사(시작시각, "balance_audit")
                후보들 = 묶음["candidates"][:]
                난수 = random.Random(씨앗 ^ int(고정해시("순열", str(묶음["block_id"]))[:16], 16))
                난수.shuffle(후보들)
                # 질의행은 후보순열과 다른 영역의 SHA로 독립 정렬한다.
                행들 = sorted(
                    묶음["queries"],
                    key=lambda 행: 고정해시(f"행순서-{씨앗}", 행["group"]),
                )
                for 행번호, 행 in enumerate(행들):
                    답자리 = 후보들.index(행["target"])
                    자리[답자리] += 1
                    행자리맞음[씨앗] += int(행번호 % 후보수 == 답자리)
                # 같은 후보집합을 8답에 한 번씩 쓰므로 모든 고정 후보선택은 1/8이다.
                선택기 = {
                    "최빈": min(후보들, key=lambda x: (-빈도[낱말들[x]], 낱말들[x])),
                    "최저빈": min(후보들, key=lambda x: (빈도[낱말들[x]], 낱말들[x])),
                    "어휘순최소": min(후보들, key=lambda x: 낱말들[x]),
                    "어휘순최대": max(후보들, key=lambda x: 낱말들[x]),
                    "길이최소": min(후보들, key=lambda x: (len(낱말들[x]), 낱말들[x])),
                    "길이최대": max(후보들, key=lambda x: (len(낱말들[x]), 낱말들[x])),
                    "후보첫째": 후보들[0],
                }
                목표들 = [행["target"] for 행 in 행들]
                for 이름, 고른낱말 in 선택기.items():
                    후보전용[이름] += sum(고른낱말 == 목표 for 목표 in 목표들)
                후보전용분모 += len(행들)
        위치감사.append({"seed": 씨앗, "answer_positions": dict(자리)})

    for 구간 in ("기존", "추가"):
        for 묶음 in 선택[구간]:
            후보집합 = set(묶음["candidates"])
            출발집합 = {행["source"] for 행 in 묶음["queries"]}
            정답집합 = {행["target"] for 행 in 묶음["queries"]}
            출발후보겹침 += len(후보집합 & 출발집합)
            출발중복 += 후보수 - len(출발집합)
            정답중복 += 후보수 - len(정답집합)
            전체문서.extend(행["group"] for 행 in 묶음["queries"])
            for 출발 in 출발집합:
                for 후보 in 후보집합:
                    직접누출 += int(출발 * 폭 + 후보 in 직접쌍)
                    역직접누출 += int(후보 * 폭 + 출발 in 직접쌍)

    묶음수 = sum(len(선택[구간]) for 구간 in 선택)
    기대자리 = 묶음수
    위치통과 = all(
        set(행["answer_positions"]) == set(range(후보수))
        and all(횟수 == 기대자리 for 횟수 in 행["answer_positions"].values())
        for 행 in 위치감사
    )
    후보전용정확도 = (
        {이름: 100.0 * 맞음 / 후보전용분모 for 이름, 맞음 in 후보전용.items()}
        if 후보전용분모 else {}
    )
    행자리정확도 = (
        {str(씨앗): 100.0 * 행자리맞음[씨앗] / (묶음수 * 후보수)
         for 씨앗 in 후보순열씨앗들}
        if 묶음수 else {}
    )
    행자리통과 = max(행자리정확도.values(), default=0.0) <= 18.0
    return {
        "position_audit": 위치감사,
        "position_balance_pass": 위치통과,
        "candidate_only_accuracy_percent": 후보전용정확도,
        "row_ordinal_accuracy_percent": 행자리정확도,
        "row_ordinal_control_pass": 행자리통과,
        "unique_documents": len(set(전체문서)),
        "documents": len(전체문서),
        "document_duplicates": len(전체문서) - len(set(전체문서)),
        "source_duplicates_within_blocks": 출발중복,
        "target_duplicates_within_blocks": 정답중복,
        "source_candidate_overlaps": 출발후보겹침,
        "direct_leaks": 직접누출,
        "reverse_direct_leaks": 역직접누출,
    }


def 실행():
    시작 = time.perf_counter()
    출력폴더.mkdir(parents=True, exist_ok=True)
    기반 = runpy.run_path(str(기반경로), run_name="glim3_327a_library")
    기반["원자JSON쓰기"](결과경로, {
        "code_version": 코드버전, "verdict": "GLIM3_332P_RUNNING",
        "performance_opened": False, "labels_scored": 0,
    })
    말뭉치 = 기반["로컬말뭉치"]
    낱말들, 주소들, 큰그래프, 자산 = 기반["저장자산읽기"](기반["로컬자산"])
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    빈도, 시험행, 직접쌍, 작은재료, 훑기 = 기반["한통과스캔"](
        말뭉치, 20_000_000, 10_000_000, 낱말번호,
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
    블록들, 소속 = 후보블록고정(낱말들, 빈도, 낱말번호)
    모음, 원시후보수 = 질의후보모으기(
        시험행, 블록들, 소속, 낱말번호, 직접쌍, len(낱말들), 큰그래프, 시작
    )
    선택, 자격완전블록 = 완전블록고정(모음, 블록들, 시작)
    감사 = 균형감사(선택, 빈도, 낱말들, 직접쌍, len(낱말들), 시작)
    수율통과 = all(len(선택[구간]) >= 구간별필요묶음 for 구간 in ("기존", "추가"))
    후보통과 = bool(감사["candidate_only_accuracy_percent"]) and all(
        값 <= 12.5 + 1e-12 for 값 in 감사["candidate_only_accuracy_percent"].values()
    )
    구조통과 = (
        해시통과 and 수율통과 and 감사["position_balance_pass"]
        and 감사["document_duplicates"] == 0 and 후보통과
        and 감사["direct_leaks"] == 0 and 감사["reverse_direct_leaks"] == 0
        and 감사["source_duplicates_within_blocks"] == 0
        and 감사["target_duplicates_within_blocks"] == 0
        and 감사["source_candidate_overlaps"] == 0
        and 감사["row_ordinal_control_pass"]
    )
    판정 = (
        "GLIM3_332P_BALANCED_OCTET_DIRECT_READY" if 구조통과
        else "GLIM3_332P_NOT_TESTED_LOW_YIELD" if 해시통과 and not 수율통과
        else "GLIM3_332P_INVALID_DIRECT_CONTRACT"
    )
    결과 = {
        "code_version": 코드버전, "verdict": 판정,
        "performance_opened": False, "labels_scored": 0,
        "configuration": {"max_bytes": 20_000_000, "base_bytes": 10_000_000,
                          "frequency_bin_width": 빈도칸폭, "block_size": 후보수,
                          "required_blocks_per_segment": 구간별필요묶음,
                          "deadline_seconds": 시한초},
        "scan_audit": 훑기, "asset_audit": 자산, "hashes_pass": 해시통과,
        "prefixed_candidate_blocks": len(블록들), "raw_query_candidates": 원시후보수,
        "eligible_complete_blocks_seen": 자격완전블록,
        "selected_blocks": {구간: len(선택[구간]) for 구간 in 선택},
        "selected_queries": {구간: 8 * len(선택[구간]) for 구간 in 선택},
        "balance_audit": 감사,
        "gates": {"G1_hashes": 해시통과, "G2_yield": 수율통과,
                  "G3_position_balance": 감사["position_balance_pass"],
                  "G4_candidate_only_le_12_5": 후보통과,
                  "G5_unique_documents": 감사["document_duplicates"] == 0,
                  "G6_raw_bidirectional_pair_leaks_zero": (
                      감사["direct_leaks"] == 0 and 감사["reverse_direct_leaks"] == 0
                  ),
                  "G7_row_ordinal_control_le_18": 감사["row_ordinal_control_pass"],
                  "G8_source_target_uniqueness": (
                      감사["source_duplicates_within_blocks"] == 0
                      and 감사["target_duplicates_within_blocks"] == 0
                      and 감사["source_candidate_overlaps"] == 0
                  )},
        "elapsed_seconds": time.perf_counter() - 시작,
        "claim_boundary": "후보판 직접발동만 판정했다. CCTC 정확도와 규모성능은 열지 않았다.",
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
        기반 = runpy.run_path(str(기반경로), run_name="glim3_327a_budget_receipt")
        결과 = {
            "code_version": 코드버전,
            "verdict": "GLIM3_332P_NOT_TESTED_BUDGET",
            "stage": str(오류), "deadline_seconds": 시한초,
            "performance_opened": False, "labels_scored": 0,
        }
        기반["원자JSON쓰기"](결과경로, 결과)
        print(f"[VERDICT] verdict={결과['verdict']} stage={결과['stage']}")


if __name__ == "__main__":
    main()
