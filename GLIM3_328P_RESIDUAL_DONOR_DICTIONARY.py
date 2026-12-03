#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 328P: 후보를 보기 전에 출발행을 잔차소거 대여자 사전으로 분해한다."""

from __future__ import annotations

import collections
import heapq
import importlib.util
import json
from pathlib import Path
import random
import time

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_328P_RESIDUAL_DONOR_DICTIONARY_V1"
출력경로 = Path("_glim3_328p_local/glim3_328p_residual_donor_dictionary_results.json")
붓스트랩횟수 = 2_000


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 모듈읽기(파일명: str, 이름: str):
    경로 = Path(__file__).with_name(파일명)
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    모듈 = importlib.util.module_from_spec(명세)
    assert 명세.loader is not None
    명세.loader.exec_module(모듈)
    return 모듈


def 행값(csr, 행번호: int, 열번호: int) -> int:
    왼쪽, 오른쪽 = csr.indptr[행번호], csr.indptr[행번호+1]
    열들 = csr.indices[왼쪽:오른쪽]
    위치 = int(np.searchsorted(열들, 열번호))
    if 위치 < len(열들) and int(열들[위치]) == 열번호:
        return int(csr.data[왼쪽+위치])
    return 0


def 잔차사전(그래프, 출발: int):
    """후보·정답 없이 출발행 하나만 탐욕 분해한다."""
    csr, csc = 그래프["csr"], 그래프["csc"]
    왼쪽, 오른쪽 = csr.indptr[출발], csr.indptr[출발+1]
    끝점들 = csr.indices[왼쪽:오른쪽]
    출발값들 = csr.data[왼쪽:오른쪽]
    적격 = 그래프["eligible"][끝점들]
    잔차 = {int(y): int(v) for y, v in zip(끝점들[적격], 출발값들[적격])}

    점 = np.zeros(csr.shape[0], dtype=np.int64)
    for y, 출발값 in 잔차.items():
        c0, c1 = csc.indptr[y], csc.indptr[y+1]
        np.add.at(점, csc.indices[c0:c1], 출발값*csc.data[c0:c1])
    점[출발] = 0
    더미 = [(-int(점[x]), int(x)) for x in np.flatnonzero(점 > 0)]
    heapq.heapify(더미)

    사전 = []
    알파불일치 = 0
    제거끝점 = 0
    while 더미 and 잔차:
        음수값, 대여자 = heapq.heappop(더미)
        현재값 = int(점[대여자])
        if -음수값 != 현재값:
            continue
        if 현재값 <= 0:
            break

        r0, r1 = csr.indptr[대여자], csr.indptr[대여자+1]
        대여끝점 = csr.indices[r0:r1]
        대여값 = csr.data[r0:r1]
        설명 = []
        for y, 출발값 in list(잔차.items()):
            위치 = int(np.searchsorted(대여끝점, y))
            if 위치 < len(대여끝점) and int(대여끝점[위치]) == y:
                설명.append((y, 출발값, int(대여값[위치])))
        if not 설명:
            점[대여자] = 0
            continue

        알파 = sum(출발값*대여값한개 for _y, 출발값, 대여값한개 in 설명)
        알파불일치 += int(알파 != 현재값)
        사전.append((대여자, 알파))

        바뀐대여자 = set()
        for y, 출발값, _대여값한개 in 설명:
            del 잔차[y]
            제거끝점 += 1
            c0, c1 = csc.indptr[y], csc.indptr[y+1]
            관련 = csc.indices[c0:c1]
            점[관련] -= 출발값*csc.data[c0:c1]
            바뀐대여자.update(int(x) for x in 관련)
        점[출발] = 0
        for x in 바뀐대여자:
            if 점[x] > 0:
                heapq.heappush(더미, (-int(점[x]), x))

    return 사전, {
        "eligible_source_endpoints": len(끝점들[적격]),
        "removed_endpoints": 제거끝점,
        "unexplained_endpoints": len(잔차),
        "alpha_mismatches": 알파불일치,
    }


def 사전점수(csr, 사전, 후보들, 가중: bool, 최대수=None, 배선=None):
    쓸사전 = 사전 if 최대수 is None else 사전[:최대수]
    결과 = []
    for 후보 in 후보들:
        합 = 0
        for 대여자, 알파 in 쓸사전:
            실제대여자 = int(배선[대여자]) if 배선 is not None else 대여자
            연결 = 행값(csr, 실제대여자, 후보)
            합 += (알파 if 가중 else 1)*연결
        결과.append(합)
    return 결과


def 고유양의선택(점수):
    최고 = max(점수)
    선두 = [i for i, 값 in enumerate(점수) if 값 == 최고]
    return 선두[0] if 최고 > 0 and len(선두) == 1 else -1


def 짝붓스트랩(앞, 뒤, 씨앗: int):
    난수 = random.Random(씨앗); n = len(앞); 차이 = []
    for _ in range(붓스트랩횟수):
        합 = 0
        for _j in range(n):
            i = 난수.randrange(n); 합 += 앞[i]-뒤[i]
        차이.append(100.0*합/n)
    차이.sort()
    return [차이[int(0.025*len(차이))], 차이[int(0.975*len(차이))]]


def 세씨앗묶음붓스트랩(앞들, 뒤들, 씨앗: int):
    난수 = random.Random(씨앗); n = len(앞들[0]); 차이 = []
    for _ in range(붓스트랩횟수):
        합 = 0
        for _j in range(n):
            i = 난수.randrange(n)
            for k in range(len(앞들)):
                합 += 앞들[k][i]-뒤들[k][i]
        차이.append(100.0*합/(n*len(앞들)))
    차이.sort()
    return [차이[int(0.025*len(차이))], 차이[int(0.975*len(차이))]]


def 사전자기시험():
    # 출발0의 끝점2·3을 대여자1이 함께 설명하고, 대여자4는 끝점3만 설명한다.
    행 = np.array([0, 0, 1, 1, 4], dtype=np.int32)
    열 = np.array([2, 3, 2, 3, 3], dtype=np.int32)
    값 = np.array([4, 3, 3, 2, 9], dtype=np.int64)
    csr = sparse.coo_matrix((값, (행, 열)), shape=(5, 5), dtype=np.int64).tocsr()
    csr.sort_indices(); csc = csr.tocsc(); csc.sort_indices()
    그래프 = {"csr": csr, "csc": csc, "eligible": np.ones(5, dtype=bool)}
    사전, 감사 = 잔차사전(그래프, 0)
    return (
        사전 == [(4, 27), (1, 12)]
        and 감사["removed_endpoints"] == 2 and 감사["unexplained_endpoints"] == 0
        and 감사["alpha_mismatches"] == 0
    )


def 실행():
    시작 = time.perf_counter()
    m323 = 모듈읽기("GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB.py", "glim3_323_for_328p")
    m325 = 모듈읽기("GLIM3_325P_LEAK_FREE_NATURAL_UNSEEN_PLATE.py", "glim3_325_for_328p")
    자기시험통과 = 사전자기시험()
    if not 자기시험통과:
        raise AssertionError("잔차사전 실제 희소자료형 자기시험 실패")

    낱말들, 주소들, 그래프, 자산 = m323.저장자산읽기(m323.로컬322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    빈도, 시험행, 직접쌍, 훑기 = m323.자료한번훑기(
        m323.로컬말뭉치, m325.입력바이트, m325.기존바이트, 낱말번호
    )
    구간후보, 순위 = m325.기본문항후보(
        m323, 시험행, 낱말들, 낱말번호, 빈도, 그래프, 직접쌍
    )
    기본문항 = m325.기본문항고정(구간후보)
    if len(기본문항) != 300:
        raise RuntimeError(f"기본문항 부족: {len(기본문항)}")
    후보판들 = [m325.후보판만들기(기본문항, 씨앗) for 씨앗 in m325.후보씨앗들]

    배선들 = []
    배선감사 = []
    for 씨앗 in m325.대여자뒤섞기씨앗들:
        배선, 고정, 칸수, 활성 = m323.빈도차수뒤섞기(낱말들, 빈도, 그래프, 씨앗)
        배선들.append(배선)
        배선감사.append({"seed": 씨앗, "fixed": 고정, "bins": 칸수, "active": 활성})

    고유출발 = sorted({행["source"] for 행 in 기본문항})
    사전들 = {}
    사전감사 = {}
    for 번호, 출발 in enumerate(고유출발):
        사전들[출발], 사전감사[출발] = 잔차사전(그래프, 출발)
        if (번호+1) % 50 == 0:
            진행("DICTIONARY", built=번호+1, total=len(고유출발))

    이름들 = [
        "전체CCTC", "기존상위32", "잔차전부무가중", "잔차전부가중",
        "잔차32무가중", "잔차32가중", "뒤섞기1", "뒤섞기2", "뒤섞기3",
    ]
    선택 = [{이름: [] for 이름 in 이름들} for _ in 후보판들]
    직접누출 = 0
    후보중복 = 0
    for 문항번호, 기본 in enumerate(기본문항):
        출발 = 기본["source"]
        점 = m323.공유상태(그래프, 출발)
        사전 = 사전들[출발]
        for 씨앗번호, 후보판 in enumerate(후보판들):
            문항 = 후보판[문항번호]
            후보들 = 문항["candidates"]
            직접누출 += sum(출발*len(낱말들)+후보 in 직접쌍 for 후보 in 후보들)
            후보중복 += int(len(set(후보들)) != len(후보들))
            점수행 = {
                "전체CCTC": m323.전체점수(그래프, 점, 후보들),
                "기존상위32": m323.상위32점수(그래프, 점, 후보들),
                "잔차전부무가중": 사전점수(그래프["csr"], 사전, 후보들, False),
                "잔차전부가중": 사전점수(그래프["csr"], 사전, 후보들, True),
                "잔차32무가중": 사전점수(그래프["csr"], 사전, 후보들, False, 32),
                "잔차32가중": 사전점수(그래프["csr"], 사전, 후보들, True, 32),
            }
            for i, 배선 in enumerate(배선들):
                점수행[f"뒤섞기{i+1}"] = 사전점수(
                    그래프["csr"], 사전, 후보들, True, None, 배선
                )
            for 이름, 점수 in 점수행.items():
                선택[씨앗번호][이름].append(고유양의선택(점수))

    문항수 = len(기본문항)
    사전크기 = [len(사전들[행["source"]]) for 행 in 기본문항]
    알파불일치 = sum(행["alpha_mismatches"] for 행 in 사전감사.values())
    두명이상 = 100.0*sum(크기 >= 2 for 크기 in 사전크기)/문항수
    발동률 = [100.0*sum(x >= 0 for x in 선택[k]["잔차전부가중"])/문항수 for k in range(3)]
    전체차이 = [100.0*sum(a != b for a, b in zip(선택[k]["잔차전부가중"], 선택[k]["전체CCTC"]))/문항수 for k in range(3)]
    상위차이 = [100.0*sum(a != b for a, b in zip(선택[k]["잔차전부가중"], 선택[k]["기존상위32"]))/문항수 for k in range(3)]
    뒤섞기차이 = [
        [100.0*sum(a != b for a, b in zip(선택[k]["잔차전부가중"], 선택[k][f"뒤섞기{i+1}"]))/문항수 for i in range(3)]
        for k in range(3)
    ]
    경과_개봉전 = time.perf_counter()-시작
    입력통과 = (
        자기시험통과 and len({행["group"] for 행 in 기본문항}) == 300
        and 직접누출 == 0 and 후보중복 == 0
        and sum(m323.주소복원(a) != w for a, w in zip(주소들, 낱말들)) == 0
        and len(주소들) == len(set(주소들))
    )
    직접통과 = (
        입력통과 and 알파불일치 == 0 and 두명이상 >= 50.0
        and min(발동률) >= 95.0 and min(전체차이) >= 20.0 and min(상위차이) >= 20.0
        and min(min(행) for 행 in 뒤섞기차이) >= 20.0
        and 경과_개봉전 <= 600.0
    )

    결과 = {
        "code_version": 코드버전,
        "configuration": {
            "queries_per_seed": 문항수, "candidate_seeds": list(m325.후보씨앗들),
            "top32_diagnostic_only": True, "backprop_used": False,
            "float_learning_used": False, "candidate_or_answer_used_in_dictionary": False,
        },
        "assets": 자산, "scan": 훑기,
        "integrity": {
            "selftest_pass": 자기시험통과, "unique_groups": len({행["group"] for 행 in 기본문항}),
            "direct_candidate_leaks_all_seeds": 직접누출, "candidate_duplicates": 후보중복,
            "alpha_mismatches": 알파불일치,
        },
        "mechanism_before_score": {
            "unique_sources": len(고유출발), "dictionary_size_min": min(사전크기),
            "dictionary_size_median": float(np.median(사전크기)), "dictionary_size_max": max(사전크기),
            "queries_with_two_or_more_donors_percent": 두명이상,
            "main_activation_percent": 발동률,
            "main_choice_difference_vs_full_cctc_percent": 전체차이,
            "main_choice_difference_vs_top32_percent": 상위차이,
            "main_choice_difference_vs_deranged_percent": 뒤섞기차이,
            "elapsed_before_score_seconds": 경과_개봉전,
            "direct_gate_pass": 직접통과,
        },
        "derangement": 배선감사,
    }

    if not 직접통과:
        결과.update({
            "verdict": "GLIM3_328P_DIRECT_ACTIVATION_FAIL_NO_SCORE",
            "accuracy_opened": False,
            "elapsed_seconds": time.perf_counter()-시작,
        })
        출력경로.parent.mkdir(parents=True, exist_ok=True)
        출력경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        진행("VERDICT", verdict=결과["verdict"], elapsed=round(결과["elapsed_seconds"], 2))
        진행("RESULTS", path=출력경로)
        return 결과

    # 여기부터 처음으로 정답 위치를 읽는다.
    씨앗결과 = []
    주력맞음들 = []; 기준맞음들 = []
    전체승격 = True
    for k, 후보판 in enumerate(후보판들):
        답 = [문항["answer"] for 문항 in 후보판]
        맞음 = {이름: [int(고름 == 정답) for 고름, 정답 in zip(선택[k][이름], 답)] for 이름 in 이름들}
        정확도 = {이름: 100.0*sum(행)/문항수 for 이름, 행 in 맞음.items()}
        후보평가 = m325.후보전용평가(후보판, 낱말들, 순위)
        후보정확도 = 후보평가["accuracy_percent"]
        최강후보 = max(후보정확도, key=후보정확도.get)
        최강뒤섞기 = max((f"뒤섞기{i+1}" for i in range(3)), key=lambda 이름: 정확도[이름])
        기준차이 = 정확도["잔차전부가중"]-정확도["전체CCTC"]
        뒤섞기성능차이 = 정확도["잔차전부가중"]-정확도[최강뒤섞기]
        후보차이 = 정확도["잔차전부가중"]-후보정확도[최강후보]
        기준구간 = 짝붓스트랩(맞음["잔차전부가중"], 맞음["전체CCTC"], 328_100+k)
        뒤섞기구간 = 짝붓스트랩(맞음["잔차전부가중"], 맞음[최강뒤섞기], 328_200+k)
        후보구간 = 짝붓스트랩(맞음["잔차전부가중"], 후보평가["hits"][최강후보], 328_300+k)
        씨앗통과 = (
            기준차이 >= 3.0 and 기준구간[0] > 0
            and 뒤섞기성능차이 >= 10.0 and 뒤섞기구간[0] > 0
            and 후보차이 >= 20.0 and 후보구간[0] > 0
        )
        전체승격 = 전체승격 and 씨앗통과
        주력맞음들.append(맞음["잔차전부가중"]); 기준맞음들.append(맞음["전체CCTC"])
        씨앗결과.append({
            "candidate_seed": m325.후보씨앗들[k], "accuracy_percent": 정확도,
            "candidate_only_accuracy_percent": 후보정확도,
            "strongest_candidate_only": 최강후보, "strongest_deranged": 최강뒤섞기,
            "delta_main_vs_full_cctc_pp": 기준차이,
            "delta_main_vs_deranged_pp": 뒤섞기성능차이,
            "delta_main_vs_candidate_only_pp": 후보차이,
            "main_vs_full_cctc_ci95": 기준구간,
            "main_vs_deranged_ci95": 뒤섞기구간,
            "main_vs_candidate_only_ci95": 후보구간,
            "seed_gate_pass": 씨앗통과,
        })

    합친구간 = 세씨앗묶음붓스트랩(주력맞음들, 기준맞음들, 328_400)
    경과 = time.perf_counter()-시작
    예산통과 = 경과 <= 600.0
    전체승격 = 전체승격 and 합친구간[0] > 0 and 예산통과
    판정 = "GLIM3_328P_RESIDUAL_DONOR_DICTIONARY_PASS" if 전체승격 else "GLIM3_328P_RESIDUAL_DONOR_DICTIONARY_FAIL"
    결과.update({
        "verdict": 판정, "accuracy_opened": True, "seed_results": 씨앗결과,
        "block_main_vs_full_cctc_ci95": 합친구간,
        "gates": {"direct_gate": 직접통과, "all_seed_performance": all(행["seed_gate_pass"] for 행 in 씨앗결과),
                  "block_ci_lower_gt_zero": 합친구간[0] > 0, "elapsed_le_600s": 예산통과},
        "elapsed_seconds": 경과,
        "claim_boundary": [
            "20MB 누출 없는 자연 미본 후보선택의 잔차소거 대여자 읽기만 판정한다.",
            "자유생성·101 환류·BPC·packed-XNOR 실행은 시험하지 않는다.",
        ],
    })
    출력경로.parent.mkdir(parents=True, exist_ok=True)
    출력경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    진행("VERDICT", verdict=판정, block_ci=합친구간, elapsed=round(경과, 2))
    진행("RESULTS", path=출력경로)
    return 결과


if __name__ == "__main__":
    실행()
