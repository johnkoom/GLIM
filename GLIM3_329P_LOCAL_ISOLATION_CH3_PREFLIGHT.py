#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 329P: 후보별 지역공동체 밖 연결수를 쓰는 CH3-L3 자연 직접발동판.

325P의 누출 없는 자연 미본 문항과 전체 CCTC 경로를 그대로 둔다. 새 변수는
각 후보의 모든 3홉 경로가 만든 지역공동체 밖으로 새는 중간 낱말의 연결수뿐이다.
정답은 직접발동 관문을 모두 통과한 뒤에만 읽는다.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import psutil


코드버전 = "GLIM3_329P_LOCAL_ISOLATION_CH3_PREFLIGHT_V1"
출력경로 = Path("_glim3_329p_local/glim3_329p_local_isolation_ch3_preflight_results.json")
스모크출력경로 = Path("_glim3_329p_local/glim3_329p_local_isolation_ch3_smoke_results.json")
입력바이트 = 20_000_000
작은바이트 = 10_000_000
시간한도초 = 600.0
경로기록한도 = 50_000_000
메모리한도바이트 = 3 * 1024**3
뒤섞기씨앗들 = (329_201, 329_202, 329_203)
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


def 고립계수(e: int) -> int:
    """floor(2^32 / sqrt(1+e))를 정수 연산으로 정확히 계산한다."""
    if e < 0:
        raise AssertionError(f"음수 외부연결수: {e}")
    return math.isqrt((1 << 64) // (1 + e))


def 강제비동일뒤섞기(노드들, 값들, 씨앗: int):
    """값 다중집합은 보존하고 노드 귀속만 바꾼다."""
    원본 = list(값들)
    섞임 = 원본[:]
    난수 = random.Random(씨앗)
    난수.shuffle(섞임)
    if len(섞임) > 1 and 섞임 == 원본:
        섞임 = 섞임[1:] + 섞임[:1]
    return {노드: 값 for 노드, 값 in zip(노드들, 섞임)}


class 예산초과(RuntimeError):
    pass


class 경로스코어러:
    def __init__(self, 그래프, 시작시각: float, 뒤섞기씨앗=(), 고정밀감사=True):
        self.그래프 = 그래프
        self.시작시각 = 시작시각
        self.뒤섞기씨앗 = tuple(뒤섞기씨앗)
        self.고정밀감사 = 고정밀감사
        self.캐시 = {}
        self.출발다리 = {}
        self.고립캐시 = {}
        self.실제경로기록 = 0
        self.논리경로기록 = 0
        self.최대RSS = psutil.Process().memory_info().rss
        csr, csc = 그래프["csr"], 그래프["csc"]
        self.나가는차수 = np.diff(csr.indptr)
        self.들어오는차수 = np.diff(csc.indptr)

    def 예산확인(self):
        경과 = time.perf_counter() - self.시작시각
        self.최대RSS = max(self.최대RSS, psutil.Process().memory_info().rss)
        if 경과 > 시간한도초:
            raise 예산초과(f"벽시계 초과: {경과:.3f}s")
        if self.실제경로기록 > 경로기록한도:
            raise 예산초과(f"경로기록 초과: {self.실제경로기록}")
        if self.최대RSS > 메모리한도바이트:
            raise 예산초과(f"메모리 초과: {self.최대RSS}")

    def q(self, e: int) -> int:
        값 = self.고립캐시.get(e)
        if 값 is None:
            값 = 고립계수(e)
            self.고립캐시[e] = 값
        return 값

    def 출발다리읽기(self, 출발: int):
        저장 = self.출발다리.get(출발)
        if 저장 is not None:
            return 저장
        csr = self.그래프["csr"]
        왼쪽, 오른쪽 = csr.indptr[출발], csr.indptr[출발 + 1]
        다리 = {}
        for y, 값 in zip(csr.indices[왼쪽:오른쪽], csr.data[왼쪽:오른쪽]):
            y = int(y)
            if self.그래프["eligible"][y]:
                다리[y] = int(값)
        self.출발다리[출발] = 다리
        return 다리

    def 하나(self, 출발: int, 후보: int):
        열쇠 = (출발, 후보)
        저장 = self.캐시.get(열쇠)
        if 저장 is not None:
            self.논리경로기록 += 저장["paths"]
            return 저장

        self.예산확인()
        csr, csc = self.그래프["csr"], self.그래프["csc"]
        출발다리 = self.출발다리읽기(출발)
        경로들 = []
        x별내부 = {}
        y별내부 = {}

        왼쪽, 오른쪽 = csc.indptr[후보], csc.indptr[후보 + 1]
        for x, x후보값 in zip(csc.indices[왼쪽:오른쪽], csc.data[왼쪽:오른쪽]):
            x = int(x)
            if x == 출발:
                continue
            행왼쪽, 행오른쪽 = csr.indptr[x], csr.indptr[x + 1]
            x경로수 = 0
            for y, xy값 in zip(csr.indices[행왼쪽:행오른쪽], csr.data[행왼쪽:행오른쪽]):
                y = int(y)
                sy값 = 출발다리.get(y)
                if sy값 is None:
                    continue
                반복량 = int(sy값) * int(xy값) * int(x후보값)
                경로들.append((x, y, 반복량))
                x경로수 += 1
                y별내부[y] = y별내부.get(y, 0) + 1
            if x경로수:
                x별내부[x] = x경로수

        경로수 = len(경로들)
        self.실제경로기록 += 경로수
        self.논리경로기록 += 경로수
        self.예산확인()

        if not 경로들:
            결과 = {
                "paths": 0, "base": 0, "main": 0, "float": 0.0,
                "binary_ch3": 0, "shuffles": [0] * len(self.뒤섞기씨앗),
                "x_nodes": 0, "y_nodes": 0,
            }
            self.캐시[열쇠] = 결과
            return 결과

        # 후보 끝점과 질의 시작점으로 향하는 씨앗선은 외부선에서 제외한다.
        x외부 = {
            x: int(self.나가는차수[x]) - 1 - 내부
            for x, 내부 in x별내부.items()
        }
        y외부 = {
            y: int(self.들어오는차수[y]) - 1 - 내부
            for y, 내부 in y별내부.items()
        }
        if min(x외부.values()) < 0 or min(y외부.values()) < 0:
            raise AssertionError("지역공동체 외부연결수 계산이 음수가 됨")
        xq = {x: self.q(e) for x, e in x외부.items()}
        yq = {y: self.q(e) for y, e in y외부.items()}

        뒤섞인쌍 = []
        x노드 = sorted(xq)
        y노드 = sorted(yq)
        for 씨앗 in self.뒤섞기씨앗:
            공통 = (씨앗 * 1_000_003 + (출발 + 1) * 97_409 + (후보 + 1) * 65_537) & ((1 << 63) - 1)
            뒤섞인쌍.append((
                강제비동일뒤섞기(x노드, [xq[x] for x in x노드], 공통 ^ 0x13579BDF),
                강제비동일뒤섞기(y노드, [yq[y] for y in y노드], 공통 ^ 0x2468ACE0),
            ))

        원점수 = 0
        주점수 = 0
        이진CH3 = 0
        고정밀 = 0.0
        뒤섞기점수 = [0] * len(뒤섞인쌍)
        for x, y, 반복량 in 경로들:
            계수 = xq[x] * yq[y]
            원점수 += 반복량
            주점수 += 반복량 * 계수
            이진CH3 += 계수
            if self.고정밀감사:
                고정밀 += 반복량 / math.sqrt((1 + x외부[x]) * (1 + y외부[y]))
            for 번호, (x섞임, y섞임) in enumerate(뒤섞인쌍):
                뒤섞기점수[번호] += 반복량 * x섞임[x] * y섞임[y]

        결과 = {
            "paths": 경로수,
            "base": 원점수,
            "main": 주점수,
            "float": 고정밀,
            "binary_ch3": 이진CH3,
            "shuffles": 뒤섞기점수,
            "x_nodes": len(x노드),
            "y_nodes": len(y노드),
        }
        self.캐시[열쇠] = 결과
        return 결과


def 눈가림질의(문항들):
    정답열쇠 = [int(문항["answer"]) for 문항 in 문항들]
    눈가림 = [
        {열쇠: 값 for 열쇠, 값 in 문항.items() if 열쇠 != "answer"}
        for 문항 in 문항들
    ]
    if any("answer" in 문항 for 문항 in 눈가림):
        raise AssertionError("눈가림 질의에 정답이 남음")
    return 눈가림, 정답열쇠


def 직접평가(m323, 그래프, 눈가림문항들, 스코어러):
    이름들 = ["전체CCTC", "국소고립", "고정밀", "이진CH3"]
    이름들 += [f"고립뒤섞기{i + 1}" for i in range(len(스코어러.뒤섞기씨앗))]
    선택 = {이름: [] for 이름 in 이름들}
    재구성불일치 = 0
    지지불일치 = 0
    후보칸 = 0

    for 문항번호, 문항 in enumerate(눈가림문항들):
        if 문항번호 % 50 == 0:
            스코어러.예산확인()
        원상태 = m323.공유상태(그래프, 문항["source"])
        원참조 = m323.전체점수(그래프, 원상태, 문항["candidates"])
        기록들 = [스코어러.하나(문항["source"], 후보) for 후보 in 문항["candidates"]]
        행 = {
            "전체CCTC": [기록["base"] for 기록 in 기록들],
            "국소고립": [기록["main"] for 기록 in 기록들],
            "고정밀": [기록["float"] for 기록 in 기록들],
            "이진CH3": [기록["binary_ch3"] for 기록 in 기록들],
        }
        for 번호 in range(len(스코어러.뒤섞기씨앗)):
            행[f"고립뒤섞기{번호 + 1}"] = [기록["shuffles"][번호] for 기록 in 기록들]
        재구성불일치 += sum(a != b for a, b in zip(원참조, 행["전체CCTC"]))
        지지불일치 += sum((a > 0) != (b > 0) for a, b in zip(행["전체CCTC"], 행["국소고립"]))
        후보칸 += len(문항["candidates"])
        for 이름 in 이름들:
            선택[이름].append(m323.고유양의선택(행[이름]))

    개수 = len(눈가림문항들)
    발동률 = 100.0 * sum(값 >= 0 for 값 in 선택["국소고립"]) / 개수
    원점수차이 = 100.0 * sum(a != b for a, b in zip(선택["국소고립"], 선택["전체CCTC"])) / 개수
    고정밀불일치 = sum(a != b for a, b in zip(선택["국소고립"], 선택["고정밀"]))
    뒤섞기차이 = {
        이름: 100.0 * sum(a != b for a, b in zip(선택["국소고립"], 선택[이름])) / 개수
        for 이름 in 선택 if 이름.startswith("고립뒤섞기")
    }
    return {
        "choices": 선택,
        "candidate_cells": 후보칸,
        "baseline_reconstruction_mismatches": 재구성불일치,
        "positive_support_mismatches": 지지불일치,
        "main_activation_percent": 발동률,
        "main_choice_difference_from_full_cctc_percent": 원점수차이,
        "main_choice_difference_from_derangements_percent": 뒤섞기차이,
        "q32_vs_high_precision_choice_mismatches": 고정밀불일치,
    }


def 맞음열(선택, 정답):
    return [int(a == b) for a, b in zip(선택, 정답)]


def 정확도(맞음):
    return 100.0 * sum(맞음) / max(1, len(맞음))


def 문장묶음구간(m323, 앞, 뒤, 그룹, 씨앗):
    return m323.문장묶음붓스트랩(앞, 뒤, 그룹, 씨앗, 붓스트랩횟수)["ci95"]


def 스모크실행():
    """공식판과 같은 희소행렬·문항·후보·10MB 재구성 자료형을 끝까지 한 번 흘린다."""
    시작 = time.perf_counter()
    m322 = 모듈읽기("GLIM3_322A_FULL_SCALE_CCTC_COLAB.py", "glim3_322_for_329p_smoke")
    m323 = 모듈읽기("GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB.py", "glim3_323_for_329p_smoke")
    m325 = 모듈읽기("GLIM3_325P_LEAK_FREE_NATURAL_UNSEEN_PLATE.py", "glim3_325_for_329p_smoke")
    낱말들, _주소들, 큰장, 자산 = m323.저장자산읽기(m323.로컬322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    빈도, 시험행, 직접쌍, 훑기 = m323.자료한번훑기(
        m323.로컬말뭉치, 입력바이트, 작은바이트, 낱말번호
    )
    구간후보, 순위 = m325.기본문항후보(
        m323, 시험행, 낱말들, 낱말번호, 빈도, 큰장, 직접쌍
    )
    기본문항 = m325.기본문항고정(구간후보)
    if not 기본문항:
        raise RuntimeError("스모크 기본문항 0개")
    원문항 = m325.후보판만들기(기본문항[:1], m325.후보씨앗들[0])
    눈가림, 정답 = 눈가림질의(원문항)
    스코어러 = 경로스코어러(큰장, 시작, 뒤섞기씨앗들, 고정밀감사=True)
    직접 = 직접평가(m323, 큰장, 눈가림, 스코어러)
    후보평가 = m325.후보전용평가(원문항, 낱말들, 순위)
    주력맞음 = 맞음열(직접["choices"]["국소고립"], 정답)

    연결수 = m322.둘째통과(m323.로컬말뭉치, 입력바이트, 작은바이트, 낱말번호)
    작은장 = m322.희소그래프(
        연결수["base_pairs"], 연결수["base_row"], 연결수["base_in"],
        연결수["base_total"], len(낱말들), "GRAPH-10M-329P-SMOKE"
    )
    작은스코어러 = 경로스코어러(작은장, 시작, (), 고정밀감사=False)
    작은점수 = [작은스코어러.하나(눈가림[0]["source"], 후보)["main"] for 후보 in 눈가림[0]["candidates"]]
    작은선택 = m323.고유양의선택(작은점수)
    통과 = (
        직접["candidate_cells"] == 8
        and 직접["baseline_reconstruction_mismatches"] == 0
        and 직접["positive_support_mismatches"] == 0
        and len(직접["choices"]["국소고립"]) == 1
        and len(후보평가["hits"]["후보첫째"]) == 1
        and isinstance(작은선택, int)
        and time.perf_counter() - 시작 <= 시간한도초
    )
    결과 = {
        "code_version": 코드버전,
        "verdict": "GLIM3_329P_ACTUAL_TYPE_SMOKE_PASS" if 통과 else "GLIM3_329P_ACTUAL_TYPE_SMOKE_FAIL",
        "assets": 자산,
        "scan": 훑기,
        "direct": {열쇠: 값 for 열쇠, 값 in 직접.items() if 열쇠 != "choices"},
        "main_hit_opened_for_pipeline_only": 주력맞음,
        "small_10m_choice": 작은선택,
        "small_10m_path_records": 작은스코어러.실제경로기록,
        "elapsed_seconds": time.perf_counter() - 시작,
    }
    스모크출력경로.parent.mkdir(parents=True, exist_ok=True)
    스모크출력경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    진행("VERDICT", verdict=결과["verdict"], elapsed=round(결과["elapsed_seconds"], 3))
    진행("RESULTS", path=스모크출력경로)
    return 결과


def 실행():
    시작 = time.perf_counter()
    m322 = 모듈읽기("GLIM3_322A_FULL_SCALE_CCTC_COLAB.py", "glim3_322_for_329p")
    m323 = 모듈읽기("GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB.py", "glim3_323_for_329p")
    m325 = 모듈읽기("GLIM3_325P_LEAK_FREE_NATURAL_UNSEEN_PLATE.py", "glim3_325_for_329p")

    낱말들, 주소들, 큰장, 자산 = m323.저장자산읽기(m323.로컬322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    빈도, 시험행, 직접쌍, 훑기 = m323.자료한번훑기(
        m323.로컬말뭉치, 입력바이트, 작은바이트, 낱말번호
    )
    구간후보, 순위 = m325.기본문항후보(
        m323, 시험행, 낱말들, 낱말번호, 빈도, 큰장, 직접쌍
    )
    기본문항 = m325.기본문항고정(구간후보)
    if len(기본문항) != 300:
        raise RuntimeError(f"기본문항 부족: {len(기본문항)}")

    씨앗판 = []
    정답열쇠봉투 = []
    for 후보씨앗 in m325.후보씨앗들:
        원문항 = m325.후보판만들기(기본문항, 후보씨앗)
        눈가림, 열쇠 = 눈가림질의(원문항)
        씨앗판.append({"candidate_seed": 후보씨앗, "blind_queries": 눈가림, "full_queries": 원문항})
        정답열쇠봉투.append(열쇠)

    스코어러 = 경로스코어러(큰장, 시작, 뒤섞기씨앗들, 고정밀감사=True)
    직접결과 = []
    예산오류 = None
    try:
        for 판 in 씨앗판:
            직접결과.append(직접평가(m323, 큰장, 판["blind_queries"], 스코어러))
    except 예산초과 as 오류:
        예산오류 = str(오류)

    경과직접 = time.perf_counter() - 시작
    메모리통과 = 스코어러.최대RSS <= 메모리한도바이트
    예산통과 = (
        예산오류 is None
        and 경과직접 <= 시간한도초
        and 스코어러.실제경로기록 <= 경로기록한도
        and 메모리통과
    )
    직접통과 = (
        예산통과
        and len(직접결과) == len(씨앗판)
        and all(행["candidate_cells"] == 2_400 for 행 in 직접결과)
        and all(행["baseline_reconstruction_mismatches"] == 0 for 행 in 직접결과)
        and all(행["positive_support_mismatches"] == 0 for 행 in 직접결과)
        and all(행["main_activation_percent"] >= 95.0 for 행 in 직접결과)
        and all(행["main_choice_difference_from_full_cctc_percent"] >= 20.0 for 행 in 직접결과)
        and all(
            all(차이 >= 20.0 for 차이 in 행["main_choice_difference_from_derangements_percent"].values())
            for 행 in 직접결과
        )
        and all(행["q32_vs_high_precision_choice_mismatches"] == 0 for 행 in 직접결과)
    )

    결과 = {
        "code_version": 코드버전,
        "configuration": {
            "input_bytes": 입력바이트,
            "small_bytes": 작은바이트,
            "queries_per_seed": 300,
            "candidate_seeds": list(m325.후보씨앗들),
            "derangement_seeds": list(뒤섞기씨앗들),
            "backprop_used": False,
            "float_learning_used": False,
            "packed_xnor_executed": 0,
        },
        "assets": 자산,
        "scan": 훑기,
        "direct_activation": [
            {열쇠: 값 for 열쇠, 값 in 행.items() if 열쇠 != "choices"}
            for 행 in 직접결과
        ],
        "budget": {
            "elapsed_after_direct_seconds": 경과직접,
            "actual_path_records": 스코어러.실제경로기록,
            "logical_path_records": 스코어러.논리경로기록,
            "peak_rss_bytes": 스코어러.최대RSS,
            "error": 예산오류,
        },
        "gates": {"direct_activation_pass": 직접통과},
        "performance_opened": False,
        "claim_boundary": [
            "글몸 비트는 가역 주소이고 의미값은 코퍼스 연결에서만 온다.",
            "통과해도 자연 미본 연결 선택과 10MB→20MB 학습 신호만 주장한다.",
            "자유생성·101 환류·packed-XNOR 실행·의미 100점을 주장하지 않는다.",
        ],
    }

    if not 직접통과:
        결과["verdict"] = "GLIM3_329P_LOCAL_ISOLATION_DIRECT_FAIL_NO_SCORE"
        결과["family_status"] = "CH3_eLCL_경로고립_종료"
        결과["elapsed_seconds"] = time.perf_counter() - 시작
        출력경로.parent.mkdir(parents=True, exist_ok=True)
        출력경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        진행("VERDICT", verdict=결과["verdict"], elapsed=round(결과["elapsed_seconds"], 3))
        진행("RESULTS", path=출력경로)
        return 결과

    # 여기부터만 봉인해 둔 정답열쇠를 읽는다.
    결과["performance_opened"] = True
    씨앗성능 = []
    합친주력 = []
    합친원점수 = []
    합친뒤섞기 = []
    합친후보전용 = []
    합친그룹 = []
    성능통과 = True

    for 번호, (판, 직접, 정답) in enumerate(zip(씨앗판, 직접결과, 정답열쇠봉투)):
        주력맞음 = 맞음열(직접["choices"]["국소고립"], 정답)
        원점수맞음 = 맞음열(직접["choices"]["전체CCTC"], 정답)
        뒤섞기맞음들 = {
            이름: 맞음열(선택, 정답)
            for 이름, 선택 in 직접["choices"].items() if 이름.startswith("고립뒤섞기")
        }
        뒤섞기정확도 = {이름: 정확도(맞음) for 이름, 맞음 in 뒤섞기맞음들.items()}
        최강뒤섞기 = max(뒤섞기정확도, key=뒤섞기정확도.get)
        후보평가 = m325.후보전용평가(판["full_queries"], 낱말들, 순위)
        최강후보 = max(후보평가["accuracy_percent"], key=후보평가["accuracy_percent"].get)
        후보맞음 = 후보평가["hits"][최강후보]
        그룹 = [문항["group"] for 문항 in 판["blind_queries"]]

        주력정확도 = 정확도(주력맞음)
        원점수정확도 = 정확도(원점수맞음)
        원점수구간 = 문장묶음구간(m323, 주력맞음, 원점수맞음, 그룹, 329_300 + 번호)
        뒤섞기구간 = 문장묶음구간(m323, 주력맞음, 뒤섞기맞음들[최강뒤섞기], 그룹, 329_400 + 번호)
        후보구간 = 문장묶음구간(m323, 주력맞음, 후보맞음, 그룹, 329_500 + 번호)
        판통과 = (
            주력정확도 - 원점수정확도 >= 3.0 and 원점수구간[0] > 0
            and 주력정확도 - 뒤섞기정확도[최강뒤섞기] >= 10.0 and 뒤섞기구간[0] > 0
            and 주력정확도 - 후보평가["accuracy_percent"][최강후보] >= 20.0 and 후보구간[0] > 0
        )
        성능통과 = 성능통과 and 판통과
        씨앗성능.append({
            "candidate_seed": 판["candidate_seed"],
            "main_accuracy_percent": 주력정확도,
            "full_cctc_accuracy_percent": 원점수정확도,
            "delta_main_minus_full_cctc_pp": 주력정확도 - 원점수정확도,
            "main_minus_full_cctc_ci95": 원점수구간,
            "deranged_accuracy_percent": 뒤섞기정확도,
            "strongest_deranged": 최강뒤섞기,
            "main_minus_strongest_deranged_ci95": 뒤섞기구간,
            "candidate_only_accuracy_percent": 후보평가["accuracy_percent"],
            "strongest_candidate_only": 최강후보,
            "main_minus_candidate_only_ci95": 후보구간,
            "seed_gate_pass": 판통과,
        })
        합친주력.extend(주력맞음)
        합친원점수.extend(원점수맞음)
        합친뒤섞기.extend(뒤섞기맞음들[최강뒤섞기])
        합친후보전용.extend(후보맞음)
        합친그룹.extend(그룹)

    합친원점수구간 = 문장묶음구간(m323, 합친주력, 합친원점수, 합친그룹, 329_600)
    합친뒤섞기구간 = 문장묶음구간(m323, 합친주력, 합친뒤섞기, 합친그룹, 329_601)
    합친후보구간 = 문장묶음구간(m323, 합친주력, 합친후보전용, 합친그룹, 329_602)
    성능통과 = 성능통과 and all(
        구간[0] > 0 for 구간 in (합친원점수구간, 합친뒤섞기구간, 합친후보구간)
    )
    결과["performance"] = {
        "seed_results": 씨앗성능,
        "combined_main_minus_full_cctc_ci95": 합친원점수구간,
        "combined_main_minus_deranged_ci95": 합친뒤섞기구간,
        "combined_main_minus_candidate_only_ci95": 합친후보구간,
    }
    결과["gates"]["performance_pass"] = 성능통과

    규모통과 = False
    if 성능통과:
        연결수 = m322.둘째통과(m323.로컬말뭉치, 입력바이트, 작은바이트, 낱말번호)
        작은장 = m322.희소그래프(
            연결수["base_pairs"], 연결수["base_row"], 연결수["base_in"],
            연결수["base_total"], len(낱말들), "GRAPH-10M-329P"
        )
        작은스코어러 = 경로스코어러(작은장, 시작, (), 고정밀감사=False)
        작은씨앗성능 = []
        합친작은 = []
        규모통과 = True
        try:
            for 번호, (판, 정답, 큰성능) in enumerate(zip(씨앗판, 정답열쇠봉투, 씨앗성능)):
                작은선택 = []
                for 문항 in 판["blind_queries"]:
                    점수 = [작은스코어러.하나(문항["source"], 후보)["main"] for 후보 in 문항["candidates"]]
                    작은선택.append(m323.고유양의선택(점수))
                작은맞음 = 맞음열(작은선택, 정답)
                작은정확도 = 정확도(작은맞음)
                큰정확도 = 큰성능["main_accuracy_percent"]
                씨앗상승 = 큰정확도 - 작은정확도
                규모통과 = 규모통과 and 씨앗상승 > 0
                작은씨앗성능.append({
                    "candidate_seed": 판["candidate_seed"],
                    "small_10m_accuracy_percent": 작은정확도,
                    "large_20m_accuracy_percent": 큰정확도,
                    "delta_20m_minus_10m_pp": 씨앗상승,
                })
                합친작은.extend(작은맞음)
        except 예산초과 as 오류:
            결과["scale_budget_error"] = str(오류)
            규모통과 = False

        규모구간 = 문장묶음구간(m323, 합친주력, 합친작은, 합친그룹, 329_700) if 합친작은 else [0.0, 0.0]
        규모통과 = 규모통과 and 규모구간[0] > 0
        결과["scale_learning"] = {
            "seed_results": 작은씨앗성능,
            "combined_20m_minus_10m_ci95": 규모구간,
            "small_actual_path_records": 작은스코어러.실제경로기록,
        }
    결과["gates"]["scale_learning_pass"] = 규모통과

    총경과 = time.perf_counter() - 시작
    최종예산통과 = 총경과 <= 시간한도초 and psutil.Process().memory_info().rss <= 메모리한도바이트
    최종통과 = 직접통과 and 성능통과 and 규모통과 and 최종예산통과
    결과["gates"]["final_budget_pass"] = 최종예산통과
    결과["verdict"] = (
        "GLIM3_329P_LOCAL_ISOLATION_CH3_PREFLIGHT_PASS"
        if 최종통과 else "GLIM3_329P_LOCAL_ISOLATION_CH3_PREFLIGHT_FAIL"
    )
    결과["family_status"] = "승격후보" if 최종통과 else "CH3_eLCL_경로고립_종료"
    결과["elapsed_seconds"] = 총경과
    출력경로.parent.mkdir(parents=True, exist_ok=True)
    출력경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    진행("VERDICT", verdict=결과["verdict"], elapsed=round(총경과, 3))
    if 결과.get("performance"):
        for 행 in 씨앗성능:
            진행(
                "SEED", seed=행["candidate_seed"],
                main=round(행["main_accuracy_percent"], 3),
                full=round(행["full_cctc_accuracy_percent"], 3),
                delta=round(행["delta_main_minus_full_cctc_pp"], 3),
            )
    진행("RESULTS", path=출력경로)
    return 결과


if __name__ == "__main__":
    해석기 = argparse.ArgumentParser()
    해석기.add_argument("--smoke", action="store_true")
    인수 = 해석기.parse_args()
    스모크실행() if 인수.smoke else 실행()
