#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 330P exact 등가가속판.

원본 ``GLIM3_330P_DOCUMENT_USAGE_LINK_ITSEM_PREFLIGHT.py``의 수식·자료·후보판·
문턱은 바꾸지 않는다. 달라지는 것은 계산 순서뿐이다.

1. 같은 300개 기본문항에서 나온 후보씨앗 세 개를 출발낱말별로 합친다.
2. 후보의 CSC 열로 실제 후보에 닿는 대여자만 먼저 표시한다.
3. 각 ``(출발, 후보)`` 점수는 한 번만 계산하고 세 씨앗의 원래 자리로 되돌린다.
4. 네 눈의 Q16 값과 주력 float 감사는 같은 교집합/합집합 수를 공유한다.

정수 누적은 끝까지 Python ``int``다. float 감사도 원본의 ``y -> x`` 누적순서를
보존한다. 기본 실행은 등가시험이며, ``--official``을 명시해야만 300x3 직접판을
연다. 이 파일은 공식판을 자동 실행하지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import time

import numpy as np


코드버전 = "GLIM3_330P_DOCUMENT_USAGE_LINK_ITSEM_EXACT_OPT_V1"
참조파일 = "GLIM3_330P_DOCUMENT_USAGE_LINK_ITSEM_PREFLIGHT.py"
출력폴더 = Path("_glim3_330p_exact_opt_local")
공식정답SHA = "101eedc8545bec2d9c48097d6eae4e3441da81e816c014f86d89bb7e59bdb759"
내부마감초 = 590.0


class 예산종료(RuntimeError):
    pass


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    모듈 = importlib.util.module_from_spec(명세)
    assert 명세.loader is not None
    명세.loader.exec_module(모듈)
    return 모듈


def 원자JSON쓰기(경로: Path, 내용) -> None:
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


def 현재코드SHA() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def 시간확인(마감, 진행상태, 단계: str) -> None:
    if 마감 is not None and time.perf_counter() >= 마감:
        진행상태["stage"] = 단계
        진행상태["elapsed_seconds"] = time.perf_counter() - 진행상태["started_at"]
        raise 예산종료(단계)


def 환경읽기():
    뿌리 = Path(__file__).resolve().parent
    참조 = 모듈읽기(뿌리 / 참조파일, "glim3_330p_reference")
    모듈323 = 참조.모듈읽기(
        "GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB.py", "glim3_323_for_330p_exact"
    )
    모듈325 = 참조.모듈읽기(
        "GLIM3_325P_LEAK_FREE_NATURAL_UNSEEN_PLATE.py", "glim3_325_for_330p_exact"
    )
    참조.모듈323 = 모듈323
    return 참조, 모듈323, 모듈325


def 판준비(참조, 모듈323, 모듈325, 문항수: int, 정답파일쓰기: bool):
    낱말들, 주소들, 그래프, 자산 = 모듈323.저장자산읽기(모듈323.로컬322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    빈도, 시험행, 직접쌍, 훑기 = 모듈323.자료한번훑기(
        모듈323.로컬말뭉치, 참조.입력바이트, 10_000_000, 낱말번호
    )
    구간후보, 순위 = 모듈325.기본문항후보(
        모듈323, 시험행, 낱말들, 낱말번호, 빈도, 그래프, 직접쌍
    )
    기본문항 = 모듈325.기본문항고정(구간후보)
    if len(기본문항) != 300:
        raise RuntimeError(f"기본문항 부족: {len(기본문항)}")
    if 자산["csr_sha256"] != 참조.기대_CSR_SHA or 자산["vocab_sha256"] != 참조.기대_어휘_SHA:
        raise RuntimeError("325P 저장자산 SHA 불일치")
    if 훑기["full_sha256"] != 참조.기대_말뭉치20M_SHA or 훑기["bytes_read"] != 참조.입력바이트:
        raise RuntimeError("325P 20MB 말뭉치 계약 불일치")
    if len({행["group"] for 행 in 기본문항}) != 300:
        raise RuntimeError("325P 기본문항 문서중복")

    무표지묶음 = []
    정답봉투 = {"contract": "GLIM3_330P_LABELS_V1", "seeds": {}}
    for 후보씨앗 in 모듈325.후보씨앗들:
        문항들 = 모듈325.후보판만들기(기본문항, 후보씨앗)[:문항수]
        정답열 = [int(문항.pop("answer")) for 문항 in 문항들]
        if any("answer" in 문항 or "target" in 문항 for 문항 in 문항들):
            raise RuntimeError("무표지 문항에 정답필드 잔존")
        무표지묶음.append((후보씨앗, 문항들))
        정답봉투["seeds"][str(후보씨앗)] = 정답열
        del 정답열

    정답바이트 = (
        json.dumps(정답봉투, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    정답SHA = hashlib.sha256(정답바이트).hexdigest()
    정답경로 = None
    if 정답파일쓰기:
        if 문항수 != 300 or 정답SHA != 공식정답SHA:
            raise RuntimeError(f"공식 정답 SHA 불일치: {정답SHA}")
        정답경로 = 출력폴더 / "glim3_330p_exact_opt_labels_sealed.json"
        정답경로.parent.mkdir(parents=True, exist_ok=True)
        정답경로.write_bytes(정답바이트)
    del 정답봉투, 정답바이트, 기본문항, 구간후보
    return {
        "words": 낱말들,
        "addresses": 주소들,
        "graph": 그래프,
        "assets": 자산,
        "word_id": 낱말번호,
        "frequency": 빈도,
        "direct_pairs": 직접쌍,
        "scan": 훑기,
        "rank": 순위,
        "query_groups": 무표지묶음,
        "label_path": 정답경로,
        "label_sha256": 정답SHA,
    }


class 공용겹침:
    """네 눈과 float 감사가 실제 문서 교집합/합집합 수 하나를 공유한다."""

    def __init__(self, 비트집합, 배선들, q폭: int):
        self.비트집합 = 비트집합
        self.배선들 = [None, *배선들]
        self.q폭 = q폭
        self.수캐시 = {}

    def 비우기(self) -> None:
        self.수캐시.clear()

    def 실제번호(self, 팔: int, 번호: int) -> int:
        배선 = self.배선들[팔]
        return int(배선[번호]) if 배선 is not None else int(번호)

    def 교합수(self, 앞: int, 뒤: int):
        if 앞 > 뒤:
            앞, 뒤 = 뒤, 앞
        열쇠 = (int(앞) << 16) | int(뒤)
        저장 = self.수캐시.get(열쇠)
        if 저장 is not None:
            return 저장
        가 = self.비트집합[앞]
        나 = self.비트집합[뒤]
        교집합 = (가 & 나).bit_count()
        합집합 = (가 | 나).bit_count()
        저장 = (교집합, 합집합)
        self.수캐시[열쇠] = 저장
        return 저장

    def 네눈값(self, 앞: int, 뒤: int):
        정수값 = []
        주력실수 = 0.0
        for 팔 in range(4):
            실제앞 = self.실제번호(팔, 앞)
            실제뒤 = self.실제번호(팔, 뒤)
            교집합, 합집합 = self.교합수(실제앞, 실제뒤)
            값 = 0 if 합집합 == 0 else (교집합 << self.q폭) // 합집합
            정수값.append(값)
            if 팔 == 0:
                주력실수 = 0.0 if 합집합 == 0 else 교집합 / 합집합
        return tuple(정수값), 주력실수


def 출발별후보(무표지묶음):
    """후보씨앗과 문항순서를 보존하면서 출발별 후보 합집합을 만든다."""
    묶음 = collections.OrderedDict()
    for _씨앗, 문항들 in 무표지묶음:
        for 문항 in 문항들:
            출발 = int(문항["source"])
            if 출발 not in 묶음:
                묶음[출발] = collections.OrderedDict()
            for 후보 in 문항["candidates"]:
                묶음[출발][int(후보)] = None
    return {출발: list(후보사전) for 출발, 후보사전 in 묶음.items()}


def exact최적점수(모듈323, 그래프, 무표지묶음, 겹침, 마감=None, 진행상태=None):
    """후보 CSC 반결합으로 원본과 같은 y->x 경로순서를 한 번만 읽는다."""
    if 진행상태 is None:
        진행상태 = {"started_at": time.perf_counter()}
    csr, csc = 그래프["csr"], 그래프["csc"]
    출발후보 = 출발별후보(무표지묶음)
    쌍결과 = {}
    구조사용 = {}
    실행고유경로 = 0
    출발수 = len(출발후보)
    진행상태.update({"stage": "optimized_scoring", "total_sources": 출발수,
                     "completed_sources": 0, "executed_unique_paths": 0})

    for 출발순서, (출발, 후보들) in enumerate(출발후보.items()):
        시간확인(마감, 진행상태, "before_source")
        겹침.비우기()
        후보위치 = {후보: 번호 for 번호, 후보 in enumerate(후보들)}
        후보수 = len(후보들)
        대여자후보 = collections.defaultdict(list)
        활성대여자 = np.zeros(csr.shape[0], dtype=np.bool_)
        for 후보 in 후보들:
            왼쪽, 오른쪽 = csc.indptr[후보], csc.indptr[후보 + 1]
            대여자들 = csc.indices[왼쪽:오른쪽]
            대여값들 = csc.data[왼쪽:오른쪽]
            활성대여자[대여자들] = True
            for 대여자, 값 in zip(대여자들.tolist(), 대여값들.tolist()):
                대여자후보[int(대여자)].append((후보, int(값)))

        정수점수 = [[0] * 후보수 for _ in range(4)]
        실수점수 = [0.0] * 후보수
        경로수 = [0] * 후보수
        첫겹캐시 = {}
        둘째겹캐시 = {}
        사용낱말 = {출발}

        # 전체 CCTC도 같은 출발에서 한 번만 계산한다.
        dots = 모듈323.공유상태(그래프, 출발)
        CCTC점수 = 모듈323.전체점수(그래프, dots, 후보들)

        시작, 끝 = csr.indptr[출발], csr.indptr[출발 + 1]
        다리들 = csr.indices[시작:끝]
        출발값들 = csr.data[시작:끝]
        보존 = 그래프["eligible"][다리들]
        다리들 = 다리들[보존]
        출발값들 = 출발값들[보존]
        사용낱말.update(int(x) for x in 다리들.tolist())

        for 다리순서, (다리0, 출발값0) in enumerate(zip(다리들.tolist(), 출발값들.tolist())):
            if 다리순서 % 8 == 0:
                진행상태["completed_sources"] = 출발순서
                진행상태["executed_unique_paths"] = 실행고유경로
                시간확인(마감, 진행상태, "inside_source")
            다리 = int(다리0)
            출발값 = int(출발값0)
            왼쪽, 오른쪽 = csc.indptr[다리], csc.indptr[다리 + 1]
            대여자들 = csc.indices[왼쪽:오른쪽]
            대여값들 = csc.data[왼쪽:오른쪽]
            # 원본 used_words는 후보에 닿지 않는 대여자도 기록한다.
            사용낱말.update(int(x) for x in 대여자들.tolist())
            맞은자리 = np.flatnonzero(활성대여자[대여자들])
            for 자리0 in 맞은자리.tolist():
                대여자 = int(대여자들[자리0])
                if 대여자 == 출발:
                    continue
                대여값 = int(대여값들[자리0])
                첫겹 = 첫겹캐시.get(대여자)
                if 첫겹 is None:
                    첫겹 = 겹침.네눈값(출발, 대여자)
                    첫겹캐시[대여자] = 첫겹
                첫정수들, 첫실수 = 첫겹
                for 후보, 행값 in 대여자후보[대여자]:
                    후보자리 = 후보위치[후보]
                    경로수[후보자리] += 1
                    실행고유경로 += 1
                    if 실행고유경로 > 50_000_000:
                        raise RuntimeError("경로기록 상한 초과")
                    둘째열쇠 = (다리 << 16) | 후보
                    둘째겹 = 둘째겹캐시.get(둘째열쇠)
                    if 둘째겹 is None:
                        둘째겹 = 겹침.네눈값(다리, 후보)
                        둘째겹캐시[둘째열쇠] = 둘째겹
                    둘째정수들, 둘째실수 = 둘째겹
                    바닥 = 출발값 * 대여값 * int(행값)
                    for 팔 in range(4):
                        첫정수 = 첫정수들[팔]
                        둘째정수 = 둘째정수들[팔]
                        if 첫정수 and 둘째정수:
                            정수점수[팔][후보자리] += 바닥 * 첫정수 * 둘째정수
                    if 첫실수 and 둘째실수:
                        # 원본과 같은 왼쪽 결합 곱셈과 y->x 누적순서다.
                        실수점수[후보자리] += 바닥 * 첫실수 * 둘째실수

        for 후보자리, 후보 in enumerate(후보들):
            쌍결과[(출발, 후보)] = {
                "integer": tuple(정수점수[팔][후보자리] for 팔 in range(4)),
                "float": 실수점수[후보자리],
                "cctc": int(CCTC점수[후보자리]),
                "paths": int(경로수[후보자리]),
            }
            # 후보 낱말은 씨앗마다 후보판이 다르므로 여기서 공용 구조집합에
            # 섞지 않는다. 아래 복원 단계에서 해당 씨앗에 실제 경로가 있던
            # 후보만 더해야 원본 used_words와 exact 같다.
        구조사용[출발] = 사용낱말
        진행상태["completed_sources"] = 출발순서 + 1
        진행상태["executed_unique_paths"] = 실행고유경로

    씨앗결과 = []
    for 후보씨앗, 문항들 in 무표지묶음:
        상세 = []
        주력선택 = []
        대조선택 = [[], [], []]
        CCTC선택 = []
        실수선택 = []
        논리경로 = 0
        사용낱말 = set()
        for 문항 in 문항들:
            출발 = int(문항["source"])
            후보들 = [int(x) for x in 문항["candidates"]]
            열 = [쌍결과[(출발, 후보)] for 후보 in 후보들]
            정수 = [[행["integer"][팔] for 행 in 열] for 팔 in range(4)]
            실수 = [행["float"] for 행 in 열]
            cctc = [행["cctc"] for 행 in 열]
            경로 = sum(행["paths"] for 행 in 열)
            논리경로 += 경로
            사용낱말.update(구조사용[출발])
            사용낱말.update(후보 for 후보, 행 in zip(후보들, 열) if 행["paths"] > 0)
            주력선택.append(참조모듈.고유양수선택(정수[0]))
            for 팔 in range(3):
                대조선택[팔].append(참조모듈.고유양수선택(정수[팔 + 1]))
            CCTC선택.append(참조모듈.고유양수선택(cctc))
            실수선택.append(참조모듈.고유양수선택(실수))
            상세.append({"integer": 정수, "float": 실수, "cctc": cctc, "paths": 경로})
        씨앗결과.append({
            "candidate_seed": 후보씨앗,
            "main": 주력선택,
            "controls": 대조선택,
            "cctc": CCTC선택,
            "float": 실수선택,
            "paths": 논리경로,
            "used_words": 사용낱말,
            "details": 상세,
        })
    진행상태["logical_paths"] = sum(행["paths"] for 행 in 씨앗결과)
    return 씨앗결과, {
        "unique_sources": len(출발후보),
        "unique_source_target_pairs": len(쌍결과),
        "executed_unique_paths": 실행고유경로,
        "logical_paths": 진행상태["logical_paths"],
    }


def 참조점수(참조, 모듈323, 그래프, 무표지묶음, 눈들):
    결과 = []
    for 후보씨앗, 문항들 in 무표지묶음:
        상세 = []
        주력선택 = []
        대조선택 = [[], [], []]
        CCTC선택 = []
        실수선택 = []
        경로누계 = [0]
        사용낱말 = set()
        for 문항 in 문항들:
            dots = 모듈323.공유상태(그래프, int(문항["source"]))
            cctc = 모듈323.전체점수(그래프, dots, 문항["candidates"])
            전경로 = 경로누계[0]
            정수, 실수 = 참조.한문항점수(그래프, 문항, 눈들, 경로누계, 사용낱말)
            문항경로 = 경로누계[0] - 전경로
            주력선택.append(참조.고유양수선택(정수[0]))
            for 팔 in range(3):
                대조선택[팔].append(참조.고유양수선택(정수[팔 + 1]))
            CCTC선택.append(참조.고유양수선택(cctc))
            실수선택.append(참조.고유양수선택(실수))
            상세.append({"integer": 정수, "float": 실수, "cctc": cctc, "paths": 문항경로})
        결과.append({
            "candidate_seed": 후보씨앗,
            "main": 주력선택,
            "controls": 대조선택,
            "cctc": CCTC선택,
            "float": 실수선택,
            "paths": 경로누계[0],
            "used_words": 사용낱말,
            "details": 상세,
        })
    return 결과


def float비트같음(앞, 뒤) -> bool:
    return struct.pack("!d", float(앞)) == struct.pack("!d", float(뒤))


def 등가감사(참조결과, 최적결과):
    감사 = collections.Counter()
    if len(참조결과) != len(최적결과):
        raise RuntimeError("씨앗 수 불일치")
    for 앞, 뒤 in zip(참조결과, 최적결과):
        감사["seed_groups"] += 1
        감사["seed_id_mismatches"] += int(앞["candidate_seed"] != 뒤["candidate_seed"])
        감사["main_choice_mismatches"] += sum(a != b for a, b in zip(앞["main"], 뒤["main"]))
        감사["cctc_choice_mismatches"] += sum(a != b for a, b in zip(앞["cctc"], 뒤["cctc"]))
        감사["float_choice_mismatches"] += sum(a != b for a, b in zip(앞["float"], 뒤["float"]))
        for 앞팔, 뒤팔 in zip(앞["controls"], 뒤["controls"]):
            감사["control_choice_mismatches"] += sum(a != b for a, b in zip(앞팔, 뒤팔))
        감사["logical_path_mismatches"] += int(앞["paths"] != 뒤["paths"])
        감사["used_word_set_mismatches"] += int(앞["used_words"] != 뒤["used_words"])
        for 앞문항, 뒤문항 in zip(앞["details"], 뒤["details"]):
            감사["queries"] += 1
            감사["query_path_mismatches"] += int(앞문항["paths"] != 뒤문항["paths"])
            감사["cctc_score_mismatches"] += sum(a != b for a, b in zip(앞문항["cctc"], 뒤문항["cctc"]))
            for 앞팔, 뒤팔 in zip(앞문항["integer"], 뒤문항["integer"]):
                감사["integer_score_mismatches"] += sum(a != b for a, b in zip(앞팔, 뒤팔))
            감사["float_score_bit_mismatches"] += sum(
                not float비트같음(a, b) for a, b in zip(앞문항["float"], 뒤문항["float"])
            )
    불일치열쇠 = [열쇠 for 열쇠, 값 in 감사.items() if "mismatch" in 열쇠 and 값]
    return dict(감사), not 불일치열쇠


def 용례와배선(참조, 모듈323, 낱말번호, 바이트수):
    비트집합, 지지수, 용례감사 = 참조.문서용례비트집합(
        모듈323.로컬말뭉치, 바이트수, 낱말번호, 모듈323
    )
    배선들 = []
    배선감사 = []
    for 씨앗 in 참조.문서뒤섞기씨앗들:
        배선, 감사 = 참조.sattolo_문서집합배선(지지수, 씨앗)
        배선들.append(배선)
        배선감사.append(감사)
    return 비트집합, 지지수, 용례감사, 배선들, 배선감사


def 등가실행(문항수: int, 용례바이트: int, 이름: str):
    시작 = time.perf_counter()
    global 참조모듈
    참조, 모듈323, 모듈325 = 환경읽기()
    참조모듈 = 참조
    판 = 판준비(참조, 모듈323, 모듈325, 문항수, 정답파일쓰기=False)
    비트집합, _지지수, 용례감사, 배선들, 배선감사 = 용례와배선(
        참조, 모듈323, 판["word_id"], 용례바이트
    )
    참조눈들 = [참조.겹침눈(비트집합), *[참조.겹침눈(비트집합, 배선) for 배선 in 배선들]]
    공용눈 = 공용겹침(비트집합, 배선들, 참조.Q폭)

    참조시작 = time.perf_counter()
    원본결과 = 참조점수(참조, 모듈323, 판["graph"], 판["query_groups"], 참조눈들)
    참조초 = time.perf_counter() - 참조시작
    최적시작 = time.perf_counter()
    상태 = {"started_at": 최적시작}
    최적결과, 최적감사 = exact최적점수(
        모듈323, 판["graph"], 판["query_groups"], 공용눈, 진행상태=상태
    )
    최적초 = time.perf_counter() - 최적시작
    등가, 통과 = 등가감사(원본결과, 최적결과)
    판정 = "GLIM3_330P_EXACT_EQUIVALENCE_PASS" if 통과 else "GLIM3_330P_EXACT_EQUIVALENCE_FAIL"
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 현재코드SHA(),
        "verdict": 판정,
        "mode": 이름,
        "configuration": {
            "usage_corpus_bytes": 용례바이트,
            "base_queries": 문항수,
            "candidate_seeds": list(모듈325.후보씨앗들),
            "q_bits": 참조.Q폭,
            "formula_changed": False,
            "thresholds_changed": False,
            "labels_opened": False,
        },
        "assets": 판["assets"],
        "scan": 판["scan"],
        "usage_incidence": 용례감사,
        "derangement": 배선감사,
        "equivalence": 등가,
        "optimization": 최적감사,
        "timing": {
            "reference_score_seconds": 참조초,
            "optimized_score_seconds": 최적초,
            "score_speedup": None if 최적초 == 0 else 참조초 / 최적초,
            "total_seconds": time.perf_counter() - 시작,
            "rss_bytes": 현재메모리(),
        },
        "claim_boundary": "등가성과 구현가속만 검사하며 의미 성능점수를 열지 않았다.",
    }
    경로 = 출력폴더 / f"glim3_330p_exact_equivalence_{이름}.json"
    원자JSON쓰기(경로, 결과)
    진행("VERDICT", verdict=판정, mode=이름, speedup=결과["timing"]["score_speedup"])
    진행("RESULTS", path=경로)
    return 결과


def 공식실행():
    시작 = time.perf_counter()
    마감 = 시작 + 내부마감초
    상태 = {
        "started_at": 시작,
        "stage": "startup",
        "labels_read": 0,
        "performance_opened": 0,
    }
    global 참조모듈
    참조, 모듈323, 모듈325 = 환경읽기()
    참조모듈 = 참조
    부분경로 = 출력폴더 / "glim3_330p_exact_opt_budget_receipt.json"
    try:
        판 = 판준비(참조, 모듈323, 모듈325, 300, 정답파일쓰기=True)
        상태["stage"] = "usage_incidence"
        시간확인(마감, 상태, 상태["stage"])
        비트집합, 지지수, 용례감사, 배선들, 배선감사 = 용례와배선(
            참조, 모듈323, 판["word_id"], 참조.입력바이트
        )
        시간확인(마감, 상태, "after_usage_incidence")
        공용눈 = 공용겹침(비트집합, 배선들, 참조.Q폭)
        선택결과, 최적감사 = exact최적점수(
            모듈323, 판["graph"], 판["query_groups"], 공용눈, 마감=마감, 진행상태=상태
        )
        시간확인(마감, 상태, "after_direct_scoring")

        모든직접누출 = 0
        for _씨앗, 문항들 in 판["query_groups"]:
            for 문항 in 문항들:
                모든직접누출 += sum(
                    int(문항["source"]) * len(판["words"]) + int(후보) in 판["direct_pairs"]
                    for 후보 in 문항["candidates"]
                )
        씨앗직접 = []
        직접통과 = True
        전체사용 = set()
        for 행 in 선택결과:
            전체사용.update(행["used_words"])
            C차이 = 참조.차이율(행["main"], 행["cctc"])
            대조차이 = [참조.차이율(행["main"], 대조) for 대조 in 행["controls"]]
            실수불일치 = sum(a != b for a, b in zip(행["main"], 행["float"]))
            직접 = {
                "candidate_seed": 행["candidate_seed"],
                "queries": len(행["main"]),
                "activation_percent": 참조.발동률(행["main"]),
                "choice_difference_vs_cctc_percent": C차이,
                "choice_difference_vs_controls_percent": 대조차이,
                "q16_float_choice_mismatches": 실수불일치,
                "paths": 행["paths"],
            }
            통과 = (
                직접["activation_percent"] >= 95.0 and C차이 >= 20.0
                and min(대조차이) >= 20.0 and 실수불일치 == 0
            )
            직접["direct_gate_pass"] = 통과
            직접통과 = 직접통과 and 통과
            씨앗직접.append(직접)

        보유낱말 = sum(지지수[번호] > 0 for 번호 in 전체사용)
        보유율 = 100.0 * 보유낱말 / max(1, len(전체사용))
        주소오류 = sum(모듈323.주소복원(a) != w for a, w in zip(판["addresses"], 판["words"]))
        주소충돌 = len(판["addresses"]) - len(set(판["addresses"]))
        경과직접 = time.perf_counter() - 시작
        메모리 = 현재메모리()
        공통통과 = (
            모든직접누출 == 0 and 주소오류 == 0 and 주소충돌 == 0
            and 보유율 >= 95.0 and 최적감사["logical_paths"] <= 참조.경로상한
            and (메모리 == 0 or 메모리 <= 참조.메모리상한)
            and 경과직접 <= 참조.시간상한초
            and all(감사["movable_fixed"] == 0 for 감사 in 배선감사)
        )
        직접통과 = 직접통과 and 공통통과
        if not 직접통과:
            판정 = "GLIM3_330P_EXACT_OPT_NO_SCORE_DIRECT"
            성능 = None
        else:
            시간확인(마감, 상태, "before_label_open")
            정답바이트 = 판["label_path"].read_bytes()
            if hashlib.sha256(정답바이트).hexdigest() != 판["label_sha256"]:
                raise RuntimeError("정답봉투 SHA 불일치")
            상태["labels_read"] = 1
            상태["performance_opened"] = 1
            정답표 = json.loads(정답바이트.decode("utf-8"))["seeds"]
            씨앗성능 = []
            씨앗주력맞음 = []
            씨앗C맞음 = []
            씨앗최강대조맞음 = []
            문항표 = {씨앗: 문항들 for 씨앗, 문항들 in 판["query_groups"]}
            for 행 in 선택결과:
                시간확인(마감, 상태, "performance_seed")
                씨앗 = 행["candidate_seed"]
                정답들 = [int(x) for x in 정답표[str(씨앗)]]
                주력맞음 = 참조.맞음열(행["main"], 정답들)
                C맞음 = 참조.맞음열(행["cctc"], 정답들)
                대조맞음 = [참조.맞음열(x, 정답들) for x in 행["controls"]]
                정확도 = lambda x: 100.0 * sum(x) / len(x)
                대조정확도 = [정확도(x) for x in 대조맞음]
                최강번호 = max(range(3), key=lambda i: 대조정확도[i])
                라벨문항들 = [
                    {**문항, "answer": 정답} for 문항, 정답 in zip(문항표[씨앗], 정답들)
                ]
                후보전용 = 모듈325.후보전용평가(라벨문항들, 판["words"], 판["rank"])
                최강후보 = max(후보전용["accuracy_percent"], key=후보전용["accuracy_percent"].get)
                씨앗성능.append({
                    "candidate_seed": 씨앗,
                    "main_accuracy_percent": 정확도(주력맞음),
                    "cctc_accuracy_percent": 정확도(C맞음),
                    "control_accuracy_percent": 대조정확도,
                    "strongest_control": 최강번호,
                    "strongest_candidate_only": 최강후보,
                    "strongest_candidate_only_accuracy_percent": 후보전용["accuracy_percent"][최강후보],
                })
                씨앗주력맞음.append(주력맞음)
                씨앗C맞음.append(C맞음)
                씨앗최강대조맞음.append(대조맞음[최강번호])
            시간확인(마감, 상태, "before_bootstrap")
            C구간 = 참조.묶음붓스트랩차이(씨앗주력맞음, 씨앗C맞음, 330_401)
            대조구간 = 참조.묶음붓스트랩차이(씨앗주력맞음, 씨앗최강대조맞음, 330_402)
            시간확인(마감, 상태, "after_bootstrap")
            성능통과 = (
                all(x["main_accuracy_percent"] - x["cctc_accuracy_percent"] >= 3.0 for x in 씨앗성능)
                and C구간[0] > 0
                and all(x["main_accuracy_percent"] - max(x["control_accuracy_percent"]) >= 10.0 for x in 씨앗성능)
                and 대조구간[0] > 0
                and all(x["main_accuracy_percent"] - x["strongest_candidate_only_accuracy_percent"] >= 20.0 for x in 씨앗성능)
            )
            판정 = (
                "GLIM3_330P_DOCUMENT_USAGE_LINK_ITSEM_EXACT_OPT_PASS"
                if 성능통과 else "GLIM3_330P_DOCUMENT_USAGE_LINK_ITSEM_EXACT_OPT_FAIL"
            )
            성능 = {
                "seed_results": 씨앗성능,
                "combined_vs_cctc_ci95": C구간,
                "combined_vs_strongest_control_ci95": 대조구간,
                "performance_gate_pass": 성능통과,
            }

        결과 = {
            "code_version": 코드버전,
            "code_sha256": 현재코드SHA(),
            "verdict": 판정,
            "configuration": {
                "corpus_bytes": 참조.입력바이트,
                "q_bits": 참조.Q폭,
                "candidate_seeds": list(모듈325.후보씨앗들),
                "internal_deadline_seconds": 내부마감초,
                "formula_changed": False,
                "thresholds_changed": False,
            },
            "assets": 판["assets"],
            "scan": 판["scan"],
            "usage_incidence": 용례감사,
            "derangement": 배선감사,
            "integrity": {
                "direct_candidate_leaks": 모든직접누출,
                "address_roundtrip_mismatches": 주소오류,
                "address_collisions": 주소충돌,
                "sealed_label_path": str(판["label_path"]),
                "sealed_label_sha256": 판["label_sha256"],
                "labels_read": 상태["labels_read"],
                "used_path_words": len(전체사용),
                "used_path_words_with_documents_percent": 보유율,
                "logical_paths": 최적감사["logical_paths"],
                "executed_unique_paths": 최적감사["executed_unique_paths"],
                "rss_bytes": 메모리,
            },
            "direct_seed_results": 씨앗직접,
            "direct_gate_pass": 직접통과,
            "performance": 성능,
            "optimization": 최적감사,
            "elapsed_seconds": time.perf_counter() - 시작,
            "claim_boundary": [
                "원본 330P와 exact 등가인 계산 순서 변경만 사용했다.",
                "BPC·자유생성·101 환류·packed-XNOR 실행을 증명하지 않는다.",
            ],
        }
        결과경로 = 출력폴더 / "glim3_330p_document_usage_link_itsem_exact_opt_results.json"
        원자JSON쓰기(결과경로, 결과)
        진행("VERDICT", verdict=판정, direct=직접통과, elapsed=결과["elapsed_seconds"])
        진행("RESULTS", path=결과경로)
        return 결과
    except 예산종료 as 오류:
        영수증 = {
            "code_version": 코드버전,
            "code_sha256": 현재코드SHA(),
            "verdict": "GLIM3_330P_EXACT_OPT_NOT_TESTED_BUDGET",
            "reason": str(오류),
            "elapsed_seconds": time.perf_counter() - 시작,
            "internal_deadline_seconds": 내부마감초,
            "labels_read": 상태.get("labels_read", 0),
            "performance_opened": bool(상태.get("performance_opened", 0)),
            "progress": {k: v for k, v in 상태.items() if k != "started_at"},
        }
        원자JSON쓰기(부분경로, 영수증)
        진행("VERDICT", verdict=영수증["verdict"], elapsed=영수증["elapsed_seconds"])
        진행("RESULTS", path=부분경로)
        return 영수증


def main():
    파서 = argparse.ArgumentParser()
    모드 = 파서.add_mutually_exclusive_group(required=True)
    모드.add_argument("--equivalence-smoke", action="store_true")
    모드.add_argument("--equivalence-20m", action="store_true")
    모드.add_argument("--official", action="store_true")
    인수 = 파서.parse_args()
    if 인수.equivalence_smoke:
        등가실행(8, 1_000_000, "1m_8q_3seeds")
    elif 인수.equivalence_20m:
        등가실행(24, 20_000_000, "20m_24q_3seeds")
    else:
        공식실행()


if __name__ == "__main__":
    main()
