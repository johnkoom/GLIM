#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 330P — 문서용례 비트집합으로 CCTC 관계선의 사용결속을 읽는다.

정답을 읽기 전에 실제 20MB 자료형에서 직접발동·대조차이·정수근사를 먼저
검사한다. 그 관문이 모두 열릴 때만 325P의 정답칸을 읽는다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import time

import numpy as np


코드버전 = "GLIM3_330P_DOCUMENT_USAGE_LINK_ITSEM_PREFLIGHT_V1"
입력바이트 = 20_000_000
연기문서바이트 = 1_000_000
문서뒤섞기씨앗들 = (330_201, 330_202, 330_203)
경로상한 = 50_000_000
메모리상한 = 3 * 1024**3
시간상한초 = 600.0
Q폭 = 16
출력폴더 = Path("_glim3_330p_local")
기대_CSR_SHA = "23e8fe1d4113140026ca33475f12a6917e0df5f99948cc341df89bf36b3111d2"
기대_어휘_SHA = "8d06b7da042d76f92a375bb41950d93550b3c3ebb58a1bef838b68e2633080df"
기대_말뭉치20M_SHA = "719024616418224b48ccb0cf6eca4b2a57cce6df7b486043a74ff228e1618089"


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


def 현재메모리() -> int:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def 문서용례비트집합(path: Path, max_bytes: int, word_id, m323):
    """322A와 같은 문서분리에서 낱말별 훈련문서 발생을 정확 비트집합으로 만든다."""
    임시 = [set() for _ in range(len(word_id))]
    본문해시들 = set()
    읽은바이트 = 원시행 = 중복 = 시험문서 = 0
    훈련문서 = 0
    with path.open("rb") as 손잡이:
        while 읽은바이트 < max_bytes:
            시작 = 읽은바이트
            원문 = 손잡이.readline()
            if not 원문:
                break
            if 시작 + len(원문) > max_bytes:
                원문 = 원문[: max_bytes - 시작]
            읽은바이트 += len(원문)
            원시행 += 1
            낱말열 = m323.한글낱말들(원문)
            if 낱말열 is None:
                continue
            문서해시 = m323.정규해시(낱말열)
            if 문서해시 in 본문해시들:
                중복 += 1
                continue
            본문해시들.add(문서해시)
            if m323.시험접기(문서해시):
                시험문서 += 1
                continue
            고유낱말 = {word_id[낱말] for 낱말 in 낱말열 if 낱말 in word_id}
            for 번호 in 고유낱말:
                임시[번호].add(훈련문서)
            훈련문서 += 1

    비트집합 = []
    지지수 = np.zeros(len(word_id), dtype=np.int32)
    멤버십 = 0
    for 번호, 문서들 in enumerate(임시):
        마스크 = 0
        for 문서 in 문서들:
            마스크 |= 1 << 문서
        비트집합.append(마스크)
        지지수[번호] = len(문서들)
        멤버십 += len(문서들)
    return 비트집합, 지지수, {
        "bytes_read": 읽은바이트,
        "raw_lines": 원시행,
        "duplicates_removed": 중복,
        "train_documents": 훈련문서,
        "test_documents": 시험문서,
        "word_document_memberships": 멤버십,
        "words_with_documents": int(np.count_nonzero(지지수)),
    }


def sattolo_문서집합배선(지지수, 씨앗: int):
    """정확 문서지지수가 같은 낱말끼리 문서집합 전체를 고정점 없이 회전한다."""
    묶음 = collections.defaultdict(list)
    for 번호, 지지 in enumerate(지지수.tolist()):
        묶음[int(지지)].append(번호)
    난수 = random.Random(씨앗)
    배선 = np.arange(len(지지수), dtype=np.int32)
    움직임 = 고정 = 0
    for 구성원 in 묶음.values():
        if len(구성원) < 2:
            고정 += len(구성원)
            continue
        순서 = 구성원[:]
        난수.shuffle(순서)
        for 위치, 원번호 in enumerate(순서):
            배선[원번호] = 순서[(위치 + 1) % len(순서)]
            움직임 += 1
    움직이는고정점 = sum(int(배선[i]) == i for i in range(len(배선)) if len(묶음[int(지지수[i])]) >= 2)
    return 배선, {"seed": 씨앗, "moved": 움직임, "singletons": 고정, "movable_fixed": 움직이는고정점}


class 겹침눈:
    def __init__(self, 비트집합, 배선=None):
        self.비트집합 = 비트집합
        self.배선 = 배선
        self.정수캐시 = {}
        self.실수캐시 = {}

    def 실제번호(self, 번호: int) -> int:
        return int(self.배선[번호]) if self.배선 is not None else 번호

    def 정수(self, 앞: int, 뒤: int) -> int:
        앞 = self.실제번호(앞); 뒤 = self.실제번호(뒤)
        if 앞 > 뒤:
            앞, 뒤 = 뒤, 앞
        열쇠 = (앞 << 16) | 뒤
        저장 = self.정수캐시.get(열쇠)
        if 저장 is not None:
            return 저장
        가 = self.비트집합[앞]; 나 = self.비트집합[뒤]
        합집합 = (가 | 나).bit_count()
        값 = 0 if 합집합 == 0 else ((가 & 나).bit_count() << Q폭) // 합집합
        self.정수캐시[열쇠] = 값
        return 값

    def 실수(self, 앞: int, 뒤: int) -> float:
        if self.배선 is not None:
            raise ValueError("실수 감사는 주력만 허용")
        if 앞 > 뒤:
            앞, 뒤 = 뒤, 앞
        열쇠 = (앞 << 16) | 뒤
        저장 = self.실수캐시.get(열쇠)
        if 저장 is not None:
            return 저장
        가 = self.비트집합[앞]; 나 = self.비트집합[뒤]
        합집합 = (가 | 나).bit_count()
        값 = 0.0 if 합집합 == 0 else (가 & 나).bit_count() / 합집합
        self.실수캐시[열쇠] = 값
        return 값


def 고유양수선택(값들):
    최댓값 = max(값들)
    선두 = [i for i, 값 in enumerate(값들) if 값 == 최댓값]
    return 선두[0] if 최댓값 > 0 and len(선두) == 1 else -1


def 한문항점수(graph, 문항, 눈들, 경로누계, 사용낱말):
    """한 번의 경로열거로 주력·뒤섞기 세 팔·float 감사를 함께 계산한다."""
    csr, csc = graph["csr"], graph["csc"]
    출발 = int(문항["source"])
    후보들 = [int(x) for x in 문항["candidates"]]
    정수점수 = [[0] * len(후보들) for _ in 눈들]
    실수점수 = [0.0] * len(후보들)
    시작, 끝 = csr.indptr[출발], csr.indptr[출발 + 1]
    다리들 = csr.indices[시작:끝]
    출발값들 = csr.data[시작:끝]
    보존 = graph["eligible"][다리들]
    다리들 = 다리들[보존]
    출발값들 = 출발값들[보존]
    사용낱말.add(출발)

    for 다리, 출발값 in zip(다리들.tolist(), 출발값들.tolist()):
        사용낱말.add(int(다리))
        왼쪽, 오른쪽 = csc.indptr[다리], csc.indptr[다리 + 1]
        대여자들 = csc.indices[왼쪽:오른쪽]
        대여값들 = csc.data[왼쪽:오른쪽]
        for 대여자, 대여값 in zip(대여자들.tolist(), 대여값들.tolist()):
            대여자 = int(대여자)
            if 대여자 == 출발:
                continue
            사용낱말.add(대여자)
            첫겹들 = [눈.정수(출발, 대여자) for 눈 in 눈들]
            첫실수 = 눈들[0].실수(출발, 대여자)
            행시작, 행끝 = csr.indptr[대여자], csr.indptr[대여자 + 1]
            행번호 = csr.indices[행시작:행끝]
            행값 = csr.data[행시작:행끝]
            for 후보위치, 후보 in enumerate(후보들):
                자리 = int(np.searchsorted(행번호, 후보))
                if 자리 >= len(행번호) or int(행번호[자리]) != 후보:
                    continue
                경로누계[0] += 1
                if 경로누계[0] > 경로상한:
                    raise RuntimeError("경로기록 상한 초과")
                사용낱말.add(후보)
                바닥 = int(출발값) * int(대여값) * int(행값[자리])
                for 팔번호, 눈 in enumerate(눈들):
                    둘째겹 = 눈.정수(int(다리), 후보)
                    if 첫겹들[팔번호] and 둘째겹:
                        정수점수[팔번호][후보위치] += 바닥 * 첫겹들[팔번호] * 둘째겹
                둘째실수 = 눈들[0].실수(int(다리), 후보)
                if 첫실수 and 둘째실수:
                    실수점수[후보위치] += 바닥 * 첫실수 * 둘째실수
    return 정수점수, 실수점수


def 선택들평가(graph, 문항들, 눈들):
    주력선택 = []
    대조선택 = [[] for _ in 눈들[1:]]
    CCTC선택 = []
    실수선택 = []
    경로누계 = [0]
    사용낱말 = set()
    for 문항 in 문항들:
        dots = 모듈323.공유상태(graph, int(문항["source"]))
        CCTC점수 = 모듈323.전체점수(graph, dots, 문항["candidates"])
        CCTC선택.append(고유양수선택(CCTC점수))
        정수점수, 실수점수 = 한문항점수(graph, 문항, 눈들, 경로누계, 사용낱말)
        주력선택.append(고유양수선택(정수점수[0]))
        for 번호 in range(len(대조선택)):
            대조선택[번호].append(고유양수선택(정수점수[번호 + 1]))
        실수선택.append(고유양수선택(실수점수))
    return {
        "main": 주력선택,
        "controls": 대조선택,
        "cctc": CCTC선택,
        "float": 실수선택,
        "paths": 경로누계[0],
        "used_words": 사용낱말,
    }


def 차이율(앞, 뒤) -> float:
    return 100.0 * sum(a != b for a, b in zip(앞, 뒤)) / len(앞)


def 발동률(선택) -> float:
    return 100.0 * sum(x >= 0 for x in 선택) / len(선택)


def 맞음열(선택, 정답들):
    return [int(고름 == 정답) for 고름, 정답 in zip(선택, 정답들)]


def 묶음붓스트랩차이(앞씨앗들, 뒤씨앗들, 씨앗: int, 반복: int = 2_000):
    """같은 기본문항의 후보씨앗 셋을 한 묶음으로 함께 재표집한다."""
    if len(앞씨앗들) != len(뒤씨앗들) or not 앞씨앗들:
        raise ValueError("후보씨앗 묶음 불일치")
    문항수 = len(앞씨앗들[0])
    if any(len(x) != 문항수 for x in [*앞씨앗들, *뒤씨앗들]):
        raise ValueError("기본문항 길이 불일치")
    난수 = random.Random(씨앗)
    차이들 = []
    분모 = 문항수 * len(앞씨앗들)
    for _ in range(반복):
        합 = 0
        for _j in range(문항수):
            i = 난수.randrange(문항수)
            합 += sum(앞[i] - 뒤[i] for 앞, 뒤 in zip(앞씨앗들, 뒤씨앗들))
        차이들.append(100.0 * 합 / 분모)
    차이들.sort()
    return [차이들[int(0.025 * 반복)], 차이들[int(0.975 * 반복)]]


def 실행(연기: bool = False):
    시작시각 = time.perf_counter()
    global 모듈323
    모듈323 = 모듈읽기("GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_COLAB.py", "glim3_323_for_330p")
    모듈325 = 모듈읽기("GLIM3_325P_LEAK_FREE_NATURAL_UNSEEN_PLATE.py", "glim3_325_for_330p")

    낱말들, 주소들, 그래프, 자산 = 모듈323.저장자산읽기(모듈323.로컬322)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    빈도, 시험행, 직접쌍, 훑기 = 모듈323.자료한번훑기(
        모듈323.로컬말뭉치, 입력바이트, 10_000_000, 낱말번호
    )
    구간후보, 순위 = 모듈325.기본문항후보(
        모듈323, 시험행, 낱말들, 낱말번호, 빈도, 그래프, 직접쌍
    )
    기본문항 = 모듈325.기본문항고정(구간후보)
    if len(기본문항) != 300:
        raise RuntimeError(f"기본문항 부족: {len(기본문항)}")

    if 자산["csr_sha256"] != 기대_CSR_SHA or 자산["vocab_sha256"] != 기대_어휘_SHA:
        raise RuntimeError("325P 저장자산 SHA 불일치")
    if 훑기["full_sha256"] != 기대_말뭉치20M_SHA or 훑기["bytes_read"] != 입력바이트:
        raise RuntimeError("325P 20MB 말뭉치 계약 불일치")
    if len({행["group"] for 행 in 기본문항}) != 300:
        raise RuntimeError("325P 기본문항 문서중복")

    # 평가판 생성기만 target을 본다. 새 알고리즘에는 answer 없는 문항만 넘기고,
    # 정답은 별도 파일로 봉인한 뒤 직접발동이 끝날 때까지 다시 읽지 않는다.
    씨앗목록 = 모듈325.후보씨앗들[:1] if 연기 else 모듈325.후보씨앗들
    무표지묶음 = []
    정답봉투 = {"contract": "GLIM3_330P_LABELS_V1", "seeds": {}}
    for 후보씨앗 in 씨앗목록:
        문항들 = 모듈325.후보판만들기(기본문항, 후보씨앗)
        if 연기:
            문항들 = 문항들[:8]
        정답들 = [int(문항.pop("answer")) for 문항 in 문항들]
        if any("answer" in 문항 or "target" in 문항 for 문항 in 문항들):
            raise RuntimeError("무표지 문항에 정답필드 잔존")
        무표지묶음.append((후보씨앗, 문항들))
        정답봉투["seeds"][str(후보씨앗)] = 정답들
    출력폴더.mkdir(parents=True, exist_ok=True)
    정답경로 = 출력폴더 / ("glim3_330p_smoke_labels_sealed.json" if 연기 else "glim3_330p_labels_sealed.json")
    정답바이트 = (json.dumps(정답봉투, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    정답SHA = hashlib.sha256(정답바이트).hexdigest()
    정답경로.write_bytes(정답바이트)
    del 정답봉투, 정답바이트, 기본문항, 구간후보

    용례바이트 = 연기문서바이트 if 연기 else 입력바이트
    비트집합, 지지수, 용례감사 = 문서용례비트집합(
        모듈323.로컬말뭉치, 용례바이트, 낱말번호, 모듈323
    )
    배선들 = []
    배선감사 = []
    for 씨앗 in 문서뒤섞기씨앗들:
        배선, 감사 = sattolo_문서집합배선(지지수, 씨앗)
        배선들.append(배선); 배선감사.append(감사)
    눈들 = [겹침눈(비트집합), *[겹침눈(비트집합, 배선) for 배선 in 배선들]]

    씨앗결과 = []
    전체사용낱말 = set()
    전체경로 = 0
    모든직접누출 = 0
    직접통과 = True

    for 후보씨앗, 문항들 in 무표지묶음:
        for 문항 in 문항들:
            모든직접누출 += sum(
                int(문항["source"]) * len(낱말들) + int(후보) in 직접쌍
                for 후보 in 문항["candidates"]
            )
        선택 = 선택들평가(그래프, 문항들, 눈들)
        전체경로 += 선택["paths"]
        전체사용낱말.update(선택["used_words"])
        주력C차이 = 차이율(선택["main"], 선택["cctc"])
        대조차이 = [차이율(선택["main"], 대조) for 대조 in 선택["controls"]]
        정수실수불일치 = sum(a != b for a, b in zip(선택["main"], 선택["float"]))
        씨앗직접 = {
            "candidate_seed": 후보씨앗,
            "queries": len(문항들),
            "activation_percent": 발동률(선택["main"]),
            "choice_difference_vs_cctc_percent": 주력C차이,
            "choice_difference_vs_controls_percent": 대조차이,
            "q16_float_choice_mismatches": 정수실수불일치,
            "paths": 선택["paths"],
        }
        씨앗통과 = (
            씨앗직접["activation_percent"] >= 95.0
            and 주력C차이 >= 20.0
            and min(대조차이) >= 20.0
            and 정수실수불일치 == 0
        )
        씨앗직접["direct_gate_pass"] = 씨앗통과
        직접통과 = 직접통과 and 씨앗통과
        씨앗결과.append({"direct": 씨앗직접, "_choices": 선택, "_queries": 문항들})

    보유낱말 = sum(지지수[번호] > 0 for 번호 in 전체사용낱말)
    보유율 = 100.0 * 보유낱말 / max(1, len(전체사용낱말))
    주소오류 = sum(모듈323.주소복원(a) != w for a, w in zip(주소들, 낱말들))
    주소충돌 = len(주소들) - len(set(주소들))
    경과_직접 = time.perf_counter() - 시작시각
    메모리 = 현재메모리()
    공통직접 = (
        모든직접누출 == 0 and 주소오류 == 0 and 주소충돌 == 0
        and 보유율 >= 95.0 and 전체경로 <= 경로상한
        and (메모리 == 0 or 메모리 <= 메모리상한)
        and 경과_직접 <= 시간상한초
        and all(감사["movable_fixed"] == 0 for 감사 in 배선감사)
    )
    직접통과 = 직접통과 and 공통직접

    성능 = None
    판정 = "GLIM3_330P_CONTRACT_SMOKE_INCOMPLETE" if 연기 else "GLIM3_330P_NO_SCORE_DIRECT"
    if 연기 or 직접통과:
        # 연기시험은 가짜 정답으로 끝단 자료형만 검사한다. 공식판은 직접발동
        # 통과 뒤 봉인파일 SHA를 다시 확인하고 여기서 처음 실제 정답을 읽는다.
        if 연기:
            정답표 = {
                str(행["direct"]["candidate_seed"]): [i % 8 for i in range(len(행["_queries"]))]
                for 행 in 씨앗결과
            }
        else:
            현재바이트 = 정답경로.read_bytes()
            if hashlib.sha256(현재바이트).hexdigest() != 정답SHA:
                raise RuntimeError("정답봉투 SHA 불일치")
            정답표 = json.loads(현재바이트.decode("utf-8"))["seeds"]

        씨앗성능 = []
        씨앗주력맞음 = []; 씨앗C맞음 = []; 씨앗최강대조맞음 = []
        for 번호, 행 in enumerate(씨앗결과):
            문항들 = 행["_queries"]; 선택 = 행["_choices"]
            정답들 = [int(x) for x in 정답표[str(행["direct"]["candidate_seed"])]]
            주력맞음 = 맞음열(선택["main"], 정답들)
            C맞음 = 맞음열(선택["cctc"], 정답들)
            대조맞음 = [맞음열(x, 정답들) for x in 선택["controls"]]
            정확도 = lambda x: 100.0 * sum(x) / len(x)
            대조정확도 = [정확도(x) for x in 대조맞음]
            최강번호 = max(range(3), key=lambda i: 대조정확도[i])
            라벨문항들 = [{**문항, "answer": 정답} for 문항, 정답 in zip(문항들, 정답들)]
            후보전용 = 모듈325.후보전용평가(라벨문항들, 낱말들, 순위)
            최강후보 = max(후보전용["accuracy_percent"], key=후보전용["accuracy_percent"].get)
            씨앗성능.append({
                "candidate_seed": 행["direct"]["candidate_seed"],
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

        C구간 = 묶음붓스트랩차이(씨앗주력맞음, 씨앗C맞음, 330_401)
        대조구간 = 묶음붓스트랩차이(씨앗주력맞음, 씨앗최강대조맞음, 330_402)
        성능통과 = (
            all(행["main_accuracy_percent"] - 행["cctc_accuracy_percent"] >= 3.0 for 행 in 씨앗성능)
            and C구간[0] > 0
            and all(행["main_accuracy_percent"] - max(행["control_accuracy_percent"]) >= 10.0 for 행 in 씨앗성능)
            and 대조구간[0] > 0
            and all(행["main_accuracy_percent"] - 행["strongest_candidate_only_accuracy_percent"] >= 20.0 for 행 in 씨앗성능)
        )
        if 연기:
            판정 = "GLIM3_330P_CONTRACT_SMOKE_PASS"
        else:
            판정 = "GLIM3_330P_DOCUMENT_USAGE_LINK_ITSEM_PREFLIGHT_PASS" if 성능통과 else "GLIM3_330P_DOCUMENT_USAGE_LINK_ITSEM_PREFLIGHT_FAIL"
        성능 = {"seed_results": 씨앗성능, "combined_vs_cctc_ci95": C구간,
                  "combined_vs_strongest_control_ci95": 대조구간,
                  "performance_gate_pass": 성능통과 if not 연기 else None,
                  "contract_smoke_only": 연기}

    for 행 in 씨앗결과:
        행.pop("_choices", None); 행.pop("_queries", None)
    경과 = time.perf_counter() - 시작시각
    결과 = {
        "code_version": 코드버전,
        "verdict": 판정,
        "smoke": 연기,
        "configuration": {"corpus_bytes": 용례바이트, "q_bits": Q폭,
                          "candidate_seeds": list(씨앗목록), "backprop_used": False,
                          "float_learning_used": False, "packed_xnor_executed": 0},
        "assets": 자산,
        "scan": 훑기,
        "usage_incidence": 용례감사,
        "derangement": 배선감사,
        "integrity": {"direct_candidate_leaks": 모든직접누출,
                      "address_roundtrip_mismatches": 주소오류,
                      "address_collisions": 주소충돌,
                      "sealed_label_path": str(정답경로),
                      "sealed_label_sha256": 정답SHA,
                      "unlabeled_query_answer_fields": sum(
                          "answer" in 문항 or "target" in 문항
                          for _씨앗, 문항들 in 무표지묶음 for 문항 in 문항들
                      ),
                      "used_path_words": len(전체사용낱말),
                      "used_path_words_with_documents_percent": 보유율,
                      "total_paths": 전체경로,
                      "rss_bytes": 메모리},
        "direct_seed_results": 씨앗결과,
        "direct_gate_pass": 직접통과,
        "performance": 성능,
        "elapsed_seconds": 경과,
        "claim_boundary": [
            "문서용례 비트집합에 의한 관계선 사용결속의 20MB 자연 직접판이다.",
            "GLIM 비트는 가역 주소와 비트집합 연산 바닥이며 의미값은 코퍼스 연결에서만 온다.",
            "BPC·자유생성·101 환류·packed-XNOR 실행을 증명하지 않는다.",
        ],
    }
    출력폴더.mkdir(parents=True, exist_ok=True)
    이름 = "glim3_330p_contract_smoke_results.json" if 연기 else "glim3_330p_document_usage_link_itsem_results.json"
    경로 = 출력폴더 / 이름
    경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    진행("VERDICT", verdict=판정, direct=직접통과, elapsed=round(경과, 3))
    for 행 in 씨앗결과:
        진행("DIRECT", **행["direct"])
    진행("RESULTS", path=경로)
    return 결과


def main():
    파서 = argparse.ArgumentParser()
    파서.add_argument("--smoke", action="store_true")
    인수 = 파서.parse_args()
    실행(인수.smoke)


if __name__ == "__main__":
    main()
