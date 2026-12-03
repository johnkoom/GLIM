#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 334P — 후보를 만들지 않고 고정 3만 어휘 전체를 순위화한다.

이 실행기는 322A의 Q8 PPMI/CCTC 수식과 334Q의 실제 ``np.int64``
CSR 경로를 그대로 쓴다. 시험 정답은 입력계약을 감사한 뒤 별도 파일에 봉인하고,
관계망의 직접발동·대조배선 분리·비용 관문을 먼저 통과한 경우에만 읽는다.

기본 실행은 아무 점수도 열지 않는다. ``--contract-scout``는 정답 대신 고정해시
가짜끝점을 써서 512행 전체경로와 5,000회 연결성분 붓스트랩까지 연기하고,
``--smoke``는 정식 자료형 한 행을 끝까지 통과시키되 둘 다 성능값은 쓰지 않는다.
정식 512질의는 같은 코드·카드의 정찰 PASS 뒤 ``--run-performance``를 명시해야 한다.
"""

from __future__ import annotations

import argparse
import collections
import gc
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import time

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_334P_CANDIDATE_FREE_FULL_VOCAB_RANK_V5"
어휘폭 = 30_000
작은바이트 = 10_000_000
큰바이트 = 20_000_000
구간별질의수 = 256
구간성분하한 = 64
전체성분하한 = 128
구간Kish하한 = 40.0
전체Kish하한 = 80.0
최대성분몫상한 = 0.10
다리열상한 = 3_000
공통우주하한 = 20_000
정답발동하한 = 0.50
붓스트랩횟수 = 5_000
내부시한초 = 600.0
안전계수 = 2.0
비용측정출발수 = 16
스모크비율 = 1 / 1_000
관계뒤섞기씨앗들 = (334_201, 334_202, 334_203)
출발뒤섞기씨앗 = 334_401
붓스트랩씨앗 = 334_701

예상10MB해시 = "6d7634067a9182c8e36014584d4108dfce6ea9bcdb125061f3ebd8d5b73e2e20"
예상20MB해시 = "719024616418224b48ccb0cf6eca4b2a57cce6df7b486043a74ff228e1618089"

기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본322A = Path("GLIM3_322A_1G대2G_코랩복붙용_풀코드.py")
기본카드 = Path("GLIM3_334P_후보없는_전체어휘_미본관계순위카드.md")
기본출력 = Path("_glim3_334p_local")

한글만 = re.compile(r"[가-힣]")
조화누적 = np.zeros(어휘폭 + 1, dtype=np.float64)
조화누적[1:] = np.cumsum(1.0 / np.arange(1, 어휘폭 + 1, dtype=np.float64))


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 원자JSON쓰기(경로: Path, 내용) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_name(경로.name + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(임시, 경로)


def 원자희소저장(경로: Path, 행렬) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_name(경로.stem + ".tmp.npz")
    sparse.save_npz(임시, 행렬, compressed=True)
    os.replace(임시, 경로)


def 원자gzipJSON쓰기(경로: Path, 내용) -> None:
    """gzip 머리의 시간까지 고정해 같은 어휘는 같은 파일해시를 갖게 한다."""
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_name(경로.name + ".tmp")
    원시 = (json.dumps(내용, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    with 임시.open("wb") as 바깥:
        with gzip.GzipFile(filename="", mode="wb", fileobj=바깥, mtime=0) as 안쪽:
            안쪽.write(원시)
    os.replace(임시, 경로)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(4 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 접두해시(경로: Path, 바이트수: int) -> str:
    해시 = hashlib.sha256()
    남음 = 바이트수
    with 경로.open("rb") as 손잡이:
        while 남음:
            조각 = 손잡이.read(min(4 << 20, 남음))
            if not 조각:
                break
            해시.update(조각)
            남음 -= len(조각)
    if 남음:
        raise RuntimeError(f"말뭉치가 {바이트수:,}바이트보다 작다")
    return 해시.hexdigest()


def 구조해시(csr) -> str:
    해시 = hashlib.sha256()
    for 배열 in (csr.indptr, csr.indices, csr.data):
        연속 = np.ascontiguousarray(배열)
        해시.update(str(연속.dtype).encode("ascii"))
        해시.update(np.asarray(연속.shape, dtype=np.int64).tobytes())
        해시.update(연속.tobytes())
    return 해시.hexdigest()


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise ImportError(경로)
    모듈 = importlib.util.module_from_spec(명세)
    명세.loader.exec_module(모듈)
    return 모듈


class 내부시한초과(RuntimeError):
    def __init__(self, 영수증):
        super().__init__("등록된 600초 내부시한 초과")
        self.영수증 = 영수증


def 한글낱말들과위치(원시: bytes):
    """322A와 같은 낱말열을 만들면서 각 정제 토막의 문자 시작위치를 보존한다."""
    줄 = 원시.decode("utf-8", "ignore").strip()
    if len(줄) < 10:
        return None
    낱말들 = []
    위치들 = []
    for 맞음 in re.finditer(r"\S+", 줄):
        낱말 = "".join(글자 for 글자 in 맞음.group(0) if "가" <= 글자 <= "힣")
        if 낱말:
            위치들.append(len(낱말들))
            낱말들.append(낱말)
    return (낱말들, 위치들) if len(낱말들) >= 2 else None


def 정규해시(낱말들) -> bytes:
    return hashlib.sha256(" ".join(낱말들).encode("utf-8")).digest()


def 시험접기(해시: bytes) -> bool:
    return int.from_bytes(해시[:8], "big") % 100 == 0


def 완전행어휘고정(경로: Path, 시한확인, 단계영수증):
    """20MB 완전행의 학습문서만 세어 (-빈도, 낱말문자열) 상위 3만을 고정한다."""
    빈도 = collections.Counter()
    본문서 = set()
    읽은바이트 = 원시행 = 중복 = 학습문서 = 시험문서 = 0
    큰경계잘림제외 = 0
    with 경로.open("rb") as 손잡이:
        while 읽은바이트 < 큰바이트:
            시작 = 읽은바이트
            원시 = 손잡이.readline()
            if not 원시:
                break
            끝 = 시작 + len(원시)
            if 끝 > 큰바이트:
                큰경계잘림제외 += 1
                break
            읽은바이트 = 끝
            원시행 += 1
            if 원시행 % 50_000 == 0:
                시한확인("clean_vocabulary_scan", raw_lines=원시행, bytes_read=읽은바이트)
            if 원시행 % 1_000_000 == 0:
                단계영수증("clean_vocabulary_scan", raw_lines=원시행, bytes_read=읽은바이트)
            해석 = 한글낱말들과위치(원시)
            if 해석 is None:
                continue
            낱말들, _위치들 = 해석
            문서해시 = 정규해시(낱말들)
            if 문서해시 in 본문서:
                중복 += 1
                continue
            본문서.add(문서해시)
            if 시험접기(문서해시):
                시험문서 += 1
                continue
            빈도.update(낱말들)
            학습문서 += 1
    정렬 = sorted(빈도.items(), key=lambda 항: (-항[1], 항[0]))
    if len(정렬) < 어휘폭:
        raise RuntimeError(f"완전행 학습어휘가 {어휘폭:,}개보다 적다")
    낱말들 = [낱말 for 낱말, _횟수 in 정렬[:어휘폭]]
    감사 = {
        "raw_lines": 원시행,
        "bytes_read": 읽은바이트,
        "duplicates_removed": 중복,
        "training_documents": 학습문서,
        "test_documents": 시험문서,
        "unique_training_words": len(정렬),
        "large_boundary_truncated_documents_excluded": 큰경계잘림제외,
        "ordering": "(-training_frequency, word_string)",
        "complete_line_boundary": True,
    }
    return 낱말들, 빈도, 감사


def 자료와시험문서훑기(경로: Path, 낱말번호, 시한확인, 단계영수증):
    """20MB 안에서 고정 시험문서와 전역사전용 학습통계만 만든다."""
    빈도 = np.zeros(어휘폭, dtype=np.int64)
    문서빈도 = np.zeros(어휘폭, dtype=np.int64)
    시험문서 = {"기존": [], "추가": []}
    본문서 = set()
    읽은바이트 = 원시행 = 중복 = 학습문서수 = 0
    작은경계횡단제외 = 큰경계잘림제외 = 0

    with 경로.open("rb") as 손잡이:
        while 읽은바이트 < 큰바이트:
            시작 = 읽은바이트
            원시 = 손잡이.readline()
            if not 원시:
                break
            끝 = 시작 + len(원시)
            if 끝 > 큰바이트:
                큰경계잘림제외 += 1
                break
            읽은바이트 = 끝
            원시행 += 1
            if 원시행 % 50_000 == 0:
                시한확인("metadata_scan", raw_lines=원시행, bytes_read=읽은바이트)
            if 원시행 % 1_000_000 == 0:
                단계영수증("metadata_scan", raw_lines=원시행, bytes_read=읽은바이트)

            해석 = 한글낱말들과위치(원시)
            if 해석 is None:
                continue
            낱말들, 위치들 = 해석
            문서해시 = 정규해시(낱말들)
            if 문서해시 in 본문서:
                중복 += 1
                continue
            본문서.add(문서해시)
            # 작은 장은 줄 전체가 10MB 안에서 끝난 문서만 받는다. 경계를
            # 가로지른 완전행은 큰 장의 추가구간에는 들어가지만 작은 장에는 없다.
            구간 = "기존" if 끝 <= 작은바이트 else "추가"
            if 시작 < 작은바이트 < 끝:
                작은경계횡단제외 += 1
            번호열 = [낱말번호.get(낱말, -1) for 낱말 in 낱말들]
            if 시험접기(문서해시):
                연접 = []
                for 번호, (출발, 도착) in enumerate(zip(번호열, 번호열[1:])):
                    if 출발 >= 0 and 도착 >= 0 and 출발 != 도착:
                        연접.append((int(위치들[번호]), int(출발), int(도착)))
                if 연접:
                    시험문서[구간].append({
                        "doc_hash": 문서해시.hex(),
                        "pairs": 연접,
                    })
                continue

            유효 = np.asarray([번호 for 번호 in 번호열 if 번호 >= 0], dtype=np.int32)
            if 유효.size:
                np.add.at(빈도, 유효, 1)
                np.add.at(문서빈도, np.unique(유효), 1)
            학습문서수 += 1

    감사 = {
        "raw_lines": 원시행,
        "bytes_read": 읽은바이트,
        "duplicates_removed": 중복,
        "unique_documents": len(본문서),
        "training_documents": 학습문서수,
        "test_documents": {구간: len(시험문서[구간]) for 구간 in 시험문서},
        "small_boundary_crossing_documents_excluded_from_10MB": 작은경계횡단제외,
        "large_boundary_truncated_documents_excluded": 큰경계잘림제외,
        "complete_line_boundary": True,
    }
    return 빈도, 문서빈도, 시험문서, 감사


def 완전행쌍통과(경로: Path, 낱말번호, 시한확인, 단계영수증):
    """경계에서 잘린 문서를 버리고 10MB·20MB 직접 연결수를 함께 센다."""
    작은쌍 = collections.Counter()
    큰쌍 = collections.Counter()
    작은행 = np.zeros(어휘폭, dtype=np.int64)
    작은진입 = np.zeros(어휘폭, dtype=np.int64)
    큰행 = np.zeros(어휘폭, dtype=np.int64)
    큰진입 = np.zeros(어휘폭, dtype=np.int64)
    작은전체 = 큰전체 = 0
    본문서 = set()
    읽은바이트 = 원시행 = 중복 = 0
    작은경계횡단제외 = 큰경계잘림제외 = 0
    with 경로.open("rb") as 손잡이:
        while 읽은바이트 < 큰바이트:
            시작 = 읽은바이트
            원시 = 손잡이.readline()
            if not 원시:
                break
            끝 = 시작 + len(원시)
            if 끝 > 큰바이트:
                큰경계잘림제외 += 1
                break
            읽은바이트 = 끝
            원시행 += 1
            if 원시행 % 50_000 == 0:
                시한확인("complete_line_pair_scan", raw_lines=원시행, bytes_read=읽은바이트)
            if 원시행 % 1_000_000 == 0:
                단계영수증("complete_line_pair_scan", raw_lines=원시행, bytes_read=읽은바이트)
            해석 = 한글낱말들과위치(원시)
            if 해석 is None:
                continue
            낱말들, _위치들 = 해석
            문서해시 = 정규해시(낱말들)
            if 문서해시 in 본문서:
                중복 += 1
                continue
            본문서.add(문서해시)
            if 시험접기(문서해시):
                continue
            번호열 = [낱말번호.get(낱말, -1) for 낱말 in 낱말들]
            출발들 = []
            도착들 = []
            열쇠들 = []
            for 출발, 도착 in zip(번호열, 번호열[1:]):
                if 출발 < 0 or 도착 < 0:
                    continue
                출발들.append(출발)
                도착들.append(도착)
                열쇠들.append(출발 * 어휘폭 + 도착)
            if not 열쇠들:
                continue
            큰쌍.update(열쇠들)
            np.add.at(큰행, 출발들, 1)
            np.add.at(큰진입, 도착들, 1)
            큰전체 += len(열쇠들)
            if 끝 <= 작은바이트:
                작은쌍.update(열쇠들)
                np.add.at(작은행, 출발들, 1)
                np.add.at(작은진입, 도착들, 1)
                작은전체 += len(열쇠들)
            elif 시작 < 작은바이트:
                작은경계횡단제외 += 1
    return {
        "base_pairs": 작은쌍,
        "full_pairs": 큰쌍,
        "base_row": 작은행,
        "base_in": 작은진입,
        "full_row": 큰행,
        "full_in": 큰진입,
        "base_total": 작은전체,
        "full_total": 큰전체,
        "raw_lines": 원시행,
        "duplicates_removed": 중복,
        "small_boundary_crossing_documents_excluded": 작은경계횡단제외,
        "large_boundary_truncated_documents_excluded": 큰경계잘림제외,
        "complete_line_boundary": True,
    }


def 그래프정규(원본):
    csr = 원본["csr"].astype(np.int64).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    csc = csr.tocsc().astype(np.int64)
    csc.sum_duplicates()
    csc.sort_indices()
    입력차수 = np.diff(csc.indptr).astype(np.int64)
    출력차수 = np.diff(csr.indptr).astype(np.int64)
    return {
        "csr": csr,
        "csc": csc,
        "eligible": (입력차수 > 0) & (입력차수 <= 다리열상한),
        "indegree": 입력차수,
        "outdegree": 출력차수,
    }


def 원시이웃장(쌍수):
    열쇠들 = np.fromiter(쌍수.keys(), dtype=np.uint64, count=len(쌍수))
    출발 = (열쇠들 // np.uint64(어휘폭)).astype(np.int32)
    도착 = (열쇠들 % np.uint64(어휘폭)).astype(np.int32)
    값 = np.ones(len(열쇠들), dtype=np.uint8)
    csr = sparse.coo_matrix((값, (출발, 도착)), shape=(어휘폭, 어휘폭), dtype=np.uint8).tocsr()
    csr.sum_duplicates()
    csr.data[:] = 1
    csr.sort_indices()
    csc = csr.tocsc()
    csc.sort_indices()
    return csr, csc


def 재적재exact(경로: Path, csr) -> bool:
    다시 = sparse.load_npz(경로).astype(np.int64).tocsr()
    다시.sum_duplicates()
    다시.sort_indices()
    통과 = (
        np.array_equal(csr.indptr, 다시.indptr)
        and np.array_equal(csr.indices, 다시.indices)
        and np.array_equal(csr.data, 다시.data)
    )
    del 다시
    return bool(통과)


def 칸값(값: int) -> int:
    """floor(log2(value+1)/2)를 실수 없이 계산한다."""
    return ((int(값) + 1).bit_length() - 1) // 2


def 출발뒤섞기만들기(빈도, 그래프, 씨앗: int):
    칸들 = collections.defaultdict(list)
    for 번호 in range(어휘폭):
        열쇠 = (
            칸값(빈도[번호]),
            칸값(그래프["indegree"][번호]),
            칸값(그래프["outdegree"][번호]),
        )
        칸들[열쇠].append(번호)
    # V5에서 크기 1인 칸만 고정점이다. 질의 계약은 이 고정점을 제외하지만,
    # 배선 자체는 전 어휘에 정의된 진짜 순열이어야 한다.
    배선 = np.arange(어휘폭, dtype=np.int32)
    난수 = random.Random(씨앗)
    외톨이 = 0
    for 구성원 in 칸들.values():
        구성원.sort(key=lambda 번호: (
            int(빈도[번호]), int(그래프["indegree"][번호]),
            int(그래프["outdegree"][번호]), int(번호),
        ))
        if len(구성원) < 2:
            외톨이 += 1
            continue
        순환 = 구성원[:]
        난수.shuffle(순환)
        for 자리, 원래 in enumerate(순환):
            배선[원래] = 순환[(자리 + 1) % len(순환)]
    고정점 = int(np.count_nonzero(배선 == np.arange(어휘폭, dtype=np.int32)))
    return 배선, {"seed": 씨앗, "bins": len(칸들), "singletons": 외톨이, "fixed_points": 고정점}


def 관계뒤섞기만들기(빈도, 그래프, 씨앗: int):
    """빈도·입력차수·출력차수의 같은 칸 안에서 대여자 신분만 순환한다."""
    칸들 = collections.defaultdict(list)
    for 번호 in range(어휘폭):
        열쇠 = (
            칸값(빈도[번호]),
            칸값(그래프["indegree"][번호]),
            칸값(그래프["outdegree"][번호]),
        )
        칸들[열쇠].append(번호)
    배선 = np.arange(어휘폭, dtype=np.int32)
    난수 = random.Random(씨앗)
    외톨이 = 0
    for 구성원 in 칸들.values():
        if len(구성원) < 2:
            외톨이 += 1
            continue
        순환 = 구성원[:]
        난수.shuffle(순환)
        for 자리, 원래 in enumerate(순환):
            배선[원래] = 순환[(자리 + 1) % len(순환)]
    고정점 = int(np.count_nonzero(배선 == np.arange(어휘폭, dtype=np.int32)))
    return 배선, {"seed": 씨앗, "bins": len(칸들), "singletons": 외톨이, "fixed_points": 고정점}


def 이웃마스크(출발: int, 원시csr, 원시csc):
    제외 = np.zeros(어휘폭, dtype=bool)
    제외[출발] = True
    왼쪽, 오른쪽 = 원시csr.indptr[출발], 원시csr.indptr[출발 + 1]
    제외[원시csr.indices[왼쪽:오른쪽]] = True
    왼쪽, 오른쪽 = 원시csc.indptr[출발], 원시csc.indptr[출발 + 1]
    제외[원시csc.indices[왼쪽:오른쪽]] = True
    return ~제외


def 고정질의만들기(시험문서, 직접쌍, 출발배선, 원시csr, 원시csc, 큰그래프):
    """점수·빈도·정답순위 없이 문서해시와 문자위치만으로 512개를 고른다."""
    선택 = []
    정답들 = {}
    쓴쌍 = set()
    자격문서 = {}
    출발발동 = {}
    대조출발발동 = {}
    전체시험출발 = sorted({
        int(출발)
        for 구간문서 in 시험문서.values()
        for 문서 in 구간문서
        for _위치, 출발, _도착 in 문서["pairs"]
    })
    for 출발 in 전체시험출발:
        출발점수, _비용 = 전체점수(큰그래프, 출발)
        출발발동[출발] = bool(np.any(출발점수 > 0))
        del 출발점수
    활성시험출발 = [출발 for 출발 in 전체시험출발 if 출발발동[출발]]
    활성출발고정 = sum(
        int(int(출발배선[출발]) < 0 or int(출발배선[출발]) == 출발)
        for 출발 in 활성시험출발
    )
    for 구간 in ("기존", "추가"):
        문서들 = sorted(시험문서[구간], key=lambda 행: 행["doc_hash"])
        자격 = 0
        구간선택 = 0
        for 문서 in 문서들:
            적격 = []
            문서해시바이트 = bytes.fromhex(문서["doc_hash"])
            for 위치, 출발, 도착 in 문서["pairs"]:
                정방 = 출발 * 어휘폭 + 도착
                역방 = 도착 * 어휘폭 + 출발
                if 정방 in 직접쌍 or 역방 in 직접쌍 or 정방 in 쓴쌍:
                    continue
                if not 출발발동[출발]:
                    continue
                대조출발 = int(출발배선[출발])
                if 대조출발 < 0 or 대조출발 == 출발:
                    continue
                if 대조출발 not in 대조출발발동:
                    대조점수, _대조비용 = 전체점수(큰그래프, 대조출발)
                    대조출발발동[대조출발] = bool(np.any(대조점수 > 0))
                    del 대조점수
                # 출발뒤섞기 팔이 무발동 0벡터가 되어 주력에 공짜 승리를 주지 않는다.
                if not 대조출발발동[대조출발]:
                    continue
                공통 = 이웃마스크(출발, 원시csr, 원시csc)
                공통 &= 이웃마스크(대조출발, 원시csr, 원시csc)
                if int(np.count_nonzero(공통)) < 공통우주하한 or not bool(공통[도착]):
                    continue
                위치해시 = hashlib.sha256(
                    문서해시바이트 + b"|" + str(int(위치)).encode("ascii")
                ).digest()
                적격.append((위치해시, int(위치), int(출발), int(도착), 대조출발))
            if not 적격:
                continue
            자격 += 1
            _해시, 위치, 출발, 도착, 대조출발 = min(적격, key=lambda 행: 행[0])
            정방 = 출발 * 어휘폭 + 도착
            if 정방 in 쓴쌍:
                continue
            쓴쌍.add(정방)
            질의번호 = len(선택)
            원우주 = 이웃마스크(출발, 원시csr, 원시csc)
            공통우주 = 원우주 & 이웃마스크(대조출발, 원시csr, 원시csc)
            선택.append({
                "query_id": 질의번호,
                "segment": 구간,
                "doc_hash": 문서["doc_hash"],
                "char_position": 위치,
                "source": 출발,
                "shuffled_source": 대조출발,
                "universe_size": int(np.count_nonzero(원우주)),
                "shared_universe_size": int(np.count_nonzero(공통우주)),
            })
            정답들[str(질의번호)] = 도착
            구간선택 += 1
            if 구간선택 == 구간별질의수:
                break
        자격문서[구간] = 자격
    return 선택, 정답들, 자격문서, {
        "source_activation_cache_size": len(출발발동),
        "source_activation_positive_count": sum(출발발동.values()),
        "source_control_activation_cache_size": len(대조출발발동),
        "source_control_activation_positive_count": sum(대조출발발동.values()),
        "all_selected_source_controls_positive": all(
            대조출발발동.get(int(질의["shuffled_source"]), False) for 질의 in 선택
        ),
        "active_test_source_fixed_count": 활성출발고정,
        "active_test_source_fixed_rate": (
            활성출발고정 / len(활성시험출발) if 활성시험출발 else 1.0
        ),
    }


def 공유상태(그래프, 출발: int):
    csr, csc = 그래프["csr"], 그래프["csc"]
    왼쪽, 오른쪽 = csr.indptr[출발], csr.indptr[출발 + 1]
    다리 = csr.indices[왼쪽:오른쪽]
    출발값 = csr.data[왼쪽:오른쪽]
    유지 = 그래프["eligible"][다리]
    다리 = 다리[유지]
    출발값 = 출발값[유지]
    상태 = np.zeros(어휘폭, dtype=np.int64)
    방문 = 0
    for 가운데, 값 in zip(다리, 출발값):
        왼쪽2, 오른쪽2 = csc.indptr[가운데], csc.indptr[가운데 + 1]
        np.add.at(상태, csc.indices[왼쪽2:오른쪽2], int(값) * csc.data[왼쪽2:오른쪽2])
        방문 += int(오른쪽2 - 왼쪽2)
    상태[출발] = 0
    return 상태, int(len(다리)), 방문


def 전체점수(그래프, 출발: int, 배선=None):
    상태, 다리수, 상태방문 = 공유상태(그래프, 출발)
    if 배선 is not None:
        상태 = 상태[배선]
    점수 = 상태.reshape(1, -1) @ 그래프["csr"]
    if sparse.issparse(점수):
        점수 = 점수.toarray()
    점수 = np.asarray(점수, dtype=np.int64).reshape(-1)
    if 점수.shape != (어휘폭,) or np.any(점수 < 0):
        raise RuntimeError("CCTC 전체점수 자료계약 위반")
    return 점수, {
        "eligible_bridges": 다리수,
        "state_visited_nnz": 상태방문,
        "dense_sparse_upper_nnz": int(그래프["csr"].nnz),
    }


def 느린관계전체점수(그래프, 상태, 배선):
    """327A 식 Σ_x z[D(x)]C(x,t)를 열마다 직접 계산하는 정수참조다."""
    csc = 그래프["csc"]
    결과 = np.zeros(어휘폭, dtype=np.int64)
    for 도착 in range(어휘폭):
        왼쪽, 오른쪽 = csc.indptr[도착], csc.indptr[도착 + 1]
        대여자 = csc.indices[왼쪽:오른쪽]
        결과[도착] = np.dot(상태[배선[대여자]], csc.data[왼쪽:오른쪽])
    return 결과


def 느린주력전체점수(그래프, 출발: int):
    """행렬곱 단축 없이 V5의 z(s)와 z(s)C를 두 겹 루프로 다시 계산한다."""
    csr, csc = 그래프["csr"], 그래프["csc"]
    상태 = np.zeros(어휘폭, dtype=np.int64)
    왼쪽, 오른쪽 = csr.indptr[출발], csr.indptr[출발 + 1]
    for 자리 in range(왼쪽, 오른쪽):
        다리 = int(csr.indices[자리])
        if not bool(그래프["eligible"][다리]):
            continue
        출발값 = int(csr.data[자리])
        왼쪽2, 오른쪽2 = csc.indptr[다리], csc.indptr[다리 + 1]
        for 자리2 in range(왼쪽2, 오른쪽2):
            대여자 = int(csc.indices[자리2])
            상태[대여자] += 출발값 * int(csc.data[자리2])
    상태[출발] = 0
    결과 = np.zeros(어휘폭, dtype=np.int64)
    for 도착 in range(어휘폭):
        왼쪽3, 오른쪽3 = csc.indptr[도착], csc.indptr[도착 + 1]
        합 = 0
        for 자리3 in range(왼쪽3, 오른쪽3):
            대여자 = int(csc.indices[자리3])
            합 += int(상태[대여자]) * int(csc.data[자리3])
        결과[도착] = 합
    return 결과


def 그래프상계상수(그래프):
    csr, csc = 그래프["csr"], 그래프["csc"]
    최대값 = int(csr.data.max()) if csr.nnz else 0
    열합 = np.asarray(csc.sum(axis=0), dtype=np.int64).reshape(-1)
    return 최대값, (int(열합.max()) if 열합.size else 0)


def 정수상계(그래프, 출발: int, 상수):
    csr = 그래프["csr"]
    왼쪽, 오른쪽 = csr.indptr[출발], csr.indptr[출발 + 1]
    행합 = sum(int(값) for 값 in csr.data[왼쪽:오른쪽])
    최대값, 최대열합 = 상수
    상계 = 행합 * 최대값 * 최대열합
    return 상계


def 정답점수(그래프, 출발: int, 정답: int, 배선=None) -> int:
    상태, _다리수, _방문 = 공유상태(그래프, 출발)
    csc = 그래프["csc"]
    왼쪽, 오른쪽 = csc.indptr[정답], csc.indptr[정답 + 1]
    대여자 = csc.indices[왼쪽:오른쪽]
    if 배선 is None:
        값 = np.dot(상태[대여자], csc.data[왼쪽:오른쪽])
    else:
        값 = np.dot(상태[배선[대여자]], csc.data[왼쪽:오른쪽])
    return int(값)


def 동점중간순위백분위(값들):
    """큰 값이 좋으며 동점에는 중간순위를 주는 고정 백분위다."""
    값들 = np.asarray(값들)
    정렬 = np.sort(값들)
    왼쪽 = np.searchsorted(정렬, 값들, side="left")
    오른쪽 = np.searchsorted(정렬, 값들, side="right")
    return (왼쪽 + 0.5 * (오른쪽 - 왼쪽 - 1)) / (len(값들) - 1)


def 전역사전들(빈도, 문서빈도, 그래프, 낱말들):
    원본 = {
        "학습빈도": np.asarray(빈도, dtype=np.int64),
        "문서빈도": np.asarray(문서빈도, dtype=np.int64),
        "진입차수": np.asarray(그래프["indegree"], dtype=np.int64),
        "진출차수": np.asarray(그래프["outdegree"], dtype=np.int64),
    }
    백분위 = {이름: 동점중간순위백분위(값) for 이름, 값 in 원본.items()}
    결과 = dict(원본)
    결과["네지표_동일가중_동점중간백분위"] = sum(
        백분위.values(), start=np.zeros(어휘폭, dtype=np.float64)
    ) / 4.0
    어휘정렬 = sorted(range(어휘폭), key=lambda 번호: 낱말들[번호])
    어휘순위 = np.empty(어휘폭, dtype=np.int64)
    어휘순위[np.asarray(어휘정렬, dtype=np.int32)] = np.arange(어휘폭, dtype=np.int64)
    길이 = np.asarray([len(낱말) for 낱말 in 낱말들], dtype=np.int64)
    결과["어휘순_정방향"] = (어휘폭 - 1) - 어휘순위
    결과["어휘순_역방향"] = 어휘순위
    결과["낱말길이_짧은순"] = -길이
    결과["낱말길이_긴순"] = 길이
    return 결과


def 글몸꾸러미(주소들):
    정수들 = []
    비트길이 = np.empty(len(주소들), dtype=np.int32)
    for 번호, 주소 in enumerate(주소들):
        글자수 = int.from_bytes(주소[:2], "little")
        비트수 = 글자수 * 58
        정수들.append(int.from_bytes(주소[2:], "little") & ((1 << 비트수) - 1))
        비트길이[번호] = 비트수
    return 정수들, 비트길이


def 글몸닮음점수(출발: int, 주소정수, 주소비트길이):
    왼쪽 = 주소정수[출발]
    왼쪽길이 = int(주소비트길이[출발])
    분자 = np.empty(어휘폭, dtype=np.int32)
    분모 = np.empty(어휘폭, dtype=np.int32)
    for 번호, (오른쪽, 오른쪽길이값) in enumerate(zip(주소정수, 주소비트길이)):
        오른쪽길이 = int(오른쪽길이값)
        공통 = min(왼쪽길이, 오른쪽길이)
        맞음 = 공통 - ((왼쪽 ^ 오른쪽) & ((1 << 공통) - 1)).bit_count()
        # 없는 음절을 맞았다고 세지 않으며 길이가 다른 낱말을 자동 보상하지 않는다.
        분자[번호] = 맞음
        분모[번호] = max(왼쪽길이, 오른쪽길이)
    return 분자, 분모


def 평가우주(출발: int, 원시csr, 원시csc, 다른출발=None):
    우주 = 이웃마스크(출발, 원시csr, 원시csc)
    if 다른출발 is not None:
        우주 &= 이웃마스크(int(다른출발), 원시csr, 원시csc)
    return 우주


def 고정가짜끝점(질의, 원시csr, 원시csc):
    """정답을 읽지 않고 U* 안에서 질의메타 해시가 가리키는 끝점을 고른다."""
    우주 = 평가우주(질의["source"], 원시csr, 원시csc, 질의["shuffled_source"])
    번호들 = np.flatnonzero(우주)
    if len(번호들) < 공통우주하한:
        raise RuntimeError("가짜끝점 공통우주가 사전계약보다 작다")
    해시 = hashlib.sha256(
        f"334P-FAKE|{질의['doc_hash']}|{질의['char_position']}|{질의['source']}".encode("ascii")
    ).digest()
    return int(번호들[int.from_bytes(해시[:8], "big") % len(번호들)])


def 한질의지표(점수, 정답: int, 우주):
    if not bool(우주[정답]):
        raise RuntimeError("정답이 평가우주 밖이다")
    if isinstance(점수, tuple):
        분자, 분모 = 점수
        정답분자, 정답분모 = int(분자[정답]), int(분모[정답])
        왼항 = 분자[우주].astype(np.int64) * 정답분모
        오른항 = 정답분자 * 분모[우주].astype(np.int64)
        작음 = int(np.count_nonzero(왼항 < 오른항))
        큼 = int(np.count_nonzero(왼항 > 오른항))
        같음 = int(np.count_nonzero(왼항 == 오른항))
        정답양성 = int(정답분자 > 0)
        정답표현 = f"{정답분자}/{정답분모}"
        우주크기 = len(왼항)
    else:
        정답값 = 점수[정답]
        비교 = 점수[우주]
        작음 = int(np.count_nonzero(비교 < 정답값))
        큼 = int(np.count_nonzero(비교 > 정답값))
        같음 = int(np.count_nonzero(비교 == 정답값))
        정답양성 = int(정답값 > 0)
        정답표현 = float(정답값)
        우주크기 = len(비교)
    if 같음 < 1:
        raise RuntimeError("정답 자신이 동점묶음에 없다")
    음성수 = 우주크기 - 1
    auc = (작음 + 0.5 * (같음 - 1)) / 음성수
    평균순위 = 1.0 + 큼 + 0.5 * (같음 - 1)
    mrr = float((조화누적[큼 + 같음] - 조화누적[큼]) / 같음)
    기대적중 = {
        문턱: float(np.clip((문턱 - 큼) / 같음, 0.0, 1.0))
        for 문턱 in (1, 10, 100, 1_000)
    }
    return {
        "auc": float(auc),
        "rank": float(평균순위),
        "mrr": mrr,
        "top1": 기대적중[1],
        "top10": 기대적중[10],
        "top100": 기대적중[100],
        "top1000": 기대적중[1_000],
        "greater_count": 큼,
        "equal_count_including_target": 같음,
        "target_positive": 정답양성,
        "target_score": 정답표현,
        "universe_size": int(우주크기),
    }


def 정답순위핵심(점수, 정답: int, 우주):
    """AUC를 집계하지 않고 표지의존 발동관문에 필요한 순위묶음만 센다."""
    정답값 = 점수[정답]
    비교 = 점수[우주]
    return {
        "greater": int(np.count_nonzero(비교 > 정답값)),
        "equal_including_target": int(np.count_nonzero(비교 == 정답값)),
        "positive": int(정답값 > 0),
    }


def 상위서명(점수, 수=1_000):
    번호 = np.arange(len(점수), dtype=np.int32)
    순서 = np.lexsort((번호, -점수))[:수]
    return hashlib.sha256(np.ascontiguousarray(순서).tobytes()).hexdigest()


def 끝점연결성분(출발들, 도착들):
    """출발·도착 어느 역할에서든 같은 낱말을 공유한 질의를 한 성분으로 잇는다."""
    부모 = {}

    def 찾기(값):
        부모.setdefault(값, 값)
        while 부모[값] != 값:
            부모[값] = 부모[부모[값]]
            값 = 부모[값]
        return 값

    def 합치기(왼쪽, 오른쪽):
        왼뿌리, 오른뿌리 = 찾기(왼쪽), 찾기(오른쪽)
        if 왼뿌리 != 오른뿌리:
            if 왼뿌리 > 오른뿌리:
                왼뿌리, 오른뿌리 = 오른뿌리, 왼뿌리
            부모[오른뿌리] = 왼뿌리

    for 출발, 도착 in zip(출발들, 도착들):
        합치기(int(출발), int(도착))
    뿌리번호 = {}
    질의성분 = []
    for 출발, 도착 in zip(출발들, 도착들):
        뿌리 = 찾기(int(출발))
        if 찾기(int(도착)) != 뿌리:
            raise RuntimeError("끝점 연결성분 합치기 실패")
        if 뿌리 not in 뿌리번호:
            뿌리번호[뿌리] = len(뿌리번호)
        질의성분.append(뿌리번호[뿌리])
    return 질의성분, len(뿌리번호)


def 성분분포감사(성분들):
    크기 = collections.Counter(int(값) for 값 in 성분들)
    전체 = sum(크기.values())
    제곱합 = sum(값 * 값 for 값 in 크기.values())
    return {
        "component_count": len(크기),
        "max_query_share": (max(크기.values()) / 전체) if 전체 else 1.0,
        "kish_effective_components": (전체 * 전체 / 제곱합) if 제곱합 else 0.0,
        "query_count": 전체,
    }


def 끝점성분붓스트랩(앞, 뒤, 성분들, 씨앗, 횟수, 시한확인):
    앞 = np.asarray(앞, dtype=np.float64)
    뒤 = np.asarray(뒤, dtype=np.float64)
    if len(앞) == 0 or len(앞) != len(뒤):
        return [None, None]
    군집 = collections.defaultdict(list)
    for 번호, 성분 in enumerate(성분들):
        군집[int(성분)].append(번호)
    군집들 = [np.asarray(행들, dtype=np.int32) for 행들 in 군집.values()]
    if not 군집들:
        return [None, None]
    난수 = np.random.default_rng(씨앗)
    차이 = np.empty(횟수, dtype=np.float64)
    for 반복 in range(횟수):
        if 반복 % 250 == 0:
            시한확인("cluster_bootstrap", repetition=반복, repetitions=횟수)
        뽑기 = 난수.integers(0, len(군집들), size=len(군집들))
        색인 = np.concatenate([군집들[int(번호)] for 번호 in 뽑기])
        차이[반복] = float(np.mean(앞[색인] - 뒤[색인]))
    return [float(np.quantile(차이, 0.025)), float(np.quantile(차이, 0.975))]


def 평균(값들):
    return float(np.mean(np.asarray(값들, dtype=np.float64))) if 값들 else None


def 한낱말질의정보천장(출발들, 도착들):
    """출발 한 낱말만 본 분류기가 시험판에서 얻을 수 있는 진단적 천장을 센다.

    시험 정답으로 만든 사후 진단이므로 승격 관문이나 문항 선택에는 쓰지 않는다.
    ``majority_accuracy_ceiling``은 각 출발별 최빈 도착을 외운 신탁의 정확도이고,
    조건엔트로피는 질의 가중 ``H(T|S)``다.
    """
    if len(출발들) != len(도착들) or not 출발들:
        raise RuntimeError("정보천장 입력계약 위반")
    연결 = collections.defaultdict(collections.Counter)
    for 출발, 도착 in zip(출발들, 도착들):
        연결[int(출발)][int(도착)] += 1
    전체 = len(출발들)
    최빈정답 = sum(max(도착수.values()) for 도착수 in 연결.values())
    반복출발질의 = sum(sum(도착수.values()) for 도착수 in 연결.values() if sum(도착수.values()) >= 2)
    반복출발수 = sum(1 for 도착수 in 연결.values() if sum(도착수.values()) >= 2)
    조건엔트로피 = 0.0
    for 도착수 in 연결.values():
        출발횟수 = sum(도착수.values())
        부분 = 0.0
        for 횟수 in 도착수.values():
            확률 = 횟수 / 출발횟수
            부분 -= 확률 * math.log2(확률)
        조건엔트로피 += (출발횟수 / 전체) * 부분
    return {
        "diagnostic_only_not_a_gate": True,
        "query_count": 전체,
        "unique_source_count": len(연결),
        "repeated_source_count": 반복출발수,
        "repeated_source_query_coverage": 반복출발질의 / 전체,
        "source_to_heldout_target_majority_accuracy_ceiling": 최빈정답 / 전체,
        "conditional_entropy_bits_H_target_given_source": 조건엔트로피,
    }


def 정식판정(요약, 관문):
    모두 = all(bool(값) for 값 in 관문.values())
    if 모두:
        return "GLIM3_334P_CANDIDATE_FREE_FULL_VOCAB_RANK_PASS"
    if 관문.get("auc_absolute", False):
        return "GLIM3_334P_WEAK_RANK_SIGNAL_NOT_PROMOTED"
    return "GLIM3_334P_CANDIDATE_FREE_FULL_VOCAB_RANK_FAIL"


def 실행(args):
    시작시각 = time.perf_counter()
    출력폴더 = Path(args.output_dir)
    출력폴더.mkdir(parents=True, exist_ok=True)
    꼬리 = "contract_scout" if args.contract_scout else ("smoke" if args.smoke else "results")
    결과경로 = 출력폴더 / f"glim3_334p_full_vocab_{꼬리}.json"
    단계경로 = 출력폴더 / "glim3_334p_stage_receipt.json"
    정답경로 = 출력폴더 / "glim3_334p_labels_sealed.json"
    어휘경로 = 출력폴더 / "glim3_334p_clean_vocabulary_addresses.json.gz"
    작은장경로 = 출력폴더 / "glim3_334p_10m_cctc_csr.npz"
    큰장경로 = 출력폴더 / "glim3_334p_20m_cctc_csr.npz"
    카드경로 = Path(args.card)
    현재코드해시 = 파일해시(Path(__file__))
    현재카드해시 = 파일해시(카드경로) if 카드경로.is_file() else None
    계약정찰경로 = 출력폴더 / "glim3_334p_full_vocab_contract_scout.json"
    if args.run_performance:
        if not 계약정찰경로.is_file():
            raise RuntimeError("같은 출력폴더의 V5 계약정찰 PASS가 없어 정식 점수를 열 수 없다")
        계약영수증 = json.loads(계약정찰경로.read_text(encoding="utf-8"))
        계약일치 = (
            계약영수증.get("verdict") == "GLIM3_334P_V5_CONTRACT_SCOUT_PASS_NO_PERFORMANCE"
            and 계약영수증.get("code_sha256") == 현재코드해시
            and 계약영수증.get("card_sha256") == 현재카드해시
        )
        if not 계약일치:
            raise RuntimeError("V5 계약정찰의 코드/카드 해시가 현재 실행과 다르다")
    결과경로.unlink(missing_ok=True)
    단계경로.unlink(missing_ok=True)
    정답경로.unlink(missing_ok=True)

    def 단계영수증(단계: str, **추가):
        영수증 = {
            "code_version": 코드버전,
            "stage": 단계,
            "elapsed_seconds": time.perf_counter() - 시작시각,
            "performance_opened": False,
        } | 추가
        원자JSON쓰기(단계경로, 영수증)
        return 영수증

    def 시한확인(단계: str, **추가):
        경과 = time.perf_counter() - 시작시각
        if 경과 > 내부시한초:
            영수증 = {
                "code_version": 코드버전,
                "verdict": "GLIM3_334P_NOT_TESTED_BUDGET",
                "stage": 단계,
                "elapsed_seconds": 경과,
                "internal_deadline_seconds": 내부시한초,
                "performance_opened": False,
            } | 추가
            원자JSON쓰기(결과경로, 영수증)
            raise 내부시한초과(영수증)

    def 점수전종료(판정: str, **추가):
        결과 = {
            "code_version": 코드버전,
            "code_sha256": 현재코드해시,
            "card_sha256": 현재카드해시,
            "verdict": 판정,
            "performance_opened": False,
            "elapsed_seconds": time.perf_counter() - 시작시각,
        } | 추가
        원자JSON쓰기(결과경로, 결과)
        단계영수증("closed_before_performance", verdict=판정)
        진행("VERDICT", verdict=판정, elapsed=round(결과["elapsed_seconds"], 3))
        진행("RESULTS", path=결과경로)
        return 결과

    말뭉치경로 = Path(args.corpus)
    원본경로 = Path(args.source_322a)
    단계영수증("asset_contract")
    if not all(경로.is_file() for 경로 in (말뭉치경로, 원본경로, 카드경로)):
        return 점수전종료("GLIM3_334P_INVALID_ASSET", paths={
            str(경로): 경로.is_file() for 경로 in (말뭉치경로, 원본경로, 카드경로)
        })
    실제10해시 = 접두해시(말뭉치경로, 작은바이트)
    실제20해시 = 접두해시(말뭉치경로, 큰바이트)
    if (실제10해시, 실제20해시) != (예상10MB해시, 예상20MB해시):
        return 점수전종료("GLIM3_334P_INVALID_HASH", hashes={
            "corpus_10MB": 실제10해시,
            "corpus_20MB": 실제20해시,
        })

    m322 = 모듈읽기(원본경로, "glim3_322_for_334p")
    낱말들, 문자열빈도, 어휘고정감사 = 완전행어휘고정(
        말뭉치경로, 시한확인, 단계영수증
    )
    주소들 = [m322.낱말주소(낱말) for 낱말 in 낱말들]
    원자gzipJSON쓰기(어휘경로, {
        "code_version": 코드버전,
        "selection": "20MB_complete_training_rows_top30000_sorted_by_negative_frequency_then_word",
        "words": 낱말들,
        "address_hex": [주소.hex() for 주소 in 주소들],
    })
    실제어휘해시 = 파일해시(어휘경로)
    if len(낱말들) != 어휘폭 or len(set(낱말들)) != 어휘폭 or len(주소들) != 어휘폭:
        return 점수전종료("GLIM3_334P_INVALID_VOCABULARY_WIDTH")
    주소충돌 = 어휘폭 - len(set(주소들))
    왕복오류 = sum(
        m322.주소복원(주소) != 낱말 or m322.낱말주소(낱말) != 주소
        for 낱말, 주소 in zip(낱말들, 주소들)
    )
    if 주소충돌 or 왕복오류:
        return 점수전종료("GLIM3_334P_INVALID_GLIM_ADDRESS", collisions=주소충돌, roundtrip_errors=왕복오류)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    단계영수증(
        "address_contract",
        vocabulary_width=어휘폭,
        collisions=0,
        roundtrip_errors=0,
        clean_vocabulary_path=str(어휘경로),
        clean_vocabulary_sha256=실제어휘해시,
        clean_vocabulary_audit=어휘고정감사,
    )
    시한확인("address_contract")

    빈도, 문서빈도, 시험문서, 훑기감사 = 자료와시험문서훑기(
        말뭉치경로, 낱말번호, 시한확인, 단계영수증
    )
    기대빈도 = np.asarray([문자열빈도[낱말] for 낱말 in 낱말들], dtype=np.int64)
    if not np.array_equal(빈도, 기대빈도):
        return 점수전종료("GLIM3_334P_INVALID_VOCABULARY_RECOUNT")
    del 문자열빈도
    시한확인("pair_scan")
    쌍자료 = 완전행쌍통과(말뭉치경로, 낱말번호, 시한확인, 단계영수증)
    작은원본 = m322.희소그래프(
        쌍자료["base_pairs"], 쌍자료["base_row"], 쌍자료["base_in"],
        쌍자료["base_total"], 어휘폭, "GRAPH-10MB",
    )
    큰원본 = m322.희소그래프(
        쌍자료["full_pairs"], 쌍자료["full_row"], 쌍자료["full_in"],
        쌍자료["full_total"], 어휘폭, "GRAPH-20MB",
    )
    작은그래프 = 그래프정규(작은원본)
    큰그래프 = 그래프정규(큰원본)
    원자희소저장(작은장경로, 작은그래프["csr"])
    원자희소저장(큰장경로, 큰그래프["csr"])
    재적재통과 = 재적재exact(작은장경로, 작은그래프["csr"]) and 재적재exact(큰장경로, 큰그래프["csr"])
    if not 재적재통과:
        return 점수전종료("GLIM3_334P_INVALID_SPARSE_RELOAD")
    원시csr, 원시csc = 원시이웃장(쌍자료["full_pairs"])
    단계영수증(
        "graph_contract",
        graph_10MB_edges=int(작은그래프["csr"].nnz),
        graph_20MB_edges=int(큰그래프["csr"].nnz),
        raw_direct_pairs=int(len(쌍자료["full_pairs"])),
        sparse_reload_exact=True,
    )
    시한확인("graph_contract")

    출발배선, 출발배선감사 = 출발뒤섞기만들기(빈도, 큰그래프, 출발뒤섞기씨앗)
    관계배선들 = []
    관계배선감사 = []
    for 씨앗 in 관계뒤섞기씨앗들:
        배선, 감사 = 관계뒤섞기만들기(빈도, 큰그래프, 씨앗)
        관계배선들.append(배선)
        관계배선감사.append(감사)
    질의들, 봉인정답, 자격문서, 출발발동감사 = 고정질의만들기(
        시험문서, 쌍자료["full_pairs"], 출발배선, 원시csr, 원시csc, 큰그래프
    )
    정답봉투 = {
        "code_version": 코드버전,
        "selection": "document_hash_order_then_min_sha256_document_hash_pipe_character_position",
        "answers": 봉인정답,
    }
    원자JSON쓰기(정답경로, 정답봉투)
    정답해시 = 파일해시(정답경로)

    구간수 = collections.Counter(질의["segment"] for 질의 in 질의들)
    고유출발 = {
        구간: len({질의["source"] for 질의 in 질의들 if 질의["segment"] == 구간})
        for 구간 in ("기존", "추가")
    }
    전체도착 = [int(봉인정답[str(질의["query_id"])]) for 질의 in 질의들]
    전체성분, 전체성분수 = 끝점연결성분([질의["source"] for 질의 in 질의들], 전체도착)
    for 질의, 성분 in zip(질의들, 전체성분):
        질의["endpoint_component"] = int(성분)
    구간성분수 = {}
    구간성분감사 = {}
    for 구간 in ("기존", "추가"):
        색인 = [번호 for 번호, 질의 in enumerate(질의들) if 질의["segment"] == 구간]
        구간성분 = [전체성분[번호] for 번호 in 색인]
        구간성분감사[구간] = 성분분포감사(구간성분)
        구간성분수[구간] = 구간성분감사[구간]["component_count"]
    전체성분감사 = 성분분포감사(전체성분)
    출발고정률 = float(출발발동감사["active_test_source_fixed_rate"])
    문서중복 = len(질의들) - len({질의["doc_hash"] for 질의 in 질의들})
    쌍중복 = len(질의들) - len({
        질의["source"] * 어휘폭 + int(봉인정답[str(질의["query_id"])]) for 질의 in 질의들
    })
    직접누출 = sum(
        질의["source"] * 어휘폭 + int(봉인정답[str(질의["query_id"])]) in 쌍자료["full_pairs"]
        or int(봉인정답[str(질의["query_id"])]) * 어휘폭 + 질의["source"] in 쌍자료["full_pairs"]
        for 질의 in 질의들
    )
    우주통과 = all(
        질의["universe_size"] >= 공통우주하한 and 질의["shared_universe_size"] >= 공통우주하한
        for 질의 in 질의들
    )
    작은상수 = 그래프상계상수(작은그래프)
    큰상수 = 그래프상계상수(큰그래프)
    # 출발뒤섞기 팔도 같은 int64 계약 안에 들어간다. 주력 출발만 검사하면
    # 대조 출발에서 생길 수 있는 넘침을 놓치므로 둘의 합집합을 감사한다.
    공식출발들 = sorted(
        {질의["source"] for 질의 in 질의들}
        | {질의["shuffled_source"] for 질의 in 질의들}
    )
    작은최대상계 = max((정수상계(작은그래프, 출발, 작은상수) for 출발 in 공식출발들), default=0)
    큰최대상계 = max((정수상계(큰그래프, 출발, 큰상수) for 출발 in 공식출발들), default=0)
    정수상계통과 = 작은최대상계 < (1 << 63) and 큰최대상계 < (1 << 63)
    질의계약통과 = (
        구간수 == {"기존": 구간별질의수, "추가": 구간별질의수}
        and all(구간성분감사[구간]["component_count"] >= 구간성분하한 for 구간 in 구간성분감사)
        and 전체성분감사["component_count"] >= 전체성분하한
        and all(구간성분감사[구간]["max_query_share"] <= 최대성분몫상한 for 구간 in 구간성분감사)
        and 전체성분감사["max_query_share"] <= 최대성분몫상한
        and all(구간성분감사[구간]["kish_effective_components"] >= 구간Kish하한 for 구간 in 구간성분감사)
        and 전체성분감사["kish_effective_components"] >= 전체Kish하한
        and 출발고정률 <= 0.05
        and 출발발동감사["all_selected_source_controls_positive"]
        and 정수상계통과
        and 문서중복 == 0 and 쌍중복 == 0 and 직접누출 == 0 and 우주통과
    )
    질의감사 = {
        "query_counts": dict(구간수),
        "eligible_documents": 자격문서,
        "source_direct_activation": 출발발동감사,
        "unique_sources": 고유출발,
        "endpoint_components_by_segment": 구간성분감사,
        "endpoint_components_total": 전체성분감사,
        "active_source_fixed_rate": 출발고정률,
        "int64_score_upper_bound": {
            "10MB_max": 작은최대상계,
            "20MB_max": 큰최대상계,
            "limit_exclusive": 1 << 63,
            "source_union_count_including_source_derangement": len(공식출발들),
            "passed": 정수상계통과,
        },
        "document_duplicates": 문서중복,
        "exact_pair_duplicates": 쌍중복,
        "raw_forward_or_reverse_leaks": 직접누출,
        "all_universes_ge_20000": 우주통과,
        "labels_path": str(정답경로),
        "labels_sha256": 정답해시,
        "labels_in_query_rows": any("target" in 질의 for 질의 in 질의들),
    }
    단계영수증("query_contract_labels_sealed", **질의감사)
    del 봉인정답, 시험문서
    gc.collect()
    if not 질의계약통과:
        if not 정수상계통과:
            판정 = "GLIM3_334P_INVALID_INT64_SCORE_BOUND"
        elif (
            any(구간성분감사[구간]["component_count"] < 구간성분하한 for 구간 in 구간성분감사)
            or 전체성분감사["component_count"] < 전체성분하한
            or any(구간성분감사[구간]["kish_effective_components"] < 구간Kish하한 for 구간 in 구간성분감사)
            or 전체성분감사["kish_effective_components"] < 전체Kish하한
            or any(구간성분감사[구간]["max_query_share"] > 최대성분몫상한 for 구간 in 구간성분감사)
            or 전체성분감사["max_query_share"] > 최대성분몫상한
        ):
            판정 = "GLIM3_334P_LOW_DIVERSITY"
        else:
            판정 = "GLIM3_334P_LOW_YIELD_OR_INVALID_QUERY"
        return 점수전종료(판정, query_audit=질의감사, scan_audit=훑기감사)
    시한확인("query_contract")

    # 정답을 열지 않은 상태에서 실제 질의 16개의 CCTC 핵심·대조 방향을 검증한다.
    고정질의 = sorted(
        질의들,
        key=lambda 행: hashlib.sha256(
            f"334P|{행['doc_hash']}|{행['char_position']}|{행['source']}".encode("ascii")
        ).digest(),
    )[:비용측정출발수]
    고정출발 = [질의["source"] for 질의 in 고정질의]
    비용시작 = time.perf_counter()
    규모순위차이 = 0
    관계순위차이 = [0, 0, 0]
    주력참조불일치 = {"10MB": 0, "20MB": 0}
    관계참조불일치 = [0, 0, 0]
    활성대여자수 = [0, 0, 0]
    활성고정수 = [0, 0, 0]
    방문합 = 0
    for 순번, 출발 in enumerate(고정출발, 1):
        시한확인("label_free_activation_cost", source_index=순번)
        작은점수, 작은비용 = 전체점수(작은그래프, 출발)
        큰점수, 큰비용 = 전체점수(큰그래프, 출발)
        느린작은 = 느린주력전체점수(작은그래프, 출발)
        느린큰 = 느린주력전체점수(큰그래프, 출발)
        주력참조불일치["10MB"] += int(not np.array_equal(작은점수, 느린작은))
        주력참조불일치["20MB"] += int(not np.array_equal(큰점수, 느린큰))
        큰상태, _다리, _상태방문 = 공유상태(큰그래프, 출발)
        방문합 += 작은비용["state_visited_nnz"] + 큰비용["state_visited_nnz"]
        큰서명 = 상위서명(큰점수)
        규모순위차이 += int(상위서명(작은점수) != 큰서명)
        for 번호, 배선 in enumerate(관계배선들):
            대조점수, 대조비용 = 전체점수(큰그래프, 출발, 배선)
            느린점수 = 느린관계전체점수(큰그래프, 큰상태, 배선)
            관계참조불일치[번호] += int(not np.array_equal(대조점수, 느린점수))
            활성 = np.flatnonzero(큰상태 > 0)
            활성대여자수[번호] += int(len(활성))
            활성고정수[번호] += int(np.count_nonzero(배선[활성] == 활성))
            방문합 += 대조비용["state_visited_nnz"]
            관계순위차이[번호] += int(상위서명(대조점수) != 큰서명)
            del 대조점수, 느린점수
        대조출발 = int(출발배선[출발])
        if 대조출발 >= 0:
            출발대조점수, 출발대조비용 = 전체점수(큰그래프, 대조출발)
            방문합 += 출발대조비용["state_visited_nnz"]
            del 출발대조점수
        del 작은점수, 큰점수, 큰상태, 느린작은, 느린큰
    비용실측초 = time.perf_counter() - 비용시작
    활성고정률 = [
        (활성고정수[번호] / 활성대여자수[번호]) if 활성대여자수[번호] else 1.0
        for 번호 in range(3)
    ]
    라벨없는발동통과 = (
        규모순위차이 > 0
        and all(차이 > 0 for 차이 in 관계순위차이)
        and 관계참조불일치 == [0, 0, 0]
        and 주력참조불일치 == {"10MB": 0, "20MB": 0}
        and all(비율 <= 0.05 for 비율 in 활성고정률)
    )
    발동비용감사 = {
        "stage_kind": "kernel_preflight_not_full_pipeline_projection",
        "fixed_query_count": len(고정질의),
        "fixed_source_ids": 고정출발,
        "rank_signature_differences_10MB_vs_20MB": 규모순위차이,
        "rank_signature_differences_relation_derangements": 관계순위차이,
        "slow_integer_reference_mismatches": 관계참조불일치,
        "main_slow_integer_reference_mismatches": 주력참조불일치,
        "active_donor_fixed_rates": 활성고정률,
        "measured_seconds": 비용실측초,
        "visited_state_nnz": 방문합,
        "labels_loaded": False,
        "performance_opened": False,
    }
    단계영수증("label_free_activation_cost", **발동비용감사)
    if not 라벨없는발동통과:
        return 점수전종료("GLIM3_334P_NOT_TESTED_NO_DIRECT_ACTIVATION", activation_cost_audit=발동비용감사)
    시한확인("label_free_activation_cost")

    # 계약정찰은 실제 정답을 읽지 않고 U*의 고정해시 가짜끝점으로 같은 경로를 걷는다.
    if args.contract_scout:
        정답들 = {질의["query_id"]: 고정가짜끝점(질의, 원시csr, 원시csc) for 질의 in 질의들}
        실제정답읽음 = False
    else:
        # 여기서 처음 실제 정답 파일을 연다. 먼저 발동·차이 관문만 검사한다.
        if 파일해시(정답경로) != 정답해시:
            return 점수전종료("GLIM3_334P_INVALID_LABEL_HASH")
        정답자료 = json.loads(정답경로.read_text(encoding="utf-8"))
        정답들 = {int(열쇠): int(값) for 열쇠, 값 in 정답자료["answers"].items()}
        실제정답읽음 = True
    실행질의들 = 질의들
    if args.smoke:
        스모크수 = max(1, math.ceil(len(질의들) * 스모크비율))
        실행질의들 = sorted(질의들, key=lambda 행: (행["doc_hash"], 행["char_position"]))[:스모크수]
    양성 = []
    벡터차이 = {"10MB": 0, "뒤섞기1": 0, "뒤섞기2": 0, "뒤섞기3": 0}
    정답점수차이 = {"10MB": 0, "뒤섞기1": 0, "뒤섞기2": 0, "뒤섞기3": 0}
    표지규모순위차이 = 0
    표지관계순위차이 = [0, 0, 0]
    for 순번, 질의 in enumerate(실행질의들, 1):
        시한확인("label_dependent_activation", query_index=순번, queries=len(실행질의들))
        정답 = 정답들[질의["query_id"]]
        우주 = 평가우주(질의["source"], 원시csr, 원시csc)
        작은점수, _ = 전체점수(작은그래프, 질의["source"])
        큰점수, _ = 전체점수(큰그래프, 질의["source"])
        작은순위 = 정답순위핵심(작은점수, 정답, 우주)
        큰순위 = 정답순위핵심(큰점수, 정답, 우주)
        양성.append(큰순위["positive"])
        벡터차이["10MB"] += int(not np.array_equal(작은점수, 큰점수))
        정답점수차이["10MB"] += int(작은점수[정답] != 큰점수[정답])
        표지규모순위차이 += int(
            (작은순위["greater"], 작은순위["equal_including_target"])
            != (큰순위["greater"], 큰순위["equal_including_target"])
        )
        for 번호, 배선 in enumerate(관계배선들):
            대조점수, _ = 전체점수(큰그래프, 질의["source"], 배선)
            대조순위 = 정답순위핵심(대조점수, 정답, 우주)
            이름 = f"뒤섞기{번호 + 1}"
            벡터차이[이름] += int(not np.array_equal(대조점수, 큰점수))
            정답점수차이[이름] += int(대조점수[정답] != 큰점수[정답])
            표지관계순위차이[번호] += int(
                (대조순위["greater"], 대조순위["equal_including_target"])
                != (큰순위["greater"], 큰순위["equal_including_target"])
            )
            del 대조점수
        del 작은점수, 큰점수
    실제발동률 = float(np.mean(양성))
    평가수 = len(실행질의들)
    벡터차이율 = {이름: 값 / 평가수 for 이름, 값 in 벡터차이.items()}
    정답점수차이율 = {이름: 값 / 평가수 for 이름, 값 in 정답점수차이.items()}
    정답순위차이율 = {"10MB": 표지규모순위차이 / 평가수} | {
        f"뒤섞기{번호 + 1}": 표지관계순위차이[번호] / 평가수 for 번호 in range(3)
    }
    표지발동통과 = (
        실제발동률 >= 정답발동하한
        and all(비율 >= 0.95 for 비율 in 벡터차이율.values())
        and all(비율 >= 0.20 for 비율 in 정답점수차이율.values())
        and all(비율 >= 0.20 for 비율 in 정답순위차이율.values())
    )
    if args.run_performance and not 표지발동통과:
        return 점수전종료(
            "GLIM3_334P_NOT_TESTED_TARGET_ACTIVATION",
            target_activation_rate=실제발동률,
            target_activation_threshold=정답발동하한,
            target_rank_differences_10MB_vs_20MB=표지규모순위차이,
            target_rank_differences_relation_derangements=표지관계순위차이,
            score_vector_difference_rates=벡터차이율,
            target_score_difference_rates=정답점수차이율,
            target_tie_rank_difference_rates=정답순위차이율,
            activation_cost_audit=발동비용감사,
        )
    단계영수증(
        "fake_endpoint_rehearsal_activation" if args.contract_scout else ("target_activation_passed" if not args.smoke else "target_activation_smoke"),
        evaluated_queries=len(실행질의들),
        target_activation_rate=(실제발동률 if not args.smoke else "SUPPRESSED_SMOKE"),
        target_rank_differences_10MB_vs_20MB=(표지규모순위차이 if not args.smoke else "SUPPRESSED_SMOKE"),
        target_rank_differences_relation_derangements=(표지관계순위차이 if not args.smoke else "SUPPRESSED_SMOKE"),
        score_vector_difference_rates=(벡터차이율 if not args.smoke else "SUPPRESSED_SMOKE"),
        target_score_difference_rates=(정답점수차이율 if not args.smoke else "SUPPRESSED_SMOKE"),
        target_tie_rank_difference_rates=(정답순위차이율 if not args.smoke else "SUPPRESSED_SMOKE"),
        labels_loaded=실제정답읽음,
        performance_opened=False,
    )

    전역사전 = 전역사전들(빈도, 문서빈도, 큰그래프, 낱말들)
    주소정수, 주소비트길이 = 글몸꾸러미(주소들)

    def 한행전체평가(질의, 끝점):
        출발 = 질의["source"]
        대조출발 = 질의["shuffled_source"]
        정답 = int(끝점)
        우주 = 평가우주(출발, 원시csr, 원시csc)
        공통우주 = 평가우주(출발, 원시csr, 원시csc, 대조출발)
        if not bool(우주[정답]) or not bool(공통우주[정답]):
            raise RuntimeError("봉인 뒤 평가우주 계약이 바뀌었다")
        작은점수, 작은비용 = 전체점수(작은그래프, 출발)
        큰점수, 큰비용 = 전체점수(큰그래프, 출발)
        작은지표 = 한질의지표(작은점수, 정답, 우주)
        큰지표 = 한질의지표(큰점수, 정답, 우주)
        공통큰지표 = 한질의지표(큰점수, 정답, 공통우주)
        관계지표 = []
        비용들 = [작은비용, 큰비용]
        for 배선 in 관계배선들:
            대조점수, 대조비용 = 전체점수(큰그래프, 출발, 배선)
            관계지표.append(한질의지표(대조점수, 정답, 우주))
            비용들.append(대조비용)
            del 대조점수
        출발대조점수, 출발대조비용 = 전체점수(큰그래프, 대조출발)
        비용들.append(출발대조비용)
        출발대조지표 = 한질의지표(출발대조점수, 정답, 공통우주)
        글몸지표 = 한질의지표(글몸닮음점수(출발, 주소정수, 주소비트길이), 정답, 우주)
        사전지표 = {이름: 한질의지표(점수, 정답, 우주) for 이름, 점수 in 전역사전.items()}
        행 = {
            "query_id": 질의["query_id"],
            "segment": 질의["segment"],
            "source": 출발,
            "endpoint_component": 질의["endpoint_component"],
            "small": 작은지표,
            "large": 큰지표,
            "large_on_shared": 공통큰지표,
            "global_priors": 사전지표,
            "glim_xnor": 글몸지표,
            "relation_derangements": 관계지표,
            "source_derangement": 출발대조지표,
        }
        비용 = {
            "state_visited_nnz": sum(항["state_visited_nnz"] for 항 in 비용들),
            "eligible_bridges": sum(항["eligible_bridges"] for 항 in 비용들),
            "dense_sparse_upper_nnz": sum(항["dense_sparse_upper_nnz"] for 항 in 비용들),
            "python_full_vocab_iterations": 2 * 어휘폭,  # 글몸 유리수와 동점순위 전수
        }
        del 작은점수, 큰점수, 출발대조점수
        return 행, 비용

    완전경로비용감사 = None
    if not args.smoke:
        비용질의들 = 고정질의
        완전비용시작 = time.perf_counter()
        비용행들 = []
        비용합 = collections.Counter()
        for 번호, 질의 in enumerate(비용질의들, 1):
            시한확인("full_pipeline_cost_smoke", query_index=번호, queries=len(비용질의들))
            행, 비용 = 한행전체평가(질의, 정답들[질의["query_id"]])
            비용행들.append(행)
            비용합.update(비용)
        _비용붓 = 끝점성분붓스트랩(
            [행["large"]["auc"] for 행 in 비용행들],
            [행["small"]["auc"] for 행 in 비용행들],
            [행["endpoint_component"] for 행 in 비용행들],
            334_099, 붓스트랩횟수, 시한확인,
        )
        완전비용초 = time.perf_counter() - 완전비용시작
        완전예측초 = 안전계수 * 완전비용초 * (len(질의들) / len(비용질의들))
        완전경로비용감사 = {
            "fixed_query_count": len(비용질의들),
            "measured_seconds": 완전비용초,
            "projected_512_query_seconds": 완전예측초,
            "safety_factor": 안전계수,
            "included": [
                "raw_neighbor_universe_masks", "global_priors", "exact_glim_rational",
                "six_cctc_arms", "fractional_tie_ranks", "endpoint_component_bootstrap",
            ],
            "operation_proxies": dict(비용합),
            "performance_values_suppressed": True,
        }
        단계영수증("full_pipeline_cost_smoke", **완전경로비용감사)
        del 비용행들
        if args.run_performance and 완전예측초 > 내부시한초:
            return 점수전종료(
                "GLIM3_334P_NOT_TESTED_BUDGET",
                kernel_preflight=발동비용감사,
                full_pipeline_cost_smoke=완전경로비용감사,
            )

    결과행 = []
    전체경로비용합 = collections.Counter()
    for 순번, 질의 in enumerate(실행질의들, 1):
        시한확인("performance_ranking", query_index=순번, queries=len(실행질의들))
        행, _비용 = 한행전체평가(질의, 정답들[질의["query_id"]])
        결과행.append(행)
        전체경로비용합.update(_비용)

    if args.contract_scout:
        _리허설구간 = 끝점성분붓스트랩(
            [행["large"]["auc"] for 행 in 결과행],
            [행["small"]["auc"] for 행 in 결과행],
            [행["endpoint_component"] for 행 in 결과행],
            붓스트랩씨앗, 붓스트랩횟수, 시한확인,
        )
        경과 = time.perf_counter() - 시작시각
        자료형통과 = (
            len(결과행) == 512
            and all(len(행["relation_derangements"]) == 3 for 행 in 결과행)
            and all(0.0 <= 행["large"]["auc"] <= 1.0 for 행 in 결과행)
            and not 실제정답읽음
            and 경과 <= 내부시한초
        )
        판정 = (
            "GLIM3_334P_V5_CONTRACT_SCOUT_PASS_NO_PERFORMANCE"
            if 자료형통과 else "GLIM3_334P_V5_CONTRACT_SCOUT_INVALID"
        )
        결과 = {
            "code_version": 코드버전,
            "code_sha256": 현재코드해시,
            "card_sha256": 현재카드해시,
            "verdict": 판정,
            "contract_card_version": "V5_EXECUTION_FROZEN",
            "asset_hashes": {
                "corpus_10MB": 실제10해시,
                "corpus_20MB": 실제20해시,
                "clean_vocabulary": 실제어휘해시,
                "graph_10MB_structural": 구조해시(작은그래프["csr"]),
                "graph_20MB_structural": 구조해시(큰그래프["csr"]),
                "sealed_query_labels": 정답해시,
            },
            "clean_vocabulary_audit": 어휘고정감사,
            "scan_audit": 훑기감사,
            "query_audit": 질의감사,
            "kernel_preflight": 발동비용감사,
            "full_pipeline_16_query_probe": 완전경로비용감사,
            "full_512_fake_endpoint_rehearsal": {
                "queries": len(결과행),
                "bootstrap_repetitions": 붓스트랩횟수,
                "operation_proxies": dict(전체경로비용합),
                "elapsed_seconds_including_graph_build": 경과,
                "actual_labels_loaded": False,
                "metric_values_suppressed": True,
            },
            "performance_score": None,
            "performance_opened": False,
            "elapsed_seconds": 경과,
        }
        원자JSON쓰기(결과경로, 결과)
        단계영수증("contract_scout_complete", verdict=판정, performance_opened=False)
        진행("VERDICT", verdict=판정, elapsed=round(경과, 3))
        진행("RESULTS", path=결과경로)
        return 결과

    if args.smoke:
        # 지표 함수까지 실제 정답·실제 CSR로 실행했지만 숫자는 성능 주장으로 공개하지 않는다.
        자료형통과 = all(
            0.0 <= 행["large"]["auc"] <= 1.0
            and 행["large"]["rank"] >= 1.0
            and len(행["relation_derangements"]) == 3
            for 행 in 결과행
        )
        결과 = {
            "code_version": 코드버전,
            "code_sha256": 현재코드해시,
            "card_sha256": 현재카드해시,
            "verdict": "GLIM3_334P_ONE_PER_THOUSAND_REAL_TYPE_SMOKE_PASS" if 자료형통과 else "GLIM3_334P_SMOKE_INVALID",
            "configuration": {
                "requested_smoke_fraction": 스모크비율,
                "official_query_count": len(질의들),
                "executed_query_count": len(실행질의들),
                "effective_query_fraction": len(실행질의들) / len(질의들),
                "actual_np_int64_csr": True,
                "fixed_vocabulary_width": 어휘폭,
            },
            "asset_hashes": {
                "corpus_10MB": 실제10해시,
                "corpus_20MB": 실제20해시,
                "vocabulary": 실제어휘해시,
                "graph_10MB_structural": 구조해시(작은그래프["csr"]),
                "graph_20MB_structural": 구조해시(큰그래프["csr"]),
            },
            "query_audit": 질의감사,
            "activation_cost_audit": 발동비용감사,
            "relation_derangement_audit": 관계배선감사,
            "source_derangement_audit": 출발배선감사,
            "labels_loaded_after_label_free_activation": True,
            "metric_path_executed": 자료형통과,
            "metric_values_suppressed": True,
            "performance_score": None,
            "performance_opened": False,
            "elapsed_seconds": time.perf_counter() - 시작시각,
        }
        원자JSON쓰기(결과경로, 결과)
        단계영수증("smoke_complete", verdict=결과["verdict"])
        진행("VERDICT", verdict=결과["verdict"], elapsed=round(결과["elapsed_seconds"], 3))
        진행("RESULTS", path=결과경로)
        return 결과

    # 정식 512행만 아래 집계와 판정을 연다.
    구간들 = [행["segment"] for 행 in 결과행]
    출발들 = [행["source"] for 행 in 결과행]
    성분들 = [행["endpoint_component"] for 행 in 결과행]
    큰auc = [행["large"]["auc"] for 행 in 결과행]
    작은auc = [행["small"]["auc"] for 행 in 결과행]
    큰top1000 = [행["large"]["top1000"] for 행 in 결과행]
    우연top1000 = [1_000 / 행["large"]["universe_size"] for 행 in 결과행]
    사전이름들 = list(결과행[0]["global_priors"])
    사전auc = {이름: [행["global_priors"][이름]["auc"] for 행 in 결과행] for 이름 in 사전이름들}
    글몸auc = [행["glim_xnor"]["auc"] for 행 in 결과행]
    관계auc = {
        f"뒤섞기{번호 + 1}": [행["relation_derangements"][번호]["auc"] for 행 in 결과행]
        for 번호 in range(3)
    }
    공통큰auc = [행["large_on_shared"]["auc"] for 행 in 결과행]
    출발대조auc = [행["source_derangement"]["auc"] for 행 in 결과행]

    구간함수 = lambda 앞, 뒤, 씨앗: 끝점성분붓스트랩(
        앞, 뒤, 성분들, 씨앗, 붓스트랩횟수, 시한확인
    )
    auc절대CI = 구간함수(큰auc, [0.5] * len(큰auc), 붓스트랩씨앗)
    top1000CI = 구간함수(큰top1000, 우연top1000, 붓스트랩씨앗 + 1)
    # V5는 표본을 본 뒤 고른 '최강 대조군' 하나가 아니라, 등록된 모든 팔을
    # 개별 비교하도록 요구한다. 각 팔에 고정된 서로 다른 붓스트랩 난수열을 쓴다.
    사전CI들 = {
        이름: 구간함수(큰auc, 사전auc[이름], 붓스트랩씨앗 + 100 + 번호)
        for 번호, 이름 in enumerate(사전이름들)
    }
    글몸CI = 구간함수(큰auc, 글몸auc, 붓스트랩씨앗 + 200)
    관계CI들 = {
        이름: 구간함수(큰auc, 값들, 붓스트랩씨앗 + 300 + 번호)
        for 번호, (이름, 값들) in enumerate(관계auc.items())
    }
    출발CI = 구간함수(공통큰auc, 출발대조auc, 붓스트랩씨앗 + 400)
    규모CI = 구간함수(큰auc, 작은auc, 붓스트랩씨앗 + 500)

    공통마스크 = np.asarray([
        행["small"]["target_positive"] and 행["large"]["target_positive"] for 행 in 결과행
    ], dtype=bool)
    공통지원 = {}
    공통관문 = True
    for 층 in ("기존", "추가", "전체"):
        마스크 = 공통마스크 & np.asarray([층 == "전체" or 구간 == 층 for 구간 in 구간들], dtype=bool)
        색인 = np.flatnonzero(마스크)
        층앞 = [큰auc[i] for i in 색인]
        층뒤 = [작은auc[i] for i in 색인]
        층성분 = [성분들[i] for i in 색인]
        층CI = 끝점성분붓스트랩(
            층앞, 층뒤, 층성분, 붓스트랩씨앗 + 20 + (0 if 층 == "전체" else (1 if 층 == "기존" else 2)),
            붓스트랩횟수, 시한확인,
        )
        층차 = (평균(층앞) - 평균(층뒤)) if 층앞 else None
        요구수 = 256 if 층 == "전체" else 128
        층Kish = 성분분포감사(층성분)["kish_effective_components"] if 층성분 else 0.0
        요구Kish = 60.0 if 층 == "전체" else 30.0
        층통과 = (
            len(색인) >= 요구수 and 층Kish >= 요구Kish
            and 층차 is not None and 층차 >= 0.02
            and 층CI[0] is not None and 층CI[0] > 0
        )
        공통관문 &= 층통과
        공통지원[층] = {
            "n": int(len(색인)), "kish_effective_components": 층Kish,
            "auc_delta_20MB_minus_10MB": 층차,
            "component_cluster_ci95": 층CI, "passed": 층통과,
        }

    구간규모차 = {
        구간: 평균([큰auc[i] - 작은auc[i] for i in range(len(결과행)) if 구간들[i] == 구간])
        for 구간 in ("기존", "추가")
    }
    사전대조 = {
        이름: {
            "auc": 평균(사전auc[이름]),
            "delta_20MB_minus_control": 평균(큰auc) - 평균(사전auc[이름]),
            "component_cluster_ci95": 사전CI들[이름],
            "passed": (
                평균(큰auc) - 평균(사전auc[이름]) >= 0.05
                and 사전CI들[이름][0] is not None
                and 사전CI들[이름][0] > 0
            ),
        }
        for 이름 in 사전이름들
    }
    관계대조 = {
        이름: {
            "auc": 평균(값들),
            "delta_20MB_minus_control": 평균(큰auc) - 평균(값들),
            "component_cluster_ci95": 관계CI들[이름],
            "passed": (
                평균(큰auc) - 평균(값들) >= 0.05
                and 관계CI들[이름][0] is not None
                and 관계CI들[이름][0] > 0
            ),
        }
        for 이름, 값들 in 관계auc.items()
    }
    대조평균 = {
        "global_priors_each_fixed_arm": 사전대조,
        "glim_xnor": {
            "auc": 평균(글몸auc), "delta": 평균(큰auc) - 평균(글몸auc),
            "ci95": 글몸CI,
        },
        "relation_derangements_each_fixed_arm": 관계대조,
        "source_derangement_shared_universe": {
            "auc": 평균(출발대조auc), "main_auc": 평균(공통큰auc),
            "delta": 평균(공통큰auc) - 평균(출발대조auc), "ci95": 출발CI,
        },
    }
    관문 = {
        "auc_absolute": 평균(큰auc) >= 0.60 and auc절대CI[0] > 0.0,
        "top1000": 평균(큰top1000) >= 2 * 평균(우연top1000) and top1000CI[0] > 0,
        "all_global_prior_arms_gap": all(항["passed"] for 항 in 사전대조.values()),
        "glim_xnor_gap": 대조평균["glim_xnor"]["delta"] >= 0.05 and 글몸CI[0] > 0,
        "all_relation_derangement_arms_gap": all(항["passed"] for 항 in 관계대조.values()),
        "source_derangement_gap": 대조평균["source_derangement_shared_universe"]["delta"] >= 0.05 and 출발CI[0] > 0,
        "scale_auc": 평균(큰auc) - 평균(작은auc) >= 0.02 and 규모CI[0] > 0,
        "both_segments_nonnegative": all(값 >= 0 for 값 in 구간규모차.values()),
        "common_support": 공통관문,
    }
    요약 = {
        "query_count": len(결과행),
        "auc": {"10MB": 평균(작은auc), "20MB": 평균(큰auc), "20MB_ci95_vs_0_5": auc절대CI, "delta": 평균(큰auc) - 평균(작은auc), "delta_ci95": 규모CI},
        "top1000": {"20MB_hit_rate": 평균(큰top1000), "random_expectation": 평균(우연top1000), "excess_ci95": top1000CI},
        "mrr_20MB": 평균([행["large"]["mrr"] for 행 in 결과행]),
        "top_hits_20MB": {f"top{k}": 평균([행["large"][f"top{k}"] for 행 in 결과행]) for k in (1, 10, 100)},
        "target_activation_rate_20MB": 실제발동률,
        "controls": 대조평균,
        "segment_scale_delta": 구간규모차,
        "common_support": 공통지원,
        "single_source_information_ceiling": 한낱말질의정보천장(
            [질의["source"] for 질의 in 질의들],
            [정답들[질의["query_id"]] for 질의 in 질의들],
        ),
    }
    판정 = 정식판정(요약, 관문)
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 현재코드해시,
        "card_sha256": 현재카드해시,
        "verdict": 판정,
        "configuration": {
            "corpus_bytes": {"10MB": 작은바이트, "20MB": 큰바이트},
            "vocabulary_width": 어휘폭,
            "queries_per_segment": 구간별질의수,
            "bridge_indegree_ceiling": 다리열상한,
            "bootstrap_repetitions": 붓스트랩횟수,
            "internal_deadline_seconds": 내부시한초,
            "backprop_used": False,
            "float_learning_used": False,
            "packed_xnor_executed": 0,
        },
        "asset_hashes": {
            "corpus_10MB": 실제10해시,
            "corpus_20MB": 실제20해시,
            "vocabulary": 실제어휘해시,
            "source_322A": 파일해시(원본경로),
            "graph_10MB_structural": 구조해시(작은그래프["csr"]),
            "graph_20MB_structural": 구조해시(큰그래프["csr"]),
        },
        "scan_audit": 훑기감사,
        "query_audit": 질의감사,
        "source_derangement_audit": 출발배선감사,
        "relation_derangement_audit": 관계배선감사,
        "activation_cost_audit": 발동비용감사,
        "metrics": 요약,
        "gates": 관문,
        "labels_loaded_after_label_free_activation": True,
        "performance_opened": True,
        "elapsed_seconds": time.perf_counter() - 시작시각,
        "claim_boundary": [
            "고정 3만 어휘 안의 출발낱말 조건부 미본관계 순위만 판정한다.",
            "통과해도 자유생성, 101 환류, 실행 packed-XNOR, 의미 100%를 증명하지 않는다.",
            "글몸 XNOR는 의미학습기가 아니라 형태닮음 대조군이다.",
        ],
    }
    원자JSON쓰기(결과경로, 결과)
    단계영수증("complete", verdict=판정, performance_opened=True)
    진행("VERDICT", verdict=판정, auc20=round(평균(큰auc), 6), elapsed=round(결과["elapsed_seconds"], 3))
    진행("RESULTS", path=결과경로)
    return 결과


def main():
    해석기 = argparse.ArgumentParser()
    방식 = 해석기.add_mutually_exclusive_group(required=True)
    방식.add_argument("--contract-scout", action="store_true", help="V5 새 자산과 512 가짜끝점 전체경로, 성능 미개봉")
    방식.add_argument("--smoke", action="store_true", help="정식 자료형 한 행 끝까지, 성능값 비공개")
    방식.add_argument("--run-performance", action="store_true", help="정식 512질의 성능점수 개봉")
    해석기.add_argument("--corpus", default=str(기본말뭉치))
    해석기.add_argument("--source-322a", default=str(기본322A))
    해석기.add_argument("--card", default=str(기본카드))
    해석기.add_argument("--output-dir", default=str(기본출력))
    인수 = 해석기.parse_args()
    try:
        실행(인수)
    except 내부시한초과 as 오류:
        진행("VERDICT", verdict=오류.영수증["verdict"], stage=오류.영수증["stage"], elapsed=round(오류.영수증["elapsed_seconds"], 3))


if __name__ == "__main__":
    main()
