#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 341A — 1GB와 2GB CCTC의 후보 없는 전체어휘 자연 미본 순위를 맞댄다."""

from __future__ import annotations

import argparse
import collections
from array import array
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_341A_2GB_OPEN_VOCAB_SCALE_PROMOTION_V1"
전체바이트 = 2_345_562_482
기존바이트 = 1_172_781_295
전체해시 = "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"
기존해시 = "7cdac3789c601da16d613b6999df7ca852e6aa261c43fc2df25afb20c00d54cf"
추가해시 = "e571a5f01af1e5f6c8b1aaceae8348e096be00b8aa5f62ecf9825090d529c688"
그래프2G해시 = "e063e7e5d7463afe41488bb797b8269c2daa05c5a9acb4fbf70b53a2bb9e4fcc"
어휘해시 = "2b06f501b5ed30bd6a4793004c36e3d922e39c4b75b1bda4b5f8234c5bc0d7b2"

어휘폭 = 30_000
다리열상한 = 3_000
구간별질의 = 256
공통우주하한 = 20_000
씨앗 = 341_001
뒤섞기씨앗들 = (341_101, 341_102, 341_103)


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={값[열쇠]}" for 열쇠 in sorted(값))
    print(f"[{표지}] {꼬리}", flush=True)


def 파일해시(경로: Path, 한도: int | None = None) -> str:
    해시 = hashlib.sha256()
    남음 = 한도
    with 경로.open("rb") as 손잡이:
        while True:
            크기 = 16 << 20 if 남음 is None else min(16 << 20, 남음)
            if 크기 <= 0:
                break
            조각 = 손잡이.read(크기)
            if not 조각:
                break
            해시.update(조각)
            if 남음 is not None:
                남음 -= len(조각)
    return 해시.hexdigest()


def 원자JSON쓰기(경로: Path, 내용: Any) -> str:
    경로.parent.mkdir(parents=True, exist_ok=True)
    원시 = (json.dumps(내용, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    임시 = 경로.with_name(경로.name + f".tmp.{os.getpid()}")
    try:
        with 임시.open("wb") as 손잡이:
            손잡이.write(원시)
            손잡이.flush()
            os.fsync(손잡이.fileno())
        os.replace(임시, 경로)
    finally:
        if 임시.exists():
            임시.unlink()
    return hashlib.sha256(원시).hexdigest()


def 한글낱말들(원시: bytes) -> list[str] | None:
    줄 = 원시.decode("utf-8", "ignore").strip()
    if len(줄) < 10:
        return None
    낱말들 = [
        "".join(글자 for 글자 in 토큰 if "가" <= 글자 <= "힣")
        for 토큰 in 줄.split()
    ]
    낱말들 = [낱말 for 낱말 in 낱말들 if 낱말]
    return 낱말들 if len(낱말들) >= 2 else None


def 정규해시(낱말들: list[str]) -> bytes:
    return hashlib.sha256(" ".join(낱말들).encode("utf-8")).digest()


def 시험접기(해시: bytes) -> bool:
    return int.from_bytes(해시[:8], "big") % 100 == 0


def q8로그2비(분자: int, 분모: int) -> int:
    if 분자 <= 분모 or 분모 <= 0:
        return 0
    값 = (분자 << 31) // 분모
    지수 = 값.bit_length() - 32
    값 >>= 지수
    소수 = 0
    for 자리 in range(8):
        값 = (값 * 값) >> 31
        if 값 >= (1 << 32):
            값 >>= 1
            소수 |= 1 << (7 - 자리)
    return 지수 * 256 + 소수


def 어휘읽기(
    경로: Path, 기대해시: str | None = 어휘해시
) -> tuple[list[str], list[str], dict[str, Any]]:
    if 기대해시 is not None and 파일해시(경로) != 기대해시:
        raise RuntimeError("322A 동결 어휘주소 SHA-256 불일치")
    with gzip.open(경로, "rt", encoding="utf-8") as 손잡이:
        자료 = json.load(손잡이)
    낱말들 = 자료.get("words", [])
    주소들 = 자료.get("address_hex", [])
    if len(낱말들) != 어휘폭 or len(주소들) != 어휘폭 or len(set(낱말들)) != 어휘폭:
        raise RuntimeError("동결 30,000 어휘 계약 불일치")
    주소충돌 = len(주소들) - len(set(주소들))
    길이오류 = 0
    for 낱말, 주소16 in zip(낱말들, 주소들):
        주소 = bytes.fromhex(주소16)
        if len(주소) < 3 or int.from_bytes(주소[:2], "little") != len(낱말):
            길이오류 += 1
    if 주소충돌 or 길이오류:
        raise RuntimeError("동결 GLIM 낱말주소 계약 불일치")
    return 낱말들, 주소들, {
        "words": len(낱말들), "address_collisions": 주소충돌, "length_errors": 길이오류
    }


def 말뭉치한통과(
    경로: Path,
    낱말번호: dict[str, int],
    최대바이트: int = 전체바이트,
    접두바이트: int = 기존바이트,
    해시강제: bool = True,
) -> dict[str, Any]:
    """1GB 학습쌍과 2GB 직접쌍집합, 시험문서를 한 번에 만든다."""
    기본쌍 = collections.Counter()
    전체직접쌍: set[int] = set()
    기본행 = np.zeros(어휘폭, dtype=np.int64)
    기본진입 = np.zeros(어휘폭, dtype=np.int64)
    전체빈도 = np.zeros(어휘폭, dtype=np.int64)
    기본전체 = 0
    시험문서: dict[str, list[tuple[str, list[int]]]] = {"기존": [], "추가": []}
    본문서: set[bytes] = set()
    전체해시기 = hashlib.sha256()
    기본해시기 = hashlib.sha256()
    추가해시기 = hashlib.sha256()
    읽은바이트 = 원시행 = 중복 = 0
    with 경로.open("rb") as 손잡이:
        while 읽은바이트 < 최대바이트:
            시작 = 읽은바이트
            원시 = 손잡이.readline()
            if not 원시:
                break
            if 시작 + len(원시) > 최대바이트:
                원시 = 원시[: 최대바이트 - 시작]
            읽은바이트 += len(원시)
            원시행 += 1
            전체해시기.update(원시)
            if 시작 < 접두바이트:
                자름 = min(len(원시), 접두바이트 - 시작)
                기본해시기.update(원시[:자름])
                if 자름 < len(원시):
                    추가해시기.update(원시[자름:])
            else:
                추가해시기.update(원시)
            낱말들 = 한글낱말들(원시)
            if 낱말들 is None:
                continue
            문서해시 = 정규해시(낱말들)
            if 문서해시 in 본문서:
                중복 += 1
                continue
            본문서.add(문서해시)
            번호열 = [낱말번호.get(낱말, -1) for 낱말 in 낱말들]
            if 시험접기(문서해시):
                구간 = "기존" if 시작 < 접두바이트 else "추가"
                시험문서[구간].append((문서해시.hex(), 번호열))
                continue
            유효번호 = [번호 for 번호 in 번호열 if 번호 >= 0]
            if 유효번호:
                np.add.at(전체빈도, 유효번호, 1)
            for 출발, 도착 in zip(번호열, 번호열[1:]):
                if 출발 < 0 or 도착 < 0:
                    continue
                열쇠 = 출발 * 어휘폭 + 도착
                전체직접쌍.add(열쇠)
                if 시작 < 접두바이트:
                    기본쌍[열쇠] += 1
                    기본행[출발] += 1
                    기본진입[도착] += 1
                    기본전체 += 1
            if 원시행 % 250_000 == 0:
                진행(
                    "SCAN", lines=원시행, bytes=읽은바이트,
                    base_pairs=len(기본쌍), full_seen=len(전체직접쌍),
                )
    감사 = {
        "raw_lines": 원시행,
        "unique_documents": len(본문서),
        "duplicates_removed": 중복,
        "bytes_read": 읽은바이트,
        "full_sha256": 전체해시기.hexdigest(),
        "base_sha256": 기본해시기.hexdigest(),
        "append_sha256": 추가해시기.hexdigest(),
        "base_unique_pairs": len(기본쌍),
        "full_seen_pairs": len(전체직접쌍),
        "test_documents": {구간: len(값) for 구간, 값 in 시험문서.items()},
    }
    if 해시강제 and (
        감사["full_sha256"] != 전체해시 or 감사["base_sha256"] != 기존해시
    ):
        raise RuntimeError("말뭉치 전체 또는 1GB 접두 SHA-256 불일치")
    if 해시강제 and 감사["append_sha256"] != 추가해시:
        raise RuntimeError("말뭉치 추가 1GB SHA-256 불일치")
    return {
        "base_pairs": 기본쌍, "base_row": 기본행, "base_in": 기본진입,
        "base_total": 기본전체, "full_seen": 전체직접쌍,
        "frequency": 전체빈도, "test_documents": 시험문서, "audit": 감사,
    }


def 희소그래프(쌍수, 행합, 진입합, 전체쌍: int, 표지: str) -> dict[str, Any]:
    출발들 = array("I")
    도착들 = array("I")
    값들 = array("I")
    for 열쇠, 생횟수 in 쌍수.items():
        출발, 도착 = divmod(int(열쇠), 어휘폭)
        값 = q8로그2비(int(생횟수) * int(전체쌍), int(행합[출발]) * int(진입합[도착]))
        if 값 > 0:
            출발들.append(출발)
            도착들.append(도착)
            값들.append(값)
    출발배열 = np.frombuffer(출발들, dtype=np.uint32).astype(np.int32)
    도착배열 = np.frombuffer(도착들, dtype=np.uint32).astype(np.int32)
    값배열 = np.frombuffer(값들, dtype=np.uint32).astype(np.int64)
    csr = sparse.coo_matrix(
        (값배열, (출발배열, 도착배열)), shape=(어휘폭, 어휘폭), dtype=np.int64
    ).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    csc = csr.tocsc()
    csc.sort_indices()
    진입차수 = np.diff(csc.indptr).astype(np.int64)
    적격 = (진입차수 > 0) & (진입차수 <= 다리열상한)
    최대행합 = int(np.max(np.asarray(csr.sum(axis=1), dtype=np.int64)))
    최대열합 = int(np.max(np.asarray(csr.sum(axis=0), dtype=np.int64)))
    진행(표지, positive_edges=csr.nnz, eligible=int(적격.sum()))
    return {
        "csr": csr, "csc": csc, "eligible": 적격,
        "max_row_sum": 최대행합, "max_column_sum": 최대열합,
    }


def 동결2G읽기(경로: Path, 기대해시: str | None = 그래프2G해시) -> dict[str, Any]:
    if 기대해시 is not None and 파일해시(경로) != 기대해시:
        raise RuntimeError("322A 동결 2GB CSR SHA-256 불일치")
    csr = sparse.load_npz(경로).astype(np.int64).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    if csr.shape != (어휘폭, 어휘폭) or np.any(csr.data <= 0):
        raise RuntimeError("동결 2GB CSR 자료형·양수 계약 불일치")
    csc = csr.tocsc()
    csc.sort_indices()
    진입차수 = np.diff(csc.indptr).astype(np.int64)
    적격 = (진입차수 > 0) & (진입차수 <= 다리열상한)
    최대행합 = int(np.max(np.asarray(csr.sum(axis=1), dtype=np.int64)))
    최대열합 = int(np.max(np.asarray(csr.sum(axis=0), dtype=np.int64)))
    진행("GRAPH-2G-LOAD", positive_edges=csr.nnz, eligible=int(적격.sum()))
    return {
        "csr": csr, "csc": csc, "eligible": 적격,
        "max_row_sum": 최대행합, "max_column_sum": 최대열합,
    }


def 공유상태(그래프: dict[str, Any], 출발: int) -> np.ndarray:
    csr, csc = 그래프["csr"], 그래프["csc"]
    왼쪽, 오른쪽 = int(csr.indptr[출발]), int(csr.indptr[출발 + 1])
    다리 = csr.indices[왼쪽:오른쪽]
    출발값 = csr.data[왼쪽:오른쪽]
    유지 = 그래프["eligible"][다리]
    다리, 출발값 = 다리[유지], 출발값[유지]
    상태상계 = (
        int(np.max(출발값)) * int(그래프["max_row_sum"])
        if len(출발값) else 0
    )
    if 상태상계 >= np.iinfo(np.int64).max:
        raise OverflowError(f"공유상태 int64 상계 초과: {상태상계}")
    상태 = np.zeros(어휘폭, dtype=np.int64)
    for 가운데, 값 in zip(다리, 출발값):
        왼쪽2, 오른쪽2 = int(csc.indptr[가운데]), int(csc.indptr[가운데 + 1])
        np.add.at(상태, csc.indices[왼쪽2:오른쪽2], int(값) * csc.data[왼쪽2:오른쪽2])
    상태[출발] = 0
    return 상태


def 상태전체점수(
    그래프: dict[str, Any], 상태: np.ndarray, 배선: np.ndarray | None = None
) -> np.ndarray:
    if 배선 is not None:
        상태 = 상태[배선]
    점수상계 = (
        int(np.max(상태)) * int(그래프["max_column_sum"])
        if len(상태) else 0
    )
    if 점수상계 >= np.iinfo(np.int64).max:
        raise OverflowError(f"전체점수 int64 상계 초과: {점수상계}")
    점수 = 상태.reshape(1, -1) @ 그래프["csr"]
    if sparse.issparse(점수):
        점수 = 점수.toarray()
    결과 = np.asarray(점수, dtype=np.int64).reshape(-1)
    if 결과.shape != (어휘폭,) or np.any(결과 < 0):
        raise RuntimeError("CCTC 점수 계약 불일치")
    return 결과


def 전체점수(그래프: dict[str, Any], 출발: int, 배선: np.ndarray | None = None) -> np.ndarray:
    return 상태전체점수(그래프, 공유상태(그래프, 출발), 배선)


def 상위32점수(
    그래프: dict[str, Any], 출발: int, 상태: np.ndarray | None = None
) -> np.ndarray:
    if 상태 is None:
        상태 = 공유상태(그래프, 출발)
    활성 = np.flatnonzero(상태 > 0)
    if len(활성) > 32:
        순서 = np.lexsort((활성, -상태[활성]))
        활성 = 활성[순서[:32]]
    결과 = np.zeros(어휘폭, dtype=np.int64)
    csr = 그래프["csr"]
    for 대여자 in 활성:
        왼쪽, 오른쪽 = int(csr.indptr[대여자]), int(csr.indptr[대여자 + 1])
        np.add.at(결과, csr.indices[왼쪽:오른쪽], csr.data[왼쪽:오른쪽])
    return 결과


def 칸값(값: int) -> int:
    return ((int(값) + 1).bit_length() - 1) // 2


def 관계뒤섞기(빈도: np.ndarray, 그래프: dict[str, Any], 씨앗값: int):
    csr, csc = 그래프["csr"], 그래프["csc"]
    진입 = np.diff(csc.indptr)
    진출 = np.diff(csr.indptr)
    칸들: dict[tuple[int, int, int], list[int]] = collections.defaultdict(list)
    for 번호 in range(어휘폭):
        칸들[(칸값(빈도[번호]), 칸값(진입[번호]), 칸값(진출[번호]))].append(번호)
    배선 = np.arange(어휘폭, dtype=np.int32)
    난수 = random.Random(씨앗값)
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
    return 배선, {"seed": 씨앗값, "bins": len(칸들), "singletons": 외톨이, "fixed_points": 고정점}


def 평가우주(출발: int, 직접쌍: set[int]) -> np.ndarray:
    번호 = np.arange(어휘폭, dtype=np.int64)
    우주 = np.ones(어휘폭, dtype=bool)
    우주[출발] = False
    for 도착 in 번호:
        값 = int(도착)
        if 출발 * 어휘폭 + 값 in 직접쌍 or 값 * 어휘폭 + 출발 in 직접쌍:
            우주[값] = False
    return 우주


def 질의만들기(
    시험문서: dict[str, list[tuple[str, list[int]]]],
    직접쌍: set[int], 그래프1: dict[str, Any], 그래프2: dict[str, Any],
    구간목표: int = 구간별질의,
) -> tuple[
    list[dict[str, Any]], dict[str, Any],
    dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
]:
    질의 = []
    제외 = collections.Counter()
    발동캐시: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    우주캐시: dict[int, np.ndarray] = {}
    for 구간 in ("기존", "추가"):
        뽑음 = 0
        for 문서해시, 번호열 in sorted(시험문서[구간], key=lambda x: x[0]):
            후보 = []
            해시바이트 = bytes.fromhex(문서해시)
            for 위치, (출발, 표적) in enumerate(zip(번호열, 번호열[1:])):
                if 출발 < 0 or 표적 < 0 or 출발 == 표적:
                    continue
                if 출발 * 어휘폭 + 표적 in 직접쌍 or 표적 * 어휘폭 + 출발 in 직접쌍:
                    제외["direct_pair"] += 1
                    continue
                if 그래프1["csr"].indptr[출발] == 그래프1["csr"].indptr[출발 + 1]:
                    제외["base_source_empty"] += 1
                    continue
                위치해시 = hashlib.sha256(
                    해시바이트 + b"|341A|" + str(위치).encode("ascii")
                ).digest()
                후보.append((위치해시, 위치, int(출발), int(표적)))
            if not 후보:
                continue
            _해시, 위치, 출발, 표적 = min(후보, key=lambda x: x[0])
            if 출발 not in 발동캐시:
                상태1 = 공유상태(그래프1, 출발)
                상태2 = 공유상태(그래프2, 출발)
                발동캐시[출발] = (
                    상태전체점수(그래프1, 상태1),
                    상태전체점수(그래프2, 상태2),
                    상태2,
                )
            점수1, 점수2, _상태2 = 발동캐시[출발]
            if not bool(np.any(점수1 > 0) and np.any(점수2 > 0)):
                제외["source_inactive"] += 1
                continue
            if 출발 not in 우주캐시:
                우주캐시[출발] = 평가우주(출발, 직접쌍)
            우주 = 우주캐시[출발]
            if int(np.count_nonzero(우주)) < 공통우주하한 or not bool(우주[표적]):
                제외["universe"] += 1
                continue
            질의.append({
                "query_id": len(질의), "segment": 구간, "doc_hash": 문서해시,
                "position": 위치, "source": 출발, "target": 표적,
                "universe": 우주.copy(), "universe_size": int(np.count_nonzero(우주)),
            })
            뽑음 += 1
            if 뽑음 == 구간목표:
                break
        if 뽑음 != 구간목표:
            raise RuntimeError(f"{구간} 질의수율 {뽑음}/{구간목표}")
    return 질의, {
        "exclusions": dict(제외), "activation_cache": len(발동캐시),
        "universe_cache": len(우주캐시),
    }, 발동캐시


def 한질의지표(점수: np.ndarray, 정답: int, 우주: np.ndarray) -> dict[str, Any]:
    if not bool(우주[정답]):
        raise RuntimeError("정답이 우주 밖")
    정답값 = int(점수[정답])
    비교 = 점수[우주]
    작음 = int(np.count_nonzero(비교 < 정답값))
    큼 = int(np.count_nonzero(비교 > 정답값))
    같음 = int(np.count_nonzero(비교 == 정답값))
    음성수 = len(비교) - 1
    AUC = (작음 + 0.5 * (같음 - 1)) / 음성수
    기대적중 = {문턱: float(np.clip((문턱 - 큼) / 같음, 0.0, 1.0)) for 문턱 in (1, 10, 100, 1_000)}
    return {
        "auc": float(AUC), "top1": 기대적중[1], "top10": 기대적중[10],
        "top100": 기대적중[100], "top1000": 기대적중[1_000],
        "target_positive": int(정답값 > 0), "target_score": 정답값,
    }


def 붓스트랩차이(왼쪽: list[float], 오른쪽: list[float], 반복: int = 5_000):
    차이 = np.asarray(왼쪽, dtype=np.float64) - np.asarray(오른쪽, dtype=np.float64)
    난수 = np.random.default_rng(341_901)
    표본 = np.empty(반복, dtype=np.float64)
    for i in range(반복):
        번호 = 난수.integers(0, len(차이), size=len(차이))
        표본[i] = float(np.mean(차이[번호]))
    return [float(np.quantile(표본, 0.025)), float(np.quantile(표본, 0.975))]


def 느린점수(그래프: dict[str, Any], 출발: int, 배선: np.ndarray | None = None) -> np.ndarray:
    상태 = 공유상태(그래프, 출발)
    csc = 그래프["csc"]
    결과 = np.zeros(어휘폭, dtype=np.int64)
    for 도착 in range(어휘폭):
        왼쪽, 오른쪽 = int(csc.indptr[도착]), int(csc.indptr[도착 + 1])
        대여자 = csc.indices[왼쪽:오른쪽]
        읽기 = 대여자 if 배선 is None else 배선[대여자]
        결과[도착] = int(np.dot(상태[읽기], csc.data[왼쪽:오른쪽]))
    return 결과


def 로컬사전점검() -> int:
    """실제 CSR·어휘·말뭉치 자료형으로 표지를 열지 않고 종단 배선을 검사한다."""
    시작 = time.perf_counter()
    작업공간 = Path(__file__).resolve().parent
    말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
    자산폴더 = 작업공간 / "_glim3_322a_local"
    그래프경로 = 자산폴더 / "glim3_322a_cctc_2g_csr.npz"
    어휘경로 = 자산폴더 / "glim3_322a_vocabulary_addresses.json.gz"
    for 경로 in (말뭉치, 그래프경로, 어휘경로):
        if not 경로.is_file():
            raise FileNotFoundError(경로)
    낱말들, _주소들, 주소감사 = 어휘읽기(어휘경로, 기대해시=None)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    그래프2 = 동결2G읽기(그래프경로, 기대해시=None)
    자료 = 말뭉치한통과(
        말뭉치, 낱말번호, 최대바이트=20_000_000, 접두바이트=10_000_000,
        해시강제=False,
    )
    그래프1 = 희소그래프(
        자료["base_pairs"], 자료["base_row"], 자료["base_in"],
        자료["base_total"], "PREFLIGHT-GRAPH-1",
    )
    배선, 배선감사 = 관계뒤섞기(자료["frequency"], 그래프2, 뒤섞기씨앗들[0])
    질의들, 질의감사, 점수캐시 = 질의만들기(
        자료["test_documents"], 자료["full_seen"], 그래프1, 그래프2,
        구간목표=2,
    )
    참조 = []
    for 번호, 질의 in enumerate(질의들):
        출발 = 질의["source"]
        빠른1, 빠른2, 상태2 = 점수캐시[출발]
        빠른뒤 = 상태전체점수(그래프2, 상태2, 배선)
        위32 = 상위32점수(그래프2, 출발, 상태2)
        참조.append({
            "query": 번호,
            "base_exact": bool(np.array_equal(빠른1, 느린점수(그래프1, 출발))),
            "full_exact": bool(np.array_equal(빠른2, 느린점수(그래프2, 출발))),
            "deranged_exact": bool(np.array_equal(빠른뒤, 느린점수(그래프2, 출발, 배선))),
            "top32_nonnegative": bool(np.all(위32 >= 0)),
            "universe_size": 질의["universe_size"],
        })
    관문 = {
        "actual_types_loaded": True,
        "queries_4_two_per_segment": len(질의들) == 4,
        "all_universes_ge_20000": all(q["universe_size"] >= 20_000 for q in 질의들),
        "all_integer_references_exact": all(
            all(행[k] for k in ("base_exact", "full_exact", "deranged_exact", "top32_nonnegative"))
            for 행 in 참조
        ),
        "no_performance_metric_opened": True,
    }
    판정 = "GLIM3_341A_ACTUAL_TYPE_PREFLIGHT_PASS" if all(관문.values()) else "GLIM3_341A_ACTUAL_TYPE_PREFLIGHT_FAIL"
    결과 = {
        "verdict": 판정,
        "code_version": 코드버전,
        "performance_opened": False,
        "bytes_read": 자료["audit"]["bytes_read"],
        "address_audit": 주소감사,
        "query_audit": 질의감사,
        "derangement_audit": 배선감사,
        "numeric_audit": {
            "base_max_row_sum": 그래프1["max_row_sum"],
            "base_max_column_sum": 그래프1["max_column_sum"],
            "full_max_row_sum": 그래프2["max_row_sum"],
            "full_max_column_sum": 그래프2["max_column_sum"],
            "int64_guards_executed": True,
        },
        "reference_audit": 참조,
        "gates": 관문,
        "elapsed_seconds": time.perf_counter() - 시작,
    }
    출력 = 작업공간 / "_glim3_341a_local" / "glim3_341a_actual_type_preflight.json"
    결과["result_sha256"] = 원자JSON쓰기(출력, 결과)
    진행("VERDICT", verdict=판정, elapsed=f"{결과['elapsed_seconds']:.2f}", path=출력)
    return 0 if 판정.endswith("PASS") else 2


def 인수읽기() -> argparse.Namespace:
    파서 = argparse.ArgumentParser(add_help=True)
    파서.add_argument("--local-preflight", action="store_true")
    인수, _알수없음 = 파서.parse_known_args()
    return 인수


def main() -> int:
    인수 = 인수읽기()
    if 인수.local_preflight:
        return 로컬사전점검()
    시작시각 = time.perf_counter()
    if "google.colab" in sys.modules:
        from google.colab import drive

        drive.mount("/content/drive")
    말뭉치 = Path("/content/drive/MyDrive/korean_corpus2.txt")
    자산폴더 = Path("/content/drive/MyDrive/GLIM3_322A")
    출력폴더 = Path("/content/drive/MyDrive/GLIM3_341A")
    출력폴더.mkdir(parents=True, exist_ok=True)
    그래프경로 = 자산폴더 / "glim3_322a_cctc_2g_csr.npz"
    어휘경로 = 자산폴더 / "glim3_322a_vocabulary_addresses.json.gz"
    for 경로 in (말뭉치, 그래프경로, 어휘경로):
        if not 경로.is_file():
            raise FileNotFoundError(경로)

    낱말들, _주소들, 주소감사 = 어휘읽기(어휘경로)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    그래프2 = 동결2G읽기(그래프경로)
    자료 = 말뭉치한통과(말뭉치, 낱말번호)
    그래프1 = 희소그래프(
        자료["base_pairs"], 자료["base_row"], 자료["base_in"], 자료["base_total"], "GRAPH-1G"
    )
    del 자료["base_pairs"]

    배선들, 배선감사 = [], []
    for 씨앗값 in 뒤섞기씨앗들:
        배선, 감사 = 관계뒤섞기(자료["frequency"], 그래프2, 씨앗값)
        배선들.append(배선)
        배선감사.append(감사)
    질의들, 질의감사, 점수캐시 = 질의만들기(
        자료["test_documents"], 자료["full_seen"], 그래프1, 그래프2
    )
    if len(질의들) != 512 or len({q["doc_hash"] for q in 질의들}) != 512:
        raise RuntimeError("512개 문서독립 질의계약 실패")

    이름들 = ["1GB", "2GB", "2GB상위32", "뒤섞기1", "뒤섞기2", "뒤섞기3"]
    지표 = {이름: collections.defaultdict(list) for 이름 in 이름들}
    구간차이 = {"기존": [], "추가": []}
    참조일치 = []
    for 번호, 질의 in enumerate(질의들):
        출발, 정답, 우주 = 질의["source"], 질의["target"], 질의["universe"]
        점수1, 점수2, 상태2 = 점수캐시[출발]
        점수들 = {
            "1GB": 점수1,
            "2GB": 점수2,
            "2GB상위32": 상위32점수(그래프2, 출발, 상태2),
        }
        for i, 배선 in enumerate(배선들):
            점수들[f"뒤섞기{i + 1}"] = 상태전체점수(그래프2, 상태2, 배선)
        if 번호 < 4:
            참조일치.append({
                "query": 번호,
                "1GB": bool(np.array_equal(점수들["1GB"], 느린점수(그래프1, 출발))),
                "2GB": bool(np.array_equal(점수들["2GB"], 느린점수(그래프2, 출발))),
                "deranged1": bool(np.array_equal(점수들["뒤섞기1"], 느린점수(그래프2, 출발, 배선들[0]))),
            })
            if 번호 == 3 and not all(
                all(행[열쇠] for 열쇠 in ("1GB", "2GB", "deranged1"))
                for 행 in 참조일치
            ):
                raise RuntimeError("첫 네 질의 느린 정수참조 불일치 — 공식 성능 중지")
        행지표 = {}
        for 이름, 점수 in 점수들.items():
            값 = 한질의지표(점수, 정답, 우주)
            행지표[이름] = 값
            for 열쇠, 수치 in 값.items():
                지표[이름][열쇠].append(float(수치))
        구간차이[질의["segment"]].append(행지표["2GB"]["auc"] - 행지표["1GB"]["auc"])
        if (번호 + 1) % 32 == 0:
            진행("EVAL", rows=번호 + 1, total=len(질의들))

    평균 = {
        이름: {열쇠: float(np.mean(값)) for 열쇠, 값 in 열들.items()}
        for 이름, 열들 in 지표.items()
    }
    최강뒤섞기 = max((평균[f"뒤섞기{i + 1}"]["auc"], f"뒤섞기{i + 1}") for i in range(3))[1]
    규모구간 = 붓스트랩차이(지표["2GB"]["auc"], 지표["1GB"]["auc"])
    대조구간 = 붓스트랩차이(지표["2GB"]["auc"], 지표[최강뒤섞기]["auc"])
    관문 = {
        "G1_contract_512_no_leak": len(질의들) == 512,
        "G2_reference_exact": all(all(x[k] for k in ("1GB", "2GB", "deranged1")) for x in 참조일치),
        "G3_2gb_auc_ge_090": 평균["2GB"]["auc"] >= 0.90,
        "G4_2gb_minus_1gb_ge_003": 평균["2GB"]["auc"] - 평균["1GB"]["auc"] >= 0.03,
        "G5_scale_ci_lower_gt_0": 규모구간[0] > 0,
        "G6_no_segment_retreat": all(np.mean(값) >= 0 for 값 in 구간차이.values()),
        "G7_2gb_minus_control_ge_005": 평균["2GB"]["auc"] - 평균[최강뒤섞기]["auc"] >= 0.05,
        "G8_control_ci_lower_gt_0": 대조구간[0] > 0,
        "G9_target_positive_ge_099": 평균["2GB"]["target_positive"] >= 0.99,
        "G10_top1000_ge_060": 평균["2GB"]["top1000"] >= 0.60,
        "G11_top100_ge_030": 평균["2GB"]["top100"] >= 0.30,
    }
    판정 = "GLIM3_341A_2GB_OPEN_VOCAB_SCALE_PASS" if all(관문.values()) else "GLIM3_341A_2GB_OPEN_VOCAB_SCALE_FAIL"
    원천이름 = globals().get("__file__")
    원천해시 = (
        파일해시(Path(원천이름))
        if 원천이름 and Path(원천이름).is_file()
        else "COLAB_CELL_INLINE"
    )
    결과 = {
        "verdict": 판정,
        "code_version": 코드버전,
        "configuration": {
            "vocabulary": 어휘폭, "queries": len(질의들), "base_bytes": 기존바이트,
            "full_bytes": 전체바이트, "backprop_used": False, "float_learning_used": False,
            "packed_xnor_executed": 0, "gpu_used_for_learning": False,
        },
        "address_audit": 주소감사,
        "scan_audit": 자료["audit"],
        "query_audit": 질의감사,
        "derangement_audits": 배선감사,
        "numeric_audit": {
            "base_max_row_sum": 그래프1["max_row_sum"],
            "base_max_column_sum": 그래프1["max_column_sum"],
            "full_max_row_sum": 그래프2["max_row_sum"],
            "full_max_column_sum": 그래프2["max_column_sum"],
            "int64_guards_executed": True,
        },
        "means": 평균,
        "delta": {
            "2gb_minus_1gb_auc": 평균["2GB"]["auc"] - 평균["1GB"]["auc"],
            "2gb_minus_top32_auc": 평균["2GB"]["auc"] - 평균["2GB상위32"]["auc"],
            "2gb_minus_strongest_deranged_auc": 평균["2GB"]["auc"] - 평균[최강뒤섞기]["auc"],
            "segment_2gb_minus_1gb": {구간: float(np.mean(값)) for 구간, 값 in 구간차이.items()},
        },
        "bootstrap": {"scale_auc": 규모구간, "control_auc": 대조구간},
        "strongest_deranged": 최강뒤섞기,
        "reference_audit": 참조일치,
        "gates": 관문,
        "elapsed_seconds": time.perf_counter() - 시작시각,
        "provenance": {
            "corpus": str(말뭉치), "graph2g": str(그래프경로), "vocabulary": str(어휘경로),
            "source_sha256": 원천해시,
        },
        "claim_boundary": [
            "2GB 자료규모의 후보 없는 자연 엄격미본 관계순위만 판정한다.",
            "자유생성·역할결속·packed-XNOR 실행·글림 소리비트 의미우월은 판정하지 않는다.",
            "GLIM58은 가역 낱말주소이고 의미값은 코퍼스 낱말연결에서 학습됐다.",
        ],
    }
    결과경로 = 출력폴더 / "glim3_341a_2gb_open_vocab_scale_results.json"
    결과["result_sha256"] = 원자JSON쓰기(결과경로, 결과)
    진행(
        "VERDICT", verdict=판정, auc_1g=f"{평균['1GB']['auc']:.6f}",
        auc_2g=f"{평균['2GB']['auc']:.6f}", delta=f"{결과['delta']['2gb_minus_1gb_auc']:.6f}",
        elapsed=f"{결과['elapsed_seconds']:.2f}", path=결과경로,
    )
    return 0 if 판정.endswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
