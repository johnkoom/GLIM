#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 355P — 거리맞춤 상호정보 방아쇠 1% 자연 직접판.

외부 사전학습·임베딩·전역 역전파 없이, GLIM58 가역 낱말주소가 최근 문맥을
흐를 때 거리별 정수 상호정보 행을 더해 실제 다음 낱말을 순위화한다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_355P_DISTANCE_MI_TRIGGER_DIRECT_V1"
어휘폭 = 30_000
직접바이트 = 20_000_000
연기바이트 = 2_000_000
기존경계 = 10_000_000
문맥창 = 10
최소지지 = 3
구간질의목표 = 128
구간질의하한 = 100
연기질의수 = 8
평가우주하한 = 20_000
다리열상한 = 3_000
붓스트랩횟수 = 3_000
뒤섞기씨앗들 = (355_201, 355_202, 355_203)
붓스트랩씨앗 = 355_701

기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본출력 = Path("_glim3_355p_local")
카드이름 = "GLIM3_355P_거리맞춤상호정보방아쇠_직접판카드.md"
기반322이름 = "GLIM3_322A_1G대2G_코랩복붙용_풀코드.py"
기반334이름 = "GLIM3_334P_후보없는_전체어휘_미본관계순위.py"


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(4 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 원자JSON쓰기(경로: Path, 내용) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_name(경로.name + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(임시, 경로)


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise ImportError(경로)
    모듈 = importlib.util.module_from_spec(명세)
    명세.loader.exec_module(모듈)
    return 모듈


def 현재경로들(args):
    작업공간 = Path(__file__).resolve().parent
    출력 = Path(args.output_dir).resolve()
    return {
        "workspace": 작업공간,
        "code": Path(__file__).resolve(),
        "card": 작업공간 / 카드이름,
        "base322": 작업공간 / 기반322이름,
        "base334": 작업공간 / 기반334이름,
        "output": 출력,
        "smoke": 출력 / "glim3_355p_pipeline_smoke_results.json",
        "direct": 출력 / "glim3_355p_distance_mi_trigger_direct_results.json",
    }


def 접기(문서해시: bytes) -> int:
    return int.from_bytes(문서해시[:8], "big") % 100


def 칸값(값: int) -> int:
    return int(값).bit_length()


def 어휘고정(말뭉치: Path, m334):
    빈도 = collections.Counter()
    본문서 = set()
    읽은바이트 = 원시행 = 중복 = 학습문서 = 보류0 = 보류1 = 0
    with 말뭉치.open("rb") as 손잡이:
        while 읽은바이트 < 직접바이트:
            시작 = 읽은바이트
            원시 = 손잡이.readline()
            if not 원시:
                break
            끝 = 시작 + len(원시)
            if 끝 > 직접바이트:
                break
            읽은바이트 = 끝
            원시행 += 1
            해석 = m334.한글낱말들과위치(원시)
            if 해석 is None:
                continue
            낱말들, _위치 = 해석
            문서해시 = m334.정규해시(낱말들)
            if 문서해시 in 본문서:
                중복 += 1
                continue
            본문서.add(문서해시)
            번호 = 접기(문서해시)
            if 번호 == 0:
                보류0 += 1
                continue
            if 번호 == 1:
                보류1 += 1
                continue
            빈도.update(낱말들)
            학습문서 += 1
    정렬 = sorted(빈도.items(), key=lambda 항: (-항[1], 항[0]))
    if len(정렬) < 어휘폭:
        raise RuntimeError(f"학습어휘 부족: {len(정렬):,} < {어휘폭:,}")
    낱말들 = [낱말 for 낱말, _횟수 in 정렬[:어휘폭]]
    return 낱말들, {
        "raw_lines": 원시행,
        "bytes_read": 읽은바이트,
        "duplicates_removed": 중복,
        "training_documents": 학습문서,
        "reserved_fold0_documents": 보류0,
        "test_fold1_documents": 보류1,
        "unique_training_words": len(정렬),
    }


def 글림주소감사(낱말들, m322):
    주소들 = []
    왕복오류 = 0
    for 낱말 in 낱말들:
        주소 = m322.낱말주소(낱말)
        주소들.append(주소)
        for 글자 in 낱말:
            비트 = m322.glim.encode_syllable(글자)
            if 비트 is None or m322.glim.decode_syllable(비트) != 글자:
                왕복오류 += 1
    주소해시 = hashlib.sha256()
    for 주소 in 주소들:
        주소해시.update(len(주소).to_bytes(4, "little"))
        주소해시.update(주소)
    return 주소들, {
        "vocabulary_size": len(주소들),
        "address_collisions": len(주소들) - len(set(주소들)),
        "syllable_roundtrip_errors": 왕복오류,
        "ordered_address_sha256": 주소해시.hexdigest(),
        "bits_per_syllable": 58,
    }


def 자료스캔(말뭉치: Path, 바이트한계: int, 낱말번호, m334):
    학습문서들 = []
    시험문서들 = []
    빈도 = np.zeros(어휘폭, dtype=np.int64)
    문서빈도 = np.zeros(어휘폭, dtype=np.int64)
    본문서 = set()
    읽은바이트 = 원시행 = 중복 = 보류0 = 0
    with 말뭉치.open("rb") as 손잡이:
        while 읽은바이트 < 바이트한계:
            시작 = 읽은바이트
            원시 = 손잡이.readline()
            if not 원시:
                break
            끝 = 시작 + len(원시)
            if 끝 > 바이트한계:
                break
            읽은바이트 = 끝
            원시행 += 1
            해석 = m334.한글낱말들과위치(원시)
            if 해석 is None:
                continue
            낱말들, _위치 = 해석
            문서해시 = m334.정규해시(낱말들)
            if 문서해시 in 본문서:
                중복 += 1
                continue
            본문서.add(문서해시)
            번호열 = np.asarray([낱말번호.get(낱말, -1) for 낱말 in 낱말들], dtype=np.int32)
            번호 = 접기(문서해시)
            if 번호 == 0:
                보류0 += 1
                continue
            if 번호 == 1:
                시험문서들.append({
                    "doc_hash": 문서해시.hex(),
                    "segment": "기존" if 끝 <= min(기존경계, 바이트한계) else "추가",
                    "ids": 번호열,
                })
                continue
            학습문서들.append(번호열)
            유효 = 번호열[번호열 >= 0]
            if 유효.size:
                np.add.at(빈도, 유효, 1)
                np.add.at(문서빈도, np.unique(유효), 1)
    return {
        "train_docs": 학습문서들,
        "test_docs": 시험문서들,
        "frequency": 빈도,
        "document_frequency": 문서빈도,
        "audit": {
            "raw_lines": 원시행,
            "bytes_read": 읽은바이트,
            "duplicates_removed": 중복,
            "unique_documents": len(본문서),
            "training_documents": len(학습문서들),
            "test_fold1_documents": len(시험문서들),
            "reserved_fold0_documents": 보류0,
        },
    }


def 거리쌍수(학습문서들, 거리: int):
    조각들 = []
    전체 = 0
    for 번호열 in 학습문서들:
        if len(번호열) <= 거리:
            continue
        출발 = 번호열[:-거리]
        도착 = 번호열[거리:]
        유지 = (출발 >= 0) & (도착 >= 0)
        if not np.any(유지):
            continue
        열쇠 = 출발[유지].astype(np.uint64) * np.uint64(어휘폭)
        열쇠 += 도착[유지].astype(np.uint64)
        조각들.append(열쇠)
        전체 += int(len(열쇠))
    if not 조각들:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.int64), 0
    모두 = np.concatenate(조각들)
    열쇠, 횟수 = np.unique(모두, return_counts=True)
    return 열쇠, 횟수.astype(np.int64), 전체


def 희소공기초과장(열쇠, 횟수, 전체쌍: int, 최소횟수: int, m322):
    if len(열쇠) == 0:
        빈 = sparse.csr_matrix((어휘폭, 어휘폭), dtype=np.int64)
        return {
            "csr": 빈, "csc": 빈.tocsc(), "eligible": np.zeros(어휘폭, dtype=bool),
            "row_count": np.zeros(어휘폭, dtype=np.int64),
            "row_weight": np.zeros(어휘폭, dtype=np.int64),
            "raw_pairs": 0, "positive_edges": 0, "total_pairs": 0,
        }
    출발 = (열쇠 // np.uint64(어휘폭)).astype(np.int32)
    도착 = (열쇠 % np.uint64(어휘폭)).astype(np.int32)
    행합 = np.zeros(어휘폭, dtype=np.int64)
    열합 = np.zeros(어휘폭, dtype=np.int64)
    np.add.at(행합, 출발, 횟수)
    np.add.at(열합, 도착, 횟수)
    지지 = 횟수 >= int(최소횟수)
    분자 = 횟수 * np.int64(전체쌍)
    분모 = 행합[출발] * 열합[도착]
    유지 = 지지 & (분자 > 분모) & (분모 > 0)
    출발2 = 출발[유지]
    도착2 = 도착[유지]
    값 = np.fromiter(
        (m322.q8_log2_ratio(int(분자값), int(분모값)) for 분자값, 분모값 in zip(분자[유지], 분모[유지])),
        dtype=np.int64,
        count=int(np.count_nonzero(유지)),
    )
    양수 = 값 > 0
    csr = sparse.coo_matrix(
        (값[양수], (출발2[양수], 도착2[양수])),
        shape=(어휘폭, 어휘폭), dtype=np.int64,
    ).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    csc = csr.tocsc()
    csc.sort_indices()
    입력차수 = np.diff(csc.indptr).astype(np.int64)
    행차수 = np.diff(csr.indptr).astype(np.int64)
    행가중 = np.asarray(csr.sum(axis=1), dtype=np.int64).reshape(-1)
    return {
        "csr": csr,
        "csc": csc,
        "eligible": (입력차수 > 0) & (입력차수 <= 다리열상한),
        "row_count": 행차수,
        "row_weight": 행가중,
        "raw_pairs": int(len(열쇠)),
        "positive_edges": int(csr.nnz),
        "total_pairs": int(전체쌍),
    }


def 원시연접장(열쇠):
    출발 = (열쇠 // np.uint64(어휘폭)).astype(np.int32)
    도착 = (열쇠 % np.uint64(어휘폭)).astype(np.int32)
    값 = np.ones(len(열쇠), dtype=np.uint8)
    csr = sparse.coo_matrix((값, (출발, 도착)), shape=(어휘폭, 어휘폭), dtype=np.uint8).tocsr()
    csr.sum_duplicates()
    if csr.nnz:
        csr.data[:] = 1
    csr.sort_indices()
    csc = csr.tocsc()
    csc.sort_indices()
    return csr, csc


def 포함(정렬열쇠, 열쇠: int) -> bool:
    자리 = int(np.searchsorted(정렬열쇠, np.uint64(열쇠)))
    return 자리 < len(정렬열쇠) and int(정렬열쇠[자리]) == int(열쇠)


def 평가우주(출발: int, 원시csr, 원시csc):
    우주 = np.ones(어휘폭, dtype=bool)
    우주[출발] = False
    왼쪽, 오른쪽 = 원시csr.indptr[출발], 원시csr.indptr[출발 + 1]
    우주[원시csr.indices[왼쪽:오른쪽]] = False
    왼쪽, 오른쪽 = 원시csc.indptr[출발], 원시csc.indptr[출발 + 1]
    우주[원시csc.indices[왼쪽:오른쪽]] = False
    return 우주


def 질의고정(시험문서들, 연접열쇠, 원시csr, 원시csc, 연기: bool):
    문서후보 = []
    for 문서 in 시험문서들:
        번호열 = 문서["ids"]
        적격 = []
        for 위치 in range(1, len(번호열)):
            표적 = int(번호열[위치])
            출발 = int(번호열[위치 - 1])
            if 표적 < 0 or 출발 < 0 or 표적 == 출발:
                continue
            문맥 = []
            for 거리 in range(1, min(문맥창, 위치) + 1):
                낱말 = int(번호열[위치 - 거리])
                if 낱말 >= 0:
                    문맥.append((거리, 낱말))
            if len(문맥) < 4:
                continue
            정방 = 출발 * 어휘폭 + 표적
            역방 = 표적 * 어휘폭 + 출발
            if 포함(연접열쇠, 정방) or 포함(연접열쇠, 역방):
                continue
            우주 = 평가우주(출발, 원시csr, 원시csc)
            if not bool(우주[표적]) or int(np.count_nonzero(우주)) < 평가우주하한:
                continue
            위치해시 = hashlib.sha256(
                b"355P|" + bytes.fromhex(문서["doc_hash"]) + b"|" + str(위치).encode("ascii")
            ).hexdigest()
            적격.append((위치해시, 위치, 출발, 표적, 문맥, int(np.count_nonzero(우주))))
        if 적격:
            문서후보.append((문서["segment"], 문서["doc_hash"], min(적격, key=lambda 행: 행[0])))

    문서후보.sort(key=lambda 행: hashlib.sha256((행[1] + "|355P-DOC").encode("ascii")).hexdigest())
    선택 = []
    쓴쌍 = set()
    구간수 = collections.Counter()
    목표 = 연기질의수 if 연기 else 구간질의목표 * 2
    for 구간, 문서해시, 행 in 문서후보:
        _해시, 위치, 출발, 표적, 문맥, 우주크기 = 행
        쌍 = (출발, 표적)
        if 쌍 in 쓴쌍:
            continue
        if not 연기 and 구간수[구간] >= 구간질의목표:
            continue
        쓴쌍.add(쌍)
        선택.append({
            "query_id": len(선택), "segment": 구간, "doc_hash": 문서해시,
            "position": 위치, "source": 출발, "target": 표적,
            "context": [[int(거리), int(낱말)] for 거리, 낱말 in 문맥],
            "universe_size": 우주크기,
        })
        구간수[구간] += 1
        if len(선택) >= 목표:
            break
    return 선택, {"eligible_documents": len(문서후보), "selected_by_segment": dict(구간수)}


def 행뒤섞기(장들, 빈도, 씨앗: int):
    결과 = [np.arange(어휘폭, dtype=np.int32) for _ in range(문맥창 + 1)]
    감사 = []
    난수 = random.Random(씨앗)
    for 거리 in range(1, 문맥창 + 1):
        장 = 장들[거리]
        칸들 = collections.defaultdict(list)
        for 낱말 in np.flatnonzero(장["row_count"] > 0):
            낱말 = int(낱말)
            열쇠 = (칸값(빈도[낱말]), 칸값(장["row_count"][낱말]), 칸값(장["row_weight"][낱말]))
            칸들[열쇠].append(낱말)
        외톨이 = 0
        for 구성원 in 칸들.values():
            if len(구성원) < 2:
                외톨이 += 1
                continue
            순환 = 구성원[:]
            난수.shuffle(순환)
            for 자리, 원래 in enumerate(순환):
                결과[거리][원래] = 순환[(자리 + 1) % len(순환)]
        if len(np.unique(결과[거리])) != 어휘폭:
            raise RuntimeError("행뒤섞기가 전단사 순열이 아니다")
        감사.append({
            "distance": 거리, "bins": len(칸들), "singletons": 외톨이,
            "fixed_points": int(np.count_nonzero(결과[거리] == np.arange(어휘폭))),
        })
    return 결과, 감사


def 단항점수(빈도, m322):
    return np.fromiter(
        (m322.q8_log2_ratio(int(값) + 1, 1) for 값 in 빈도),
        dtype=np.int64, count=어휘폭,
    )


def 방아쇠점수(문맥, 장들, 단항, 배선들=None):
    점수 = 단항.copy()
    for 거리, 낱말 in 문맥:
        거리 = int(거리)
        낱말 = int(낱말)
        if 배선들 is not None:
            낱말 = int(배선들[거리][낱말])
        csr = 장들[거리]["csr"]
        왼쪽, 오른쪽 = csr.indptr[낱말], csr.indptr[낱말 + 1]
        점수[csr.indices[왼쪽:오른쪽]] += csr.data[왼쪽:오른쪽]
    return 점수


def CCTC점수(장, 출발: int):
    csr, csc = 장["csr"], 장["csc"]
    왼쪽, 오른쪽 = csr.indptr[출발], csr.indptr[출발 + 1]
    다리 = csr.indices[왼쪽:오른쪽]
    출발값 = csr.data[왼쪽:오른쪽]
    유지 = 장["eligible"][다리]
    상태 = np.zeros(어휘폭, dtype=np.int64)
    for 가운데, 값 in zip(다리[유지], 출발값[유지]):
        왼쪽2, 오른쪽2 = csc.indptr[가운데], csc.indptr[가운데 + 1]
        상태[csc.indices[왼쪽2:오른쪽2]] += int(값) * csc.data[왼쪽2:오른쪽2]
    상태[출발] = 0
    점수 = 상태.reshape(1, -1) @ csr
    if sparse.issparse(점수):
        점수 = 점수.toarray()
    return np.asarray(점수, dtype=np.int64).reshape(-1)


def 상위서명(점수, 우주, 수=100):
    번호 = np.flatnonzero(우주).astype(np.int32)
    순서 = np.lexsort((번호, -점수[번호]))[:수]
    return hashlib.sha256(np.ascontiguousarray(번호[순서]).tobytes()).hexdigest()


def 느린후보값(문맥, 후보: int, 장들, 단항, 배선들=None):
    합 = int(단항[후보])
    for 거리, 낱말 in 문맥:
        거리, 낱말 = int(거리), int(낱말)
        if 배선들 is not None:
            낱말 = int(배선들[거리][낱말])
        csr = 장들[거리]["csr"]
        왼쪽, 오른쪽 = csr.indptr[낱말], csr.indptr[낱말 + 1]
        자리 = int(np.searchsorted(csr.indices[왼쪽:오른쪽], 후보))
        if 자리 < 오른쪽 - 왼쪽 and int(csr.indices[왼쪽 + 자리]) == 후보:
            합 += int(csr.data[왼쪽 + 자리])
    return 합


def 평균지표(행들, 팔):
    열쇠들 = ("auc", "mrr", "top1", "top10", "top100", "top1000", "target_positive")
    return {열쇠: float(np.mean([행[팔][열쇠] for 행 in 행들])) for 열쇠 in 열쇠들}


def 층화붓스트랩(앞, 뒤, 구간들, 씨앗: int, 횟수: int):
    앞 = np.asarray(앞, dtype=np.float64)
    뒤 = np.asarray(뒤, dtype=np.float64)
    구간들 = np.asarray(구간들)
    난수 = np.random.default_rng(씨앗)
    고유 = sorted(set(구간들.tolist()))
    결과 = np.empty(횟수, dtype=np.float64)
    for 반복 in range(횟수):
        고른 = []
        for 구간 in 고유:
            번호 = np.flatnonzero(구간들 == 구간)
            고른.append(난수.choice(번호, size=len(번호), replace=True))
        표본 = np.concatenate(고른)
        결과[반복] = float(np.mean(앞[표본] - 뒤[표본]))
    return [float(np.quantile(결과, 0.025)), float(np.quantile(결과, 0.975))]


def 준비(args, 바이트한계: int):
    경로들 = 현재경로들(args)
    m322 = 모듈읽기(경로들["base322"], "glim3_355_base322")
    m334 = 모듈읽기(경로들["base334"], "glim3_355_base334")
    말뭉치 = Path(args.corpus)
    시작 = time.perf_counter()
    낱말들, 어휘감사 = 어휘고정(말뭉치, m334)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    _주소들, 주소감사 = 글림주소감사(낱말들, m322)
    자료 = 자료스캔(말뭉치, 바이트한계, 낱말번호, m334)
    장들 = [None] * (문맥창 + 1)
    거리감사 = []
    연접열쇠 = 연접횟수 = None
    for 거리 in range(1, 문맥창 + 1):
        열쇠, 횟수, 전체 = 거리쌍수(자료["train_docs"], 거리)
        if 거리 == 1:
            연접열쇠, 연접횟수 = 열쇠, 횟수
        장들[거리] = 희소공기초과장(열쇠, 횟수, 전체, 최소지지, m322)
        거리감사.append({
            "distance": 거리, "raw_pairs": int(len(열쇠)),
            "positive_edges": 장들[거리]["positive_edges"], "total_pairs": 전체,
        })
    기준장 = 희소공기초과장(연접열쇠, 연접횟수, int(np.sum(연접횟수)), 1, m322)
    원시csr, 원시csc = 원시연접장(연접열쇠)
    단항 = 단항점수(자료["frequency"], m322)
    배선들 = []
    배선감사 = []
    for 씨앗 in 뒤섞기씨앗들:
        배선, 감사 = 행뒤섞기(장들, 자료["frequency"], 씨앗)
        배선들.append(배선)
        배선감사.append({"seed": 씨앗, "distances": 감사})
    진행("READY", bytes=바이트한계, train_docs=len(자료["train_docs"]), test_docs=len(자료["test_docs"]), elapsed=f"{time.perf_counter()-시작:.2f}")
    return {
        "paths": 경로들, "m322": m322, "m334": m334, "words": 낱말들,
        "vocab_audit": 어휘감사, "address_audit": 주소감사, "data": 자료,
        "graphs": 장들, "baseline_graph": 기준장, "raw_csr": 원시csr,
        "raw_csc": 원시csc, "adjacent_keys": 연접열쇠, "unigram": 단항,
        "mappings": 배선들, "mapping_audit": 배선감사,
        "distance_audit": 거리감사, "elapsed_prepare": time.perf_counter() - 시작,
    }


def 직접계산(상태, 연기: bool):
    질의들, 질의감사 = 질의고정(
        상태["data"]["test_docs"], 상태["adjacent_keys"], 상태["raw_csr"], 상태["raw_csc"], 연기
    )
    팔들 = ["방아쇠", "CCTC", "단항빈도"] + [f"행뒤섞기_{씨앗}" for 씨앗 in 뒤섞기씨앗들]
    행들 = []
    활성 = 0
    서명차이 = collections.Counter()
    표적방아쇠 = 0
    느린불일치 = 0
    사용활성 = [0] * len(뒤섞기씨앗들)
    사용고정 = [0] * len(뒤섞기씨앗들)
    누출 = 0
    for 질의번호, 질의 in enumerate(질의들):
        출발, 표적 = int(질의["source"]), int(질의["target"])
        문맥 = 질의["context"]
        if 포함(상태["adjacent_keys"], 출발 * 어휘폭 + 표적) or 포함(상태["adjacent_keys"], 표적 * 어휘폭 + 출발):
            누출 += 1
        우주 = 평가우주(출발, 상태["raw_csr"], 상태["raw_csc"])
        점수들 = {
            "방아쇠": 방아쇠점수(문맥, 상태["graphs"], 상태["unigram"]),
            "CCTC": CCTC점수(상태["baseline_graph"], 출발),
            "단항빈도": 상태["unigram"],
        }
        for 번호, 씨앗 in enumerate(뒤섞기씨앗들):
            점수들[f"행뒤섞기_{씨앗}"] = 방아쇠점수(
                문맥, 상태["graphs"], 상태["unigram"], 상태["mappings"][번호]
            )
            for 거리, 낱말 in 문맥:
                거리, 낱말 = int(거리), int(낱말)
                if 상태["graphs"][거리]["row_count"][낱말] > 0:
                    사용활성[번호] += 1
                    if int(상태["mappings"][번호][거리][낱말]) == 낱말:
                        사용고정[번호] += 1
        if np.any((점수들["방아쇠"] - 상태["unigram"])[우주] != 0):
            활성 += 1
        주력서명 = 상위서명(점수들["방아쇠"], 우주)
        for 씨앗 in 뒤섞기씨앗들:
            if 주력서명 != 상위서명(점수들[f"행뒤섞기_{씨앗}"], 우주):
                서명차이[씨앗] += 1
        if 점수들["방아쇠"][표적] > 상태["unigram"][표적]:
            표적방아쇠 += 1
        if 질의번호 < 8:
            후보들 = np.flatnonzero(우주)
            해시난수 = np.random.default_rng(355_900 + 질의번호)
            후보들 = 해시난수.choice(후보들, size=min(32, len(후보들)), replace=False)
            for 후보 in 후보들:
                if int(점수들["방아쇠"][후보]) != 느린후보값(문맥, int(후보), 상태["graphs"], 상태["unigram"]):
                    느린불일치 += 1
                for 번호, 씨앗 in enumerate(뒤섞기씨앗들):
                    if int(점수들[f"행뒤섞기_{씨앗}"][후보]) != 느린후보값(
                        문맥, int(후보), 상태["graphs"], 상태["unigram"], 상태["mappings"][번호]
                    ):
                        느린불일치 += 1
        지표 = {팔: 상태["m334"].한질의지표(점수들[팔], 표적, 우주) for 팔 in 팔들}
        행들.append({"query": 질의, **지표})

    직접 = {
        "query_count": len(질의들),
        "query_audit": 질의감사,
        "strict_direct_pair_leaks": 누출,
        "main_vector_activation_rate": 활성 / len(질의들) if 질의들 else 0.0,
        "target_trigger_positive_rate": 표적방아쇠 / len(질의들) if 질의들 else 0.0,
        "top100_difference_rate_vs_controls": {
            str(씨앗): 서명차이[씨앗] / len(질의들) if 질의들 else 0.0 for 씨앗 in 뒤섞기씨앗들
        },
        "used_active_trigger_fixed_rate": {
            str(씨앗): 사용고정[번호] / 사용활성[번호] if 사용활성[번호] else 1.0
            for 번호, 씨앗 in enumerate(뒤섞기씨앗들)
        },
        "slow_reference_mismatches": 느린불일치,
    }
    return 질의들, 행들, 직접


def 연기시험(args):
    시작 = time.perf_counter()
    상태 = 준비(args, 연기바이트)
    질의들, _행들, 직접 = 직접계산(상태, 연기=True)
    통과 = (
        len(질의들) == 연기질의수
        and 상태["address_audit"]["address_collisions"] == 0
        and 상태["address_audit"]["syllable_roundtrip_errors"] == 0
        and 직접["strict_direct_pair_leaks"] == 0
        and 직접["slow_reference_mismatches"] == 0
    )
    경로들 = 상태["paths"]
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(경로들["code"]),
        "card_sha256": 파일해시(경로들["card"]),
        "base322_sha256": 파일해시(경로들["base322"]),
        "base334_sha256": 파일해시(경로들["base334"]),
        "verdict": "GLIM3_355P_ACTUAL_TYPE_SMOKE_PASS" if 통과 else "GLIM3_355P_ACTUAL_TYPE_SMOKE_FAIL",
        "scientific_scores_opened": False,
        "bytes": 연기바이트,
        "vocabulary_audit": 상태["vocab_audit"],
        "address_audit": 상태["address_audit"],
        "data_audit": 상태["data"]["audit"],
        "distance_audit": 상태["distance_audit"],
        "mapping_audit": 상태["mapping_audit"],
        "direct_audit": 직접,
        "elapsed_seconds": time.perf_counter() - 시작,
    }
    원자JSON쓰기(경로들["smoke"], 결과)
    진행("SMOKE", verdict=결과["verdict"], queries=len(질의들), elapsed=f"{결과['elapsed_seconds']:.2f}")
    return 0 if 통과 else 2


def 직접판(args):
    시작 = time.perf_counter()
    경로들 = 현재경로들(args)
    if not 경로들["smoke"].exists():
        raise RuntimeError("현재 코드·카드의 연기시험 PASS가 없다")
    연기 = json.loads(경로들["smoke"].read_text(encoding="utf-8"))
    현재코드 = 파일해시(경로들["code"])
    현재카드 = 파일해시(경로들["card"])
    if (
        연기.get("verdict") != "GLIM3_355P_ACTUAL_TYPE_SMOKE_PASS"
        or 연기.get("code_sha256") != 현재코드
        or 연기.get("card_sha256") != 현재카드
    ):
        raise RuntimeError("연기시험 뒤 코드·카드가 바뀌었거나 PASS가 아니다")
    상태 = 준비(args, 직접바이트)
    질의들, 행들, 직접 = 직접계산(상태, 연기=False)
    구간수 = collections.Counter(질의["segment"] for 질의 in 질의들)
    입력관문 = {
        "address_collision_zero": 상태["address_audit"]["address_collisions"] == 0,
        "syllable_roundtrip_error_zero": 상태["address_audit"]["syllable_roundtrip_errors"] == 0,
        "segment_query_min_100": 구간수["기존"] >= 구간질의하한 and 구간수["추가"] >= 구간질의하한,
        "strict_direct_pair_leak_zero": 직접["strict_direct_pair_leaks"] == 0,
        "slow_reference_exact": 직접["slow_reference_mismatches"] == 0,
    }
    직접관문 = {
        "main_vector_activation_ge_080": 직접["main_vector_activation_rate"] >= 0.80,
        "all_control_top100_difference_ge_080": min(직접["top100_difference_rate_vs_controls"].values(), default=0.0) >= 0.80,
        "all_used_trigger_fixed_rate_le_005": max(직접["used_active_trigger_fixed_rate"].values(), default=1.0) <= 0.05,
    }
    평균 = {팔: 평균지표(행들, 팔) for 팔 in 행들[0] if 팔 not in ("query",)} if 행들 else {}
    대조팔들 = [f"행뒤섞기_{씨앗}" for 씨앗 in 뒤섞기씨앗들]
    최강대조 = max(대조팔들, key=lambda 팔: 평균[팔]["auc"]) if 행들 else None
    구간들 = [행["query"]["segment"] for 행 in 행들]
    CCTC구간 = 층화붓스트랩(
        [행["방아쇠"]["auc"] for 행 in 행들], [행["CCTC"]["auc"] for 행 in 행들],
        구간들, 붓스트랩씨앗, 붓스트랩횟수,
    ) if 행들 else [0.0, 0.0]
    대조구간 = 층화붓스트랩(
        [행["방아쇠"]["auc"] for 행 in 행들], [행[최강대조]["auc"] for 행 in 행들],
        구간들, 붓스트랩씨앗 + 1, 붓스트랩횟수,
    ) if 행들 else [0.0, 0.0]
    구간차이 = {}
    for 구간 in ("기존", "추가"):
        번호 = [i for i, 값 in enumerate(구간들) if 값 == 구간]
        구간차이[구간] = float(np.mean([행들[i]["방아쇠"]["auc"] - 행들[i]["CCTC"]["auc"] for i in 번호])) if 번호 else -1.0
    성능관문 = {
        "target_trigger_positive_ge_020": 직접["target_trigger_positive_rate"] >= 0.20,
        "main_minus_cctc_auc_ge_001": 평균.get("방아쇠", {}).get("auc", 0.0) - 평균.get("CCTC", {}).get("auc", 1.0) >= 0.010,
        "main_minus_cctc_ci_lower_gt_0": CCTC구간[0] > 0,
        "main_minus_control_auc_ge_005": 평균.get("방아쇠", {}).get("auc", 0.0) - 평균.get(최강대조, {}).get("auc", 1.0) >= 0.050 if 최강대조 else False,
        "main_minus_control_ci_lower_gt_0": 대조구간[0] > 0,
        "main_minus_cctc_top100_ge_002": 평균.get("방아쇠", {}).get("top100", 0.0) - 평균.get("CCTC", {}).get("top100", 1.0) >= 0.020,
        "both_segments_nonnegative": min(구간차이.values(), default=-1.0) >= 0,
    }
    if not all(입력관문.values()):
        판정 = "GLIM3_355P_NOT_TESTED_INPUT_GATE"
    elif not all(직접관문.values()):
        판정 = "GLIM3_355P_MI_TRIGGER_ACTIVATION_FAIL"
    elif all(성능관문.values()):
        판정 = "GLIM3_355P_DISTANCE_MI_TRIGGER_DIRECT_PASS"
    elif (
        성능관문["target_trigger_positive_ge_020"]
        and 성능관문["main_minus_control_auc_ge_005"]
        and 성능관문["main_minus_control_ci_lower_gt_0"]
    ):
        판정 = "GLIM3_355P_DIRECT_SIGNAL_ONLY"
    else:
        판정 = "GLIM3_355P_DISTANCE_MI_TRIGGER_DIRECT_FAIL"
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 현재코드,
        "card_sha256": 현재카드,
        "smoke_sha256": 파일해시(경로들["smoke"]),
        "verdict": 판정,
        "bytes": 직접바이트,
        "formula": "U(t)+sum_d positive_Q8_PMI_d(context[-d],t), d=1..10, support>=3",
        "vocabulary_audit": 상태["vocab_audit"],
        "address_audit": 상태["address_audit"],
        "data_audit": 상태["data"]["audit"],
        "distance_audit": 상태["distance_audit"],
        "mapping_audit": 상태["mapping_audit"],
        "direct_audit": 직접,
        "input_gates": 입력관문,
        "activation_gates": 직접관문,
        "metrics": 평균,
        "strongest_control": 최강대조,
        "deltas": {
            "main_minus_cctc_auc": 평균.get("방아쇠", {}).get("auc", 0.0) - 평균.get("CCTC", {}).get("auc", 0.0),
            "main_minus_control_auc": 평균.get("방아쇠", {}).get("auc", 0.0) - 평균.get(최강대조, {}).get("auc", 0.0) if 최강대조 else 0.0,
            "main_minus_cctc_top100": 평균.get("방아쇠", {}).get("top100", 0.0) - 평균.get("CCTC", {}).get("top100", 0.0),
            "segment_main_minus_cctc_auc": 구간차이,
        },
        "bootstrap_ci95": {"vs_cctc_auc": CCTC구간, "vs_strongest_control_auc": 대조구간},
        "performance_gates": 성능관문,
        "elapsed_seconds": time.perf_counter() - 시작,
        "claim_boundary": "새 fold1 자연문에서 엄격미본 연접 다음낱말을 거리별 MI 방아쇠가 직접 순위화하는 능력만 판정했다.",
    }
    원자JSON쓰기(경로들["direct"], 결과)
    진행(
        "VERDICT", verdict=판정, main=f"{평균.get('방아쇠',{}).get('auc',0):.6f}",
        cctc=f"{평균.get('CCTC',{}).get('auc',0):.6f}", control=f"{평균.get(최강대조,{}).get('auc',0):.6f}" if 최강대조 else "NA",
        elapsed=f"{결과['elapsed_seconds']:.2f}",
    )
    진행("RESULTS", path=str(경로들["direct"]))
    return 0 if 판정 == "GLIM3_355P_DISTANCE_MI_TRIGGER_DIRECT_PASS" else 2


def 자기시험():
    작업공간 = Path(__file__).resolve().parent
    m322 = 모듈읽기(작업공간 / 기반322이름, "glim3_355_self322")
    if m322.q8_log2_ratio(2, 1) != 256 or m322.q8_log2_ratio(1, 2) != 0:
        raise AssertionError("Q8 자기시험 실패")
    for 글자 in ("가", "힣", "글", "림"):
        비트 = m322.glim.encode_syllable(글자)
        if len(비트) != 58 or m322.glim.decode_syllable(비트) != 글자:
            raise AssertionError("GLIM58 왕복 자기시험 실패")
    작은 = sparse.csr_matrix(
        (np.asarray([7, 11], dtype=np.int64), np.asarray([1, 3], dtype=np.int32), np.asarray([0, 2, 2, 2, 2, 2], dtype=np.int32)),
        shape=(5, 5), dtype=np.int64,
    )
    장들 = [None] * 11
    for 거리 in range(1, 11):
        장들[거리] = {
            "csr": 작은, "csc": 작은.tocsc(), "row_count": np.diff(작은.indptr),
            "row_weight": np.asarray(작은.sum(axis=1)).reshape(-1),
        }
    단항 = np.arange(5, dtype=np.int64)
    점수 = 방아쇠점수([[1, 0], [2, 0]], 장들, 단항)
    if int(점수[1]) != 1 + 14 or int(점수[3]) != 3 + 22:
        raise AssertionError("거리행 누적 자기시험 실패")
    if 느린후보값([[1, 0], [2, 0]], 3, 장들, 단항) != int(점수[3]):
        raise AssertionError("느린참조 자기시험 실패")
    진행("SELFTEST", verdict="PASS")
    return 0


def 명령행():
    파서 = argparse.ArgumentParser(description="GLIM3 355P 거리맞춤 상호정보 방아쇠 직접판")
    파서.add_argument("--self-test", action="store_true")
    파서.add_argument("--pipeline-smoke", action="store_true")
    파서.add_argument("--run-direct", action="store_true")
    파서.add_argument("--corpus", default=str(기본말뭉치))
    파서.add_argument("--output-dir", default=str(기본출력))
    args = 파서.parse_args()
    if sum((args.self_test, args.pipeline_smoke, args.run_direct)) != 1:
        파서.error("--self-test / --pipeline-smoke / --run-direct 중 하나만 고른다")
    return args


def main():
    args = 명령행()
    if args.self_test:
        return 자기시험()
    if args.pipeline_smoke:
        return 연기시험(args)
    return 직접판(args)


if __name__ == "__main__":
    raise SystemExit(main())
