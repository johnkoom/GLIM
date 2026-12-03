#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 356P — 거리별 CCTC 합성질량을 공통 Q8 공기비로 바꾸는 직접판."""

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


코드버전 = "GLIM3_356P_CCTC_INFORMATION_RATIO_DIRECT_V1"
어휘폭 = 30_000
직접바이트 = 20_000_000
연기바이트 = 2_000_000
기존경계 = 10_000_000
시험접기 = 2
보존접기 = (0, 1)
문맥창 = 10
구간질의목표 = 128
구간질의하한 = 100
연기질의수 = 8
붓스트랩횟수 = 3_000
뒤섞기씨앗들 = (356_201, 356_202, 356_203)
붓스트랩씨앗 = 356_701
내부시한초 = 600.0

기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본출력 = Path("_glim3_356p_local")
카드이름 = "GLIM3_356P_거리별겹다리공기비_직접판카드.md"
기반355이름 = "GLIM3_355P_DISTANCE_MI_TRIGGER_DIRECT.py"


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


class 시한:
    def __init__(self):
        self.시작 = time.perf_counter()

    def 확인(self, 단계: str):
        경과 = time.perf_counter() - self.시작
        if 경과 > 내부시한초:
            raise RuntimeError(f"내부시한초과:{단계}:{경과:.3f}")
        return 경과


def 현재경로들(args):
    작업공간 = Path(__file__).resolve().parent
    출력 = Path(args.output_dir).resolve()
    return {
        "workspace": 작업공간,
        "code": Path(__file__).resolve(),
        "card": 작업공간 / 카드이름,
        "base355": 작업공간 / 기반355이름,
        "output": 출력,
        "smoke": 출력 / "glim3_356p_pipeline_smoke_results.json",
        "direct": 출력 / "glim3_356p_cctc_information_ratio_direct_results.json",
    }


def 접기(문서해시: bytes) -> int:
    return int.from_bytes(문서해시[:8], "big") % 100


def 어휘고정(말뭉치: Path, m334, 시간: 시한):
    빈도 = collections.Counter()
    본문서 = set()
    읽은바이트 = 원시행 = 중복 = 학습문서 = 0
    접기수 = collections.Counter()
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
            if 원시행 % 50_000 == 0:
                시간.확인("vocabulary")
            해석 = m334.한글낱말들과위치(원시)
            if 해석 is None:
                continue
            낱말들, _ = 해석
            문서해시 = m334.정규해시(낱말들)
            if 문서해시 in 본문서:
                중복 += 1
                continue
            본문서.add(문서해시)
            번호 = 접기(문서해시)
            if 번호 in (*보존접기, 시험접기):
                접기수[번호] += 1
                continue
            빈도.update(낱말들)
            학습문서 += 1
    정렬 = sorted(빈도.items(), key=lambda 항: (-항[1], 항[0]))
    if len(정렬) < 어휘폭:
        raise RuntimeError(f"학습어휘 부족:{len(정렬)}")
    return [낱말 for 낱말, _ in 정렬[:어휘폭]], {
        "raw_lines": 원시행, "bytes_read": 읽은바이트,
        "duplicates_removed": 중복, "training_documents": 학습문서,
        "reserved_fold0_documents": 접기수[0],
        "reserved_fold1_documents": 접기수[1],
        "test_fold2_documents": 접기수[2],
        "unique_training_words": len(정렬),
    }


def 자료스캔(말뭉치: Path, 바이트한계: int, 낱말번호, m334, 시간: 시한):
    학습문서들 = []
    시험문서들 = []
    빈도 = np.zeros(어휘폭, dtype=np.int64)
    본문서 = set()
    읽은바이트 = 원시행 = 중복 = 0
    보존수 = collections.Counter()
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
            if 원시행 % 50_000 == 0:
                시간.확인("data_scan")
            해석 = m334.한글낱말들과위치(원시)
            if 해석 is None:
                continue
            낱말들, _ = 해석
            문서해시 = m334.정규해시(낱말들)
            if 문서해시 in 본문서:
                중복 += 1
                continue
            본문서.add(문서해시)
            번호열 = np.asarray([낱말번호.get(낱말, -1) for 낱말 in 낱말들], dtype=np.int32)
            번호 = 접기(문서해시)
            if 번호 in 보존접기:
                보존수[번호] += 1
                continue
            if 번호 == 시험접기:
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
    return {
        "train_docs": 학습문서들, "test_docs": 시험문서들, "frequency": 빈도,
        "audit": {
            "raw_lines": 원시행, "bytes_read": 읽은바이트,
            "duplicates_removed": 중복, "unique_documents": len(본문서),
            "training_documents": len(학습문서들),
            "test_fold2_documents": len(시험문서들),
            "reserved_fold0_documents": 보존수[0],
            "reserved_fold1_documents": 보존수[1],
        },
    }


def 주변량(장, m322):
    C = 장["csr"]
    T = C.transpose().tocsr()
    하나 = np.ones(어휘폭, dtype=np.int64)
    E = 장["eligible"].astype(np.int64)
    C1 = np.asarray(C @ 하나, dtype=np.int64).reshape(-1)
    TC1 = np.asarray(T @ C1, dtype=np.int64).reshape(-1)
    행 = np.asarray(C @ (E * TC1), dtype=np.int64).reshape(-1)
    T1 = np.asarray(T @ 하나, dtype=np.int64).reshape(-1)
    CET1 = np.asarray(C @ (E * T1), dtype=np.int64).reshape(-1)
    열 = np.asarray(T @ CET1, dtype=np.int64).reshape(-1)
    행전체 = sum(map(int, 행))
    열전체 = sum(map(int, 열))
    음수 = int(np.count_nonzero(행 < 0) + np.count_nonzero(열 < 0))
    중간음수 = int(
        np.count_nonzero(C1 < 0) + np.count_nonzero(TC1 < 0)
        + np.count_nonzero(T1 < 0) + np.count_nonzero(CET1 < 0)
    )
    최대 = max((int(행.max()), int(열.max()), int(C1.max()), int(TC1.max()), int(T1.max()), int(CET1.max())), default=0)
    행로그 = np.zeros(어휘폭, dtype=np.int32)
    열로그 = np.zeros(어휘폭, dtype=np.int32)
    양수행 = np.flatnonzero(행 > 0)
    양수열 = np.flatnonzero(열 > 0)
    행로그[양수행] = np.fromiter((m322.q8_log2_ratio(int(행[i]), 1) for i in 양수행), dtype=np.int32, count=len(양수행))
    열로그[양수열] = np.fromiter((m322.q8_log2_ratio(int(열[i]), 1) for i in 양수열), dtype=np.int32, count=len(양수열))
    전체로그 = m322.q8_log2_ratio(행전체, 1) if 행전체 > 0 else 0
    return {
        "row": 행, "col": 열, "row_log": 행로그, "col_log": 열로그,
        "total": 행전체, "total_log": 전체로그,
        "audit": {
            "row_total": 행전체, "column_total": 열전체,
            "totals_exact": 행전체 == 열전체,
            "negative_values": 음수, "negative_intermediates": 중간음수,
            "max_individual_int64_value": 최대,
            "int64_individual_safe": 최대 < (1 << 63),
        },
    }


def 직접관측가림(출발: int, 원시csr, 원시csc):
    허용 = np.ones(어휘폭, dtype=bool)
    허용[출발] = False
    왼쪽, 오른쪽 = 원시csr.indptr[출발], 원시csr.indptr[출발 + 1]
    허용[원시csr.indices[왼쪽:오른쪽]] = False
    왼쪽, 오른쪽 = 원시csc.indptr[출발], 원시csc.indptr[출발 + 1]
    허용[원시csc.indices[왼쪽:오른쪽]] = False
    return 허용


def 공기비행(장, 주변, 원시csr, 원시csc, 출발: int, m355, m322):
    결과 = np.zeros(어휘폭, dtype=np.int32)
    행질량 = int(주변["row"][출발])
    if 행질량 <= 0 or 주변["total"] <= 0:
        return 결과, np.zeros(어휘폭, dtype=np.int64)
    원점수 = m355.CCTC점수(장, 출발)
    허용 = 직접관측가림(출발, 원시csr, 원시csc)
    번호 = np.flatnonzero((원점수 > 0) & (주변["col"] > 0) & 허용)
    if len(번호):
        원로그 = np.fromiter(
            (m322.q8_log2_ratio(int(원점수[i]), 1) for i in 번호),
            dtype=np.int32, count=len(번호),
        )
        값 = (
            원로그.astype(np.int64) + int(주변["total_log"])
            - int(주변["row_log"][출발]) - 주변["col_log"][번호].astype(np.int64)
        )
        양수 = 값 > 0
        결과[번호[양수]] = 값[양수].astype(np.int32)
    return 결과, 원점수


def 문맥소유권뒤섞기(질의들, 씨앗: int):
    실제 = [dict((int(d), int(w)) for d, w in 질의["context"]) for 질의 in 질의들]
    대조 = [dict(문맥) for 문맥 in 실제]
    감사 = []
    for 거리 in range(1, 문맥창 + 1):
        위치들 = [i for i, 문맥 in enumerate(실제) if 거리 in 문맥]
        원낱말 = [실제[i][거리] for i in 위치들]
        if len(위치들) < 2:
            raise RuntimeError(f"거리{거리} 대조 위치 부족")
        찾음 = None
        시도수 = 0
        for 시도 in range(10_000):
            시도수 = 시도 + 1
            난수 = random.Random(씨앗 + 거리 * 100_003 + 시도)
            대여자리 = list(range(len(위치들)))
            난수.shuffle(대여자리)
            if all(대여자리[j] != j and 원낱말[대여자리[j]] != 원낱말[j] for j in range(len(위치들))):
                찾음 = 대여자리
                break
        if 찾음 is None:
            raise RuntimeError(f"거리{거리} 무고정 다중집합 대조를 만들 수 없다")
        배정 = [원낱말[찾음[j]] for j in range(len(위치들))]
        for 자리, 질의번호 in enumerate(위치들):
            대조[질의번호][거리] = 배정[자리]
        감사.append({
            "distance": 거리, "positions": len(위치들), "attempts": 시도수,
            "position_fixed_points": sum(int(찾음[j] == j) for j in range(len(위치들))),
            "word_identity_fixed_points": sum(int(배정[j] == 원낱말[j]) for j in range(len(위치들))),
            "word_multiset_exact": sorted(배정) == sorted(원낱말),
        })
    return [[[d, w] for d, w in sorted(문맥.items())] for 문맥 in 대조], 감사


def 평균지표(행들, 팔):
    열쇠들 = ("auc", "mrr", "top1", "top10", "top100", "top1000", "target_positive")
    return {열쇠: float(np.mean([행[팔][열쇠] for 행 in 행들])) for 열쇠 in 열쇠들}


def 층화붓스트랩(앞, 뒤, 구간들, 씨앗: int):
    앞 = np.asarray(앞, dtype=np.float64)
    뒤 = np.asarray(뒤, dtype=np.float64)
    구간들 = np.asarray(구간들)
    난수 = np.random.default_rng(씨앗)
    결과 = np.empty(붓스트랩횟수, dtype=np.float64)
    for 반복 in range(붓스트랩횟수):
        표본들 = []
        for 구간 in sorted(set(구간들.tolist())):
            번호 = np.flatnonzero(구간들 == 구간)
            표본들.append(난수.choice(번호, size=len(번호), replace=True))
        표본 = np.concatenate(표본들)
        결과[반복] = float(np.mean(앞[표본] - 뒤[표본]))
    return [float(np.quantile(결과, 0.025)), float(np.quantile(결과, 0.975))]


def 준비(args, 바이트한계: int):
    시간 = 시한()
    경로들 = 현재경로들(args)
    m355 = 모듈읽기(경로들["base355"], "glim3_356_base355")
    m322, m334 = m355.모듈읽기(경로들["workspace"] / m355.기반322이름, "glim3_356_base322"), m355.모듈읽기(경로들["workspace"] / m355.기반334이름, "glim3_356_base334")
    말뭉치 = Path(args.corpus)
    낱말들, 어휘감사 = 어휘고정(말뭉치, m334, 시간)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    _주소, 주소감사 = m355.글림주소감사(낱말들, m322)
    자료 = 자료스캔(말뭉치, 바이트한계, 낱말번호, m334, 시간)
    장들 = [None] * (문맥창 + 1)
    주변들 = [None] * (문맥창 + 1)
    원시장들 = [None] * (문맥창 + 1)
    열쇠들 = [None] * (문맥창 + 1)
    거리감사 = []
    for 거리 in range(1, 문맥창 + 1):
        시간.확인(f"distance_{거리}")
        열쇠, 횟수, 전체 = m355.거리쌍수(자료["train_docs"], 거리)
        장 = m355.희소공기초과장(열쇠, 횟수, 전체, 1, m322)
        원시csr, 원시csc = m355.원시연접장(열쇠)
        주변 = 주변량(장, m322)
        장들[거리], 주변들[거리], 원시장들[거리], 열쇠들[거리] = 장, 주변, (원시csr, 원시csc), 열쇠
        거리감사.append({
            "distance": 거리, "raw_pairs": int(len(열쇠)),
            "positive_edges": 장["positive_edges"], "total_pairs": 전체,
            "marginal": 주변["audit"],
        })
    단항 = m355.단항점수(자료["frequency"], m322)
    진행("READY", bytes=바이트한계, train_docs=len(자료["train_docs"]), test_docs=len(자료["test_docs"]), elapsed=f"{시간.확인('ready'):.2f}")
    return {
        "paths": 경로들, "m355": m355, "m322": m322, "m334": m334,
        "words": 낱말들, "vocab_audit": 어휘감사, "address_audit": 주소감사,
        "data": 자료, "graphs": 장들, "marginals": 주변들,
        "raw_graphs": 원시장들, "pair_keys": 열쇠들, "unigram": 단항,
        "distance_audit": 거리감사, "clock": 시간,
    }


def 질의와입력관문(상태, 연기: bool):
    원시csr, 원시csc = 상태["raw_graphs"][1]
    질의들, 질의감사 = 상태["m355"].질의고정(
        상태["data"]["test_docs"], 상태["pair_keys"][1], 원시csr, 원시csc, 연기
    )
    구간수 = collections.Counter(질의["segment"] for 질의 in 질의들)
    주변감사 = [상태["marginals"][d]["audit"] for d in range(1, 문맥창 + 1)]
    입력관문 = {
        "address_collision_zero": 상태["address_audit"]["address_collisions"] == 0,
        "syllable_roundtrip_error_zero": 상태["address_audit"]["syllable_roundtrip_errors"] == 0,
        "query_contract": len(질의들) == 연기질의수 if 연기 else (구간수["기존"] >= 구간질의하한 and 구간수["추가"] >= 구간질의하한),
        "all_marginal_totals_exact": all(감사["totals_exact"] for 감사 in 주변감사),
        "all_marginal_nonnegative": all(감사["negative_values"] == 0 and 감사["negative_intermediates"] == 0 for 감사 in 주변감사),
        "all_individual_int64_safe": all(감사["int64_individual_safe"] for 감사 in 주변감사),
    }
    return 질의들, 질의감사, 입력관문


def 점수판준비(상태, 질의들):
    시간 = 상태["clock"]
    질의수 = len(질의들)
    실제문맥 = [[[int(d), int(w)] for d, w in 질의["context"]] for 질의 in 질의들]
    대조문맥들, 대조감사 = [], []
    for 씨앗 in 뒤섞기씨앗들:
        대조, 감사 = 문맥소유권뒤섞기(질의들, 씨앗)
        대조문맥들.append(대조)
        대조감사.append({"seed": 씨앗, "distances": 감사})
    주력 = np.tile(상태["unigram"], (질의수, 1))
    대조들 = [np.tile(상태["unigram"], (질의수, 1)) for _ in 뒤섞기씨앗들]
    CCTC = np.zeros((질의수, 어휘폭), dtype=np.int64)
    느린원행 = {}
    공기비캐시통계 = []
    for 거리 in range(1, 문맥창 + 1):
        시간.확인(f"score_distance_{거리}")
        실제사전 = [dict(문맥) for 문맥 in 실제문맥]
        대조사전들 = [[dict(문맥) for 문맥 in 대조] for 대조 in 대조문맥들]
        필요한 = {문맥[거리] for 문맥 in 실제사전 if 거리 in 문맥}
        캐시 = {}
        원점수캐시 = {}
        for 출발 in sorted(필요한):
            공기비, 원점수 = 공기비행(
                상태["graphs"][거리], 상태["marginals"][거리],
                *상태["raw_graphs"][거리], 출발, 상태["m355"], 상태["m322"]
            )
            캐시[출발] = 공기비
            if 거리 == 1:
                원점수캐시[출발] = 원점수
            if 출발 in {dict(질의들[i]["context"]).get(거리) for i in range(min(8, 질의수))}:
                느린원행[(거리, 출발)] = 원점수
        for i, 문맥 in enumerate(실제사전):
            if 거리 in 문맥:
                주력[i] += 캐시[문맥[거리]]
                if 거리 == 1:
                    CCTC[i] = 원점수캐시[문맥[거리]]
        for 대조번호, 대조사전 in enumerate(대조사전들):
            for i, 문맥 in enumerate(대조사전):
                if 거리 in 문맥:
                    대조들[대조번호][i] += 캐시[문맥[거리]]
        공기비캐시통계.append({
            "distance": 거리, "unique_context_rows": len(캐시),
            "positive_cells": int(sum(np.count_nonzero(행) for 행 in 캐시.values())),
        })
        del 캐시, 원점수캐시

    원시csr1, 원시csc1 = 상태["raw_graphs"][1]
    활성 = 0
    서명차이 = collections.Counter()
    느린불일치 = 0
    최대점수 = 0
    for i, 질의 in enumerate(질의들):
        우주 = 상태["m355"].평가우주(int(질의["source"]), 원시csr1, 원시csc1)
        if np.any((주력[i] - 상태["unigram"])[우주] != 0):
            활성 += 1
        주력서명 = 상태["m355"].상위서명(주력[i], 우주, 100)
        for 번호, 씨앗 in enumerate(뒤섞기씨앗들):
            if 주력서명 != 상태["m355"].상위서명(대조들[번호][i], 우주, 100):
                서명차이[씨앗] += 1
        최대점수 = max(최대점수, int(주력[i].max()), int(CCTC[i].max()), *(int(대조[i].max()) for 대조 in 대조들))
        if i < 8:
            후보들 = np.flatnonzero(우주)
            후보들 = np.random.default_rng(356_900 + i).choice(후보들, size=min(32, len(후보들)), replace=False)
            문맥 = dict((int(d), int(w)) for d, w in 질의["context"])
            for 후보 in 후보들:
                합 = int(상태["unigram"][후보])
                for 거리, 출발 in 문맥.items():
                    원점수 = 느린원행[(거리, 출발)]
                    주변 = 상태["marginals"][거리]
                    허용 = 직접관측가림(출발, *상태["raw_graphs"][거리])
                    if 원점수[후보] > 0 and 주변["col"][후보] > 0 and 허용[후보] and 주변["row"][출발] > 0:
                        값 = (
                            상태["m322"].q8_log2_ratio(int(원점수[후보]), 1)
                            + int(주변["total_log"]) - int(주변["row_log"][출발])
                            - int(주변["col_log"][후보])
                        )
                        if 값 > 0:
                            합 += 값
                if 합 != int(주력[i, 후보]):
                    느린불일치 += 1
    대조계약 = {
        str(감사["seed"]): {
            "all_position_fixed_zero": all(거리["position_fixed_points"] == 0 for 거리 in 감사["distances"]),
            "all_word_identity_fixed_zero": all(거리["word_identity_fixed_points"] == 0 for 거리 in 감사["distances"]),
            "all_word_multisets_exact": all(거리["word_multiset_exact"] for 거리 in 감사["distances"]),
        } for 감사 in 대조감사
    }
    직접감사 = {
        "main_vector_activation_rate": 활성 / 질의수 if 질의수 else 0.0,
        "top100_difference_rate_vs_controls": {str(씨앗): 서명차이[씨앗] / 질의수 if 질의수 else 0.0 for 씨앗 in 뒤섞기씨앗들},
        "control_contract": 대조계약,
        "slow_reference_mismatches": 느린불일치,
        "max_score": 최대점수,
        "all_scores_int64_safe": 최대점수 < (1 << 63),
        "cache_audit": 공기비캐시통계,
    }
    직접관문 = {
        "main_vector_activation_ge_080": 직접감사["main_vector_activation_rate"] >= 0.80,
        "all_control_top100_difference_ge_080": min(직접감사["top100_difference_rate_vs_controls"].values(), default=0.0) >= 0.80,
        "all_control_contracts_exact": all(all(계약.values()) for 계약 in 대조계약.values()),
        "slow_reference_exact": 느린불일치 == 0,
        "all_scores_int64_safe": 직접감사["all_scores_int64_safe"],
    }
    return {"main": 주력, "controls": 대조들, "cctc": CCTC}, 직접감사, 직접관문, 대조감사


def 성능평가(상태, 질의들, 점수판):
    """입력·직접관문 PASS 뒤에만 호출되는 유일한 표적 성능함수다."""
    원시csr1, 원시csc1 = 상태["raw_graphs"][1]
    팔들 = ["겹다리공기비", "CCTC", "단항빈도"] + [f"소유권뒤섞기_{씨앗}" for 씨앗 in 뒤섞기씨앗들]
    행들 = []
    표적공기비 = 0
    for i, 질의 in enumerate(질의들):
        출발, 표적 = int(질의["source"]), int(질의["target"])
        우주 = 상태["m355"].평가우주(출발, 원시csr1, 원시csc1)
        점수들 = {
            "겹다리공기비": 점수판["main"][i],
            "CCTC": 점수판["cctc"][i],
            "단항빈도": 상태["unigram"],
        }
        for 번호, 씨앗 in enumerate(뒤섞기씨앗들):
            점수들[f"소유권뒤섞기_{씨앗}"] = 점수판["controls"][번호][i]
        if 점수들["겹다리공기비"][표적] > 상태["unigram"][표적]:
            표적공기비 += 1
        지표 = {팔: 상태["m334"].한질의지표(점수들[팔], 표적, 우주) for 팔 in 팔들}
        행들.append({"query": 질의, **지표})
    평균 = {팔: 평균지표(행들, 팔) for 팔 in 팔들}
    대조팔들 = [f"소유권뒤섞기_{씨앗}" for 씨앗 in 뒤섞기씨앗들]
    최강대조 = max(대조팔들, key=lambda 팔: 평균[팔]["auc"])
    구간들 = [행["query"]["segment"] for 행 in 행들]
    CCTC구간 = 층화붓스트랩([행["겹다리공기비"]["auc"] for 행 in 행들], [행["CCTC"]["auc"] for 행 in 행들], 구간들, 붓스트랩씨앗)
    대조구간 = 층화붓스트랩([행["겹다리공기비"]["auc"] for 행 in 행들], [행[최강대조]["auc"] for 행 in 행들], 구간들, 붓스트랩씨앗 + 1)
    구간차이 = {}
    for 구간 in ("기존", "추가"):
        번호 = [i for i, 값 in enumerate(구간들) if 값 == 구간]
        구간차이[구간] = float(np.mean([행들[i]["겹다리공기비"]["auc"] - 행들[i]["CCTC"]["auc"] for i in 번호]))
    표적률 = 표적공기비 / len(질의들)
    관문 = {
        "target_unseen_information_positive_ge_050": 표적률 >= 0.50,
        "main_minus_cctc_auc_ge_001": 평균["겹다리공기비"]["auc"] - 평균["CCTC"]["auc"] >= 0.010,
        "main_minus_cctc_ci_lower_gt_0": CCTC구간[0] > 0,
        "main_minus_control_auc_ge_005": 평균["겹다리공기비"]["auc"] - 평균[최강대조]["auc"] >= 0.050,
        "main_minus_control_ci_lower_gt_0": 대조구간[0] > 0,
        "main_minus_cctc_top100_ge_002": 평균["겹다리공기비"]["top100"] - 평균["CCTC"]["top100"] >= 0.020,
        "both_segments_nonnegative": min(구간차이.values()) >= 0,
    }
    return {
        "target_unseen_information_positive_rate": 표적률,
        "metrics": 평균, "strongest_control": 최강대조,
        "deltas": {
            "main_minus_cctc_auc": 평균["겹다리공기비"]["auc"] - 평균["CCTC"]["auc"],
            "main_minus_control_auc": 평균["겹다리공기비"]["auc"] - 평균[최강대조]["auc"],
            "main_minus_cctc_top100": 평균["겹다리공기비"]["top100"] - 평균["CCTC"]["top100"],
            "segment_main_minus_cctc_auc": 구간차이,
        },
        "bootstrap_ci95": {"vs_cctc_auc": CCTC구간, "vs_strongest_control_auc": 대조구간},
        "performance_gates": 관문,
    }


def 연기시험(args):
    시작 = time.perf_counter()
    상태 = 준비(args, 연기바이트)
    질의들, 질의감사, 입력관문 = 질의와입력관문(상태, True)
    점수판 = 직접감사 = 직접관문 = 대조감사 = None
    if all(입력관문.values()):
        점수판, 직접감사, 직접관문, 대조감사 = 점수판준비(상태, 질의들)
    통과 = all(입력관문.values()) and all(직접관문.values())
    경로들 = 상태["paths"]
    결과 = {
        "code_version": 코드버전, "code_sha256": 파일해시(경로들["code"]),
        "card_sha256": 파일해시(경로들["card"]), "base355_sha256": 파일해시(경로들["base355"]),
        "verdict": "GLIM3_356P_ACTUAL_TYPE_SMOKE_PASS" if 통과 else "GLIM3_356P_ACTUAL_TYPE_SMOKE_FAIL",
        "scientific_scores_opened": False, "bytes": 연기바이트,
        "vocabulary_audit": 상태["vocab_audit"], "address_audit": 상태["address_audit"],
        "data_audit": 상태["data"]["audit"], "query_audit": 질의감사,
        "distance_audit": 상태["distance_audit"], "input_gates": 입력관문,
        "direct_audit": 직접감사, "activation_gates": 직접관문,
        "control_audit": 대조감사, "elapsed_seconds": time.perf_counter() - 시작,
    }
    원자JSON쓰기(경로들["smoke"], 결과)
    진행("SMOKE", verdict=결과["verdict"], queries=len(질의들), elapsed=f"{결과['elapsed_seconds']:.2f}")
    del 점수판
    return 0 if 통과 else 2


def 직접판(args):
    시작 = time.perf_counter()
    경로들 = 현재경로들(args)
    if not 경로들["smoke"].exists():
        raise RuntimeError("현재 코드·카드의 연기시험 PASS가 없다")
    연기 = json.loads(경로들["smoke"].read_text(encoding="utf-8"))
    현재코드, 현재카드 = 파일해시(경로들["code"]), 파일해시(경로들["card"])
    if 연기.get("verdict") != "GLIM3_356P_ACTUAL_TYPE_SMOKE_PASS" or 연기.get("code_sha256") != 현재코드 or 연기.get("card_sha256") != 현재카드:
        raise RuntimeError("연기시험 뒤 코드·카드가 바뀌었거나 PASS가 아니다")
    상태 = 준비(args, 직접바이트)
    질의들, 질의감사, 입력관문 = 질의와입력관문(상태, False)
    공통 = {
        "code_version": 코드버전, "code_sha256": 현재코드, "card_sha256": 현재카드,
        "smoke_sha256": 파일해시(경로들["smoke"]), "bytes": 직접바이트,
        "vocabulary_audit": 상태["vocab_audit"], "address_audit": 상태["address_audit"],
        "data_audit": 상태["data"]["audit"], "query_audit": 질의감사,
        "distance_audit": 상태["distance_audit"], "input_gates": 입력관문,
    }
    if not all(입력관문.values()):
        결과 = {**공통, "verdict": "GLIM3_356P_NOT_TESTED_INPUT_GATE", "scientific_scores_opened": False, "elapsed_seconds": time.perf_counter() - 시작}
        원자JSON쓰기(경로들["direct"], 결과)
        진행("VERDICT", verdict=결과["verdict"], elapsed=f"{결과['elapsed_seconds']:.2f}")
        return 2
    점수판, 직접감사, 직접관문, 대조감사 = 점수판준비(상태, 질의들)
    if not all(직접관문.values()):
        결과 = {
            **공통, "verdict": "GLIM3_356P_CCTC_INFORMATION_RATIO_ACTIVATION_FAIL",
            "scientific_scores_opened": False, "direct_audit": 직접감사,
            "activation_gates": 직접관문, "control_audit": 대조감사,
            "elapsed_seconds": time.perf_counter() - 시작,
        }
        원자JSON쓰기(경로들["direct"], 결과)
        진행("VERDICT", verdict=결과["verdict"], elapsed=f"{결과['elapsed_seconds']:.2f}")
        return 2
    성능 = 성능평가(상태, 질의들, 점수판)
    관문 = 성능["performance_gates"]
    if all(관문.values()):
        판정 = "GLIM3_356P_CCTC_INFORMATION_RATIO_DIRECT_PASS"
    elif 관문["target_unseen_information_positive_ge_050"] and 관문["main_minus_control_auc_ge_005"] and 관문["main_minus_control_ci_lower_gt_0"]:
        판정 = "GLIM3_356P_DIRECT_SIGNAL_ONLY"
    else:
        판정 = "GLIM3_356P_CCTC_INFORMATION_RATIO_DIRECT_FAIL"
    결과 = {
        **공통, "verdict": 판정, "scientific_scores_opened": True,
        "formula": "J_d=positive_Q8_PMI(C_d E_d C_d^T C_d); U+sum_d J_d",
        "direct_audit": 직접감사, "activation_gates": 직접관문,
        "control_audit": 대조감사, **성능,
        "elapsed_seconds": time.perf_counter() - 시작,
        "claim_boundary": "새 fold2 자연문에서 직접 관측선을 가린 거리별 CCTC 공기비의 엄격미본 다음낱말 순위만 판정했다.",
    }
    원자JSON쓰기(경로들["direct"], 결과)
    진행(
        "VERDICT", verdict=판정,
        main=f"{성능['metrics']['겹다리공기비']['auc']:.6f}",
        cctc=f"{성능['metrics']['CCTC']['auc']:.6f}",
        control=f"{성능['metrics'][성능['strongest_control']]['auc']:.6f}",
        elapsed=f"{결과['elapsed_seconds']:.2f}",
    )
    진행("RESULTS", path=str(경로들["direct"]))
    return 0 if 판정 == "GLIM3_356P_CCTC_INFORMATION_RATIO_DIRECT_PASS" else 2


def 자기시험():
    작업공간 = Path(__file__).resolve().parent
    m355 = 모듈읽기(작업공간 / 기반355이름, "glim3_356_self355")
    m322 = m355.모듈읽기(작업공간 / m355.기반322이름, "glim3_356_self322")
    C = sparse.csr_matrix(np.asarray([
        [0, 4, 0, 1, 0], [2, 0, 3, 0, 0], [0, 1, 0, 5, 0],
        [1, 0, 2, 0, 3], [0, 0, 1, 2, 0],
    ], dtype=np.int64))
    장 = {
        "csr": C, "csc": C.tocsc(), "eligible": np.asarray([True] * 5),
        "row_count": np.diff(C.indptr), "row_weight": np.asarray(C.sum(axis=1)).reshape(-1),
    }
    global 어휘폭
    원폭 = 어휘폭
    어휘폭 = 5
    try:
        주변 = 주변량(장, m322)
        M = C.toarray() @ C.toarray().T @ C.toarray()
        if not np.array_equal(주변["row"], M.sum(axis=1)) or not np.array_equal(주변["col"], M.sum(axis=0)):
            raise AssertionError("겹다리 주변량 dense 참조 불일치")
        가짜질의 = []
        for i in range(8):
            가짜질의.append({
                "context": [[거리, (i + 거리) % 8] for 거리 in range(1, 문맥창 + 1)]
            })
        대조, 감사 = 문맥소유권뒤섞기(가짜질의, 356_999)
        if not all(a["word_multiset_exact"] and a["word_identity_fixed_points"] == 0 for a in 감사[:2]):
            raise AssertionError("문맥소유권 대조 자기시험 실패")
    finally:
        어휘폭 = 원폭
    for 글자 in ("가", "글", "림", "힣"):
        비트 = m322.glim.encode_syllable(글자)
        if len(비트) != 58 or m322.glim.decode_syllable(비트) != 글자:
            raise AssertionError("GLIM58 왕복 실패")
    진행("SELFTEST", verdict="PASS")
    return 0


def 명령행():
    파서 = argparse.ArgumentParser(description="GLIM3 356P 거리별 겹다리 공기비 직접판")
    파서.add_argument("--self-test", action="store_true")
    파서.add_argument("--pipeline-smoke", action="store_true")
    파서.add_argument("--run-direct", action="store_true")
    파서.add_argument("--corpus", default=str(기본말뭉치))
    파서.add_argument("--output-dir", default=str(기본출력))
    args = 파서.parse_args()
    if sum((args.self_test, args.pipeline_smoke, args.run_direct)) != 1:
        파서.error("실행모드 하나만 고른다")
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
