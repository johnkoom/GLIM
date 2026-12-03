#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 345P — 두 시기의 Q8 연결눈금을 보존한 상보기억 분리합류.

느린 앞물과 빠른 뒷물을 각각 독립 PPMI 장으로 학습하고, 두 장의 CCTC
예측만 1:1 정수합한다. 외부 모델, 역전파, float 학습, 표지 학습은 없다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np


g = importlib.import_module("GLIM3_341A_2GB_후보없는_전체어휘_규모승격_COLAB")

코드버전 = "GLIM3_345P_COMPLEMENTARY_MEMORY_SEPARATE_READ_V1"
앞물바이트 = 10_000_000
전체바이트 = 20_000_000
구간별질의 = 128
공통우주하한 = 20_000
뒤섞기씨앗들 = (345_101, 345_102, 345_103)
출력기본 = Path(__file__).resolve().parent / "_glim3_345p_local" / "glim3_345p_complementary_memory_results.json"
말뭉치기본 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
어휘기본 = Path(__file__).resolve().parent / "_glim3_322a_local" / "glim3_322a_vocabulary_addresses.json.gz"


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={값[열쇠]}" for 열쇠 in sorted(값))
    print(f"[{표지}] {꼬리}", flush=True)


def 현재RSS() -> int | None:
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None


def 합계(왼쪽: np.ndarray, 오른쪽: np.ndarray) -> np.ndarray:
    if 왼쪽.shape != (g.어휘폭,) or 오른쪽.shape != (g.어휘폭,):
        raise RuntimeError("상보기억 점수폭 불일치")
    최대왼쪽 = int(np.max(왼쪽, initial=0))
    최대오른쪽 = int(np.max(오른쪽, initial=0))
    if 최대왼쪽 > np.iinfo(np.int64).max - 최대오른쪽:
        raise OverflowError("상보기억 정수합 int64 상계 초과")
    결과 = 왼쪽 + 오른쪽
    if np.any(결과 < 0):
        raise RuntimeError("상보기억 정수합 음수")
    return 결과


def 말뭉치두물훑기(
    경로: Path,
    낱말번호: dict[str, int],
    최대바이트: int = 전체바이트,
    경계바이트: int = 앞물바이트,
) -> dict[str, Any]:
    """완전행 문서를 앞물/뒷물로 나누고 시험 1%를 두 장 모두에서 제외한다."""
    쌍수 = {"기존": collections.Counter(), "추가": collections.Counter()}
    행합 = {구간: np.zeros(g.어휘폭, dtype=np.int64) for 구간 in 쌍수}
    진입합 = {구간: np.zeros(g.어휘폭, dtype=np.int64) for 구간 in 쌍수}
    빈도 = {구간: np.zeros(g.어휘폭, dtype=np.int64) for 구간 in 쌍수}
    전체쌍수 = collections.Counter()
    전체행 = np.zeros(g.어휘폭, dtype=np.int64)
    전체진입 = np.zeros(g.어휘폭, dtype=np.int64)
    전체빈도 = np.zeros(g.어휘폭, dtype=np.int64)
    전체직접쌍: set[int] = set()
    총쌍 = {"기존": 0, "추가": 0, "전체": 0}
    시험문서: dict[str, list[tuple[str, list[int]]]] = {"기존": [], "추가": []}
    본문서: set[bytes] = set()
    읽은바이트 = 0
    원시행 = 0
    중복 = 0
    경계행제외 = 0
    with 경로.open("rb") as 손잡이:
        while 읽은바이트 < 최대바이트:
            시작 = 읽은바이트
            원시 = 손잡이.readline()
            if not 원시:
                break
            끝 = 시작 + len(원시)
            if 끝 > 최대바이트:
                break
            읽은바이트 = 끝
            원시행 += 1
            if 시작 < 경계바이트 < 끝:
                경계행제외 += 1
                continue
            구간 = "기존" if 끝 <= 경계바이트 else "추가"
            낱말들 = g.한글낱말들(원시)
            if 낱말들 is None:
                continue
            문서해시 = g.정규해시(낱말들)
            if 문서해시 in 본문서:
                중복 += 1
                continue
            본문서.add(문서해시)
            번호열 = [낱말번호.get(낱말, -1) for 낱말 in 낱말들]
            if g.시험접기(문서해시):
                시험문서[구간].append((문서해시.hex(), 번호열))
                continue
            유효번호 = [번호 for 번호 in 번호열 if 번호 >= 0]
            if 유효번호:
                np.add.at(빈도[구간], 유효번호, 1)
                np.add.at(전체빈도, 유효번호, 1)
            for 출발, 도착 in zip(번호열, 번호열[1:]):
                if 출발 < 0 or 도착 < 0:
                    continue
                열쇠 = int(출발) * g.어휘폭 + int(도착)
                쌍수[구간][열쇠] += 1
                행합[구간][출발] += 1
                진입합[구간][도착] += 1
                총쌍[구간] += 1
                전체쌍수[열쇠] += 1
                전체행[출발] += 1
                전체진입[도착] += 1
                총쌍["전체"] += 1
                전체직접쌍.add(열쇠)
    return {
        "pairs": 쌍수,
        "row": 행합,
        "incoming": 진입합,
        "frequency": 빈도,
        "totals": 총쌍,
        "full_pairs": 전체쌍수,
        "full_row": 전체행,
        "full_incoming": 전체진입,
        "full_frequency": 전체빈도,
        "full_seen": 전체직접쌍,
        "test_documents": 시험문서,
        "audit": {
            "bytes_read": 읽은바이트,
            "raw_lines": 원시행,
            "unique_documents": len(본문서),
            "duplicates_removed": 중복,
            "boundary_rows_excluded": 경계행제외,
            "unique_pairs": {구간: len(값) for 구간, 값 in 쌍수.items()},
            "full_unique_pairs": len(전체쌍수),
            "pair_events": 총쌍,
            "test_documents": {구간: len(값) for 구간, 값 in 시험문서.items()},
        },
    }


def 출발활성(그래프: dict[str, Any], 출발: int) -> bool:
    csr = 그래프["csr"]
    return int(csr.indptr[출발]) < int(csr.indptr[출발 + 1])


def 질의만들기(
    시험문서: dict[str, list[tuple[str, list[int]]]],
    직접쌍: set[int],
    느린장: dict[str, Any],
    빠른장: dict[str, Any],
    한장: dict[str, Any],
    구간목표: int = 구간별질의,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[int, dict[str, np.ndarray]]]:
    질의들: list[dict[str, Any]] = []
    제외 = collections.Counter()
    점수캐시: dict[int, dict[str, np.ndarray]] = {}
    우주캐시: dict[int, np.ndarray] = {}
    for 구간 in ("기존", "추가"):
        뽑음 = 0
        for 문서해시, 번호열 in sorted(시험문서[구간], key=lambda 행: 행[0]):
            후보 = []
            해시바이트 = bytes.fromhex(문서해시)
            for 위치, (출발, 표적) in enumerate(zip(번호열, 번호열[1:])):
                if 출발 < 0 or 표적 < 0 or 출발 == 표적:
                    continue
                정방 = int(출발) * g.어휘폭 + int(표적)
                역방 = int(표적) * g.어휘폭 + int(출발)
                if 정방 in 직접쌍 or 역방 in 직접쌍:
                    제외["direct_pair"] += 1
                    continue
                if not all(출발활성(장, int(출발)) for 장 in (느린장, 빠른장, 한장)):
                    제외["lane_source_empty"] += 1
                    continue
                위치해시 = hashlib.sha256(
                    해시바이트 + b"|345P|" + str(위치).encode("ascii")
                ).digest()
                후보.append((위치해시, 위치, int(출발), int(표적)))
            if not 후보:
                continue
            _위치해시, 위치, 출발, 표적 = min(후보, key=lambda 행: 행[0])
            if 출발 not in 우주캐시:
                우주캐시[출발] = g.평가우주(출발, 직접쌍)
            우주 = 우주캐시[출발]
            if int(np.count_nonzero(우주)) < 공통우주하한 or not bool(우주[표적]):
                제외["universe"] += 1
                continue
            if 출발 not in 점수캐시:
                느린상태 = g.공유상태(느린장, 출발)
                빠른상태 = g.공유상태(빠른장, 출발)
                한상태 = g.공유상태(한장, 출발)
                느린점수 = g.상태전체점수(느린장, 느린상태)
                빠른점수 = g.상태전체점수(빠른장, 빠른상태)
                한점수 = g.상태전체점수(한장, 한상태)
                if not all(np.any(점수 > 0) for 점수 in (느린점수, 빠른점수, 한점수)):
                    제외["lane_score_inactive"] += 1
                    continue
                점수캐시[출발] = {
                    "slow_state": 느린상태,
                    "fast_state": 빠른상태,
                    "pooled_state": 한상태,
                    "slow": 느린점수,
                    "fast": 빠른점수,
                    "pooled": 한점수,
                    "dual": 합계(느린점수, 빠른점수),
                }
            질의들.append({
                "query_id": len(질의들),
                "segment": 구간,
                "doc_hash": 문서해시,
                "position": 위치,
                "source": 출발,
                "target": 표적,
                "universe": 우주.copy(),
                "universe_size": int(np.count_nonzero(우주)),
            })
            뽑음 += 1
            if 뽑음 == 구간목표:
                break
        if 뽑음 != 구간목표:
            raise RuntimeError(f"{구간} 질의수율 {뽑음}/{구간목표}")
    return 질의들, {
        "queries": len(질의들),
        "per_segment": dict(collections.Counter(행["segment"] for 행 in 질의들)),
        "unique_documents": len({행["doc_hash"] for 행 in 질의들}),
        "unique_sources": len({행["source"] for 행 in 질의들}),
        "minimum_universe": min(행["universe_size"] for 행 in 질의들),
        "exclusions": dict(제외),
    }, 점수캐시


def 뒤섞기이론감사(빈도: np.ndarray, 그래프: dict[str, Any]) -> dict[str, int]:
    csr, csc = 그래프["csr"], 그래프["csc"]
    진입 = np.diff(csc.indptr)
    진출 = np.diff(csr.indptr)
    칸수 = collections.Counter(
        (g.칸값(빈도[번호]), g.칸값(진입[번호]), g.칸값(진출[번호]))
        for 번호 in range(g.어휘폭)
    )
    이론최소고정 = sum(1 for 크기 in 칸수.values() if 크기 == 1)
    return {
        "bins": len(칸수),
        "singleton_bins": 이론최소고정,
        "theoretical_minimum_fixed_points": 이론최소고정,
        "maximum_movable": g.어휘폭 - 이론최소고정,
    }


def 직접관문(
    질의들: list[dict[str, Any]],
    점수캐시: dict[int, dict[str, np.ndarray]],
    느린장: dict[str, Any],
    빠른장: dict[str, Any],
    한장: dict[str, Any],
    배선들: list[np.ndarray],
    배선감사: list[dict[str, Any]],
    이론감사: dict[str, int],
) -> tuple[dict[str, Any], dict[int, list[np.ndarray]]]:
    한장차이 = 0
    대조차이 = [0 for _ in 배선들]
    대조캐시: dict[int, list[np.ndarray]] = {}
    참조 = []
    for 번호, 질의 in enumerate(질의들):
        출발 = 질의["source"]
        캐시 = 점수캐시[출발]
        if 출발 not in 대조캐시:
            대조캐시[출발] = [
                합계(
                    캐시["slow"],
                    g.상태전체점수(빠른장, 캐시["fast_state"], 배선),
                )
                for 배선 in 배선들
            ]
        한장차이 += int(not np.array_equal(캐시["dual"], 캐시["pooled"]))
        for i, 대조점수 in enumerate(대조캐시[출발]):
            대조차이[i] += int(not np.array_equal(캐시["dual"], 대조점수))
        if 번호 < 4:
            느린참조 = g.느린점수(느린장, 출발)
            빠른참조 = g.느린점수(빠른장, 출발)
            한참조 = g.느린점수(한장, 출발)
            대조참조 = 합계(느린참조, g.느린점수(빠른장, 출발, 배선들[0]))
            참조.append({
                "query": 번호,
                "slow_exact": bool(np.array_equal(캐시["slow"], 느린참조)),
                "fast_exact": bool(np.array_equal(캐시["fast"], 빠른참조)),
                "pooled_exact": bool(np.array_equal(캐시["pooled"], 한참조)),
                "dual_exact": bool(np.array_equal(캐시["dual"], 합계(느린참조, 빠른참조))),
                "deranged_exact": bool(np.array_equal(대조캐시[출발][0], 대조참조)),
            })
    수 = len(질의들)
    고정점exact = all(
        int(감사["fixed_points"]) == 이론감사["theoretical_minimum_fixed_points"]
        for 감사 in 배선감사
    )
    관문 = {
        "G1_actual_types_end_to_end": True,
        "G2_256_queries_balanced_no_leak": (
            수 == 2 * 구간별질의
            and len({행["doc_hash"] for 행 in 질의들}) == 수
            and min(행["universe_size"] for 행 in 질의들) >= 공통우주하한
        ),
        "G3_both_lanes_active_all_queries": all(
            np.any(점수캐시[행["source"]][이름] > 0)
            for 행 in 질의들 for 이름 in ("slow", "fast")
        ),
        "G4_dual_vs_pooled_vector_difference_ge_020": 한장차이 / 수 >= 0.20,
        "G5_dual_vs_each_deranged_difference_ge_020": all(차이 / 수 >= 0.20 for 차이 in 대조차이),
        "G6_derangement_reaches_theoretical_minimum_fixed_points": 고정점exact,
        "G7_first4_all_integer_references_exact": all(
            all(
                행[열쇠]
                for 열쇠 in (
                    "slow_exact", "fast_exact", "pooled_exact", "dual_exact", "deranged_exact"
                )
            )
            for 행 in 참조
        ),
    }
    return {
        "performance_opened": False,
        "dual_vs_pooled_vector_difference": 한장차이 / 수,
        "dual_vs_deranged_vector_difference": [차이 / 수 for 차이 in 대조차이],
        "derangement_theory": 이론감사,
        "derangement_audits": 배선감사,
        "reference_audit": 참조,
        "gates": 관문,
        "passed": all(관문.values()),
    }, 대조캐시


def 붓스트랩(왼쪽: list[float], 오른쪽: list[float], 씨앗: int = 345_901) -> list[float]:
    차이 = np.asarray(왼쪽, dtype=np.float64) - np.asarray(오른쪽, dtype=np.float64)
    난수 = np.random.default_rng(씨앗)
    표본 = np.empty(5_000, dtype=np.float64)
    for i in range(len(표본)):
        번호 = 난수.integers(0, len(차이), size=len(차이))
        표본[i] = float(np.mean(차이[번호]))
    return [float(np.quantile(표본, 0.025)), float(np.quantile(표본, 0.975))]


def 실행(인수: argparse.Namespace) -> int:
    시작 = time.perf_counter()
    말뭉치 = Path(인수.corpus)
    어휘경로 = Path(인수.vocabulary)
    출력경로 = Path(인수.output)
    for 경로 in (말뭉치, 어휘경로):
        if not 경로.is_file():
            raise FileNotFoundError(경로)
    낱말들, _주소들, 주소감사 = g.어휘읽기(어휘경로, 기대해시=None)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    자료 = 말뭉치두물훑기(말뭉치, 낱말번호)
    느린장 = g.희소그래프(
        자료["pairs"]["기존"], 자료["row"]["기존"], 자료["incoming"]["기존"],
        자료["totals"]["기존"], "GRAPH-SLOW",
    )
    빠른장 = g.희소그래프(
        자료["pairs"]["추가"], 자료["row"]["추가"], 자료["incoming"]["추가"],
        자료["totals"]["추가"], "GRAPH-FAST",
    )
    한장 = g.희소그래프(
        자료["full_pairs"], 자료["full_row"], 자료["full_incoming"],
        자료["totals"]["전체"], "GRAPH-POOLED",
    )
    배선들, 배선감사 = [], []
    for 씨앗 in 뒤섞기씨앗들:
        배선, 감사 = g.관계뒤섞기(자료["frequency"]["추가"], 빠른장, 씨앗)
        배선들.append(배선)
        배선감사.append(감사)
    이론감사 = 뒤섞기이론감사(자료["frequency"]["추가"], 빠른장)
    질의들, 질의감사, 점수캐시 = 질의만들기(
        자료["test_documents"], 자료["full_seen"], 느린장, 빠른장, 한장
    )
    직접, 대조캐시 = 직접관문(
        질의들, 점수캐시, 느린장, 빠른장, 한장, 배선들, 배선감사, 이론감사
    )
    공통 = {
        "code_version": 코드버전,
        "configuration": {
            "corpus_bytes": 전체바이트,
            "split_bytes": 앞물바이트,
            "vocabulary": g.어휘폭,
            "queries": len(질의들),
            "backprop_used": False,
            "float_learning_used": False,
            "external_pretrained_model_used": False,
            "packed_xnor_executed": 0,
        },
        "address_audit": 주소감사,
        "scan_audit": 자료["audit"],
        "query_audit": 질의감사,
        "graphs": {
            "slow_positive_edges": int(느린장["csr"].nnz),
            "fast_positive_edges": int(빠른장["csr"].nnz),
            "pooled_positive_edges": int(한장["csr"].nnz),
        },
        "direct": 직접,
        "peak_rss_bytes": 현재RSS(),
        "provenance": {
            "corpus": str(말뭉치),
            "vocabulary": str(어휘경로),
            "source_sha256": g.파일해시(Path(__file__)),
            "card_sha256": g.파일해시(Path(__file__).with_name("GLIM3_345P_상보기억_분리합류_직접판카드.md")),
        },
    }
    if not 직접["passed"]:
        결과 = {
            **공통,
            "verdict": "GLIM3_345P_DIRECT_ACTIVATION_FAIL_NO_SCORE",
            "stop_reason": "completed_no_score",
            "elapsed_seconds": time.perf_counter() - 시작,
            "performance_opened": False,
        }
        결과["result_sha256"] = g.원자JSON쓰기(출력경로, 결과)
        진행("VERDICT", verdict=결과["verdict"], elapsed=f"{결과['elapsed_seconds']:.2f}", path=출력경로)
        return 2

    이름들 = ["상보기억", "한장기준", "느린장", "빠른장", "뒤섞기1", "뒤섞기2", "뒤섞기3"]
    지표 = {이름: collections.defaultdict(list) for 이름 in 이름들}
    구간차이 = {"기존": [], "추가": []}
    for 순번, 질의 in enumerate(질의들, 1):
        출발, 표적, 우주 = 질의["source"], 질의["target"], 질의["universe"]
        캐시 = 점수캐시[출발]
        점수들 = {
            "상보기억": 캐시["dual"],
            "한장기준": 캐시["pooled"],
            "느린장": 캐시["slow"],
            "빠른장": 캐시["fast"],
        }
        for i, 점수 in enumerate(대조캐시[출발]):
            점수들[f"뒤섞기{i + 1}"] = 점수
        행지표 = {}
        for 이름, 점수 in 점수들.items():
            값 = g.한질의지표(점수, 표적, 우주)
            행지표[이름] = 값
            for 열쇠, 수치 in 값.items():
                지표[이름][열쇠].append(float(수치))
        구간차이[질의["segment"]].append(
            행지표["상보기억"]["auc"] - 행지표["한장기준"]["auc"]
        )
        if 순번 % 32 == 0:
            진행("EVAL", rows=순번, total=len(질의들))
    평균 = {
        이름: {열쇠: float(np.mean(값)) for 열쇠, 값 in 열들.items()}
        for 이름, 열들 in 지표.items()
    }
    최강뒤섞기 = max((평균[f"뒤섞기{i}"]["auc"], f"뒤섞기{i}") for i in range(1, 4))[1]
    기준구간 = 붓스트랩(지표["상보기억"]["auc"], 지표["한장기준"]["auc"], 345_901)
    대조구간 = 붓스트랩(지표["상보기억"]["auc"], 지표[최강뒤섞기]["auc"], 345_902)
    관문 = {
        "G1_dual_minus_pooled_auc_ge_001": 평균["상보기억"]["auc"] - 평균["한장기준"]["auc"] >= 0.010,
        "G2_dual_minus_pooled_ci_lower_gt_0": 기준구간[0] > 0,
        "G3_no_segment_retreat": all(float(np.mean(값)) >= 0.0 for 값 in 구간차이.values()),
        "G4_top1000_nonretreat": 평균["상보기억"]["top1000"] >= 평균["한장기준"]["top1000"],
        "G5_dual_minus_deranged_auc_ge_003": 평균["상보기억"]["auc"] - 평균[최강뒤섞기]["auc"] >= 0.030,
        "G6_dual_minus_deranged_ci_lower_gt_0": 대조구간[0] > 0,
        "G7_target_positive_within_001": 평균["상보기억"]["target_positive"] >= 평균["한장기준"]["target_positive"] - 0.01,
    }
    판정 = "GLIM3_345P_COMPLEMENTARY_MEMORY_PASS" if all(관문.values()) else "GLIM3_345P_COMPLEMENTARY_MEMORY_FAIL"
    결과 = {
        **공통,
        "verdict": 판정,
        "stop_reason": "completed",
        "performance_opened": True,
        "means": 평균,
        "delta": {
            "dual_minus_pooled_auc": 평균["상보기억"]["auc"] - 평균["한장기준"]["auc"],
            "dual_minus_strongest_deranged_auc": 평균["상보기억"]["auc"] - 평균[최강뒤섞기]["auc"],
            "segment_dual_minus_pooled": {구간: float(np.mean(값)) for 구간, 값 in 구간차이.items()},
        },
        "bootstrap": {"vs_pooled_auc": 기준구간, "vs_deranged_auc": 대조구간},
        "strongest_deranged": 최강뒤섞기,
        "performance_gates": 관문,
        "elapsed_seconds": time.perf_counter() - 시작,
        "claim_boundary": [
            "20MB 자연 엄격미본 전체어휘 순위에서 두 시기 연결눈금 분리의 효과만 판정한다.",
            "2GB 재현, 생성, BPC, 역할결속, 실제 packed-XNOR 실행은 판정하지 않는다.",
        ],
    }
    결과["result_sha256"] = g.원자JSON쓰기(출력경로, 결과)
    진행(
        "VERDICT", verdict=판정,
        dual=f"{평균['상보기억']['auc']:.6f}", pooled=f"{평균['한장기준']['auc']:.6f}",
        delta=f"{결과['delta']['dual_minus_pooled_auc']:+.6f}",
        elapsed=f"{결과['elapsed_seconds']:.2f}", path=출력경로,
    )
    return 0 if 판정.endswith("PASS") else 2


def 자기시험() -> int:
    a = np.zeros(g.어휘폭, dtype=np.int64)
    b = np.zeros(g.어휘폭, dtype=np.int64)
    a[:3] = (0, 1, 2)
    b[:3] = (3, 4, 5)
    기대 = np.zeros(g.어휘폭, dtype=np.int64)
    기대[:3] = (3, 5, 7)
    if not np.array_equal(합계(a, b), 기대):
        raise AssertionError("상보기억 합계 자기시험 실패")
    다중집합들 = ([1, 1, 1, 2, 2], [1, 1, 1, 1, 2, 3], [1, 2, 3, 4])
    for 값들 in 다중집합들:
        최빈 = max(collections.Counter(값들).values())
        이론일치최소 = max(0, 2 * 최빈 - len(값들))
        정렬 = sorted(값들)
        회전 = 정렬[최빈:] + 정렬[:최빈]
        실제일치 = sum(a == b for a, b in zip(정렬, 회전))
        if 실제일치 != 이론일치최소:
            raise AssertionError("다중집합 최대무고정 자기시험 실패")
    진행("SELFTEST", complementary_sum="PASS", multiset_ceiling="PASS")
    return 0


def 인수읽기() -> argparse.Namespace:
    파서 = argparse.ArgumentParser()
    파서.add_argument("--corpus", default=str(말뭉치기본))
    파서.add_argument("--vocabulary", default=str(어휘기본))
    파서.add_argument("--output", default=str(출력기본))
    파서.add_argument("--self-test", action="store_true")
    인수, _알수없음 = 파서.parse_known_args()
    return 인수


def main() -> int:
    인수 = 인수읽기()
    if 인수.self_test:
        return 자기시험()
    return 실행(인수)


if __name__ == "__main__":
    raise SystemExit(main())
