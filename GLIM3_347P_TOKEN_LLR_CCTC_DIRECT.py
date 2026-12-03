#!/usr/bin/env python3
"""GLIM3 347P: 토큰 2x2 Q8 제곱근 우도증거로 CCTC 연결을 학습한다.

한 번의 관측/기대 비율만 보는 Q8-PPMI와 달리, 방향쌍의 2x2 표 전체와
누적 증거량을 원 연결값에 넣는다. 정답표지·역전파·외부 임베딩은 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import json
import math
import time
from array import array
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse


g = importlib.import_module("GLIM3_341A_2GB_후보없는_전체어휘_규모승격_COLAB")
b345 = importlib.import_module("GLIM3_345P_상보기억_분리합류_직접판")


코드버전 = "GLIM3_347P_TOKEN_LLR_CCTC_DIRECT_V1"
전체바이트 = 20_000_000
연기바이트 = 1_000_000
구간별질의 = 128
연기구간별질의 = 4
공통우주하한 = 20_000
뒤섞기씨앗들 = (347_101, 347_102, 347_103)

말뭉치기본 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
어휘기본 = Path(__file__).resolve().parent / "_glim3_322a_local" / "glim3_322a_vocabulary_addresses.json.gz"
결과기본 = Path(__file__).resolve().parent / "_glim3_347p_local" / "glim3_347p_token_llr_cctc_results.json"
연기결과기본 = Path(__file__).resolve().parent / "_glim3_347p_local" / "glim3_347p_token_llr_cctc_smoke.json"


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={값[열쇠]}" for 열쇠 in sorted(값))
    print(f"[{표지}] {꼬리}", flush=True)


def 부호Q8로그2비(분자: int, 분모: int) -> int:
    """Q8 log2(분자/분모). 0인 관측칸은 호출자가 건너뛴다."""
    if 분자 <= 0 or 분모 <= 0:
        raise ValueError("로그비의 분자·분모는 양수여야 한다")
    if 분자 == 분모:
        return 0
    if 분자 > 분모:
        return g.q8로그2비(분자, 분모)
    return -g.q8로그2비(분모, 분자)


def 우도증거값(동시: int, 출발합: int, 도착합: int, 전체: int) -> int:
    """양의 2x2 로그우도증거를 Q8 제곱근 눈금으로 돌려준다."""
    a = int(동시)
    행 = int(출발합)
    열 = int(도착합)
    n = int(전체)
    if not (0 < a <= 행 and a <= 열 and 행 <= n and 열 <= n):
        raise ValueError((a, 행, 열, n))
    if a * n <= 행 * 열:
        return 0
    bb = 행 - a
    cc = 열 - a
    dd = n - 행 - 열 + a
    if min(bb, cc, dd) < 0:
        raise ValueError((a, bb, cc, dd))
    누적 = 0
    for 관측, 행칸, 열칸 in (
        (a, 행, 열),
        (bb, 행, n - 열),
        (cc, n - 행, 열),
        (dd, n - 행, n - 열),
    ):
        if 관측:
            누적 += 관측 * 부호Q8로그2비(관측 * n, 행칸 * 열칸)
    if 누적 <= 0:
        return 0
    # 누적은 Q8 log2 우도다. <<8 뒤 정수제곱근은 Q8 sqrt(우도)를 만든다.
    return math.isqrt(누적 << 8)


def 우도그래프(
    쌍수: collections.Counter[int],
    행합: np.ndarray,
    진입합: np.ndarray,
    전체쌍: int,
    표지: str,
) -> dict[str, Any]:
    출발들 = array("I")
    도착들 = array("I")
    값들 = array("I")
    비양연관 = 0
    양연관_반올림0 = 0
    최대값 = 0
    for 열쇠, 생횟수 in 쌍수.items():
        출발, 도착 = divmod(int(열쇠), g.어휘폭)
        if int(생횟수) * int(전체쌍) <= int(행합[출발]) * int(진입합[도착]):
            비양연관 += 1
            continue
        값 = 우도증거값(int(생횟수), int(행합[출발]), int(진입합[도착]), int(전체쌍))
        if 값 <= 0:
            양연관_반올림0 += 1
            continue
        출발들.append(출발)
        도착들.append(도착)
        값들.append(값)
        최대값 = max(최대값, 값)

    출발배열 = np.frombuffer(출발들, dtype=np.uint32).astype(np.int32)
    도착배열 = np.frombuffer(도착들, dtype=np.uint32).astype(np.int32)
    값배열 = np.frombuffer(값들, dtype=np.uint32).astype(np.int64)
    csr = sparse.coo_matrix(
        (값배열, (출발배열, 도착배열)),
        shape=(g.어휘폭, g.어휘폭),
        dtype=np.int64,
    ).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    csc = csr.tocsc()
    csc.sort_indices()
    진입차수 = np.diff(csc.indptr).astype(np.int64)
    적격 = (진입차수 > 0) & (진입차수 <= g.다리열상한)
    최대행합 = int(np.max(np.asarray(csr.sum(axis=1), dtype=np.int64))) if csr.nnz else 0
    최대열합 = int(np.max(np.asarray(csr.sum(axis=0), dtype=np.int64))) if csr.nnz else 0
    진행(
        표지,
        positive_edges=csr.nnz,
        nonpositive_association=비양연관,
        positive_rounded_zero=양연관_반올림0,
        maximum_edge=최대값,
    )
    return {
        "csr": csr,
        "csc": csc,
        "eligible": 적격,
        "max_row_sum": 최대행합,
        "max_column_sum": 최대열합,
        "edge_audit": {
            "raw_pairs": len(쌍수),
            "positive_edges": int(csr.nnz),
            "nonpositive_association": 비양연관,
            "positive_rounded_zero": 양연관_반올림0,
            "maximum_edge": 최대값,
        },
    }


def 출발활성(그래프: dict[str, Any], 출발: int) -> bool:
    csr = 그래프["csr"]
    return int(csr.indptr[출발]) < int(csr.indptr[출발 + 1])


def 질의만들기(
    시험문서: dict[str, list[tuple[str, list[int]]]],
    직접쌍: set[int],
    기준장: dict[str, Any],
    구간목표: int,
    소금: bytes,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """주력장과 정답값을 보지 않고 기준장 활성만으로 질의를 고정한다."""
    질의들: list[dict[str, Any]] = []
    제외 = collections.Counter()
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
                if not 출발활성(기준장, int(출발)):
                    제외["baseline_source_empty"] += 1
                    continue
                위치해시 = hashlib.sha256(
                    해시바이트 + 소금 + str(위치).encode("ascii")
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
        "selection_depends_on_candidate": False,
        "exclusions": dict(제외),
    }


def 자기시험내용() -> dict[str, Any]:
    독립 = 우도증거값(5, 10, 10, 20)
    양성 = 우도증거값(8, 10, 10, 20)
    네배 = 우도증거값(32, 40, 40, 80)
    로그시험 = []
    for 분자, 분모 in ((2, 1), (3, 2), (5, 7), (17, 3), (31, 29)):
        정수 = 부호Q8로그2비(분자, 분모) / 256.0
        실수 = math.log2(분자 / 분모)
        로그시험.append(abs(정수 - 실수))
    관문 = {
        "independence_zero": 독립 == 0,
        "positive_association_positive": 양성 > 0,
        "fourfold_support_exact_double_root": 네배 == 2 * 양성,
        "q8_log_error_lt_1_over_256": max(로그시험) < (1 / 256),
    }
    return {
        "values": {"independent": 독립, "positive": 양성, "fourfold": 네배},
        "max_q8_log_error": max(로그시험),
        "gates": 관문,
        "passed": all(관문.values()),
    }


def 직접관문(
    질의들: list[dict[str, Any]],
    기준장: dict[str, Any],
    주력장: dict[str, Any],
    배선들: list[np.ndarray],
    배선감사: list[dict[str, Any]],
    이론감사: dict[str, int],
    공식: bool,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    캐시: dict[int, dict[str, Any]] = {}
    기준차이 = 0
    대조차이 = [0, 0, 0]
    주력발동 = 0
    참조 = []
    for 번호, 질의 in enumerate(질의들):
        출발 = 질의["source"]
        if 출발 not in 캐시:
            기준 = g.전체점수(기준장, 출발)
            주력상태 = g.공유상태(주력장, 출발)
            주력 = g.상태전체점수(주력장, 주력상태)
            대조들 = [g.상태전체점수(주력장, 주력상태, 배선) for 배선 in 배선들]
            캐시[출발] = {"baseline": 기준, "main": 주력, "controls": 대조들}
        행 = 캐시[출발]
        주력발동 += int(np.any(행["main"] > 0))
        기준차이 += int(not np.array_equal(행["main"], 행["baseline"]))
        for i, 대조 in enumerate(행["controls"]):
            대조차이[i] += int(not np.array_equal(행["main"], 대조))
        if 번호 < 4:
            기준exact = np.array_equal(행["baseline"], g.느린점수(기준장, 출발))
            주력exact = np.array_equal(행["main"], g.느린점수(주력장, 출발))
            대조exact = [
                np.array_equal(점수, g.느린점수(주력장, 출발, 배선))
                for 점수, 배선 in zip(행["controls"], 배선들)
            ]
            참조.append({
                "query": 번호,
                "baseline_exact": bool(기준exact),
                "main_exact": bool(주력exact),
                "controls_exact": [bool(값) for 값 in 대조exact],
            })
    수 = len(질의들)
    고정점exact = all(
        감사["fixed_points"] == 이론감사["theoretical_minimum_fixed_points"]
        for 감사 in 배선감사
    )
    자기 = 자기시험내용()
    기본관문 = {
        "G1_query_contract": (
            len({행["doc_hash"] for 행 in 질의들}) == 수
            and min(행["universe_size"] for 행 in 질의들) >= 공통우주하한
        ),
        "G2_candidate_activation_ge_090": 주력발동 / 수 >= 0.90,
        "G3_candidate_vs_baseline_difference_ge_020": 기준차이 / 수 >= 0.20,
        "G4_candidate_vs_each_control_difference_ge_020": all(차이 / 수 >= 0.20 for 차이 in 대조차이),
        "G5_derangement_minimum_fixed_points_exact": 고정점exact,
        "G6_first_four_reference_exact": all(
            행["baseline_exact"] and 행["main_exact"] and all(행["controls_exact"])
            for 행 in 참조
        ),
        "G7_likelihood_self_test": 자기["passed"],
    }
    if not 공식:
        # 연기시험은 구현 끝단만 판정하며 작은 자료의 효과크기를 성능문턱으로 쓰지 않는다.
        기본관문["G2_candidate_activation_ge_090"] = 주력발동 > 0
        기본관문["G3_candidate_vs_baseline_difference_ge_020"] = 기준차이 > 0
        기본관문["G4_candidate_vs_each_control_difference_ge_020"] = all(차이 > 0 for 차이 in 대조차이)
    return {
        "passed": all(기본관문.values()),
        "gates": 기본관문,
        "candidate_activation_rate": 주력발동 / 수,
        "candidate_vs_baseline_vector_difference": 기준차이 / 수,
        "candidate_vs_control_vector_difference": [차이 / 수 for 차이 in 대조차이],
        "derangement_theory": 이론감사,
        "derangement_audits": 배선감사,
        "reference_rows": 참조,
        "self_test": 자기,
    }, 캐시


def 붓스트랩(왼쪽: list[float], 오른쪽: list[float], 씨앗: int) -> list[float]:
    차이 = np.asarray(왼쪽, dtype=np.float64) - np.asarray(오른쪽, dtype=np.float64)
    난수 = np.random.default_rng(씨앗)
    표본 = np.empty(5_000, dtype=np.float64)
    for i in range(len(표본)):
        번호 = 난수.integers(0, len(차이), size=len(차이))
        표본[i] = float(np.mean(차이[번호]))
    return [float(np.quantile(표본, 0.025)), float(np.quantile(표본, 0.975))]


def 실행(인수: argparse.Namespace) -> int:
    시작 = time.perf_counter()
    공식 = not 인수.smoke
    바이트수 = 전체바이트 if 공식 else 연기바이트
    경계 = 바이트수 // 2
    구간목표 = 구간별질의 if 공식 else 연기구간별질의
    출력경로 = Path(인수.output or (결과기본 if 공식 else 연기결과기본))
    말뭉치 = Path(인수.corpus)
    어휘경로 = Path(인수.vocabulary)
    for 경로 in (말뭉치, 어휘경로):
        if not 경로.is_file():
            raise FileNotFoundError(경로)

    낱말들, _주소들, 주소감사 = g.어휘읽기(어휘경로, 기대해시=None)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    자료 = b345.말뭉치두물훑기(말뭉치, 낱말번호, 최대바이트=바이트수, 경계바이트=경계)
    기준장 = g.희소그래프(
        자료["full_pairs"], 자료["full_row"], 자료["full_incoming"],
        자료["totals"]["전체"], "GRAPH-PPMI",
    )
    주력장 = 우도그래프(
        자료["full_pairs"], 자료["full_row"], 자료["full_incoming"],
        자료["totals"]["전체"], "GRAPH-LLR",
    )
    배선들, 배선감사 = [], []
    for 씨앗 in 뒤섞기씨앗들:
        배선, 감사 = g.관계뒤섞기(자료["full_frequency"], 주력장, 씨앗)
        배선들.append(배선)
        배선감사.append(감사)
    이론감사 = b345.뒤섞기이론감사(자료["full_frequency"], 주력장)
    질의들, 질의감사 = 질의만들기(
        자료["test_documents"], 자료["full_seen"], 기준장,
        구간목표, b"|347P|" if 공식 else b"|347P-SMOKE|",
    )
    직접, 점수캐시 = 직접관문(
        질의들, 기준장, 주력장, 배선들, 배선감사, 이론감사, 공식
    )
    공통 = {
        "code_version": 코드버전,
        "mode": "official_direct" if 공식 else "actual_type_smoke",
        "configuration": {
            "corpus_bytes": 바이트수,
            "split_bytes": 경계,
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
            "ppmi_positive_edges": int(기준장["csr"].nnz),
            "llr_positive_edges": int(주력장["csr"].nnz),
            "llr_edge_audit": 주력장["edge_audit"],
            "llr_max_row_sum": 주력장["max_row_sum"],
            "llr_max_column_sum": 주력장["max_column_sum"],
        },
        "direct": 직접,
        "peak_rss_bytes": b345.현재RSS(),
        "provenance": {
            "corpus": str(말뭉치),
            "vocabulary": str(어휘경로),
            "source_sha256": g.파일해시(Path(__file__)),
            "card_sha256": g.파일해시(Path(__file__).with_name("GLIM3_347P_우도초과_연결학습_직접판카드.md")),
        },
    }
    if not 직접["passed"] or not 공식:
        판정 = (
            "GLIM3_347P_ACTUAL_TYPE_SMOKE_PASS"
            if 직접["passed"] and not 공식
            else "GLIM3_347P_DIRECT_ACTIVATION_FAIL_NO_SCORE"
        )
        결과 = {
            **공통,
            "verdict": 판정,
            "stop_reason": "completed_smoke" if not 공식 else "completed_no_score",
            "performance_opened": False,
            "elapsed_seconds": time.perf_counter() - 시작,
        }
        결과["result_sha256"] = g.원자JSON쓰기(출력경로, 결과)
        진행("VERDICT", verdict=판정, elapsed=f"{결과['elapsed_seconds']:.2f}", path=출력경로)
        return 0 if 판정.endswith("PASS") else 2

    이름들 = ["우도초과", "공기초과기준", "뒤섞기1", "뒤섞기2", "뒤섞기3"]
    지표 = {이름: collections.defaultdict(list) for 이름 in 이름들}
    후보지표 = {이름: collections.defaultdict(list) for 이름 in ("학습빈도", "어휘순", "낱말길이")}
    구간차이 = {"기존": [], "추가": []}
    어휘순점수 = np.arange(g.어휘폭, 0, -1, dtype=np.int64)
    최대길이 = max(len(낱말) for 낱말 in 낱말들)
    길이점수 = np.asarray([최대길이 - len(낱말) + 1 for 낱말 in 낱말들], dtype=np.int64)
    빈도점수 = np.asarray(자료["full_frequency"], dtype=np.int64)
    후보벡터 = {"학습빈도": 빈도점수, "어휘순": 어휘순점수, "낱말길이": 길이점수}

    for 순번, 질의 in enumerate(질의들, 1):
        출발, 표적, 우주 = 질의["source"], 질의["target"], 질의["universe"]
        캐시 = 점수캐시[출발]
        점수들 = {"우도초과": 캐시["main"], "공기초과기준": 캐시["baseline"]}
        for i, 점수 in enumerate(캐시["controls"]):
            점수들[f"뒤섞기{i + 1}"] = 점수
        행지표 = {}
        for 이름, 점수 in 점수들.items():
            값 = g.한질의지표(점수, 표적, 우주)
            행지표[이름] = 값
            for 열쇠, 수치 in 값.items():
                지표[이름][열쇠].append(float(수치))
        for 이름, 점수 in 후보벡터.items():
            값 = g.한질의지표(점수, 표적, 우주)
            for 열쇠, 수치 in 값.items():
                후보지표[이름][열쇠].append(float(수치))
        구간차이[질의["segment"]].append(
            행지표["우도초과"]["auc"] - 행지표["공기초과기준"]["auc"]
        )
        if 순번 % 32 == 0:
            진행("EVAL", rows=순번, total=len(질의들))

    평균 = {
        이름: {열쇠: float(np.mean(값)) for 열쇠, 값 in 열들.items()}
        for 이름, 열들 in 지표.items()
    }
    후보평균 = {
        이름: {열쇠: float(np.mean(값)) for 열쇠, 값 in 열들.items()}
        for 이름, 열들 in 후보지표.items()
    }
    최강뒤섞기 = max((평균[f"뒤섞기{i}"]["auc"], f"뒤섞기{i}") for i in range(1, 4))[1]
    최강후보전용 = max((후보평균[이름]["auc"], 이름) for 이름 in 후보평균)[1]
    기준구간 = 붓스트랩(지표["우도초과"]["auc"], 지표["공기초과기준"]["auc"], 347_901)
    대조구간 = 붓스트랩(지표["우도초과"]["auc"], 지표[최강뒤섞기]["auc"], 347_902)
    관문 = {
        "G1_llr_minus_ppmi_auc_ge_001": 평균["우도초과"]["auc"] - 평균["공기초과기준"]["auc"] >= 0.010,
        "G2_llr_minus_ppmi_ci_lower_gt_0": 기준구간[0] > 0,
        "G3_no_segment_retreat": all(float(np.mean(값)) >= 0 for 값 in 구간차이.values()),
        "G4_top100_gain_ge_003": 평균["우도초과"]["top100"] - 평균["공기초과기준"]["top100"] >= 0.030,
        "G5_top1000_nonretreat": 평균["우도초과"]["top1000"] >= 평균["공기초과기준"]["top1000"],
        "G6_llr_minus_deranged_auc_ge_003": 평균["우도초과"]["auc"] - 평균[최강뒤섞기]["auc"] >= 0.030,
        "G7_llr_minus_deranged_ci_lower_gt_0": 대조구간[0] > 0,
        "G8_llr_minus_candidate_only_auc_ge_005": 평균["우도초과"]["auc"] - 후보평균[최강후보전용]["auc"] >= 0.050,
        "G9_target_positive_within_001": 평균["우도초과"]["target_positive"] >= 평균["공기초과기준"]["target_positive"] - 0.01,
    }
    판정 = "GLIM3_347P_TOKEN_LLR_CCTC_PASS" if all(관문.values()) else "GLIM3_347P_TOKEN_LLR_CCTC_FAIL"
    결과 = {
        **공통,
        "verdict": 판정,
        "stop_reason": "completed",
        "performance_opened": True,
        "means": 평균,
        "candidate_only_means": 후보평균,
        "delta": {
            "llr_minus_ppmi_auc": 평균["우도초과"]["auc"] - 평균["공기초과기준"]["auc"],
            "llr_minus_ppmi_top100": 평균["우도초과"]["top100"] - 평균["공기초과기준"]["top100"],
            "llr_minus_ppmi_top1000": 평균["우도초과"]["top1000"] - 평균["공기초과기준"]["top1000"],
            "llr_minus_strongest_deranged_auc": 평균["우도초과"]["auc"] - 평균[최강뒤섞기]["auc"],
            "llr_minus_strongest_candidate_only_auc": 평균["우도초과"]["auc"] - 후보평균[최강후보전용]["auc"],
            "segment_llr_minus_ppmi": {구간: float(np.mean(값)) for 구간, 값 in 구간차이.items()},
        },
        "bootstrap": {"vs_ppmi_auc": 기준구간, "vs_deranged_auc": 대조구간},
        "strongest_deranged": 최강뒤섞기,
        "strongest_candidate_only": 최강후보전용,
        "performance_gates": 관문,
        "elapsed_seconds": time.perf_counter() - 시작,
        "claim_boundary": [
            "20MB 자연 엄격미본 전체어휘 순위에서 토큰 2x2 제곱근 우도 연결값만 판정한다.",
            "2GB 재현, 생성, BPC, 역할결속, 실제 packed-XNOR 실행은 판정하지 않는다.",
        ],
    }
    결과["result_sha256"] = g.원자JSON쓰기(출력경로, 결과)
    진행(
        "VERDICT",
        verdict=판정,
        llr=f"{평균['우도초과']['auc']:.6f}",
        ppmi=f"{평균['공기초과기준']['auc']:.6f}",
        delta=f"{결과['delta']['llr_minus_ppmi_auc']:+.6f}",
        top100=f"{결과['delta']['llr_minus_ppmi_top100']:+.6f}",
        elapsed=f"{결과['elapsed_seconds']:.2f}",
        path=출력경로,
    )
    return 0 if 판정.endswith("PASS") else 2


def 인수읽기() -> argparse.Namespace:
    파서 = argparse.ArgumentParser()
    파서.add_argument("--corpus", default=str(말뭉치기본))
    파서.add_argument("--vocabulary", default=str(어휘기본))
    파서.add_argument("--output", default=None)
    파서.add_argument("--smoke", action="store_true")
    파서.add_argument("--self-test", action="store_true")
    return 파서.parse_args()


def main() -> int:
    인수 = 인수읽기()
    if 인수.self_test:
        결과 = 자기시험내용()
        print(json.dumps(결과, ensure_ascii=False, indent=2))
        return 0 if 결과["passed"] else 2
    return 실행(인수)


if __name__ == "__main__":
    raise SystemExit(main())
