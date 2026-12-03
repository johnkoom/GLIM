#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 346P — 앞물/뒷물 연결이 한 CCTC 경로에서 만나는 교차시간 합성."""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import importlib
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy import sparse


p345 = importlib.import_module("GLIM3_345P_상보기억_분리합류_직접판")
g = p345.g

코드버전 = "GLIM3_346P_CROSS_TIME_RELATION_COMPOSITION_V1"
말뭉치기본 = p345.말뭉치기본
어휘기본 = p345.어휘기본
출력기본 = Path(__file__).resolve().parent / "_glim3_346p_local" / "glim3_346p_cross_time_composition_results.json"


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={값[열쇠]}" for 열쇠 in sorted(값))
    print(f"[{표지}] {꼬리}", flush=True)


def 그래프감싸기(csr: sparse.csr_matrix, 표지: str) -> dict[str, Any]:
    csr = csr.astype(np.int64).tocsr()
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    if csr.shape != (g.어휘폭, g.어휘폭) or np.any(csr.data <= 0):
        raise RuntimeError(f"{표지} 합친장 계약 불일치")
    csc = csr.tocsc()
    csc.sort_indices()
    진입차수 = np.diff(csc.indptr).astype(np.int64)
    적격 = (진입차수 > 0) & (진입차수 <= g.다리열상한)
    최대행합 = int(np.max(np.asarray(csr.sum(axis=1), dtype=np.int64)))
    최대열합 = int(np.max(np.asarray(csr.sum(axis=0), dtype=np.int64)))
    if 최대행합 < 0 or 최대열합 < 0:
        raise OverflowError(f"{표지} 합친장 합계 overflow")
    진행(표지, positive_edges=csr.nnz, eligible=int(적격.sum()))
    return {
        "csr": csr,
        "csc": csc,
        "eligible": 적격,
        "max_row_sum": 최대행합,
        "max_column_sum": 최대열합,
    }


def 양끝점재명명(csr: sparse.csr_matrix, 배선: np.ndarray) -> sparse.csr_matrix:
    """old u->v를 perm(u)->perm(v)로 옮겨 빠른장 내부구조만 보존한다."""
    if 배선.shape != (g.어휘폭,) or len(np.unique(배선)) != g.어휘폭:
        raise RuntimeError("빠른장 양끝점 배선이 순열이 아님")
    coo = csr.tocoo(copy=False)
    결과 = sparse.coo_matrix(
        (coo.data.copy(), (배선[coo.row], 배선[coo.col])),
        shape=csr.shape,
        dtype=np.int64,
    ).tocsr()
    결과.sum_duplicates()
    결과.sort_indices()
    if 결과.nnz != csr.nnz or int(결과.data.sum()) != int(csr.data.sum()):
        raise RuntimeError("빠른장 재명명 값·선수 보존 실패")
    return 결과


def 더하기상계(왼쪽: sparse.csr_matrix, 오른쪽: sparse.csr_matrix) -> sparse.csr_matrix:
    최대왼쪽 = int(np.max(왼쪽.data, initial=0))
    최대오른쪽 = int(np.max(오른쪽.data, initial=0))
    if 최대왼쪽 > np.iinfo(np.int64).max - 최대오른쪽:
        raise OverflowError("연결장 int64 덧셈 상계 초과")
    return (왼쪽 + 오른쪽).astype(np.int64).tocsr()


def 점수캐시만들기(그래프: dict[str, Any], 질의들: list[dict[str, Any]]) -> dict[int, np.ndarray]:
    결과 = {}
    for 출발 in sorted({행["source"] for 행 in 질의들}):
        결과[출발] = g.전체점수(그래프, 출발)
    return 결과


def 자기시험() -> int:
    행 = np.array([0, 0, 1, 2], dtype=np.int32)
    열 = np.array([1, 2, 2, 3], dtype=np.int32)
    값 = np.array([2, 3, 5, 7], dtype=np.int64)
    원본 = sparse.coo_matrix((값, (행, 열)), shape=(g.어휘폭, g.어휘폭)).tocsr()
    배선 = np.arange(g.어휘폭, dtype=np.int32)
    배선[:4] = np.array([2, 3, 0, 1], dtype=np.int32)
    이동 = 양끝점재명명(원본, 배선)
    for u, v, 값0 in zip(행, 열, 값):
        if int(이동[배선[u], 배선[v]]) != int(값0):
            raise AssertionError("양끝점 재명명 자기시험 실패")
    합 = 그래프감싸기(더하기상계(원본, 이동), "SELFTEST-GRAPH")
    if 합["csr"].nnz <= 0:
        raise AssertionError("합친장 자기시험 실패")
    진행("SELFTEST", endpoint_relabel="PASS", graph_sum="PASS")
    return 0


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
    자료 = p345.말뭉치두물훑기(말뭉치, 낱말번호)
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
    교차장 = 그래프감싸기(더하기상계(느린장["csr"], 빠른장["csr"]), "GRAPH-CROSS")

    배선들, 배선감사 = [], []
    for 씨앗 in p345.뒤섞기씨앗들:
        배선, 감사 = g.관계뒤섞기(자료["frequency"]["추가"], 빠른장, 씨앗)
        배선들.append(배선)
        배선감사.append(감사)
    이론감사 = p345.뒤섞기이론감사(자료["frequency"]["추가"], 빠른장)
    대조장들 = [
        그래프감싸기(
            더하기상계(느린장["csr"], 양끝점재명명(빠른장["csr"], 배선)),
            f"GRAPH-DERANGED-{i + 1}",
        )
        for i, 배선 in enumerate(배선들)
    ]

    질의들, 질의감사, 순수캐시 = p345.질의만들기(
        자료["test_documents"], 자료["full_seen"], 느린장, 빠른장, 한장
    )
    교차캐시 = 점수캐시만들기(교차장, 질의들)
    대조캐시들 = [점수캐시만들기(장, 질의들) for 장 in 대조장들]

    한장차이 = 순수차이 = 0
    대조차이 = [0, 0, 0]
    참조 = []
    for 번호, 질의 in enumerate(질의들):
        출발 = 질의["source"]
        주력 = 교차캐시[출발]
        한장차이 += int(not np.array_equal(주력, 순수캐시[출발]["pooled"]))
        순수차이 += int(not np.array_equal(주력, 순수캐시[출발]["dual"]))
        for i, 캐시 in enumerate(대조캐시들):
            대조차이[i] += int(not np.array_equal(주력, 캐시[출발]))
        if 번호 < 4:
            주력참조 = g.느린점수(교차장, 출발)
            대조참조 = g.느린점수(대조장들[0], 출발)
            참조.append({
                "query": 번호,
                "cross_exact": bool(np.array_equal(주력, 주력참조)),
                "deranged_exact": bool(np.array_equal(대조캐시들[0][출발], 대조참조)),
            })
    수 = len(질의들)
    직접관문 = {
        "G1_256_queries_contract": (
            수 == 2 * p345.구간별질의
            and 질의감사["unique_documents"] == 수
            and 질의감사["minimum_universe"] >= p345.공통우주하한
        ),
        "G2_cross_vs_pooled_and_pure_difference_ge_020": 한장차이 / 수 >= 0.20 and 순수차이 / 수 >= 0.20,
        "G3_cross_vs_each_deranged_difference_ge_020": all(차이 / 수 >= 0.20 for 차이 in 대조차이),
        "G4_derangement_theoretical_fixed_points_exact": all(
            int(감사["fixed_points"]) == 이론감사["theoretical_minimum_fixed_points"]
            for 감사 in 배선감사
        ),
        "G5_first4_integer_reference_exact": all(
            행["cross_exact"] and 행["deranged_exact"] for 행 in 참조
        ),
        "G6_cross_graph_nonempty_and_int64_guarded": (
            교차장["csr"].nnz > 0 and 교차장["max_row_sum"] >= 0 and 교차장["max_column_sum"] >= 0
        ),
    }
    직접 = {
        "performance_opened": False,
        "cross_vs_pooled_vector_difference": 한장차이 / 수,
        "cross_vs_pure_vector_difference": 순수차이 / 수,
        "cross_vs_deranged_vector_difference": [차이 / 수 for 차이 in 대조차이],
        "derangement_theory": 이론감사,
        "derangement_audits": 배선감사,
        "reference_audit": 참조,
        "gates": 직접관문,
        "passed": all(직접관문.values()),
    }
    공통 = {
        "code_version": 코드버전,
        "configuration": {
            "corpus_bytes": p345.전체바이트,
            "split_bytes": p345.앞물바이트,
            "vocabulary": g.어휘폭,
            "queries": 수,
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
            "cross_positive_edges": int(교차장["csr"].nnz),
            "deranged_positive_edges": [int(장["csr"].nnz) for 장 in 대조장들],
        },
        "direct": 직접,
        "peak_rss_bytes": p345.현재RSS(),
        "provenance": {
            "corpus": str(말뭉치),
            "vocabulary": str(어휘경로),
            "source_sha256": g.파일해시(Path(__file__)),
            "card_sha256": g.파일해시(Path(__file__).with_name("GLIM3_346P_교차시간_관계합성_직접판카드.md")),
        },
    }
    if not 직접["passed"]:
        결과 = {
            **공통,
            "verdict": "GLIM3_346P_DIRECT_ACTIVATION_FAIL_NO_SCORE",
            "stop_reason": "completed_no_score",
            "performance_opened": False,
            "elapsed_seconds": time.perf_counter() - 시작,
        }
        결과["result_sha256"] = g.원자JSON쓰기(출력경로, 결과)
        진행("VERDICT", verdict=결과["verdict"], elapsed=f"{결과['elapsed_seconds']:.2f}", path=출력경로)
        return 2

    이름들 = ["교차시간", "한장기준", "순수경로", "뒤섞기1", "뒤섞기2", "뒤섞기3"]
    지표 = {이름: collections.defaultdict(list) for 이름 in 이름들}
    구간차이 = {"기존": [], "추가": []}
    for 순번, 질의 in enumerate(질의들, 1):
        출발, 표적, 우주 = 질의["source"], 질의["target"], 질의["universe"]
        점수들 = {
            "교차시간": 교차캐시[출발],
            "한장기준": 순수캐시[출발]["pooled"],
            "순수경로": 순수캐시[출발]["dual"],
            "뒤섞기1": 대조캐시들[0][출발],
            "뒤섞기2": 대조캐시들[1][출발],
            "뒤섞기3": 대조캐시들[2][출발],
        }
        행지표 = {}
        for 이름, 점수 in 점수들.items():
            값 = g.한질의지표(점수, 표적, 우주)
            행지표[이름] = 값
            for 열쇠, 수치 in 값.items():
                지표[이름][열쇠].append(float(수치))
        구간차이[질의["segment"]].append(
            행지표["교차시간"]["auc"] - 행지표["한장기준"]["auc"]
        )
        if 순번 % 32 == 0:
            진행("EVAL", rows=순번, total=수)
    평균 = {
        이름: {열쇠: float(np.mean(값)) for 열쇠, 값 in 열들.items()}
        for 이름, 열들 in 지표.items()
    }
    최강뒤섞기 = max((평균[f"뒤섞기{i}"]["auc"], f"뒤섞기{i}") for i in range(1, 4))[1]
    기준구간 = p345.붓스트랩(지표["교차시간"]["auc"], 지표["한장기준"]["auc"], 346_901)
    대조구간 = p345.붓스트랩(지표["교차시간"]["auc"], 지표[최강뒤섞기]["auc"], 346_902)
    관문 = {
        "G1_cross_minus_pooled_auc_ge_001": 평균["교차시간"]["auc"] - 평균["한장기준"]["auc"] >= 0.010,
        "G2_cross_minus_pooled_ci_lower_gt_0": 기준구간[0] > 0,
        "G3_no_segment_retreat": all(float(np.mean(값)) >= 0.0 for 값 in 구간차이.values()),
        "G4_top1000_nonretreat": 평균["교차시간"]["top1000"] >= 평균["한장기준"]["top1000"],
        "G5_cross_minus_deranged_auc_ge_003": 평균["교차시간"]["auc"] - 평균[최강뒤섞기]["auc"] >= 0.030,
        "G6_cross_minus_deranged_ci_lower_gt_0": 대조구간[0] > 0,
        "G7_target_positive_within_001": 평균["교차시간"]["target_positive"] >= 평균["한장기준"]["target_positive"] - 0.01,
    }
    판정 = "GLIM3_346P_CROSS_TIME_COMPOSITION_PASS" if all(관문.values()) else "GLIM3_346P_CROSS_TIME_COMPOSITION_FAIL"
    결과 = {
        **공통,
        "verdict": 판정,
        "stop_reason": "completed",
        "performance_opened": True,
        "means": 평균,
        "delta": {
            "cross_minus_pooled_auc": 평균["교차시간"]["auc"] - 평균["한장기준"]["auc"],
            "cross_minus_pure_auc": 평균["교차시간"]["auc"] - 평균["순수경로"]["auc"],
            "cross_minus_strongest_deranged_auc": 평균["교차시간"]["auc"] - 평균[최강뒤섞기]["auc"],
            "segment_cross_minus_pooled": {구간: float(np.mean(값)) for 구간, 값 in 구간차이.items()},
        },
        "bootstrap": {"vs_pooled_auc": 기준구간, "vs_deranged_auc": 대조구간},
        "strongest_deranged": 최강뒤섞기,
        "performance_gates": 관문,
        "elapsed_seconds": time.perf_counter() - 시작,
        "claim_boundary": [
            "20MB 자연 엄격미본 순위에서 여섯 교차시간 CCTC 항의 효과만 판정한다.",
            "2GB, 생성, BPC, 역할결속, packed-XNOR 실행은 별도다.",
        ],
    }
    결과["result_sha256"] = g.원자JSON쓰기(출력경로, 결과)
    진행(
        "VERDICT", verdict=판정,
        cross=f"{평균['교차시간']['auc']:.6f}", pooled=f"{평균['한장기준']['auc']:.6f}",
        delta=f"{결과['delta']['cross_minus_pooled_auc']:+.6f}",
        elapsed=f"{결과['elapsed_seconds']:.2f}", path=출력경로,
    )
    return 0 if 판정.endswith("PASS") else 2


def 인수읽기() -> argparse.Namespace:
    파서 = argparse.ArgumentParser()
    파서.add_argument("--corpus", default=str(말뭉치기본))
    파서.add_argument("--vocabulary", default=str(어휘기본))
    파서.add_argument("--output", default=str(출력기본))
    파서.add_argument("--self-test", action="store_true")
    인수, _나머지 = 파서.parse_known_args()
    return 인수


def main() -> int:
    인수 = 인수읽기()
    if 인수.self_test:
        return 자기시험()
    return 실행(인수)


if __name__ == "__main__":
    raise SystemExit(main())
