#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 334Q — 전체어휘 CCTC 점수 경로의 실제형 비용만 정찰한다.

성능 실험기가 아니다. 이미 로컬에 생성된 10MB·20MB CCTC를
np.int64 CSR/CSC로 읽고, 정답과 무관하게 고정한 source 32개의
`dense @ sparse`를 전체 30,000어휘 끝까지 실행한다.

판정 범위는 다음뿐이다.
  * source 8/16/32개의 공유상태 조립과 전어휘 희소곱 벽시계
  * 16개 실측치를 512질의로만 선형 확장한 뒤 안전계수 2 적용
  * 10MB 주력 1팔 + 20MB 주력·대조 5팔 전부의 600초 이하 여부

정답·순위·AUC·정확도는 생성하거나 읽지 않는다.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_334Q_FULL_VOCAB_DENSE_SPARSE_COST_SCOUT_V2"
어휘폭 = 30_000
다리열상한 = 3_000
고정출발수 = 32
측정출발수들 = (8, 16, 32)
향후질의수 = 512
안전계수 = 2.0
시간상한초 = 600.0
작은장전어휘팔수 = 1
큰장전어휘팔수 = 5  # 주력 1 + 연결뒤섮기 3 + source뒤섮기 1

말뭉치경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
어휘경로 = Path("_glim3_322a_local/glim3_322a_vocabulary_addresses.json.gz")
원본코드경로 = Path("GLIM3_322A_1G대2G_코랩복붙용_풀코드.py")
어휘기대해시 = "8d06b7da042d76f92a375bb41950d93550b3c3ebb58a1bef838b68e2633080df"
작은바이트 = 10_000_000
큰바이트 = 20_000_000

출력폴더 = Path("_glim3_334q_cost_scout")
작은장경로 = 출력폴더 / "glim3_334q_10m_cctc_csr.npz"
큰장경로 = 출력폴더 / "glim3_334q_20m_cctc_csr.npz"
결과경로 = 출력폴더 / "glim3_334q_full_vocab_cost_scout_results.json"
단계경로 = 출력폴더 / "glim3_334q_stage_receipt.json"


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 원자JSON쓰기(경로: Path, 내용) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_name(경로.name + ".tmp")
    임시.write_text(
        json.dumps(내용, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(임시, 경로)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(4 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 현재메모리() -> int:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


class 내부시한초과(RuntimeError):
    def __init__(self, 영수증):
        super().__init__("등록된 600초 내부시한 초과")
        self.영수증 = 영수증


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise ImportError(경로)
    모듈 = importlib.util.module_from_spec(명세)
    명세.loader.exec_module(모듈)
    return 모듈


def 원자희소저장(경로: Path, csr) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_name(경로.stem + ".tmp.npz")
    sparse.save_npz(임시, csr, compressed=True)
    os.replace(임시, 경로)


def 접두해시(경로: Path, 최대바이트: int) -> str:
    해시 = hashlib.sha256()
    남음 = 최대바이트
    with 경로.open("rb") as 손잡이:
        while 남음 > 0:
            조각 = 손잡이.read(min(4 << 20, 남음))
            if not 조각:
                break
            해시.update(조각)
            남음 -= len(조각)
    if 남음:
        raise RuntimeError(f"말뭉치가 {최대바이트}바이트보다 작다")
    return 해시.hexdigest()


def 구조해시(csr) -> str:
    해시 = hashlib.sha256()
    for 배열 in (csr.indptr, csr.indices, csr.data):
        연속 = np.ascontiguousarray(배열)
        해시.update(str(연속.dtype).encode("ascii"))
        해시.update(np.asarray(연속.shape, dtype=np.int64).tobytes())
        해시.update(연속.tobytes())
    return 해시.hexdigest()


def 그래프정규(원본):
    csr = 원본["csr"].astype(np.int64).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    csc = csr.tocsc().astype(np.int64)
    csc.sum_duplicates()
    csc.sort_indices()
    return {
        "csr": csr,
        "csc": csc,
        "indegree": np.diff(csc.indptr),
        "eligible": (
            (np.diff(csc.indptr) > 0)
            & (np.diff(csc.indptr) <= 다리열상한)
        ),
    }


def 실제20MB장만들기(시한확인):
    """322A의 둘째통과·희소그래프를 그대로 재사용한다."""
    m322 = 모듈읽기(원본코드경로, "glim3_322_for_334q")
    with gzip.open(어휘경로, "rt", encoding="utf-8") as 손잡이:
        어휘꾸러미 = json.load(손잡이)
    낱말들 = 어휘꾸러미["words"]
    if len(낱말들) != 어휘폭 or len(set(낱말들)) != 어휘폭:
        raise RuntimeError("30,000 어휘순서 계약 위반")
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    시한확인("before_322A_second_pass")
    시작 = time.perf_counter()
    연결수 = m322.둘째통과(
        말뭉치경로, 큰바이트, 작은바이트, 낱말번호
    )
    훑기초 = time.perf_counter() - 시작
    시한확인("after_322A_second_pass", scan_seconds=훑기초)

    시작 = time.perf_counter()
    작은원본 = m322.희소그래프(
        연결수["base_pairs"], 연결수["base_row"], 연결수["base_in"],
        연결수["base_total"], 어휘폭, "GRAPH-10MB",
    )
    작은조립초 = time.perf_counter() - 시작
    del 연결수["base_pairs"]
    시한확인("after_10MB_graph", graph_seconds=작은조립초)

    시작 = time.perf_counter()
    큰원본 = m322.희소그래프(
        연결수["full_pairs"], 연결수["full_row"], 연결수["full_in"],
        연결수["full_total"], 어휘폭, "GRAPH-20MB",
    )
    큰조립초 = time.perf_counter() - 시작
    del 연결수["full_pairs"]
    시한확인("after_20MB_graph", graph_seconds=큰조립초)

    작은그래프 = 그래프정규(작은원본)
    큰그래프 = 그래프정규(큰원본)
    원자희소저장(작은장경로, 작은그래프["csr"])
    원자희소저장(큰장경로, 큰그래프["csr"])
    감사 = {
        "source_code_path": str(원본코드경로),
        "source_code_sha256": 파일해시(원본코드경로),
        "corpus_path": str(말뭉치경로),
        "corpus_10MB_sha256": 접두해시(말뭉치경로, 작은바이트),
        "corpus_20MB_sha256": 접두해시(말뭉치경로, 큰바이트),
        "vocabulary_path": str(어휘경로),
        "vocabulary_sha256": 파일해시(어휘경로),
        "raw_lines": int(연결수["raw_lines"]),
        "duplicates_removed": int(연결수["duplicates_removed"]),
        "10MB_total_pairs": int(연결수["base_total"]),
        "20MB_total_pairs": int(연결수["full_total"]),
        "scan_seconds": 훑기초,
        "10MB_graph_seconds": 작은조립초,
        "20MB_graph_seconds": 큰조립초,
    }
    return 작은그래프, 큰그래프, 감사


def 재적재exact(경로: Path, 그래프) -> bool:
    다시 = sparse.load_npz(경로).astype(np.int64).tocsr()
    다시.sum_duplicates()
    다시.sort_indices()
    일치 = (
        np.array_equal(그래프["csr"].indptr, 다시.indptr)
        and np.array_equal(그래프["csr"].indices, 다시.indices)
        and np.array_equal(그래프["csr"].data, 다시.data)
    )
    del 다시
    return bool(일치)


def 공유상태(그래프, 출발: int):
    """327A CCTC와 동일한 정수 공유대여자 상태를 만든다."""
    csr, csc = 그래프["csr"], 그래프["csc"]
    왼쪽, 오른쪽 = csr.indptr[출발], csr.indptr[출발 + 1]
    다리 = csr.indices[왼쪽:오른쪽]
    출발값 = csr.data[왼쪽:오른쪽]
    유지 = 그래프["eligible"][다리]
    다리 = 다리[유지]
    출발값 = 출발값[유지]
    점 = np.zeros(csr.shape[0], dtype=np.int64)
    공유곱수 = 0
    for 가운데, 값 in zip(다리, 출발값):
        왼쪽2, 오른쪽2 = csc.indptr[가운데], csc.indptr[가운데 + 1]
        대여자 = csc.indices[왼쪽2:오른쪽2]
        np.add.at(
            점,
            대여자,
            int(값) * csc.data[왼쪽2:오른쪽2],
        )
        공유곱수 += int(오른쪽2 - 왼쪽2)
    점[출발] = 0
    return 점, int(len(다리)), 공유곱수


def 구조부하(그래프, 출발: int) -> int:
    csr, csc = 그래프["csr"], 그래프["csc"]
    왼쪽, 오른쪽 = csr.indptr[출발], csr.indptr[출발 + 1]
    다리 = csr.indices[왼쪽:오른쪽]
    다리 = 다리[그래프["eligible"][다리]]
    if len(다리) == 0:
        return 0
    return int(그래프["indegree"][다리].sum())


def 고정출발선택(작은그래프, 큰그래프):
    """정답을 보지 않고 두 장에서 모두 발동하는 고부하 source를 고른다."""
    작은출력 = np.diff(작은그래프["csr"].indptr) > 0
    큰출력 = np.diff(큰그래프["csr"].indptr) > 0
    공통 = np.flatnonzero(작은출력 & 큰출력)
    후보 = []
    for 출발 in 공통:
        작은부하 = 구조부하(작은그래프, int(출발))
        큰부하 = 구조부하(큰그래프, int(출발))
        if 작은부하 > 0 and 큰부하 > 0:
            후보.append((max(작은부하, 큰부하), int(출발)))
    후보.sort(key=lambda 항: (-항[0], 항[1]))
    return [출발 for _부하, 출발 in 후보[:고정출발수]], len(후보)


def 전어휘비용(그래프, 출발들, 시한확인, 표지: str):
    """source별로 실제 dense@CSR를 실행하되 순위는 만들지 않는다."""
    csr = 그래프["csr"]
    조립초 = 희소곱초 = 0.0
    다리수 = 공유곱수 = 0
    무의미검사합 = np.uint64(0)
    시작 = time.perf_counter()
    for 번호, 출발 in enumerate(출발들, 1):
        시한확인(f"{표지}_state", source_index=번호, sources=len(출발들))
        한시작 = time.perf_counter()
        점, 한다리, 한공유곱 = 공유상태(그래프, int(출발))
        조립초 += time.perf_counter() - 한시작
        다리수 += 한다리
        공유곱수 += 한공유곱

        한시작 = time.perf_counter()
        전체점수 = 점.reshape(1, -1) @ csr
        if sparse.issparse(전체점수):
            전체점수 = 전체점수.toarray()
        전체점수 = np.asarray(전체점수, dtype=np.int64).reshape(-1)
        희소곱초 += time.perf_counter() - 한시작
        if 전체점수.shape != (어휘폭,) or 전체점수.dtype != np.int64:
            raise RuntimeError("전어휘 dense@sparse 자료형 계약 위반")
        # 계산이 제거되지 않았음만 확인하고 점수·순위는 버린다.
        무의미검사합 ^= np.uint64(전체점수[(번호 * 997) % 어휘폭])
        del 점, 전체점수
        시한확인(f"{표지}_score", source_index=번호, sources=len(출발들))
    return {
        "source_count": len(출발들),
        "state_build_seconds": 조립초,
        "dense_sparse_seconds": 희소곱초,
        "total_scoring_seconds": time.perf_counter() - 시작,
        "eligible_bridge_count": 다리수,
        "state_integer_multiply_count": 공유곱수,
        "dense_sparse_multiply_upper": int(csr.nnz) * len(출발들),
        "visited_nnz": 공유곱수 + int(csr.nnz) * len(출발들),
        "python_loop_iterations": len(출발들) + 다리수,
        "integrity_checksum_uint64": int(무의미검사합),
        "rank_constructed": False,
        "auc_evaluated": False,
    }


def 실행(한출발연기: bool = False):
    전체시작 = time.perf_counter()
    출력폴더.mkdir(parents=True, exist_ok=True)
    원자JSON쓰기(결과경로, {
        "code_version": 코드버전,
        "verdict": "GLIM3_334Q_RUNNING_NO_PERFORMANCE",
        "answers_read": 0,
        "performance_opened": False,
    })

    def 단계영수증(단계: str, **추가):
        영수증 = {
            "code_version": 코드버전,
            "stage": 단계,
            "elapsed_seconds": time.perf_counter() - 전체시작,
            "answers_read": 0,
            "auc_evaluations": 0,
            "performance_opened": False,
        } | 추가
        원자JSON쓰기(단계경로, 영수증)
        return 영수증

    def 시한확인(단계: str, **추가):
        경과 = time.perf_counter() - 전체시작
        if 경과 > 시간상한초:
            영수증 = {
                "code_version": 코드버전,
                "verdict": "GLIM3_334Q_NOT_TESTED_BUDGET",
                "stage": 단계,
                "elapsed_seconds": 경과,
                "internal_deadline_seconds": 시간상한초,
                "answers_read": 0,
                "auc_evaluations": 0,
                "performance_opened": False,
            } | 추가
            원자JSON쓰기(결과경로, 영수증)
            raise 내부시한초과(영수증)

    단계영수증("asset_contract")
    경로통과 = all(경로.is_file() for 경로 in (말뭉치경로, 어휘경로, 원본코드경로))
    어휘해시 = 파일해시(어휘경로) if 어휘경로.is_file() else None
    해시통과 = 어휘해시 == 어휘기대해시
    if not (경로통과 and 해시통과):
        결과 = {
            "code_version": 코드버전,
            "verdict": "GLIM3_334Q_INVALID_ASSET_NO_COST",
            "asset_paths_exist": 경로통과,
            "vocabulary_sha256": 어휘해시,
            "answers_read": 0,
            "auc_evaluations": 0,
            "performance_opened": False,
        }
        원자JSON쓰기(결과경로, 결과)
        return 결과

    작은그래프, 큰그래프, 생성감사 = 실제20MB장만들기(시한확인)
    작은해시 = 파일해시(작은장경로)
    큰해시 = 파일해시(큰장경로)
    작은구조해시 = 구조해시(작은그래프["csr"])
    큰구조해시 = 구조해시(큰그래프["csr"])
    자료형통과 = all(
        행렬.shape == (어휘폭, 어휘폭)
        and 행렬.dtype == np.int64
        for 행렬 in (
            작은그래프["csr"], 작은그래프["csc"],
            큰그래프["csr"], 큰그래프["csc"],
        )
    )
    재적재통과 = 재적재exact(작은장경로, 작은그래프) and 재적재exact(
        큰장경로, 큰그래프
    )
    출발들, 자격출발수 = 고정출발선택(작은그래프, 큰그래프)
    직접발동통과 = len(출발들) == 고정출발수
    계약통과 = 자료형통과 and 재적재통과 and 직접발동통과
    단계영수증(
        "direct_activation",
        actual_np_int64_csr_csc=자료형통과,
        sparse_reload_exact=재적재통과,
        eligible_source_count=자격출발수,
        fixed_source_count=len(출발들),
        fixed_source_selection="label_free_top_structural_workload_common_to_10MB_20MB",
    )
    if not 계약통과:
        결과 = {
            "code_version": 코드버전,
            "verdict": "GLIM3_334Q_INVALID_REAL_TYPE_NO_COST",
            "actual_np_int64_csr_csc": 자료형통과,
            "sparse_reload_exact": 재적재통과,
            "eligible_source_count": 자격출발수,
            "fixed_source_count": len(출발들),
            "answers_read": 0,
            "auc_evaluations": 0,
            "performance_opened": False,
        }
        원자JSON쓰기(결과경로, 결과)
        return 결과

    실제측정수들 = (1,) if 한출발연기 else 측정출발수들
    측정들 = []
    for 개수 in 실제측정수들:
        시한확인("cost_measure", source_count=개수)
        고정 = 출발들[:개수]
        작은비용 = 전어휘비용(작은그래프, 고정, 시한확인, f"10MB_{개수}")
        큰비용 = 전어휘비용(큰그래프, 고정, 시한확인, f"20MB_{개수}")
        측정들.append({"source_count": 개수, "10MB": 작은비용, "20MB": 큰비용})
        단계영수증(
            "cost_measure",
            completed_source_count=개수,
            measured_points=[행["source_count"] for 행 in 측정들],
        )

    예측계약 = None
    예측10MB주력 = 예측20MB주력 = 예측전체팔 = None
    if not 한출발연기:
        # 16 source가 사전등록된 주 정찰점이다. 8/32는 선형성 진단이다.
        기준측정 = next(행 for 행 in 측정들 if 행["source_count"] == 16)
        질의배수 = 향후질의수 / 기준측정["source_count"]
        예측10MB주력 = 안전계수 * 기준측정["10MB"]["total_scoring_seconds"] * 질의배수
        예측20MB주력 = 안전계수 * 기준측정["20MB"]["total_scoring_seconds"] * 질의배수
        예측전체팔 = 안전계수 * 질의배수 * (
            작은장전어휘팔수 * 기준측정["10MB"]["total_scoring_seconds"]
            + 큰장전어휘팔수 * 기준측정["20MB"]["total_scoring_seconds"]
        )
        예측계약 = {
        "measured_source_count": 기준측정["source_count"],
        "future_query_count": 향후질의수,
        "query_count_scale_ratio": 질의배수,
        "safety_factor": 안전계수,
        "planned_dense_sparse_arms": {
            "10MB_main": 작은장전어휘팔수,
            "20MB_main_plus_three_edge_derangements_plus_source_derangement": 큰장전어휘팔수,
            "total": 작은장전어휘팔수 + 큰장전어휘팔수,
        },
        "predicted_10MB_main_512_upper_seconds": 예측10MB주력,
        "predicted_20MB_main_512_upper_seconds": 예측20MB주력,
        "predicted_all_dense_sparse_arms_512_upper_seconds": 예측전체팔,
        "runtime_budget_seconds": 시간상한초,
        "all_dense_sparse_arms_within_budget": 예측전체팔 <= 시간상한초,
        "byte_extrapolation_used": False,
        "formula": "2 * (512/16) * (1*measured_10MB_16_source_seconds + 5*measured_20MB_16_source_seconds)",
        }
    if 한출발연기:
        판정 = "GLIM3_334Q_ONE_SOURCE_SMOKE_PASS_NO_PROJECTION"
        코드제작자격 = False
    else:
        코드제작자격 = bool(예측계약["all_dense_sparse_arms_within_budget"])
        판정 = (
            "GLIM3_334Q_COST_SCOUT_PASS_PERFORMANCE_CODE_ELIGIBLE"
            if 코드제작자격 else "GLIM3_334Q_NOT_TESTED_BUDGET"
        )
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(Path(__file__)),
        "verdict": 판정,
        "performance_code_eligible": 코드제작자격,
        "configuration": {
            "vocabulary_width": 어휘폭,
            "fixed_source_counts": list(실제측정수들),
            "one_source_smoke": 한출발연기,
            "future_query_count": 향후질의수,
            "internal_deadline_seconds": 시간상한초,
            "backprop_used": False,
            "float_learning_used": False,
            "packed_xnor_executed": 0,
        },
        "assets": {
            "build_audit": 생성감사,
            "10MB_path": str(작은장경로),
            "10MB_sha256": 작은해시,
            "10MB_structural_sha256": 작은구조해시,
            "10MB_positive_edges": int(작은그래프["csr"].nnz),
            "20MB_path": str(큰장경로),
            "20MB_sha256": 큰해시,
            "20MB_structural_sha256": 큰구조해시,
            "20MB_positive_edges": int(큰그래프["csr"].nnz),
            "actual_np_int64_csr_csc": 자료형통과,
            "sparse_reload_exact": 재적재통과,
        },
        "source_contract": {
            "eligible_source_count": 자격출발수,
            "fixed_source_ids": 출발들,
            "selection": "label_free_top_structural_workload_common_to_10MB_20MB",
            "same_prefix_used_for_8_16_32": True,
        },
        "measurements": 측정들,
        "runtime_projection": 예측계약,
        "answers_read": 0,
        "labels_loaded": False,
        "rank_constructed": False,
        "auc_evaluations": 0,
        "accuracy_evaluations": 0,
        "performance_score": None,
        "performance_opened": False,
        "rss_bytes": 현재메모리(),
        "elapsed_seconds": time.perf_counter() - 전체시작,
        "claim_boundary": [
            "실제 10MB·20MB np.int64 CSR/CSC의 전어휘 점수 비용만 판정했다.",
            "정답·순위·AUC·정확도는 열지 않았다.",
            "자료량을 외삽하지 않고 주 정찰점 16→512만 선형 확장했다.",
            "통과해도 334P 성능·의미·생성·환류를 증명하지 않는다.",
        ],
    }
    원자JSON쓰기(결과경로, 결과)
    단계영수증("complete", verdict=판정, results_path=str(결과경로))
    진행("VERDICT", verdict=판정, elapsed=round(결과["elapsed_seconds"], 3))
    진행("RESULTS", path=결과경로)
    return 결과


def main():
    파서 = argparse.ArgumentParser()
    파서.add_argument("--one-source-smoke", action="store_true")
    인수 = 파서.parse_args()
    try:
        실행(인수.one_source_smoke)
    except 내부시한초과 as 오류:
        진행(
            "VERDICT",
            verdict=오류.영수증["verdict"],
            stage=오류.영수증["stage"],
            elapsed=round(오류.영수증["elapsed_seconds"], 3),
        )


if __name__ == "__main__":
    main()
