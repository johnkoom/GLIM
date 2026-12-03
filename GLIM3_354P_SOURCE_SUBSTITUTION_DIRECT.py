#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 354P: 나란히관계를 출발낱말 대리관계로 쓰는 R-C 직접판."""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_354P_SOURCE_SUBSTITUTION_DIRECT_V1"
말뭉치기본 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
카드기본 = Path("GLIM3_354P_나란히원천대리_직접판카드.md")
기준코드기본 = Path("GLIM3_334P_후보없는_전체어휘_미본관계순위.py")
주소코드기본 = Path("GLIM3_322A_FULL_SCALE_CCTC_COLAB.py")
추출코드기본 = Path("GLIM3_353P_SYMMETRIC_COORDINATION_RELATION_DIRECT.py")
이전결과기본 = Path("_glim3_353p_local/glim3_353p_direct_results.json")
어휘기본 = Path("_glim3_334p_local/glim3_334p_clean_vocabulary_addresses.json.gz")
인접장기본 = Path("_glim3_334p_local/glim3_334p_20m_cctc_csr.npz")
출력기본 = Path("_glim3_354p_local")

어휘폭 = 30_000
직접바이트 = 20_000_000
연기바이트 = 2_000_000
시한초 = 600.0
대조씨앗들 = (354_101, 354_102, 354_103)
붓씨앗 = 354_901
붓횟수 = 5_000


class 직접판종료(RuntimeError):
    pass


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise ImportError(경로)
    모듈 = importlib.util.module_from_spec(명세)
    sys.modules[이름] = 모듈
    명세.loader.exec_module(모듈)
    return 모듈


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 덩이 in iter(lambda: 손잡이.read(16 << 20), b""):
            해시.update(덩이)
    return 해시.hexdigest()


def 원자JSON쓰기(경로: Path, 내용) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_suffix(경로.suffix + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(임시, 경로)


def 최고RSS() -> int:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 관계열옮기기(관계csr, 배선):
    """출발행은 고정하고 대리자 열 정체성만 옮긴다."""
    coo = 관계csr.tocoo()
    옮김 = sparse.coo_matrix(
        (coo.data.copy(), (coo.row, 배선[coo.col])),
        shape=관계csr.shape,
        dtype=np.int64,
    ).tocsr()
    옮김.sum_duplicates()
    옮김.sort_indices()
    return 옮김


def 원천대리점수(관계csr, 인접csr, 출발: int) -> np.ndarray:
    끝 = 관계csr.getrow(출발) @ 인접csr
    if sparse.issparse(끝):
        끝 = 끝.toarray()
    점수 = np.asarray(끝, dtype=np.int64).reshape(-1)
    점수[출발] = 0
    if 점수.shape != (어휘폭,) or np.any(점수 < 0):
        raise RuntimeError("R-C 점수 자료계약 위반")
    return 점수


def 느린원천대리점수(관계csr, 인접csr, 출발: int) -> np.ndarray:
    점수 = np.zeros(어휘폭, dtype=np.int64)
    왼, 오른 = 관계csr.indptr[출발], 관계csr.indptr[출발 + 1]
    for 대리자, 관계값 in zip(관계csr.indices[왼:오른], 관계csr.data[왼:오른]):
        시작, 끝 = 인접csr.indptr[대리자], 인접csr.indptr[대리자 + 1]
        for 도착, 연결값 in zip(인접csr.indices[시작:끝], 인접csr.data[시작:끝]):
            점수[int(도착)] += int(관계값) * int(연결값)
    점수[출발] = 0
    return 점수


def 상위서명(점수, 수=1_000) -> str:
    번호 = np.arange(len(점수), dtype=np.int32)
    순서 = np.lexsort((번호, -점수))[:수]
    return hashlib.sha256(np.ascontiguousarray(순서).tobytes()).hexdigest()


def 평균(값들) -> float:
    return float(np.mean(np.asarray(값들, dtype=np.float64))) if 값들 else 0.0


def 문서붓(주력, 대조, 문서들, 씨앗):
    묶음 = collections.defaultdict(list)
    for 번호, 문서 in enumerate(문서들):
        묶음[문서].append(번호)
    열쇠들 = sorted(묶음)
    난수 = np.random.default_rng(씨앗)
    차이 = np.asarray(주력, dtype=np.float64) - np.asarray(대조, dtype=np.float64)
    표본 = np.empty(붓횟수, dtype=np.float64)
    for 반복 in range(붓횟수):
        고른 = 난수.integers(0, len(열쇠들), size=len(열쇠들))
        번호들 = [번호 for 자리 in 고른 for 번호 in 묶음[열쇠들[int(자리)]]]
        표본[반복] = float(np.mean(차이[번호들]))
    return [float(np.quantile(표본, 0.025)), float(np.quantile(표본, 0.975))]


def 실행(args):
    시작시각 = time.perf_counter()
    출력폴더 = Path(args.output_dir)
    출력폴더.mkdir(parents=True, exist_ok=True)
    모드 = "smoke" if args.smoke else "direct"
    결과경로 = 출력폴더 / f"glim3_354p_{모드}_results.json"
    코드해시 = 파일해시(Path(__file__))
    카드해시 = 파일해시(Path(args.card))

    def 시한확인(단계: str, **추가):
        경과 = time.perf_counter() - 시작시각
        if 경과 > 시한초:
            결과 = {
                "code_version": 코드버전,
                "verdict": "GLIM3_354P_NOT_TESTED_BUDGET",
                "stage": 단계,
                "elapsed_seconds": 경과,
                "performance_opened": False,
                **추가,
            }
            원자JSON쓰기(결과경로, 결과)
            raise 직접판종료(결과["verdict"])

    경로들 = {
        "corpus": Path(args.corpus),
        "card": Path(args.card),
        "source_334p": Path(args.source_334p),
        "source_322a": Path(args.source_322a),
        "source_353p": Path(args.source_353p),
        "previous_353p": Path(args.previous_353p),
        "vocabulary": Path(args.vocabulary),
        "cctc": Path(args.cctc),
    }
    if not all(경로.is_file() for 경로 in 경로들.values()):
        raise FileNotFoundError({이름: str(경로) for 이름, 경로 in 경로들.items() if not 경로.is_file()})

    기준 = 모듈읽기(경로들["source_334p"], "glim3_334p_for_354p")
    주소 = 모듈읽기(경로들["source_322a"], "glim3_322a_for_354p")
    추출 = 모듈읽기(경로들["source_353p"], "glim3_353p_for_354p")
    with gzip.open(경로들["vocabulary"], "rt", encoding="utf-8") as 손잡이:
        어휘꾸러미 = json.load(손잡이)
    낱말들 = list(어휘꾸러미["words"])
    어휘번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    if len(낱말들) != 어휘폭 or len(어휘번호) != 어휘폭:
        raise RuntimeError("동결 30,000어휘 계약 위반")
    주소충돌 = 어휘폭 - len({주소.낱말주소(낱말) for 낱말 in 낱말들})
    주소왕복오류 = sum(주소.주소복원(주소.낱말주소(낱말)) != 낱말 for 낱말 in 낱말들)
    if 주소충돌 or 주소왕복오류:
        raise RuntimeError("GLIM58 주소 계약 위반")

    인접csr = sparse.load_npz(경로들["cctc"]).astype(np.int64).tocsr()
    인접csr.sum_duplicates()
    인접csr.sort_indices()
    인접그래프 = 기준.그래프정규({"csr": 인접csr})
    빈영수증 = lambda *_args, **_kwargs: None
    빈도, _문서빈도, 시험문서, 훑기감사 = 기준.자료와시험문서훑기(
        경로들["corpus"], 어휘번호, 시한확인, 빈영수증
    )
    쌍자료 = 기준.완전행쌍통과(경로들["corpus"], 어휘번호, 시한확인, 빈영수증)
    원시csr, 원시csc = 기준.원시이웃장(쌍자료["full_pairs"])
    출발배선, _ = 기준.출발뒤섞기만들기(빈도, 인접그래프, 334_401)
    질의들, 봉인정답, _자격문서, 질의감사 = 기준.고정질의만들기(
        시험문서, 쌍자료["full_pairs"], 출발배선, 원시csr, 원시csc, 인접그래프
    )
    if len(질의들) != 512:
        raise RuntimeError("334P 512질의 재현 실패")

    이전결과 = json.loads(경로들["previous_353p"].read_text(encoding="utf-8"))
    if 이전결과.get("verdict") != "GLIM3_353P_SYMMETRIC_COORDINATION_DIRECT_FAIL":
        raise RuntimeError("353P 제외명단 원천 판정 불일치")
    제외ID = {int(v) for v in 이전결과["strict_unseen_audit"]["selected_query_ids"]}
    if len(제외ID) != 96:
        raise RuntimeError("353P 제외 ID 수 불일치")

    # 353의 추출기만 재사용하고 의미식은 새 R-C로 고정한다.
    추출.주소모듈 = 주소
    추출.기준모듈전역 = 기준
    추출.전역낱말들 = 낱말들
    바이트상한 = 연기바이트 if args.smoke else 직접바이트
    발생, 행합, 열합, 추출감사 = 추출.관계발생훑기(
        경로들["corpus"], 바이트상한, 어휘번호, 기준, 시한확인
    )
    관계그래프 = 주소.희소그래프(
        발생, 행합, 열합, int(sum(발생.values())), 어휘폭, f"GRAPH-354P-{모드}"
    )
    원관계csr = 관계그래프["csr"].astype(np.int64).tocsr()
    주력관계csr, 배선들, 배선감사 = 추출.대조배선들(
        빈도, 인접그래프, 원관계csr, 대조씨앗들
    )
    대조관계들 = [관계열옮기기(주력관계csr, 배선) for 배선 in 배선들]
    대칭오류 = int((주력관계csr != 주력관계csr.T).nnz)
    행계약오류 = 0
    for 대조 in 대조관계들:
        행계약오류 += int(not np.array_equal(np.diff(대조.indptr), np.diff(주력관계csr.indptr)))
        for 행 in np.flatnonzero(np.diff(주력관계csr.indptr)):
            a, b = 주력관계csr.indptr[행], 주력관계csr.indptr[행 + 1]
            c, d = 대조.indptr[행], 대조.indptr[행 + 1]
            if not np.array_equal(np.sort(주력관계csr.data[a:b]), np.sort(대조.data[c:d])):
                행계약오류 += 1
                break

    원관계쌍 = set(zip(원관계csr.tocoo().row.tolist(), 원관계csr.tocoo().col.tolist()))
    남은질의 = []
    직접누출 = 0
    for 질의 in 질의들:
        if int(질의["query_id"]) in 제외ID:
            continue
        출발 = int(질의["source"])
        정답 = int(봉인정답[str(질의["query_id"])])
        if (출발, 정답) in 원관계쌍 or (정답, 출발) in 원관계쌍:
            직접누출 += 1
            continue
        남은질의.append(질의)
    남은질의.sort(key=lambda q: hashlib.sha256(
        f"354P|{q['doc_hash']}|{q['char_position']}|{q['source']}".encode("ascii")
    ).digest())

    활성질의 = [q for q in 남은질의 if 주력관계csr.indptr[int(q["source"])] < 주력관계csr.indptr[int(q["source"]) + 1]]
    선택질의 = 활성질의[:8] if args.smoke else 남은질의
    점수행 = []
    서명차이 = [0, 0, 0]
    느린검사 = 느린불일치 = 비영 = 0
    for 질의 in 선택질의:
        시한확인("score_activation", completed=len(점수행))
        출발 = int(질의["source"])
        주력 = 원천대리점수(주력관계csr, 인접csr, 출발)
        대조들 = [원천대리점수(관계, 인접csr, 출발) for 관계 in 대조관계들]
        기준점수, _ = 기준.전체점수(인접그래프, 출발)
        기준점수 = np.asarray(기준점수, dtype=np.int64).reshape(-1)
        발동 = bool(np.any(주력 > 0))
        비영 += int(발동)
        if 발동:
            주력서명 = 상위서명(주력)
            for 번호, 대조점수 in enumerate(대조들):
                서명차이[번호] += int(상위서명(대조점수) != 주력서명)
            if 느린검사 < 8:
                느린 = 느린원천대리점수(주력관계csr, 인접csr, 출발)
                느린불일치 += int(not np.array_equal(주력, 느린))
                느린검사 += 1
        점수행.append((주력, 대조들, 기준점수, 발동))

    사용관계노드 = int(np.count_nonzero(
        (np.diff(주력관계csr.indptr) + np.diff(주력관계csr.tocsc().indptr)) > 0
    ))
    직접관문 = {
        "glim_address_exact": 주소충돌 == 0 and 주소왕복오류 == 0 and 추출감사["glim_address_roundtrip_errors"] == 0,
        "raw_and_coordination_direct_leaks_zero": 직접누출 == 0 and all(
            int(q["source"]) * 어휘폭 + int(봉인정답[str(q["query_id"])]) not in 쌍자료["full_pairs"]
            and int(봉인정답[str(q["query_id"])]) * 어휘폭 + int(q["source"]) not in 쌍자료["full_pairs"]
            for q in 선택질의
        ),
        "previous_exclusion_96_exact": len(제외ID) == 96,
        "untouched_queries_416_exact": len(남은질의) == 416,
        "pattern_events_ge_1000": 추출감사["accepted_patterns"] >= 1_000,
        "used_relation_edges_ge_512": int(주력관계csr.nnz) >= 512,
        "relation_nodes_ge_256": 사용관계노드 >= 256,
        "active_rows_ge_20": 비영 >= 20,
        "control_signatures_differ_ge_80pct_active": 비영 > 0 and all(v / 비영 >= 0.80 for v in 서명차이),
        "slow_reference_exact": 느린검사 >= min(8, 비영) and 느린불일치 == 0,
        "donor_fixed_points_zero": all(a["used_node_fixed_points"] == 0 for a in 배선감사),
        "row_edge_weight_multisets_exact": 행계약오류 == 0,
        "source_relation_symmetric": 대칭오류 == 0,
    }
    연기관문 = {
        "glim_address_exact": 직접관문["glim_address_exact"],
        "raw_and_coordination_direct_leaks_zero": 직접관문["raw_and_coordination_direct_leaks_zero"],
        "previous_exclusion_96_exact": 직접관문["previous_exclusion_96_exact"],
        "at_least_one_untouched_active_query": len(선택질의) > 0 and 비영 > 0,
        "pattern_and_edges_nonzero": 추출감사["accepted_patterns"] > 0 and 주력관계csr.nnz > 0,
        "each_control_changes_a_signature": all(v > 0 for v in 서명차이),
        "slow_reference_exact": 직접관문["slow_reference_exact"],
        "donor_fixed_points_zero": 직접관문["donor_fixed_points_zero"],
        "row_edge_weight_multisets_exact": 직접관문["row_edge_weight_multisets_exact"],
    }
    입력관문 = 연기관문 if args.smoke else 직접관문
    공통 = {
        "code_version": 코드버전,
        "code_sha256": 코드해시,
        "card_sha256": 카드해시,
        "mode": 모드,
        "configuration": {
            "corpus_bytes": 바이트상한,
            "vocabulary_width": 어휘폭,
            "control_seeds": list(대조씨앗들),
            "backprop_used": False,
            "float_learning_used": False,
            "glim_xnor_used_as_semantics": False,
        },
        "asset_hashes": {이름: 파일해시(경로) for 이름, 경로 in 경로들.items() if 이름 != "corpus"},
        "scan_audit": 훑기감사,
        "query_activation_audit": 질의감사,
        "extraction_audit": 추출감사,
        "relation_audit": {
            "raw_positive_edges": int(원관계csr.nnz),
            "used_positive_edges": int(주력관계csr.nnz),
            "used_relation_nodes": 사용관계노드,
            "symmetry_mismatches": 대칭오류,
            "row_contract_errors": 행계약오류,
            "control_derangements": 배선감사,
        },
        "strict_unseen_audit": {
            "previous_353p_excluded_ids": len(제외ID),
            "remaining_queries": len(남은질의),
            "coordination_direct_pairs_removed": 직접누출,
            "active_remaining_queries": len(활성질의),
            "selected_query_ids": [int(q["query_id"]) for q in 선택질의],
        },
        "direct_activation": {
            "main_nonzero_rows": 비영,
            "rank_signature_differences_vs_controls": 서명차이,
            "slow_reference_checks": 느린검사,
            "slow_reference_mismatches": 느린불일치,
        },
        "input_gates": 입력관문,
        "elapsed_seconds_before_labels": time.perf_counter() - 시작시각,
        "peak_rss_bytes": 최고RSS(),
    }

    if args.smoke:
        판정 = "GLIM3_354P_ACTUAL_TYPE_SMOKE_PASS" if all(입력관문.values()) else "GLIM3_354P_ACTUAL_TYPE_SMOKE_NO_SCORE"
        결과 = 공통 | {"verdict": 판정, "performance_opened": False, "elapsed_seconds": time.perf_counter() - 시작시각}
        원자JSON쓰기(결과경로, 결과)
        진행("VERDICT", verdict=판정, active=비영, elapsed=round(결과["elapsed_seconds"], 3))
        진행("RESULTS", path=결과경로)
        return 결과

    연기경로 = 출력폴더 / "glim3_354p_smoke_results.json"
    연기통과 = False
    if 연기경로.is_file():
        연기 = json.loads(연기경로.read_text(encoding="utf-8"))
        연기통과 = (
            연기.get("verdict") == "GLIM3_354P_ACTUAL_TYPE_SMOKE_PASS"
            and 연기.get("code_sha256") == 코드해시
            and 연기.get("card_sha256") == 카드해시
        )
    입력관문["same_source_actual_type_smoke_passed"] = 연기통과
    if not all(입력관문.values()):
        결과 = 공통 | {
            "verdict": "GLIM3_354P_NO_SCORE_DIRECT",
            "performance_opened": False,
            "input_gates": 입력관문,
            "failed_input_gates": [k for k, v in 입력관문.items() if not v],
            "elapsed_seconds": time.perf_counter() - 시작시각,
        }
        원자JSON쓰기(결과경로, 결과)
        진행("VERDICT", verdict=결과["verdict"], failed=결과["failed_input_gates"])
        진행("RESULTS", path=결과경로)
        return 결과

    # 여기서만 353P에 쓰지 않은 416개 정답을 한 번 연다.
    전체주력 = []
    전체기준 = []
    전체대조 = [[], [], []]
    활성주력 = []
    활성기준 = []
    활성대조 = [[], [], []]
    전체문서 = []
    활성문서 = []
    전체주력상위100 = []
    전체기준상위100 = []
    for 질의, (주력, 대조들, 기준점수, 발동) in zip(선택질의, 점수행):
        출발 = int(질의["source"])
        정답 = int(봉인정답[str(질의["query_id"])])
        우주 = 기준.평가우주(출발, 원시csr, 원시csc)
        기준지표 = 기준.한질의지표(기준점수, 정답, 우주)
        주력최종 = 주력 if 발동 else 기준점수
        주력지표 = 기준.한질의지표(주력최종, 정답, 우주)
        전체기준.append(float(기준지표["auc"]))
        전체주력.append(float(주력지표["auc"]))
        전체기준상위100.append(float(기준지표["top100"]))
        전체주력상위100.append(float(주력지표["top100"]))
        전체문서.append(질의["doc_hash"])
        for 번호, 대조점수 in enumerate(대조들):
            대조최종 = 대조점수 if np.any(대조점수 > 0) else 기준점수
            전체대조[번호].append(float(기준.한질의지표(대조최종, 정답, 우주)["auc"]))
        if 발동:
            활성문서.append(질의["doc_hash"])
            활성주력.append(float(기준.한질의지표(주력, 정답, 우주)["auc"]))
            활성기준.append(float(기준지표["auc"]))
            for 번호, 대조점수 in enumerate(대조들):
                활성대조[번호].append(float(기준.한질의지표(대조점수, 정답, 우주)["auc"]))

    활성주력평균 = 평균(활성주력)
    활성기준평균 = 평균(활성기준)
    활성대조평균 = [평균(v) for v in 활성대조]
    전체주력평균 = 평균(전체주력)
    전체기준평균 = 평균(전체기준)
    최강대조번호 = int(np.argmax(np.asarray(활성대조평균)))
    활성기준구간 = 문서붓(활성주력, 활성기준, 활성문서, 붓씨앗)
    활성대조구간 = 문서붓(활성주력, 활성대조[최강대조번호], 활성문서, 붓씨앗 + 1)
    전체기준구간 = 문서붓(전체주력, 전체기준, 전체문서, 붓씨앗 + 2)
    성능관문 = {
        "active_rc_auc_ge_065": 활성주력평균 >= 0.65,
        "active_rc_minus_cctc_ge_005": 활성주력평균 - 활성기준평균 >= 0.05,
        "active_rc_minus_each_control_ge_005": all(활성주력평균 - v >= 0.05 for v in 활성대조평균),
        "active_rc_minus_cctc_ci_lower_gt_zero": 활성기준구간[0] > 0.0,
        "active_rc_minus_strongest_control_ci_lower_gt_zero": 활성대조구간[0] > 0.0,
        "full_lane_minus_cctc_ge_0005": 전체주력평균 - 전체기준평균 >= 0.005,
        "full_lane_minus_cctc_ci_lower_gt_zero": 전체기준구간[0] > 0.0,
        "full_top100_nonregression": 평균(전체주력상위100) - 평균(전체기준상위100) >= -0.005,
    }
    판정 = "GLIM3_354P_SOURCE_SUBSTITUTION_DIRECT_PASS" if all(성능관문.values()) else "GLIM3_354P_SOURCE_SUBSTITUTION_DIRECT_FAIL"
    결과 = 공통 | {
        "verdict": 판정,
        "performance_opened": True,
        "input_gates": 입력관문,
        "metrics": {
            "active_query_count": len(활성주력),
            "active_rc_auc": 활성주력평균,
            "active_cctc_auc": 활성기준평균,
            "active_control_auc": 활성대조평균,
            "active_rc_minus_cctc": 활성주력평균 - 활성기준평균,
            "active_rc_minus_controls": [활성주력평균 - v for v in 활성대조평균],
            "active_rc_minus_cctc_ci95": 활성기준구간,
            "active_rc_minus_strongest_control_ci95": 활성대조구간,
            "full_lane_auc": 전체주력평균,
            "full_cctc_auc": 전체기준평균,
            "full_lane_minus_cctc": 전체주력평균 - 전체기준평균,
            "full_lane_minus_cctc_ci95": 전체기준구간,
            "full_lane_top100": 평균(전체주력상위100),
            "full_cctc_top100": 평균(전체기준상위100),
        },
        "performance_gates": 성능관문,
        "elapsed_seconds": time.perf_counter() - 시작시각,
        "peak_rss_bytes": 최고RSS(),
    }
    원자JSON쓰기(결과경로, 결과)
    진행(
        "VERDICT", verdict=판정, active=len(활성주력),
        active_rc=round(활성주력평균, 6), active_cctc=round(활성기준평균, 6),
        full_delta=round(전체주력평균 - 전체기준평균, 6),
        elapsed=round(결과["elapsed_seconds"], 3),
    )
    진행("RESULTS", path=결과경로)
    return 결과


def 인수분석기():
    분석기 = argparse.ArgumentParser()
    분석기.add_argument("--corpus", default=str(말뭉치기본))
    분석기.add_argument("--card", default=str(카드기본))
    분석기.add_argument("--source-334p", default=str(기준코드기본))
    분석기.add_argument("--source-322a", default=str(주소코드기본))
    분석기.add_argument("--source-353p", default=str(추출코드기본))
    분석기.add_argument("--previous-353p", default=str(이전결과기본))
    분석기.add_argument("--vocabulary", default=str(어휘기본))
    분석기.add_argument("--cctc", default=str(인접장기본))
    분석기.add_argument("--output-dir", default=str(출력기본))
    모드 = 분석기.add_mutually_exclusive_group(required=True)
    모드.add_argument("--smoke", action="store_true")
    모드.add_argument("--direct", action="store_true")
    return 분석기


def main():
    try:
        실행(인수분석기().parse_args())
    except 직접판종료 as 오류:
        print(str(오류), file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
