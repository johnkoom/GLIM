#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 342P — 미래 관계상태의 과대예측을 정확 CCTC 경로빚으로만 줄인다."""

from __future__ import annotations

import collections
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_342P_FUTURE_RELATION_NEGATIVE_PATH_DEBT_V1"
작업공간 = Path(__file__).resolve().parent
말뭉치경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기준코드경로 = 작업공간 / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py"
자산폴더 = 작업공간 / "_glim3_334p_local"
어휘경로 = 자산폴더 / "glim3_334p_clean_vocabulary_addresses.json.gz"
그래프경로 = 자산폴더 / "glim3_334p_20m_cctc_csr.npz"
출력경로 = 작업공간 / "_glim3_342p_local" / "glim3_342p_future_relation_negative_path_debt.json"

구간별학습질의 = 96
구간별시험질의 = 96
미래폭 = 4
직접발동하한 = 0.20
고유경로하한 = 128
내부시한초 = 600.0
붓스트랩횟수 = 3000
씨앗 = 342_701


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={값[열쇠]}" for 열쇠 in sorted(값))
    print(f"[{표지}] {꼬리}", flush=True)


def 모듈읽기(경로: Path):
    명세 = importlib.util.spec_from_file_location("glim334p_for_342p", 경로)
    if 명세 is None or 명세.loader is None:
        raise RuntimeError("334P 기준모듈을 읽을 수 없음")
    모듈 = importlib.util.module_from_spec(명세)
    명세.loader.exec_module(모듈)
    return 모듈


def 원자JSON쓰기(경로: Path, 내용) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    원시 = json.dumps(내용, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    임시 = 경로.with_name(경로.name + ".tmp")
    임시.write_text(원시, encoding="utf-8")
    임시.replace(경로)


def 칸값(값: int) -> int:
    return ((int(값) + 1).bit_length() - 1) // 2


def 둘째분할(문서해시: str) -> int:
    원시 = bytes.fromhex(문서해시)
    조각 = 원시[8:16]
    return int.from_bytes(조각, "big") & 1 if 조각 else 0


def csr값(csr, 행: int, 열: int) -> int:
    왼쪽, 오른쪽 = int(csr.indptr[행]), int(csr.indptr[행 + 1])
    번호들 = csr.indices[왼쪽:오른쪽]
    자리 = int(np.searchsorted(번호들, 열))
    if 자리 >= len(번호들) or int(번호들[자리]) != 열:
        return 0
    return int(csr.data[왼쪽 + 자리])


def 공유상태벡터(그래프, 출발: int) -> np.ndarray:
    """334P의 상태 벡터만 꺼내되 방문량 감사값은 기준 구현에 맡긴다."""
    return 기준.공유상태(그래프, 출발)[0]


def 상태상위경로(그래프, 출발: int, 미래상태: np.ndarray | None):
    상태 = 공유상태벡터(그래프, 출발)
    후보 = np.flatnonzero(상태 > 0)
    if 미래상태 is not None:
        후보 = 후보[미래상태[후보] == 0]
    if 후보.size == 0:
        return None
    값 = 상태[후보]
    대여자 = int(후보[np.lexsort((후보, -값))[0]])
    csr = 그래프["csr"]
    왼s, 오s = int(csr.indptr[출발]), int(csr.indptr[출발 + 1])
    왼x, 오x = int(csr.indptr[대여자]), int(csr.indptr[대여자 + 1])
    s번호, s값 = csr.indices[왼s:오s], csr.data[왼s:오s]
    x번호, x값 = csr.indices[왼x:오x], csr.data[왼x:오x]
    공통, s자리, x자리 = np.intersect1d(s번호, x번호, assume_unique=True, return_indices=True)
    if 공통.size == 0:
        return None
    적격 = 그래프["eligible"][공통]
    공통, s자리, x자리 = 공통[적격], s자리[적격], x자리[적격]
    if 공통.size == 0:
        return None
    곱 = s값[s자리].astype(np.int64) * x값[x자리].astype(np.int64)
    다리 = int(공통[np.lexsort((공통, -곱))[0]])
    return 다리, 대여자


def 미래상태(그래프, 미래낱말들: tuple[int, ...], 캐시: dict[int, np.ndarray]):
    합 = np.zeros(기준.어휘폭, dtype=np.int64)
    for 낱말 in 미래낱말들:
        if 낱말 not in 캐시:
            캐시[낱말] = 공유상태벡터(그래프, 낱말)
        합 += 캐시[낱말]
    return 합


def 질의고르기(시험문서, 직접쌍, 원시csr, 원시csc, 그래프):
    발동캐시: dict[int, bool] = {}
    결과 = {"B": [], "C": []}
    쓴쌍: set[int] = set()
    제외 = collections.Counter()
    for 구간 in ("기존", "추가"):
        for 분할값, 이름, 목표 in ((0, "B", 구간별학습질의), (1, "C", 구간별시험질의)):
            문서들 = [문서 for 문서 in 시험문서[구간] if 둘째분할(문서["doc_hash"]) == 분할값]
            문서들.sort(key=lambda 행: 행["doc_hash"])
            뽑음 = 0
            for 문서 in 문서들:
                쌍들 = 문서["pairs"]
                적격 = []
                for 번호, (위치, 출발, 도착) in enumerate(쌍들):
                    뒤 = tuple(int(쌍들[j][2]) for j in range(번호, min(len(쌍들), 번호 + 미래폭)))
                    if len(뒤) != 미래폭:
                        제외["short_future"] += 1
                        continue
                    정방 = int(출발) * 기준.어휘폭 + int(도착)
                    역방 = int(도착) * 기준.어휘폭 + int(출발)
                    if 정방 in 직접쌍 or 역방 in 직접쌍 or 정방 in 쓴쌍:
                        제외["seen_or_duplicate"] += 1
                        continue
                    if 출발 not in 발동캐시:
                        발동캐시[int(출발)] = bool(np.any(공유상태벡터(그래프, int(출발)) > 0))
                    if not 발동캐시[int(출발)]:
                        제외["inactive"] += 1
                        continue
                    우주 = 기준.이웃마스크(int(출발), 원시csr, 원시csc)
                    if int(np.count_nonzero(우주)) < 기준.공통우주하한 or not bool(우주[int(도착)]):
                        제외["universe"] += 1
                        continue
                    고름해시 = hashlib.sha256(
                        bytes.fromhex(문서["doc_hash"]) + b"|342P|" + str(int(위치)).encode("ascii")
                    ).digest()
                    적격.append((고름해시, int(위치), int(출발), int(도착), 뒤))
                if not 적격:
                    continue
                _해시, 위치, 출발, 도착, 뒤 = min(적격, key=lambda 행: 행[0])
                정방 = 출발 * 기준.어휘폭 + 도착
                if 정방 in 쓴쌍:
                    continue
                쓴쌍.add(정방)
                결과[이름].append({
                    "segment": 구간,
                    "doc_hash": 문서["doc_hash"],
                    "position": 위치,
                    "source": 출발,
                    "target": 도착,
                    "future": 뒤,
                })
                뽑음 += 1
                if 뽑음 == 목표:
                    break
            if 뽑음 != 목표:
                raise RuntimeError(f"{이름}/{구간} 질의수율 {뽑음}/{목표}")
    return 결과, {"exclusions": dict(제외), "activation_cache": len(발동캐시)}


def 맞춤미래배선(질의들):
    그래프 = 전역그래프
    칸들: dict[tuple, list[int]] = collections.defaultdict(list)
    for 번호, 질의 in enumerate(질의들):
        s = 질의["source"]
        열쇠 = (
            질의["segment"],
            칸값(int(전역빈도[s])),
            칸값(int(그래프["indegree"][s])),
            칸값(int(그래프["outdegree"][s])),
        )
        칸들[열쇠].append(번호)
    배선 = np.arange(len(질의들), dtype=np.int32)
    외톨이 = []
    for 열쇠 in sorted(칸들):
        번호들 = sorted(칸들[열쇠], key=lambda i: 질의들[i]["doc_hash"])
        if len(번호들) < 2:
            외톨이.extend(번호들)
            continue
        for a, b in zip(번호들, 번호들[1:] + 번호들[:1]):
            배선[a] = b
    외톨이.sort(key=lambda i: (질의들[i]["segment"], 질의들[i]["doc_hash"]))
    구간외톨이 = collections.defaultdict(list)
    for i in 외톨이:
        구간외톨이[질의들[i]["segment"]].append(i)
    for 번호들 in 구간외톨이.values():
        if len(번호들) >= 2:
            for a, b in zip(번호들, 번호들[1:] + 번호들[:1]):
                배선[a] = b
    return 배선, {
        "bins": len(칸들),
        "fixed_points": int(np.count_nonzero(배선 == np.arange(len(질의들)))),
    }


def 빚학습(그래프, 질의들, 미래배선: np.ndarray | None, 방식: str):
    빚 = collections.Counter()
    미래캐시: dict[int, np.ndarray] = {}
    사건 = 0
    for 번호, 질의 in enumerate(질의들):
        if 방식 == "hub":
            상태 = 공유상태벡터(그래프, 질의["source"])
            활성 = np.flatnonzero(상태 > 0)
            if 활성.size == 0:
                continue
            허브값 = 그래프["indegree"][활성] + 그래프["outdegree"][활성]
            대여자 = int(활성[np.lexsort((활성, -허브값))[0]])
            경로 = 상태상위경로고정대여자(그래프, 질의["source"], 대여자)
        else:
            교사번호 = int(미래배선[번호]) if 미래배선 is not None else 번호
            교사미래 = 질의들[교사번호]["future"]
            if 방식 == "oneword":
                교사미래 = (교사미래[0],)
            미래 = 미래상태(그래프, 교사미래, 미래캐시)
            경로 = 상태상위경로(그래프, 질의["source"], 미래)
        if 경로 is None:
            continue
        빚[경로] += 1
        사건 += 1
    return 빚, {"events": 사건, "unique_paths": len(빚), "max_debt": max(빚.values(), default=0)}


def 상태상위경로고정대여자(그래프, 출발: int, 대여자: int):
    csr = 그래프["csr"]
    왼s, 오s = int(csr.indptr[출발]), int(csr.indptr[출발 + 1])
    왼x, 오x = int(csr.indptr[대여자]), int(csr.indptr[대여자 + 1])
    s번호, s값 = csr.indices[왼s:오s], csr.data[왼s:오s]
    x번호, x값 = csr.indices[왼x:오x], csr.data[왼x:오x]
    공통, s자리, x자리 = np.intersect1d(s번호, x번호, assume_unique=True, return_indices=True)
    if 공통.size == 0:
        return None
    적격 = 그래프["eligible"][공통]
    공통, s자리, x자리 = 공통[적격], s자리[적격], x자리[적격]
    if 공통.size == 0:
        return None
    곱 = s값[s자리].astype(np.int64) * x값[x자리].astype(np.int64)
    다리 = int(공통[np.lexsort((공통, -곱))[0]])
    return 다리, 대여자


def 빚상태(그래프, 출발: int, 빚) -> tuple[np.ndarray, int]:
    상태 = 공유상태벡터(그래프, 출발).copy()
    csr = 그래프["csr"]
    적용 = 0
    for (다리, 대여자), 횟수 in 빚.items():
        # 334P는 자기 대여자 상태를 먼저 0으로 만든다. 다른 학습문서에서 생긴
        # 빚이 현재 출발번호와 우연히 같아도 이 제거된 상태를 다시 깎지 않는다.
        if 대여자 == 출발:
            continue
        sy = csr값(csr, 출발, 다리)
        if sy <= 0:
            continue
        xy = csr값(csr, 대여자, 다리)
        if xy <= 1:
            continue
        줄임 = min(int(횟수), xy - 1)
        상태[대여자] -= sy * 줄임
        적용 += 1
    if np.any(상태 < 0):
        raise RuntimeError("비양수 빚막이 공유상태를 음수로 만듦")
    return 상태, 적용


def 느린빚상태(그래프, 출발: int, 빚) -> np.ndarray:
    csr = 그래프["csr"]
    결과 = np.zeros(기준.어휘폭, dtype=np.int64)
    왼s, 오s = int(csr.indptr[출발]), int(csr.indptr[출발 + 1])
    for 자리 in range(왼s, 오s):
        다리 = int(csr.indices[자리])
        if not bool(그래프["eligible"][다리]):
            continue
        sy = int(csr.data[자리])
        왼, 오 = int(그래프["csc"].indptr[다리]), int(그래프["csc"].indptr[다리 + 1])
        for j in range(왼, 오):
            대여자 = int(그래프["csc"].indices[j])
            xy = int(그래프["csc"].data[j])
            줄임 = min(int(빚.get((다리, 대여자), 0)), max(0, xy - 1))
            결과[대여자] += sy * (xy - 줄임)
    결과[출발] = 0
    return 결과


def 상태점수(그래프, 상태: np.ndarray) -> np.ndarray:
    점수 = 상태.reshape(1, -1) @ 그래프["csr"]
    if sparse.issparse(점수):
        점수 = 점수.toarray()
    return np.asarray(점수, dtype=np.int64).reshape(-1)


def 붓스트랩(앞, 뒤):
    차이 = np.asarray(앞, dtype=np.float64) - np.asarray(뒤, dtype=np.float64)
    난수 = np.random.default_rng(씨앗)
    표본 = np.empty(붓스트랩횟수, dtype=np.float64)
    for i in range(붓스트랩횟수):
        번호 = 난수.integers(0, len(차이), size=len(차이))
        표본[i] = float(np.mean(차이[번호]))
    return [float(np.quantile(표본, 0.025)), float(np.quantile(표본, 0.975))]


def main() -> int:
    global 기준, 전역그래프, 전역빈도
    시작 = time.perf_counter()

    def 시한확인(단계: str, **_값):
        if time.perf_counter() - 시작 > 내부시한초:
            raise TimeoutError(f"342P 예산 초과: {단계}")

    def 영수증(_단계: str, **_값):
        return None

    기준 = 모듈읽기(기준코드경로)
    with gzip.open(어휘경로, "rt", encoding="utf-8") as 손잡이:
        어휘자료 = json.load(손잡이)
    낱말들 = 어휘자료["words"]
    if len(낱말들) != 기준.어휘폭 or len(set(낱말들)) != 기준.어휘폭:
        raise RuntimeError("334P 동결어휘 계약 불일치")
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}

    전역빈도, _문서빈도, 시험문서, 훑기감사 = 기준.자료와시험문서훑기(
        말뭉치경로, 낱말번호, 시한확인, 영수증
    )
    쌍자료 = 기준.완전행쌍통과(말뭉치경로, 낱말번호, 시한확인, 영수증)
    원시csr, 원시csc = 기준.원시이웃장(쌍자료["full_pairs"])
    전역그래프 = 기준.그래프정규({"csr": sparse.load_npz(그래프경로)})
    진행("LOAD", edges=전역그래프["csr"].nnz, test_docs=sum(map(len, 시험문서.values())))

    질의묶음, 질의감사 = 질의고르기(
        시험문서, 쌍자료["full_pairs"], 원시csr, 원시csc, 전역그래프
    )
    B, C = 질의묶음["B"], 질의묶음["C"]
    B문서 = {q["doc_hash"] for q in B}
    C문서 = {q["doc_hash"] for q in C}
    if B문서 & C문서:
        raise RuntimeError("B/C 문서분리 실패")
    배선, 배선감사 = 맞춤미래배선(B)

    진짜빚, 진짜감사 = 빚학습(전역그래프, B, None, "future")
    뒤빚, 뒤감사 = 빚학습(전역그래프, B, 배선, "future")
    허브빚, 허브감사 = 빚학습(전역그래프, B, None, "hub")
    단답빚, 단답감사 = 빚학습(전역그래프, B, None, "oneword")

    참조 = []
    적용수 = {"주력": 0, "뒤섞기": 0, "허브": 0, "단답": 0}
    서명차이 = 0
    for 번호, 질의 in enumerate(C):
        시한확인("direct_activation", query=번호)
        주력, a = 빚상태(전역그래프, 질의["source"], 진짜빚)
        뒤, b = 빚상태(전역그래프, 질의["source"], 뒤빚)
        허브, c = 빚상태(전역그래프, 질의["source"], 허브빚)
        단답, d = 빚상태(전역그래프, 질의["source"], 단답빚)
        적용수["주력"] += int(a > 0)
        적용수["뒤섞기"] += int(b > 0)
        적용수["허브"] += int(c > 0)
        적용수["단답"] += int(d > 0)
        서명차이 += int(not np.array_equal(주력, 뒤))
        if 번호 < 4:
            참조.append(bool(np.array_equal(주력, 느린빚상태(전역그래프, 질의["source"], 진짜빚))))
    적용률 = {이름: 값 / len(C) for 이름, 값 in 적용수.items()}
    직접관문 = {
        "B_C_192_each": len(B) == 192 and len(C) == 192,
        "documents_disjoint": not bool(B문서 & C문서),
        "learned_unique_paths_ge_128": len(진짜빚) >= 고유경로하한,
        "main_activation_ge_020": 적용률["주력"] >= 직접발동하한,
        "main_deranged_signature_difference_ge_020": 서명차이 / len(C) >= 0.20,
        "first4_integer_reference_exact": all(참조),
    }
    공통 = {
        "code_version": 코드버전,
        "configuration": {
            "corpus_bytes": 20_000_000,
            "vocabulary": 기준.어휘폭,
            "future_width": 미래폭,
            "backprop_used": False,
            "float_learning_used": False,
            "packed_xnor_executed": 0,
        },
        "scan_audit": 훑기감사,
        "query_audit": {
            **질의감사,
            "B": collections.Counter(q["segment"] for q in B),
            "C": collections.Counter(q["segment"] for q in C),
            "document_overlap": len(B문서 & C문서),
        },
        "derangement_audit": 배선감사,
        "debt_audits": {"main": 진짜감사, "deranged": 뒤감사, "hub": 허브감사, "oneword": 단답감사},
        "direct_activation_rates": 적용률,
        "main_deranged_signature_difference_rate": 서명차이 / len(C),
        "integer_reference_exact": 참조,
        "direct_gates": 직접관문,
    }
    if not all(직접관문.values()):
        결과 = {
            **공통,
            "verdict": "GLIM3_342P_DIRECT_ACTIVATION_FAIL_NO_SCORE",
            "performance_opened": False,
            "elapsed_seconds": time.perf_counter() - 시작,
        }
        원자JSON쓰기(출력경로, 결과)
        진행("VERDICT", verdict=결과["verdict"], elapsed=round(결과["elapsed_seconds"], 3), path=출력경로)
        return 2

    팔들 = {"baseline": None, "main": 진짜빚, "deranged": 뒤빚, "hub": 허브빚, "oneword": 단답빚}
    행들 = {이름: collections.defaultdict(list) for 이름 in 팔들}
    구간차이 = collections.defaultdict(list)
    for 번호, 질의 in enumerate(C):
        시한확인("performance", query=번호)
        우주 = 기준.이웃마스크(질의["source"], 원시csr, 원시csc)
        기본상태 = 공유상태벡터(전역그래프, 질의["source"])
        한행 = {}
        for 이름, 빚 in 팔들.items():
            상태 = 기본상태 if 빚 is None else 빚상태(전역그래프, 질의["source"], 빚)[0]
            지표 = 기준.한질의지표(상태점수(전역그래프, 상태), 질의["target"], 우주)
            한행[이름] = 지표
            for 열쇠, 값 in 지표.items():
                if isinstance(값, (int, float, np.integer, np.floating)):
                    행들[이름][열쇠].append(float(값))
        구간차이[질의["segment"]].append(한행["main"]["auc"] - 한행["baseline"]["auc"])

    평균 = {
        이름: {열쇠: float(np.mean(값)) for 열쇠, 값 in 열들.items()}
        for 이름, 열들 in 행들.items()
    }
    대조이름 = max((평균[이름]["auc"], 이름) for 이름 in ("deranged", "hub", "oneword"))[1]
    기준구간 = 붓스트랩(행들["main"]["auc"], 행들["baseline"]["auc"])
    대조구간 = 붓스트랩(행들["main"]["auc"], 행들[대조이름]["auc"])
    성능관문 = {
        "main_minus_baseline_auc_ge_001": 평균["main"]["auc"] - 평균["baseline"]["auc"] >= 0.01,
        "main_minus_baseline_ci_lower_gt_0": 기준구간[0] > 0,
        "main_minus_strongest_control_auc_ge_001": 평균["main"]["auc"] - 평균[대조이름]["auc"] >= 0.01,
        "main_minus_control_ci_lower_gt_0": 대조구간[0] > 0,
        "both_segments_nonnegative": all(float(np.mean(값)) >= 0 for 값 in 구간차이.values()),
        "top1000_nonretreat": 평균["main"]["top1000"] >= 평균["baseline"]["top1000"],
        "top100_nonretreat": 평균["main"]["top100"] >= 평균["baseline"]["top100"],
        "target_positive_drop_le_001": 평균["baseline"]["target_positive"] - 평균["main"]["target_positive"] <= 0.01,
    }
    판정 = "GLIM3_342P_FUTURE_RELATION_NEGATIVE_PATH_DEBT_PASS" if all(성능관문.values()) else "GLIM3_342P_FUTURE_RELATION_NEGATIVE_PATH_DEBT_FAIL"
    결과 = {
        **공통,
        "verdict": 판정,
        "performance_opened": True,
        "means": 평균,
        "delta": {
            "main_minus_baseline_auc": 평균["main"]["auc"] - 평균["baseline"]["auc"],
            "main_minus_strongest_control_auc": 평균["main"]["auc"] - 평균[대조이름]["auc"],
            "segment_main_minus_baseline_auc": {구간: float(np.mean(값)) for 구간, 값 in 구간차이.items()},
        },
        "bootstrap": {"baseline": 기준구간, "control": 대조구간},
        "strongest_control": 대조이름,
        "performance_gates": 성능관문,
        "elapsed_seconds": time.perf_counter() - 시작,
    }
    원자JSON쓰기(출력경로, 결과)
    진행(
        "VERDICT", verdict=판정,
        baseline=round(평균["baseline"]["auc"], 6),
        main=round(평균["main"]["auc"], 6),
        delta=round(결과["delta"]["main_minus_baseline_auc"], 6),
        elapsed=round(결과["elapsed_seconds"], 3), path=출력경로,
    )
    return 0 if 판정.endswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
