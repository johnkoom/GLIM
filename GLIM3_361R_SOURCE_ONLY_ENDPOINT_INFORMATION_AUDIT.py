#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 361R — 출발 한 낱말 엄격미본 종점의 정보량을 감사한다.

새 학습기는 만들지 않는다. 334P와 같은 20MB 자료·어휘·엄격미본 우주에서
모든 시험 발생을 모아, 출발 한 낱말만 보는 결정적 순위기의 표본 신탁상한과
문서교차 재현값을 센다. 시험답을 사용한 신탁은 진단 전용이다.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_361R_SOURCE_ONLY_ENDPOINT_INFORMATION_AUDIT_V1"
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본자산 = Path("_glim3_334p_local")
기본334P = Path("GLIM3_334P_후보없는_전체어휘_미본관계순위.py")
기본카드 = Path("GLIM3_361R_출발한낱말_엄격미본종점_정보감사카드.md")
기본출력 = Path("_glim3_361r_local")
상위목록 = (1, 10, 100, 1_000)
교차상위목록 = (1, 10, 100)
출발뒤섞기씨앗 = 334_401


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(4 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 원자JSON쓰기(경로: Path, 내용: dict[str, Any]) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_name(경로.name + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(임시, 경로)


def 모듈읽기(경로: Path):
    명세 = importlib.util.spec_from_file_location("glim3_334p_endpoint_audit_base", 경로)
    if 명세 is None or 명세.loader is None:
        raise ImportError(경로)
    모듈 = importlib.util.module_from_spec(명세)
    명세.loader.exec_module(모듈)
    return 모듈


def 최고메모리() -> int | None:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 막힌끝점들(g334, 출발: int, 대조출발: int, 원시csr, 원시csc) -> set[int]:
    막힘 = {int(출발), int(대조출발)}
    for 번호 in (출발, 대조출발):
        왼쪽, 오른쪽 = int(원시csr.indptr[번호]), int(원시csr.indptr[번호 + 1])
        막힘.update(int(x) for x in 원시csr.indices[왼쪽:오른쪽])
        왼쪽, 오른쪽 = int(원시csc.indptr[번호]), int(원시csc.indptr[번호 + 1])
        막힘.update(int(x) for x in 원시csc.indices[왼쪽:오른쪽])
    return 막힘


def 기대상위적중(정렬값: np.ndarray, 표적값: int, k: int) -> float:
    왼쪽 = int(np.searchsorted(정렬값, 표적값, side="left"))
    오른쪽 = int(np.searchsorted(정렬값, 표적값, side="right"))
    더큼 = len(정렬값) - 오른쪽
    동점 = 오른쪽 - 왼쪽
    if 더큼 >= k:
        return 0.0
    if 더큼 + 동점 <= k:
        return 1.0
    return float(k - 더큼) / max(1, 동점)


def 신탁요약(기록: dict[int, list[tuple[int, int]]], 반복만: bool = False) -> dict[str, Any]:
    분포: dict[int, collections.Counter[int]] = {}
    전체 = 0
    for 출발, 발생들 in 기록.items():
        if 반복만 and len(발생들) < 2:
            continue
        분포[출발] = collections.Counter(도착 for _절반, 도착 in 발생들)
        전체 += len(발생들)
    상위 = {str(k): 0 for k in 상위목록}
    조건엔트로피 = 0.0
    다답발생 = 0
    다답출발 = 0
    for 도착수 in 분포.values():
        횟수들 = sorted(도착수.values(), reverse=True)
        출발전체 = sum(횟수들)
        for k in 상위목록:
            상위[str(k)] += sum(횟수들[:k])
        if len(도착수) >= 2:
            다답출발 += 1
            다답발생 += 출발전체
        부분 = 0.0
        for 횟수 in 횟수들:
            확률 = 횟수 / 출발전체
            부분 -= 확률 * math.log2(확률)
        조건엔트로피 += 출발전체 * 부분
    return {
        "occurrences": 전체,
        "sources": len(분포),
        "multi_target_sources": 다답출발,
        "multi_target_occurrence_rate": 다답발생 / max(1, 전체),
        "conditional_entropy_bits_H_target_given_source": 조건엔트로피 / max(1, 전체),
        "sample_oracle_topk": {k: 값 / max(1, 전체) for k, 값 in 상위.items()},
    }


def 교차예측목록(
    기록: dict[int, list[tuple[int, int]]],
    막힘표: dict[int, set[int]],
    학습빈도순: list[int],
    학습절반: int,
    최대k: int = 100,
) -> tuple[dict[int, list[int]], set[int]]:
    결과: dict[int, list[int]] = {}
    반대절반보유: set[int] = set()
    for 출발, 발생들 in 기록.items():
        횟수 = collections.Counter(도착 for 절반, 도착 in 발생들 if 절반 == 학습절반)
        막힘 = 막힘표[출발]
        순위: list[int] = []
        쓴것: set[int] = set()
        if 횟수:
            반대절반보유.add(출발)
            for 도착, _값 in sorted(
                횟수.items(), key=lambda 항: (-항[1], 항[0])
            ):
                if 도착 not in 막힘 and 도착 not in 쓴것:
                    순위.append(int(도착))
                    쓴것.add(int(도착))
                    if len(순위) == 최대k:
                        break
        if len(순위) < 최대k:
            for 도착 in 학습빈도순:
                if 도착 in 막힘 or 도착 in 쓴것:
                    continue
                순위.append(int(도착))
                쓴것.add(int(도착))
                if len(순위) == 최대k:
                    break
        결과[출발] = 순위
    return 결과, 반대절반보유


def 교차요약(
    기록: dict[int, list[tuple[int, int]]],
    막힘표: dict[int, set[int]],
    학습빈도순: list[int],
) -> dict[str, Any]:
    예측0, 보유0 = 교차예측목록(기록, 막힘표, 학습빈도순, 학습절반=0)
    예측1, 보유1 = 교차예측목록(기록, 막힘표, 학습빈도순, 학습절반=1)
    적중 = {str(k): 0 for k in 교차상위목록}
    지원적중 = {str(k): 0 for k in 교차상위목록}
    전체 = 지원전체 = 0
    for 출발, 발생들 in 기록.items():
        for 절반, 도착 in 발생들:
            # 절반 0을 평가할 때는 절반 1로 만든 순위를 쓴다.
            순위 = 예측1[출발] if 절반 == 0 else 예측0[출발]
            지원 = 출발 in (보유1 if 절반 == 0 else 보유0)
            전체 += 1
            지원전체 += int(지원)
            for k in 교차상위목록:
                맞음 = int(도착 in 순위[:k])
                적중[str(k)] += 맞음
                if 지원:
                    지원적중[str(k)] += 맞음
    return {
        "occurrences": 전체,
        "opposite_half_source_support_rate": 지원전체 / max(1, 전체),
        "topk_with_frequency_backoff": {k: 값 / max(1, 전체) for k, 값 in 적중.items()},
        "topk_supported_sources_only": {
            k: 값 / max(1, 지원전체) for k, 값 in 지원적중.items()
        },
    }


def 실행(args: argparse.Namespace) -> dict[str, Any]:
    시작 = time.perf_counter()
    마감 = 시작 + args.deadline_seconds

    def 시한확인(_단계: str, **_값: Any) -> None:
        if time.perf_counter() > 마감:
            raise TimeoutError("361R 등록 벽시계 초과")

    def 영수증(_단계: str, **_값: Any) -> None:
        return None

    g334 = 모듈읽기(args.base_code)
    자산 = args.base_assets
    어휘경로 = 자산 / "glim3_334p_clean_vocabulary_addresses.json.gz"
    그래프경로 = 자산 / "glim3_334p_20m_cctc_csr.npz"
    with gzip.open(어휘경로, "rt", encoding="utf-8") as 손잡이:
        어휘자산 = json.load(손잡이)
    낱말들 = list(어휘자산["words"])
    if len(낱말들) != g334.어휘폭 or len(set(낱말들)) != g334.어휘폭:
        raise RuntimeError("334P 고정어휘 계약 파손")
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}

    빈도, _문서빈도, 시험문서, 훑기감사 = g334.자료와시험문서훑기(
        args.corpus, 낱말번호, 시한확인, 영수증
    )
    쌍통과 = g334.완전행쌍통과(args.corpus, 낱말번호, 시한확인, 영수증)
    직접쌍 = 쌍통과["full_pairs"]
    원시csr, 원시csc = g334.원시이웃장(직접쌍)
    큰그래프 = g334.그래프정규({"csr": sparse.load_npz(그래프경로)})
    출발배선, 배선감사 = g334.출발뒤섞기만들기(빈도, 큰그래프, 출발뒤섞기씨앗)
    학습빈도순 = [int(x) for x in np.lexsort((np.arange(g334.어휘폭), -빈도))]

    원발생: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    문서수 = 0
    for 구간 in ("기존", "추가"):
        for 문서 in 시험문서[구간]:
            문서수 += 1
            절반 = int.from_bytes(hashlib.sha256(("361R:" + 문서["doc_hash"]).encode()).digest()[:8], "big") & 1
            for _위치, 출발, 도착 in 문서["pairs"]:
                원발생[int(출발)].append((절반, int(도착)))

    기록: dict[int, list[tuple[int, int]]] = {}
    막힘표: dict[int, set[int]] = {}
    CCTC적중합 = {str(k): 0.0 for k in 상위목록}
    빈도적중합 = {str(k): 0.0 for k in 상위목록}
    처리출발 = 0
    평가발생 = 0
    직접누출 = 0
    우주최소 = g334.어휘폭
    우주최대 = 0
    점수상태충돌 = 0

    for 출발 in sorted(원발생):
        시한확인("source_audit", source=출발, processed=처리출발)
        대조출발 = int(출발배선[출발])
        if 대조출발 < 0 or 대조출발 == 출발:
            continue
        점수, _비용 = g334.전체점수(큰그래프, 출발)
        대조점수, _대조비용 = g334.전체점수(큰그래프, 대조출발)
        if not np.any(점수 > 0) or not np.any(대조점수 > 0):
            continue
        막힘 = 막힌끝점들(g334, 출발, 대조출발, 원시csr, 원시csc)
        우주크기 = g334.어휘폭 - len(막힘)
        if 우주크기 < g334.공통우주하한:
            continue
        적격: list[tuple[int, int]] = []
        for 절반, 도착 in 원발생[출발]:
            if 도착 in 막힘:
                continue
            정방 = 출발 * g334.어휘폭 + 도착
            역방 = 도착 * g334.어휘폭 + 출발
            직접누출 += int(정방 in 직접쌍 or 역방 in 직접쌍)
            적격.append((절반, 도착))
        if not 적격:
            continue
        기록[출발] = 적격
        막힘표[출발] = 막힘
        처리출발 += 1
        평가발생 += len(적격)
        우주최소 = min(우주최소, 우주크기)
        우주최대 = max(우주최대, 우주크기)

        허용 = np.ones(g334.어휘폭, dtype=bool)
        if 막힘:
            허용[np.fromiter(막힘, dtype=np.int32)] = False
        정렬점수 = np.sort(np.asarray(점수[허용], dtype=np.int64))
        정렬빈도 = np.sort(np.asarray(빈도[허용], dtype=np.int64))
        for _절반, 도착 in 적격:
            for k in 상위목록:
                CCTC적중합[str(k)] += 기대상위적중(정렬점수, int(점수[도착]), k)
                빈도적중합[str(k)] += 기대상위적중(정렬빈도, int(빈도[도착]), k)
        if len(np.unique(점수[허용])) <= 1:
            점수상태충돌 += 1
        del 점수, 대조점수, 허용, 정렬점수, 정렬빈도
        if args.smoke and 처리출발 >= args.smoke_sources:
            break

    if 직접누출 != 0:
        raise RuntimeError(f"엄격미본 직접쌍 누출 {직접누출}")
    if not 기록:
        raise RuntimeError("적격 엄격미본 발생 0")

    반복발생 = sum(len(x) for x in 기록.values() if len(x) >= 2)
    출발발생수 = np.asarray([len(x) for x in 기록.values()], dtype=np.float64)
    Kish = float(출발발생수.sum() ** 2 / np.square(출발발생수).sum())
    최대몫 = float(np.max(출발발생수) / 출발발생수.sum())
    주결과 = {
        "code_version": 코드버전,
        "mode": "actual_type_smoke_no_score" if args.smoke else "endpoint_information_audit",
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 파일해시(args.card),
        "corpus": str(args.corpus),
        "corpus_prefix_bytes": 20_000_000,
        "base_assets": {
            "vocabulary_sha256": 파일해시(어휘경로),
            "cctc_20m_sha256": 파일해시(그래프경로),
            "base_code_sha256": 파일해시(args.base_code),
        },
        "input_audit": {
            "vocabulary_size": len(낱말들),
            "test_documents": 문서수,
            "raw_test_sources": len(원발생),
            "eligible_sources": len(기록),
            "eligible_occurrences": 평가발생,
            "strict_forward_or_reverse_pair_leaks": 직접누출,
            "universe_min": 우주최소,
            "universe_max": 우주최대,
            "source_derangement": 배선감사,
            "scan": 훑기감사,
            "cctc_single_score_state_sources": 점수상태충돌,
        },
        "source_distribution": {
            "repeated_source_occurrence_coverage": 반복발생 / max(1, 평가발생),
            "kish_effective_sources": Kish,
            "max_source_occurrence_share": 최대몫,
        },
        "elapsed_seconds": time.perf_counter() - 시작,
        "peak_rss_proxy_bytes": 최고메모리(),
        "stop_reason": "completed",
    }
    if args.smoke:
        주결과["smoke_gates"] = {
            "actual_sources_ge_16": len(기록) >= args.smoke_sources,
            "eligible_occurrences_positive": 평가발생 > 0,
            "strict_pair_leakage_zero": 직접누출 == 0,
            "universe_ge_20000": 우주최소 >= g334.공통우주하한,
            "cctc_score_state_nonconstant": 점수상태충돌 == 0,
        }
        주결과["verdict"] = (
            "GLIM3_361R_ACTUAL_TYPE_SMOKE_NO_SCORE"
            if all(주결과["smoke_gates"].values())
            else "GLIM3_361R_ACTUAL_TYPE_SMOKE_INVALID"
        )
        return 주결과

    전체신탁 = 신탁요약(기록, 반복만=False)
    반복신탁 = 신탁요약(기록, 반복만=True)
    교차 = 교차요약(기록, 막힘표, 학습빈도순)
    CCTC = {k: 값 / max(1, 평가발생) for k, 값 in CCTC적중합.items()}
    빈도기준 = {k: 값 / max(1, 평가발생) for k, 값 in 빈도적중합.items()}
    반복덮개 = 반복발생 / max(1, 평가발생)
    반복top10 = float(반복신탁["sample_oracle_topk"]["10"])
    주결과["information_audit"] = {
        "all_occurrences_sample_oracle": 전체신탁,
        "repeated_sources_sample_oracle": 반복신탁,
        "cross_document_half_prediction": 교차,
        "frozen_cctc_expected_topk": CCTC,
        "training_frequency_expected_topk": 빈도기준,
    }
    주결과["interpretation_gates"] = {
        "repeated_source_occurrence_coverage_ge_050": 반복덮개 >= 0.50,
        "repeated_source_sample_oracle_top10_lt_080": 반복top10 < 0.80,
        "cross_document_top10_gap_ge_020": (
            반복top10 - float(교차["topk_supported_sources_only"]["10"])
        ) >= 0.20,
    }
    if not 주결과["interpretation_gates"]["repeated_source_occurrence_coverage_ge_050"]:
        판정 = "GLIM3_361R_SOURCE_ONLY_CEILING_UNIDENTIFIABLE"
    elif 주결과["interpretation_gates"]["repeated_source_sample_oracle_top10_lt_080"]:
        판정 = "GLIM3_361R_SOURCE_ONLY_TOPK_ENDPOINT_MISALIGNED"
    else:
        판정 = "GLIM3_361R_SOURCE_ONLY_TOPK_ENDPOINT_NOT_REJECTED"
    주결과["verdict"] = 판정
    주결과["claim_boundary"] = (
        "출발 한 낱말만 보는 334P식 결정적 순위기의 자연 다음낱말 top-k 종점만 감사한다; "
        "CCTC 관계신호와 풍부한 문맥 LM의 가능성은 판정하지 않는다."
    )
    주결과["elapsed_seconds"] = time.perf_counter() - 시작
    주결과["peak_rss_proxy_bytes"] = 최고메모리()
    return 주결과


def 인수읽기() -> argparse.Namespace:
    파서 = argparse.ArgumentParser()
    파서.add_argument("--corpus", type=Path, default=기본말뭉치)
    파서.add_argument("--base-assets", type=Path, default=기본자산)
    파서.add_argument("--base-code", type=Path, default=기본334P)
    파서.add_argument("--card", type=Path, default=기본카드)
    파서.add_argument("--output-dir", type=Path, default=기본출력)
    파서.add_argument("--deadline-seconds", type=float, default=600.0)
    파서.add_argument("--smoke", action="store_true")
    파서.add_argument("--smoke-sources", type=int, default=16)
    return 파서.parse_args()


def main() -> int:
    args = 인수읽기()
    결과 = 실행(args)
    이름 = "glim3_361r_actual_type_smoke.json" if args.smoke else "glim3_361r_endpoint_information_audit_results.json"
    경로 = args.output_dir / 이름
    원자JSON쓰기(경로, 결과)
    진행(
        "VERDICT",
        verdict=결과["verdict"],
        occurrences=결과["input_audit"]["eligible_occurrences"],
        sources=결과["input_audit"]["eligible_sources"],
        elapsed=f"{결과['elapsed_seconds']:.3f}",
        path=경로,
    )
    return 0 if "INVALID" not in 결과["verdict"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
