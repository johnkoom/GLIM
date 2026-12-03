#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 357P — 동결 CCTC 상위100 안에서만 356P 공기비가 재정렬한다."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np


코드버전 = "GLIM3_357P_CCTC_TOP100_INFORMATION_LANE_V1"
시험접기 = 3
보존접기 = (0, 1, 2)
뒤섞기씨앗들 = (357_201, 357_202, 357_203)
붓스트랩씨앗 = 357_701
상위폭 = 100
붓스트랩횟수 = 3_000

기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본출력 = Path("_glim3_357p_local")
카드이름 = "GLIM3_357P_CCTC상위100_공기비분리차선_독립승격카드.md"
기반356이름 = "GLIM3_356P_CCTC_INFORMATION_RATIO_DIRECT.py"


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
        "workspace": 작업공간, "code": Path(__file__).resolve(),
        "card": 작업공간 / 카드이름, "base356": 작업공간 / 기반356이름,
        "output": 출력,
        "smoke": 출력 / "glim3_357p_pipeline_smoke_results.json",
        "direct": 출력 / "glim3_357p_top100_information_lane_results.json",
    }


def 기반설정(m356):
    m356.시험접기 = 시험접기
    m356.보존접기 = 보존접기
    m356.뒤섞기씨앗들 = 뒤섞기씨앗들
    m356.붓스트랩씨앗 = 붓스트랩씨앗
    m356.붓스트랩횟수 = 붓스트랩횟수


def 준비(args, 바이트한계: int):
    경로들 = 현재경로들(args)
    m356 = 모듈읽기(경로들["base356"], "glim3_357_base356")
    기반설정(m356)
    m355 = m356.모듈읽기(경로들["workspace"] / m356.기반355이름, "glim3_357_base355")
    m322 = m355.모듈읽기(경로들["workspace"] / m355.기반322이름, "glim3_357_base322")
    m334 = m355.모듈읽기(경로들["workspace"] / m355.기반334이름, "glim3_357_base334")
    시간 = m356.시한()
    낱말들, 어휘감사 = m356.어휘고정(Path(args.corpus), m334, 시간)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    _주소, 주소감사 = m355.글림주소감사(낱말들, m322)
    자료 = m356.자료스캔(Path(args.corpus), 바이트한계, 낱말번호, m334, 시간)
    장들 = [None] * (m356.문맥창 + 1)
    주변들 = [None] * (m356.문맥창 + 1)
    원시장들 = [None] * (m356.문맥창 + 1)
    열쇠들 = [None] * (m356.문맥창 + 1)
    거리감사 = []
    for 거리 in range(1, m356.문맥창 + 1):
        시간.확인(f"distance_{거리}")
        열쇠, 횟수, 전체 = m355.거리쌍수(자료["train_docs"], 거리)
        장 = m355.희소공기초과장(열쇠, 횟수, 전체, 1, m322)
        원시csr, 원시csc = m355.원시연접장(열쇠)
        주변 = m356.주변량(장, m322)
        장들[거리], 주변들[거리] = 장, 주변
        원시장들[거리], 열쇠들[거리] = (원시csr, 원시csc), 열쇠
        거리감사.append({
            "distance": 거리, "raw_pairs": int(len(열쇠)),
            "positive_edges": 장["positive_edges"], "total_pairs": 전체,
            "marginal": 주변["audit"],
        })
    단항 = m355.단항점수(자료["frequency"], m322)
    진행("READY", bytes=바이트한계, train_docs=len(자료["train_docs"]), test_docs=len(자료["test_docs"]), elapsed=f"{시간.확인('ready'):.2f}")
    return {
        "paths": 경로들, "m356": m356, "m355": m355, "m322": m322, "m334": m334,
        "words": 낱말들, "vocab_audit": 어휘감사, "address_audit": 주소감사,
        "data": 자료, "graphs": 장들, "marginals": 주변들,
        "raw_graphs": 원시장들, "pair_keys": 열쇠들, "unigram": 단항,
        "distance_audit": 거리감사, "clock": 시간,
    }


def 분리차선순위점수(CCTC, 공기비, 우주):
    후보 = np.flatnonzero(우주).astype(np.int32)
    기준순서 = 후보[np.lexsort((후보, -CCTC[후보]))]
    앞 = 기준순서[:상위폭]
    앞새순서 = 앞[np.lexsort((앞, -CCTC[앞], -공기비[앞]))]
    최종순서 = np.concatenate((앞새순서, 기준순서[상위폭:]))
    점수 = np.zeros(len(CCTC), dtype=np.int64)
    점수[최종순서] = np.arange(len(최종순서), 0, -1, dtype=np.int64)
    return 점수, 기준순서, 최종순서


def 점수전차선감사(상태, 질의들, 원점수판):
    질의수 = len(질의들)
    주력 = np.zeros_like(원점수판["cctc"])
    대조들 = [np.zeros_like(원점수판["cctc"]) for _ in 뒤섞기씨앗들]
    CCTC기준 = np.zeros_like(원점수판["cctc"])
    내부차이 = 0
    대조상위10차이 = [0] * len(뒤섞기씨앗들)
    상위집합오류 = 바깥순서오류 = 0
    원시csr1, 원시csc1 = 상태["raw_graphs"][1]
    for i, 질의 in enumerate(질의들):
        우주 = 상태["m355"].평가우주(int(질의["source"]), 원시csr1, 원시csc1)
        주력[i], 기준순서, 최종순서 = 분리차선순위점수(
            원점수판["cctc"][i], 원점수판["main"][i], 우주
        )
        CCTC기준[i, 기준순서] = np.arange(len(기준순서), 0, -1, dtype=np.int64)
        if set(map(int, 기준순서[:상위폭])) != set(map(int, 최종순서[:상위폭])):
            상위집합오류 += 1
        if not np.array_equal(기준순서[상위폭:], 최종순서[상위폭:]):
            바깥순서오류 += 1
        if not np.array_equal(기준순서[:상위폭], 최종순서[:상위폭]):
            내부차이 += 1
        주력10 = tuple(map(int, 최종순서[:10]))
        for 번호 in range(len(뒤섞기씨앗들)):
            대조들[번호][i], _기준2, 대조순서 = 분리차선순위점수(
                원점수판["cctc"][i], 원점수판["controls"][번호][i], 우주
            )
            if 주력10 != tuple(map(int, 대조순서[:10])):
                대조상위10차이[번호] += 1
    감사 = {
        "top100_set_errors": 상위집합오류,
        "outside_top100_order_errors": 바깥순서오류,
        "main_internal_order_difference_rate": 내부차이 / 질의수 if 질의수 else 0.0,
        "top10_difference_rate_vs_controls": {
            str(씨앗): 대조상위10차이[번호] / 질의수 if 질의수 else 0.0
            for 번호, 씨앗 in enumerate(뒤섞기씨앗들)
        },
    }
    관문 = {
        "top100_set_exact": 상위집합오류 == 0,
        "outside_top100_order_exact": 바깥순서오류 == 0,
        "main_internal_order_difference_ge_080": 감사["main_internal_order_difference_rate"] >= 0.80,
        "all_control_top10_difference_ge_080": min(감사["top10_difference_rate_vs_controls"].values(), default=0.0) >= 0.80,
    }
    return {"main": 주력, "controls": 대조들, "cctc": CCTC기준}, 감사, 관문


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


def 성능평가(상태, 질의들, 차선점수):
    """모든 입력·직접·차선관문 PASS 뒤에만 호출한다."""
    팔들 = ["공기비분리차선", "CCTC"] + [f"소유권대조차선_{씨앗}" for 씨앗 in 뒤섞기씨앗들]
    행들 = []
    원시csr1, 원시csc1 = 상태["raw_graphs"][1]
    for i, 질의 in enumerate(질의들):
        우주 = 상태["m355"].평가우주(int(질의["source"]), 원시csr1, 원시csc1)
        점수들 = {"공기비분리차선": 차선점수["main"][i], "CCTC": 차선점수["cctc"][i]}
        for 번호, 씨앗 in enumerate(뒤섞기씨앗들):
            점수들[f"소유권대조차선_{씨앗}"] = 차선점수["controls"][번호][i]
        지표 = {팔: 상태["m334"].한질의지표(점수들[팔], int(질의["target"]), 우주) for 팔 in 팔들}
        행들.append({"query": 질의, **지표})
    평균 = {팔: 상태["m356"].평균지표(행들, 팔) for 팔 in 팔들}
    대조팔들 = [f"소유권대조차선_{씨앗}" for 씨앗 in 뒤섞기씨앗들]
    최강대조 = max(대조팔들, key=lambda 팔: 평균[팔]["top10"])
    구간들 = [행["query"]["segment"] for 행 in 행들]
    top10구간 = 층화붓스트랩([행["공기비분리차선"]["top10"] for 행 in 행들], [행["CCTC"]["top10"] for 행 in 행들], 구간들, 붓스트랩씨앗)
    mrr구간 = 층화붓스트랩([행["공기비분리차선"]["mrr"] for 행 in 행들], [행["CCTC"]["mrr"] for 행 in 행들], 구간들, 붓스트랩씨앗 + 1)
    대조구간 = 층화붓스트랩([행["공기비분리차선"]["top10"] for 행 in 행들], [행[최강대조]["top10"] for 행 in 행들], 구간들, 붓스트랩씨앗 + 2)
    구간차이 = {}
    for 구간 in ("기존", "추가"):
        번호 = [i for i, 값 in enumerate(구간들) if 값 == 구간]
        구간차이[구간] = float(np.mean([행들[i]["공기비분리차선"]["top10"] - 행들[i]["CCTC"]["top10"] for i in 번호]))
    차이 = {
        "main_minus_cctc_top10": 평균["공기비분리차선"]["top10"] - 평균["CCTC"]["top10"],
        "main_minus_cctc_top1": 평균["공기비분리차선"]["top1"] - 평균["CCTC"]["top1"],
        "main_minus_cctc_mrr": 평균["공기비분리차선"]["mrr"] - 평균["CCTC"]["mrr"],
        "main_minus_cctc_auc": 평균["공기비분리차선"]["auc"] - 평균["CCTC"]["auc"],
        "main_minus_control_top10": 평균["공기비분리차선"]["top10"] - 평균[최강대조]["top10"],
        "main_minus_cctc_top100": 평균["공기비분리차선"]["top100"] - 평균["CCTC"]["top100"],
        "segment_main_minus_cctc_top10": 구간차이,
    }
    관문 = {
        "main_minus_cctc_top10_ge_002": 차이["main_minus_cctc_top10"] >= 0.020,
        "main_minus_cctc_top10_ci_lower_gt_0": top10구간[0] > 0,
        "main_minus_cctc_top1_ge_0005": 차이["main_minus_cctc_top1"] >= 0.005,
        "main_minus_cctc_mrr_ge_001": 차이["main_minus_cctc_mrr"] >= 0.010,
        "main_minus_cctc_mrr_ci_lower_gt_0": mrr구간[0] > 0,
        "main_minus_control_top10_ge_002": 차이["main_minus_control_top10"] >= 0.020,
        "main_minus_control_top10_ci_lower_gt_0": 대조구간[0] > 0,
        "both_segments_top10_nonnegative": min(구간차이.values()) >= 0,
        "main_minus_cctc_auc_nonnegative": 차이["main_minus_cctc_auc"] >= 0,
        "top100_exact": abs(차이["main_minus_cctc_top100"]) < 1e-15,
    }
    return {
        "metrics": 평균, "strongest_control": 최강대조, "deltas": 차이,
        "bootstrap_ci95": {"vs_cctc_top10": top10구간, "vs_cctc_mrr": mrr구간, "vs_control_top10": 대조구간},
        "performance_gates": 관문,
    }


def 연기시험(args):
    시작 = time.perf_counter()
    상태 = 준비(args, 상태바이트 := 상태바이트값(True))
    질의들, 질의감사, 입력관문 = 상태["m356"].질의와입력관문(상태, True)
    원점수판 = 직접감사 = 직접관문 = 대조감사 = None
    차선점수 = 차선감사 = 차선관문 = None
    if all(입력관문.values()):
        원점수판, 직접감사, 직접관문, 대조감사 = 상태["m356"].점수판준비(상태, 질의들)
    if 직접관문 is not None and all(직접관문.values()):
        차선점수, 차선감사, 차선관문 = 점수전차선감사(상태, 질의들, 원점수판)
    통과 = all(입력관문.values()) and all(직접관문.values()) and all(차선관문.values())
    경로들 = 상태["paths"]
    결과 = {
        "code_version": 코드버전, "code_sha256": 파일해시(경로들["code"]),
        "card_sha256": 파일해시(경로들["card"]), "base356_sha256": 파일해시(경로들["base356"]),
        "verdict": "GLIM3_357P_ACTUAL_TYPE_SMOKE_PASS" if 통과 else "GLIM3_357P_ACTUAL_TYPE_SMOKE_FAIL",
        "scientific_scores_opened": False, "bytes": 상태바이트,
        "vocabulary_audit": 상태["vocab_audit"], "address_audit": 상태["address_audit"],
        "data_audit": 상태["data"]["audit"], "query_audit": 질의감사,
        "distance_audit": 상태["distance_audit"], "input_gates": 입력관문,
        "direct_audit": 직접감사, "activation_gates": 직접관문, "control_audit": 대조감사,
        "lane_audit": 차선감사, "lane_gates": 차선관문,
        "elapsed_seconds": time.perf_counter() - 시작,
    }
    원자JSON쓰기(경로들["smoke"], 결과)
    진행("SMOKE", verdict=결과["verdict"], queries=len(질의들), elapsed=f"{결과['elapsed_seconds']:.2f}")
    del 원점수판, 차선점수
    return 0 if 통과 else 2


def 상태바이트값(연기: bool):
    # 기반 모듈을 읽지 않아도 영수증에 고정값을 남길 수 있다.
    return 2_000_000 if 연기 else 20_000_000


def 직접판(args):
    시작 = time.perf_counter()
    경로들 = 현재경로들(args)
    if not 경로들["smoke"].exists():
        raise RuntimeError("현재 코드·카드의 연기시험 PASS가 없다")
    연기 = json.loads(경로들["smoke"].read_text(encoding="utf-8"))
    현재코드, 현재카드 = 파일해시(경로들["code"]), 파일해시(경로들["card"])
    if 연기.get("verdict") != "GLIM3_357P_ACTUAL_TYPE_SMOKE_PASS" or 연기.get("code_sha256") != 현재코드 or 연기.get("card_sha256") != 현재카드:
        raise RuntimeError("연기시험 뒤 코드·카드가 바뀌었거나 PASS가 아니다")
    상태 = 준비(args, 상태바이트값(False))
    질의들, 질의감사, 입력관문 = 상태["m356"].질의와입력관문(상태, False)
    공통 = {
        "code_version": 코드버전, "code_sha256": 현재코드, "card_sha256": 현재카드,
        "smoke_sha256": 파일해시(경로들["smoke"]), "bytes": 상태바이트값(False),
        "vocabulary_audit": 상태["vocab_audit"], "address_audit": 상태["address_audit"],
        "data_audit": 상태["data"]["audit"], "query_audit": 질의감사,
        "distance_audit": 상태["distance_audit"], "input_gates": 입력관문,
    }
    if not all(입력관문.values()):
        결과 = {**공통, "verdict": "GLIM3_357P_NOT_TESTED_INPUT_GATE", "scientific_scores_opened": False, "elapsed_seconds": time.perf_counter() - 시작}
        원자JSON쓰기(경로들["direct"], 결과); return 2
    원점수판, 직접감사, 직접관문, 대조감사 = 상태["m356"].점수판준비(상태, 질의들)
    if not all(직접관문.values()):
        결과 = {**공통, "verdict": "GLIM3_357P_NOT_TESTED_BASE_ACTIVATION", "scientific_scores_opened": False, "direct_audit": 직접감사, "activation_gates": 직접관문, "control_audit": 대조감사, "elapsed_seconds": time.perf_counter() - 시작}
        원자JSON쓰기(경로들["direct"], 결과); return 2
    차선점수, 차선감사, 차선관문 = 점수전차선감사(상태, 질의들, 원점수판)
    if not all(차선관문.values()):
        결과 = {**공통, "verdict": "GLIM3_357P_NOT_TESTED_LANE_ACTIVATION", "scientific_scores_opened": False, "direct_audit": 직접감사, "activation_gates": 직접관문, "control_audit": 대조감사, "lane_audit": 차선감사, "lane_gates": 차선관문, "elapsed_seconds": time.perf_counter() - 시작}
        원자JSON쓰기(경로들["direct"], 결과); return 2
    성능 = 성능평가(상태, 질의들, 차선점수)
    판정 = "GLIM3_357P_CCTC_TOP100_INFORMATION_LANE_PASS" if all(성능["performance_gates"].values()) else "GLIM3_357P_CCTC_TOP100_INFORMATION_LANE_FAIL"
    결과 = {
        **공통, "verdict": 판정, "scientific_scores_opened": True,
        "formula": "CCTC top100 set fixed; rerank only inside by (-J,-CCTC,address)",
        "direct_audit": 직접감사, "activation_gates": 직접관문, "control_audit": 대조감사,
        "lane_audit": 차선감사, "lane_gates": 차선관문, **성능,
        "elapsed_seconds": time.perf_counter() - 시작,
        "claim_boundary": "새 fold3에서 CCTC 상위100 집합과 바깥순서를 고정한 공기비 내부 재정렬만 판정했다.",
    }
    원자JSON쓰기(경로들["direct"], 결과)
    진행(
        "VERDICT", verdict=판정,
        top10=f"{성능['metrics']['공기비분리차선']['top10']:.6f}",
        cctc=f"{성능['metrics']['CCTC']['top10']:.6f}",
        control=f"{성능['metrics'][성능['strongest_control']]['top10']:.6f}",
        elapsed=f"{결과['elapsed_seconds']:.2f}",
    )
    진행("RESULTS", path=str(경로들["direct"]))
    return 0 if 판정.endswith("_PASS") else 2


def 자기시험():
    C = np.asarray([9, 8, 7, 6, 5, 4], dtype=np.int64)
    J = np.asarray([0, 2, 9, 1, 8, 7], dtype=np.int64)
    우주 = np.ones(6, dtype=bool)
    global 상위폭
    원폭 = 상위폭
    상위폭 = 3
    try:
        _점수, 기준, 최종 = 분리차선순위점수(C, J, 우주)
        if set(기준[:3]) != set(최종[:3]) or not np.array_equal(기준[3:], 최종[3:]):
            raise AssertionError("분리차선 보존 자기시험 실패")
        if list(map(int, 최종[:3])) != [2, 1, 0]:
            raise AssertionError("공기비 내부순서 자기시험 실패")
    finally:
        상위폭 = 원폭
    진행("SELFTEST", verdict="PASS")
    return 0


def 명령행():
    파서 = argparse.ArgumentParser(description="GLIM3 357P CCTC 상위100 공기비 분리차선")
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
