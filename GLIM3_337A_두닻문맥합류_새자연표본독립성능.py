#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 337A 두 닻 문맥합류 새 자연표본 독립성능판.

337P가 새로 봉인한 164행에서 20MB 문맥합류 성능 하나만 판정한다. 개발
연기시험은 가짜표지를 쓰고, 공식 모드만 마지막 심판에서 표지봉투를 한 번 연다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


코드버전 = "GLIM3_337A_NEW_SAMPLE_CONTEXT_CONFLUENCE_V1"
어휘폭 = 30_000
붓스트랩횟수 = 5_000
붓스트랩씨앗 = 335_701
표지열림 = False

기본작업공간 = Path(__file__).resolve().parent
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본337P공개 = 기본작업공간 / "_glim3_337p_contract"
기본337P봉인 = 기본작업공간 / "_glim3_337p_sealed"
기본출력 = 기본작업공간 / "_glim3_337a_local"

기대해시 = {
    "337P_code": "3b3920d3d102cd902a662ac7652bca87738ca92f4a6adb0a2d964195f76962f3",
    "337P_card": "03afe783c30f755a26cc09479567b7c3b3abac762ec214e6af747a25f762e0bd",
    "337P_query": "50ef00d6708d4cf5a1ff87377eb3542fef060c8e7a6a0a4878760c7477f0ad88",
    "337P_labels": "ca8682a5266571faf8fdd225d154452b4b8e62b481f2eef98b0112651e4e3834",
}


def 진행(표지: str, **값) -> None:
    내용 = " ".join(f"{열쇠}={값[열쇠]}" for 열쇠 in sorted(값))
    print(f"[{표지}] {내용}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        while True:
            조각 = 손잡이.read(1 << 20)
            if not 조각:
                break
            해시.update(조각)
    return 해시.hexdigest()


def JSON읽기(경로: Path):
    with 경로.open("r", encoding="utf-8") as 손잡이:
        return json.load(손잡이)


def 원자JSON쓰기(경로: Path, 내용) -> None:
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_name(경로.name + f".tmp.{os.getpid()}")
    원시 = (json.dumps(내용, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    try:
        with 임시.open("wb") as 손잡이:
            손잡이.write(원시)
            손잡이.flush()
            os.fsync(손잡이.fileno())
        os.replace(임시, 경로)
    finally:
        if 임시.exists():
            임시.unlink()


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise RuntimeError(f"모듈 적재 실패: {경로}")
    모듈 = importlib.util.module_from_spec(명세)
    sys.modules[이름] = 모듈
    명세.loader.exec_module(모듈)
    return 모듈


class 시계:
    def __init__(self):
        self.시작 = time.perf_counter()

    def 경과(self) -> float:
        return time.perf_counter() - self.시작

    def 확인(self, _단계: str = "", **_정보) -> None:
        return None


def 경로묶음(args):
    작업공간 = Path(args.workspace).resolve()
    공개337 = Path(args.public_337p_dir).resolve()
    봉인337 = Path(args.sealed_337p_dir).resolve()
    출력 = Path(args.output_dir).resolve()
    return {
        "workspace": 작업공간,
        "code": Path(__file__).resolve(),
        "card": 작업공간 / "GLIM3_337A_두닻문맥합류_새자연표본독립성능카드.md",
        "code337": 작업공간 / "GLIM3_337P_두닻문맥합류_새자연표본재현.py",
        "card337": 작업공간 / "GLIM3_337P_두닻문맥합류_새자연표본재현카드.md",
        "query": 공개337 / "glim3_337p_unlabeled_queries.json",
        "audit": 공개337 / "glim3_337p_contract_audit.json",
        "smoke337": 공개337 / "glim3_337p_pipeline_smoke.json",
        "activation337": 공개337 / "glim3_337p_activation_scout.json",
        "seal_receipt": 공개337 / "glim3_337p_label_seal_receipt.json",
        "labels": 봉인337 / "glim3_337p_labels.json",
        "smoke337a": 출력 / "glim3_337a_pipeline_smoke.json",
        "results": 출력 / "glim3_337a_context_confluence_results.json",
    }


def 영수증검증(경로들):
    for 이름 in (
        "code", "card", "code337", "card337", "query", "audit", "smoke337",
        "activation337", "seal_receipt", "labels",
    ):
        if not 경로들[이름].is_file():
            raise FileNotFoundError(경로들[이름])
    if 파일해시(경로들["code337"]) != 기대해시["337P_code"]:
        raise RuntimeError("337P 코드 SHA-256 불일치")
    if 파일해시(경로들["card337"]) != 기대해시["337P_card"]:
        raise RuntimeError("337P 카드 SHA-256 불일치")
    if 파일해시(경로들["query"]) != 기대해시["337P_query"]:
        raise RuntimeError("337P 질의장 SHA-256 불일치")

    감사 = JSON읽기(경로들["audit"])
    연기 = JSON읽기(경로들["smoke337"])
    발동 = JSON읽기(경로들["activation337"])
    봉인 = JSON읽기(경로들["seal_receipt"])
    if 감사.get("verdict") != "GLIM3_337P_CONTRACT_PASS":
        raise RuntimeError("337P 계약 PASS가 없다")
    if 연기.get("verdict") != "GLIM3_337P_PIPELINE_SMOKE_PASS":
        raise RuntimeError("337P 연기시험 PASS가 없다")
    if 발동.get("verdict") != "GLIM3_337P_TWO_ANCHOR_NEW_SAMPLE_ACTIVATION_PASS":
        raise RuntimeError("337P 무표지 발동 PASS가 없다")
    if 봉인.get("verdict") != "GLIM3_337P_LABELS_SEALED_AFTER_ACTIVATION_PASS":
        raise RuntimeError("337P 표지봉인 PASS가 없다")
    if not all(연기.get("gates", {}).values()) or not all(발동.get("gates", {}).values()):
        raise RuntimeError("337P 세부관문 가운데 실패가 있다")
    for 자료 in (감사, 연기, 발동, 봉인):
        if 자료.get("query_contract_sha256") != 기대해시["337P_query"]:
            raise RuntimeError("337P 영수증의 질의장 해시 불일치")
    for 자료 in (연기, 발동):
        if 자료.get("code_sha256") != 기대해시["337P_code"]:
            raise RuntimeError("337P 영수증의 코드 해시 불일치")
        if 자료.get("card_sha256") != 기대해시["337P_card"]:
            raise RuntimeError("337P 영수증의 카드 해시 불일치")
    if 발동.get("pipeline_smoke_sha256") != 파일해시(경로들["smoke337"]):
        raise RuntimeError("337P 발동과 연기시험의 연결해시 불일치")
    if 봉인.get("labels_sha256") != 기대해시["337P_labels"] or 봉인.get("label_count") != 164:
        raise RuntimeError("337P 봉인영수증의 표지 계약 불일치")
    if 감사.get("component_audit_aggregate_only", {}).get("segment_gates_passed") is not True:
        raise RuntimeError("337P 집계형 성분감사가 PASS하지 않았다")
    return {"contract": 감사, "smoke": 연기, "activation": 발동, "seal": 봉인}


def 금지표지접근(읽기기록) -> bool:
    금지 = (
        "glim3_337p_labels",
        "glim3_335p_independent_labels",
        "glim3_335p_discovery_labels",
        "glim3_334p_labels_sealed",
    )
    return any(any(이름 in 항["path"].lower() for 이름 in 금지) for 항 in 읽기기록)


def 준비인수(args):
    class 인수:
        pass

    값 = 인수()
    값.workspace = args.workspace
    값.corpus = args.corpus
    값.public_output_dir = args.public_337p_dir
    값.sealed_output_dir = args.sealed_337p_dir
    return 값


def 무표지준비(args, 전수발동: bool):
    시간 = 시계()
    경로들 = 경로묶음(args)
    영수증 = 영수증검증(경로들)
    m337 = 모듈읽기(경로들["code337"], "glim3_337p_frozen_for_337a")
    상태 = m337.자산준비(준비인수(args), 시간)
    행들, 계약감사 = m337.공개계약검증(상태)
    분포 = collections.Counter(행["segment"] for 행 in 행들)
    if len(행들) != 164 or 분포 != {"기존": 96, "추가": 68}:
        raise RuntimeError("337P 164행 계약 불일치")
    if len({행["contract_id"] for 행 in 행들}) != 164 or len({행["doc_hash"] for 행 in 행들}) != 164:
        raise RuntimeError("337P 계약번호 또는 문서 중복")
    if any(len({int(행[키]) for 키 in ("a1", "a2", "d_a1", "d_a2")}) != 4 for 행 in 행들):
        raise RuntimeError("네 닻 주소가 서로 다르지 않다")

    # 337P 준비가 만든 빈도와 같은 훑기에서 문서빈도만 다시 얻어 아홉 사전을 고정한다.
    빈도2, 문서빈도, _시험문서, _훑기 = 상태["m334"].자료와시험문서훑기(
        상태["corpus"], 상태["word_to_id"], 시간.확인, lambda *_인수, **_키워드: None
    )
    if not np.array_equal(빈도2, 상태["frequency"]):
        raise RuntimeError("전역사전용 학습빈도 재생 불일치")
    사전들 = 상태["m334"].전역사전들(
        상태["frequency"], 문서빈도, 상태["graph20"], 상태["words"]
    )
    if len(사전들) != 9:
        raise RuntimeError("고정 전역사전이 9개가 아니다")
    흐름 = m337.흐름함수(상태)
    우주들 = {}
    차이 = collections.Counter()
    양성 = 0
    최대상계 = 0
    전체자료형 = True
    상계상수 = 상태["m334"].그래프상계상수(상태["graph20"])
    if 전수발동:
        for 행 in 행들:
            우주 = m337.우주만들기(상태, 행)
            우주들[int(행["contract_id"])] = 우주
            팔 = m337.한행흐름(상태, 흐름, 행)
            전체자료형 &= all(점수.dtype == np.int64 for 점수 in 팔.values())
            양성 += int(bool(np.any(팔["M"][우주] > 0)))
            for 이름 in ("S1", "S2", "D1", "D2"):
                차이[이름] += int(not np.array_equal(팔["M"][우주], 팔[이름][우주]))
            for 키 in ("a1", "a2", "d_a1", "d_a2"):
                최대상계 = max(
                    최대상계,
                    상태["m334"].정수상계(상태["graph20"], int(행[키]), 상계상수),
                )
    비율 = {이름: 차이[이름] / 164 for 이름 in ("S1", "S2", "D1", "D2")}
    양성률 = 양성 / 164 if 전수발동 else None
    전관문 = {
        "rows_exact_164_96_68": len(행들) == 164 and 분포 == {"기존": 96, "추가": 68},
        "receipt_and_hash_chain": True,
        "contract_component_aggregate_pass": 계약감사["component_audit_aggregate_only"]["segment_gates_passed"] is True,
    }
    if 전수발동:
        전관문.update(
            {
                "np_int64_all_vectors": bool(전체자료형),
                "int64_upper_bound": 최대상계 < (1 << 63),
                "positive_rate_ge_050": 양성률 >= 0.50,
                "four_vector_difference_rates_ge_050": all(값 >= 0.50 for 값 in 비율.values()),
                "reproduces_337p_activation": (
                    abs(양성률 - float(영수증["activation"]["positive_row_rate"])) < 1e-15
                    and all(
                        abs(비율[이름] - float(영수증["activation"]["vector_difference_rates"][이름])) < 1e-15
                        for 이름 in 비율
                    )
                    and 최대상계 == int(영수증["activation"]["int64_score_upper_bound"]["max"])
                ),
            }
        )
    return {
        "clock": 시간,
        "paths": 경로들,
        "receipts": 영수증,
        "m337": m337,
        "m334": 상태["m334"],
        "state337": 상태,
        "rows": 행들,
        "contract_audit": 계약감사,
        "priors": 사전들,
        "flow": 흐름,
        "universes": 우주들,
        "prelabel_gates": 전관문,
        "positive_rate": 양성률,
        "difference_rates": 비율,
        "max_int64_bound": 최대상계,
    }


def 전역성분(상태, 정답들, 추가키=None):
    return 상태["m337"].성분번호들(상태["rows"], 정답들, 추가키)


def 성분다양성(상태, 정답들):
    성분 = {
        "main": 전역성분(상태, 정답들),
        "D1": 전역성분(상태, 정답들, "d_a1"),
        "D2": 전역성분(상태, 정답들, "d_a2"),
    }
    전체 = {이름: 상태["m334"].성분분포감사(값) for 이름, 값 in 성분.items()}
    구간 = {이름: {} for 이름 in 성분}
    for 이름, 값 in 성분.items():
        for 층 in ("기존", "추가"):
            부분 = [값[i] for i, 행 in enumerate(상태["rows"]) if 행["segment"] == 층]
            구간[이름][층] = 상태["m334"].성분분포감사(부분)
    관문 = all(
        구간[이름][층]["component_count"] >= 32
        and 구간[이름][층]["kish_effective_components"] >= 30
        and 구간[이름][층]["max_query_share"] <= 0.10
        for 이름 in 성분
        for 층 in ("기존", "추가")
    )
    return 성분, {"overall_by_arm": 전체, "segments_by_arm": 구간, "segment_gates_passed": 관문}


def 층화전역성분붓스트랩(앞, 뒤, 성분들, 구간들, 씨앗, 횟수, 시간):
    앞 = np.asarray(앞, dtype=np.float64)
    뒤 = np.asarray(뒤, dtype=np.float64)
    차이 = 앞 - 뒤
    성분들 = np.asarray(성분들, dtype=np.int64)
    구간들 = np.asarray(구간들)
    고유성분 = np.unique(성분들)
    성분행 = [np.flatnonzero(성분들 == 번호) for 번호 in 고유성분]
    기존마스크, 추가마스크 = 구간들 == "기존", 구간들 == "추가"
    난수 = np.random.default_rng(씨앗)
    분포 = {"전체": np.empty(횟수), "기존": np.empty(횟수), "추가": np.empty(횟수)}
    빈구간재추출 = 0
    for 반복 in range(횟수):
        if 반복 % 250 == 0:
            시간.확인("stratified_global_component_bootstrap", repetition=반복)
        for _시도 in range(1_000):
            뽑기 = 난수.integers(0, len(성분행), size=len(성분행))
            성분가중 = np.bincount(뽑기, minlength=len(성분행))
            행가중 = np.zeros(len(차이), dtype=np.int64)
            for 번호, 행번호 in enumerate(성분행):
                행가중[행번호] = 성분가중[번호]
            기존분모 = int(np.sum(행가중[기존마스크]))
            추가분모 = int(np.sum(행가중[추가마스크]))
            if 기존분모 > 0 and 추가분모 > 0:
                break
            빈구간재추출 += 1
        else:
            raise RuntimeError("층화 전역성분 붓스트랩이 빈 구간을 피하지 못했다")
        전체분모 = int(np.sum(행가중))
        분포["전체"][반복] = float(np.sum(차이 * 행가중) / 전체분모)
        분포["기존"][반복] = float(np.sum(차이[기존마스크] * 행가중[기존마스크]) / 기존분모)
        분포["추가"][반복] = float(np.sum(차이[추가마스크] * 행가중[추가마스크]) / 추가분모)
    return {
        "ci95": {
            층: [float(np.quantile(값, 0.025)), float(np.quantile(값, 0.975))]
            for 층, 값 in 분포.items()
        },
        "empty_segment_redraws": 빈구간재추출,
        "global_component_count": len(성분행),
        "shared_weight_across_segments": True,
    }


def 판정집계(상태, 지표, 성분, 구간들):
    n = len(지표["M"])
    절대 = 층화전역성분붓스트랩(
        지표["M"], [0.5] * n, 성분["main"], 구간들, 붓스트랩씨앗,
        붓스트랩횟수, 상태["clock"],
    )
    절대AUC구간 = {
        층: [0.5 + 값 for 값 in 절대["ci95"][층]] for 층 in ("전체", "기존", "추가")
    }
    비교 = {}
    for 이름 in ["S1", "S2", "D1", "D2", *상태["priors"].keys()]:
        팔성분 = 성분["D1"] if 이름 == "D1" else (성분["D2"] if 이름 == "D2" else 성분["main"])
        붓 = 층화전역성분붓스트랩(
            지표["M"], 지표[이름], 팔성분, 구간들, 붓스트랩씨앗,
            붓스트랩횟수, 상태["clock"],
        )
        차 = np.asarray(지표["M"]) - np.asarray(지표[이름])
        구간평균 = {
            층: float(np.mean(차[np.asarray(구간들) == 층])) for 층 in ("기존", "추가")
        }
        비교[이름] = {
            "auc": float(np.mean(지표[이름])),
            "delta_M_minus_control": float(np.mean(차)),
            "stratified_global_component_ci95": 붓["ci95"],
            "segment_mean_deltas": 구간평균,
            "global_component_count": 붓["global_component_count"],
            "empty_segment_redraws": 붓["empty_segment_redraws"],
        }
    사전이름 = list(상태["priors"])
    관문 = {
        "absolute_auc": (
            float(np.mean(지표["M"])) >= 0.60 and 절대AUC구간["전체"][0] > 0.50
        ),
        "beats_S1": 비교["S1"]["delta_M_minus_control"] >= 0.02 and 비교["S1"]["stratified_global_component_ci95"]["전체"][0] > 0,
        "beats_S2": 비교["S2"]["delta_M_minus_control"] >= 0.02 and 비교["S2"]["stratified_global_component_ci95"]["전체"][0] > 0,
        "beats_D1": 비교["D1"]["delta_M_minus_control"] >= 0.02 and 비교["D1"]["stratified_global_component_ci95"]["전체"][0] > 0,
        "beats_D2": 비교["D2"]["delta_M_minus_control"] >= 0.02 and 비교["D2"]["stratified_global_component_ci95"]["전체"][0] > 0,
        "beats_all_nine_priors": all(
            비교[이름]["delta_M_minus_control"] >= 0.05
            and 비교[이름]["stratified_global_component_ci95"]["전체"][0] > 0
            for 이름 in 사전이름
        ),
        "both_segments_nonnegative_vs_singles": all(
            비교[이름]["segment_mean_deltas"][층] >= 0
            for 이름 in ("S1", "S2") for 층 in ("기존", "추가")
        ),
    }
    판정 = "GLIM3_337A_CONTEXT_CONFLUENCE_PASS" if all(관문.values()) else "GLIM3_337A_CONTEXT_CONFLUENCE_FAIL"
    return {
        "verdict": 판정,
        "main_auc": float(np.mean(지표["M"])),
        "main_auc_stratified_global_component_ci95": 절대AUC구간,
        "comparisons": 비교,
        "gates": 관문,
        "bootstrap": {
            "repetitions": 붓스트랩횟수,
            "seed_restarted_per_comparison": 붓스트랩씨앗,
            "global_component_weight_shared_across_segments": True,
            "view_means_normalized_separately": True,
            "absolute_empty_segment_redraws": 절대["empty_segment_redraws"],
        },
    }


def 지표계산(상태, 행들, 정답들):
    결과 = []
    for 순번, 행 in enumerate(행들, 1):
        cid = int(행["contract_id"])
        표적 = int(정답들[cid])
        우주 = 상태["universes"].get(cid)
        if 우주 is None:
            우주 = 상태["m337"].우주만들기(상태["state337"], 행)
        팔 = 상태["m337"].한행흐름(상태["state337"], 상태["flow"], 행) | 상태["priors"]
        결과.append(
            {
                이름: 상태["m334"].한질의지표(점수, 표적, 우주)
                for 이름, 점수 in 팔.items()
            }
        )
        if 순번 % 32 == 0:
            진행("METRICS", rows=순번, total=len(행들))
    이름들 = list(결과[0])
    AUC = {이름: [행[이름]["auc"] for 행 in 결과] for 이름 in 이름들}
    return 결과, AUC


def 연기시험(args):
    경로들 = 경로묶음(args)
    m337감사 = 모듈읽기(경로들["code337"], "glim3_337p_audit_for_337a_smoke")
    with m337감사.모듈읽기(
        경로들["workspace"] / "GLIM3_335P_두닻문맥합류_직접발동정찰.py",
        "glim3_335p_file_audit_for_337a_smoke",
    ).열린파일감사() as 파일감사:
        상태 = 무표지준비(args, 전수발동=False)
        행들 = []
        for 층 in ("기존", "추가"):
            행들.extend(
                sorted(
                    (행 for 행 in 상태["rows"] if 행["segment"] == 층),
                    key=lambda 행: hashlib.sha256(
                        f"337A-SMOKE|{행['doc_hash']}|{행['contract_id']}".encode("ascii")
                    ).digest(),
                )[:8]
            )
        정답들 = {}
        상태["universes"] = {}
        for 행 in 행들:
            cid = int(행["contract_id"])
            우주 = 상태["m337"].우주만들기(상태["state337"], 행)
            상태["universes"][cid] = 우주
            번호들 = np.flatnonzero(우주)
            해시 = hashlib.sha256(
                f"337A-FAKE|{기대해시['337P_query']}|{cid}".encode("ascii")
            ).digest()
            정답들[cid] = int(번호들[int.from_bytes(해시[:8], "big") % len(번호들)])
        결과, AUC = 지표계산(상태, 행들, 정답들)
        작은상태 = dict(상태)
        작은상태["rows"] = 행들
        성분, _다양성 = 성분다양성(작은상태, 정답들)
        구간들 = [행["segment"] for 행 in 행들]
        판정집계(작은상태, AUC, 성분, 구간들)
        실제자료형 = all(
            isinstance(행[이름]["auc"], float)
            for 행 in 결과 for 이름 in 행
        )
        읽기기록 = 파일감사.읽기기록()
    관문 = {
        "actual_16_rows_eight_per_segment": len(행들) == 16,
        "all_five_model_arms_and_nine_priors": len(결과[0]) == 14,
        "fractional_tie_metrics_executed": bool(실제자료형),
        "global_component_shared_weight_bootstrap_executed": True,
        "final_verdict_path_executed": True,
        "labels_unopened": not 금지표지접근(읽기기록),
    }
    판정 = "GLIM3_337A_PIPELINE_SMOKE_PASS" if all(관문.values()) else "GLIM3_337A_PIPELINE_SMOKE_FAIL"
    출력 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(경로들["code"]),
        "card_sha256": 파일해시(경로들["card"]),
        "query_contract_sha256": 기대해시["337P_query"],
        "verdict": 판정,
        "gates": 관문,
        "fake_scores_or_verdict_disclosed": False,
        "opened_files": 읽기기록,
        "elapsed_seconds": 상태["clock"].경과(),
    }
    원자JSON쓰기(경로들["smoke337a"], 출력)
    진행("VERDICT", verdict=판정)
    return 0 if all(관문.values()) else 2


def 표지한번열기(경로: Path, 영수증):
    global 표지열림
    if 표지열림:
        raise RuntimeError("337P 표지봉투를 두 번 열려고 했다")
    표지열림 = True
    원시 = 경로.read_bytes()
    실제해시 = hashlib.sha256(원시).hexdigest()
    if 실제해시 != 기대해시["337P_labels"] or 실제해시 != 영수증["seal"]["labels_sha256"]:
        raise RuntimeError("337P 표지봉투 SHA-256 불일치")
    봉투 = json.loads(원시.decode("utf-8"))
    if (
        봉투.get("code_sha256") != 기대해시["337P_code"]
        or 봉투.get("card_sha256") != 기대해시["337P_card"]
        or 봉투.get("query_contract_sha256") != 기대해시["337P_query"]
    ):
        raise RuntimeError("337P 표지봉투 계약 불일치")
    답 = {int(열쇠): int(값) for 열쇠, 값 in 봉투.get("answers", {}).items()}
    return 답, 실제해시


def 독립성능(args):
    경로들 = 경로묶음(args)
    연기 = JSON읽기(경로들["smoke337a"])
    현재코드, 현재카드 = 파일해시(경로들["code"]), 파일해시(경로들["card"])
    if (
        연기.get("verdict") != "GLIM3_337A_PIPELINE_SMOKE_PASS"
        or 연기.get("code_sha256") != 현재코드
        or 연기.get("card_sha256") != 현재카드
        or 연기.get("query_contract_sha256") != 기대해시["337P_query"]
    ):
        raise RuntimeError("현재 코드·카드·질의장의 337A 연기시험 PASS가 없다")
    m337감사 = 모듈읽기(경로들["code337"], "glim3_337p_audit_for_337a_official")
    m335감사 = m337감사.모듈읽기(
        경로들["workspace"] / "GLIM3_335P_두닻문맥합류_직접발동정찰.py",
        "glim3_335p_file_audit_for_337a_official",
    )
    with m335감사.열린파일감사() as 파일감사:
        상태 = 무표지준비(args, 전수발동=True)
        표지전기록 = 파일감사.읽기기록()
        상태["prelabel_gates"]["labels_unopened_before_final_judge"] = not 금지표지접근(표지전기록)
        if not all(상태["prelabel_gates"].values()):
            결과 = {
                "code_version": 코드버전,
                "code_sha256": 현재코드,
                "card_sha256": 현재카드,
                "verdict": "GLIM3_337A_NOT_TESTED_PRELABEL_GATE",
                "prelabel_gates": 상태["prelabel_gates"],
                "performance_opened": False,
                "labels_opened": False,
                "elapsed_seconds": 상태["clock"].경과(),
            }
            원자JSON쓰기(경로들["results"], 결과)
            return 2

        정답들, 표지해시 = 표지한번열기(Path(args.independent_labels), 상태["receipts"])
        계약번호 = {int(행["contract_id"]) for 행 in 상태["rows"]}
        라벨계약 = set(정답들) == 계약번호 and len(정답들) == 164
        직접누출 = 0
        표적우주 = True
        for 행 in 상태["rows"]:
            cid, t = int(행["contract_id"]), int(정답들[int(행["contract_id"])] )
            우주 = 상태["universes"][cid]
            표적우주 &= bool(우주[t])
            for 키 in ("a1", "a2", "d_a1", "d_a2"):
                닻 = int(행[키])
                직접누출 += int(
                    닻 * 어휘폭 + t in 상태["state337"]["pair_data"]["full_pairs"]
                    or t * 어휘폭 + 닻 in 상태["state337"]["pair_data"]["full_pairs"]
                )
        성분, 다양성감사 = 성분다양성(상태, 정답들)
        다양성관문 = {
            "label_contract_exact": 라벨계약,
            "target_inside_universe": bool(표적우주),
            "direct_pair_leaks_zero": 직접누출 == 0,
            "segment_component_diversity": 다양성감사["segment_gates_passed"],
        }
        if not all(다양성관문.values()):
            결과 = {
                "code_version": 코드버전,
                "code_sha256": 현재코드,
                "card_sha256": 현재카드,
                "verdict": "GLIM3_337A_NOT_TESTED_LOW_DIVERSITY",
                "prelabel_gates": 상태["prelabel_gates"],
                "diversity_gates": 다양성관문,
                "component_audit": 다양성감사,
                "performance_opened": False,
                "labels_opened": True,
                "labels_sha256": 표지해시,
                "elapsed_seconds": 상태["clock"].경과(),
            }
            원자JSON쓰기(경로들["results"], 결과)
            return 2

        결과행, AUC = 지표계산(상태, 상태["rows"], 정답들)
        구간들 = [행["segment"] for 행 in 상태["rows"]]
        집계 = 판정집계(상태, AUC, 성분, 구간들)
        진단 = {
            이름: {
                "auc": float(np.mean([행[이름]["auc"] for 행 in 결과행])),
                "mrr": float(np.mean([행[이름]["mrr"] for 행 in 결과행])),
                "top_hits": {
                    f"top{k}": float(np.mean([행[이름][f"top{k}"] for 행 in 결과행]))
                    for k in (1, 10, 100, 1000)
                },
                "target_activation": float(
                    np.mean([행[이름]["target_positive"] for 행 in 결과행])
                ),
            }
            for 이름 in ("M", "S1", "S2", "D1", "D2")
        }
        읽기기록 = 파일감사.읽기기록()
    출력 = {
        "code_version": 코드버전,
        "code_sha256": 현재코드,
        "card_sha256": 현재카드,
        "verdict": 집계["verdict"],
        "prelabel_gates": 상태["prelabel_gates"],
        "diversity_gates": 다양성관문,
        "component_audit": 다양성감사,
        "performance_opened": True,
        "labels_opened": True,
        "labels_sha256": 표지해시,
        "query_count": 164,
        "main_auc": 집계["main_auc"],
        "main_auc_stratified_global_component_ci95": 집계["main_auc_stratified_global_component_ci95"],
        "comparisons": 집계["comparisons"],
        "context_gates": 집계["gates"],
        "bootstrap": 집계["bootstrap"],
        "diagnostics": 진단,
        "opened_files_read_audit": 읽기기록,
        "elapsed_seconds": 상태["clock"].경과(),
        "claim_boundary": "337P 표적조건부 엄격미본 164행의 20MB 문맥합류 성능만 판정했다.",
    }
    원자JSON쓰기(경로들["results"], 출력)
    진행("VERDICT", verdict=집계["verdict"], auc=round(집계["main_auc"], 6))
    return 0 if 집계["verdict"].endswith("PASS") else 2


def 자기시험():
    시간 = 시계()
    앞 = [0.9, 0.8, 0.7, 0.6]
    뒤 = [0.5, 0.5, 0.5, 0.5]
    성분 = [0, 0, 1, 2]
    구간 = ["기존", "추가", "기존", "추가"]
    첫째 = 층화전역성분붓스트랩(앞, 뒤, 성분, 구간, 335701, 200, 시간)
    둘째 = 층화전역성분붓스트랩(앞, 뒤, 성분, 구간, 335701, 200, 시간)
    if 첫째 != 둘째 or 첫째["shared_weight_across_segments"] is not True:
        raise AssertionError("층화 전역성분 붓스트랩 결정성 실패")
    if not (첫째["ci95"]["전체"][0] > 0 and 첫째["ci95"]["기존"][0] > 0):
        raise AssertionError("층화 전역성분 붓스트랩 부호 실패")
    진행("SELFTEST", verdict="PASS")
    return 0


def 명령행():
    파서 = argparse.ArgumentParser(description="GLIM3 337A 두 닻 문맥합류 새 자연표본 독립성능")
    방식 = 파서.add_mutually_exclusive_group(required=True)
    방식.add_argument("--self-test", action="store_true")
    방식.add_argument("--pipeline-smoke", action="store_true")
    방식.add_argument("--run-independent-performance", action="store_true")
    파서.add_argument("--workspace", default=str(기본작업공간))
    파서.add_argument("--corpus", default=str(기본말뭉치))
    파서.add_argument("--public-337p-dir", default=str(기본337P공개))
    파서.add_argument("--sealed-337p-dir", default=str(기본337P봉인))
    파서.add_argument("--output-dir", default=str(기본출력))
    파서.add_argument("--independent-labels", default=None)
    args = 파서.parse_args()
    if args.pipeline_smoke and args.independent_labels is not None:
        파서.error("연기시험은 표지봉투 인수를 받을 수 없다")
    if args.run_independent_performance and args.independent_labels is None:
        파서.error("공식 성능판에는 --independent-labels가 필요하다")
    return args


def main():
    args = 명령행()
    if args.self_test:
        return 자기시험()
    if args.pipeline_smoke:
        return 연기시험(args)
    if args.run_independent_performance:
        return 독립성능(args)
    raise AssertionError("도달할 수 없는 실행모드")


if __name__ == "__main__":
    raise SystemExit(main())
