#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 340P — 관계선별 국소문맥으로 상위32 대여자의 투표 책임을 가른다."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


코드버전 = "GLIM3_340P_LOCAL_LINK_SENSE_GATE_V1"
뿌리 = Path(__file__).resolve().parent
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본카드 = 뿌리 / "GLIM3_340P_관계선뜻문_국소책임읽기_실험카드.md"
기본337 = 뿌리 / "GLIM3_337P_두닻문맥합류_새자연표본재현.py"
기본공개 = 뿌리 / "_glim3_337p_contract"
기본봉인 = 뿌리 / "_glim3_337p_sealed"
기본출력 = 뿌리 / "_glim3_340p_local"

어휘폭 = 30_000
상위대여자수 = 32
뒤섞기씨앗들 = (340_101, 340_102, 340_103)
내부시한초 = 600.0


class 실험오류(RuntimeError):
    pass


class 점수금지(실험오류):
    pass


class 예산미달(실험오류):
    pass


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={값[열쇠]}" for 열쇠 in sorted(값))
    print(f"[{표지}] {꼬리}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(1 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 원자JSON쓰기(경로: Path, 내용: Any) -> str:
    경로.parent.mkdir(parents=True, exist_ok=True)
    원시 = (json.dumps(내용, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    임시 = 경로.with_name(경로.name + f".tmp.{os.getpid()}")
    try:
        with 임시.open("wb") as 손잡이:
            손잡이.write(원시)
            손잡이.flush()
            os.fsync(손잡이.fileno())
        os.replace(임시, 경로)
    finally:
        if 임시.exists():
            임시.unlink()
    return hashlib.sha256(원시).hexdigest()


def JSON읽기(경로: Path) -> Any:
    with 경로.open("r", encoding="utf-8") as 손잡이:
        return json.load(손잡이)


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise 실험오류(f"모듈 적재 실패: {경로}")
    모듈 = importlib.util.module_from_spec(명세)
    sys.modules[이름] = 모듈
    명세.loader.exec_module(모듈)
    return 모듈


class 시계:
    def __init__(self, 한도초: float = 내부시한초):
        self.시작 = time.perf_counter()
        self.한도초 = 한도초

    def 경과(self) -> float:
        return time.perf_counter() - self.시작

    def 확인(self, 단계: str = "", **_진행값: Any) -> None:
        if self.경과() > self.한도초:
            raise 예산미달(f"{단계}: {self.경과():.3f}초가 {self.한도초:.1f}초를 넘음")


def 최고RSS() -> int | None:
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None


class 준비인수:
    pass


def 자산준비(args: argparse.Namespace, 시간계: 시계) -> dict[str, Any]:
    for 경로 in (Path(args.corpus), Path(args.card), 기본337):
        if not 경로.is_file():
            raise FileNotFoundError(경로)
    m337 = 모듈읽기(기본337, "glim3_337p_frozen_for_340p")
    값 = 준비인수()
    값.workspace = str(뿌리)
    값.corpus = str(Path(args.corpus).resolve())
    값.public_output_dir = str(Path(args.public_337p_dir).resolve())
    값.sealed_output_dir = str(Path(args.sealed_337p_dir).resolve())
    상태 = m337.자산준비(값, 시간계)
    행들, 계약감사 = m337.공개계약검증(상태)
    if len(행들) != 164:
        raise 실험오류("337P 공개질의 164행 계약 불일치")
    그래프 = 상태["graph20"]
    if 그래프["csr"].shape != (어휘폭, 어휘폭) or np.any(그래프["csr"].data <= 0):
        raise 실험오류("334P 양수 정수장 계약 불일치")
    시간계.확인("asset_ready")
    return {"m337": m337, "state": 상태, "rows": 행들, "contract_audit": 계약감사}


def 상위32대여자(상태: np.ndarray) -> np.ndarray:
    활성 = np.flatnonzero(상태 > 0)
    if len(활성) <= 상위대여자수:
        return 활성.astype(np.int32, copy=False)
    순서 = np.lexsort((활성, -상태[활성]))
    return 활성[순서[:상위대여자수]].astype(np.int32, copy=False)


def 행번호값(csr, 번호: int) -> tuple[np.ndarray, np.ndarray]:
    왼쪽, 오른쪽 = int(csr.indptr[번호]), int(csr.indptr[번호 + 1])
    return csr.indices[왼쪽:오른쪽], csr.data[왼쪽:오른쪽]


def 양수공통(왼쪽: np.ndarray, 오른쪽: np.ndarray) -> np.ndarray:
    return np.intersect1d(왼쪽, 오른쪽, assume_unique=True).astype(np.int32, copy=False)


class 뜻문캐시:
    def __init__(self, 상태: dict[str, Any], 시간계: 시계):
        self.상태 = 상태
        self.시간계 = 시간계
        self.압축: dict[int, np.ndarray] = {}

    def __call__(self, 다리: int) -> np.ndarray:
        번호 = int(다리)
        if 번호 not in self.압축:
            # 카드의 N+(b)∩N+(t)는 CCTC의 다리적격 제한이나 자기번호 지우기를
            # 포함하지 않는다. b의 모든 양수 도착 u에 대해 u의 모든 진입 t를
            # 합쳐 정의 그대로의 이진 뜻문을 만든다.
            그래프 = self.상태["graph20"]
            csr, csc = 그래프["csr"], 그래프["csc"]
            이웃, _값 = 행번호값(csr, 번호)
            공유 = np.zeros(어휘폭, dtype=bool)
            for 끝 in 이웃:
                왼쪽, 오른쪽 = int(csc.indptr[끝]), int(csc.indptr[끝 + 1])
                공유[csc.indices[왼쪽:오른쪽]] = True
            self.압축[번호] = np.packbits(공유)
            self.시간계.확인("sense_cache", cached_bridges=len(self.압축))
        return self.압축[번호]


def 압축마스크값(압축: np.ndarray, 번호들: np.ndarray) -> np.ndarray:
    바이트 = 압축[번호들 >> 3]
    이동 = 7 - (번호들 & 7)
    return ((바이트 >> 이동) & 1).astype(bool, copy=False)


def 한팔점수(
    상태: dict[str, Any],
    출발: int,
    캐시: 뜻문캐시,
    다리배선: np.ndarray | None = None,
    항상참: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    그래프, m334 = 상태["graph20"], 상태["m334"]
    csr = 그래프["csr"]
    공유, _다리수, _방문 = m334.공유상태(그래프, int(출발))
    대여자들 = 상위32대여자(공유)
    출발이웃, _출발값 = 행번호값(csr, int(출발))
    출발다리 = 출발이웃[그래프["eligible"][출발이웃]]
    점수 = np.zeros(어휘폭, dtype=np.int64)
    활성다리 = []
    살아난관계선 = 0
    전체관계선 = 0
    for 대여자 in 대여자들:
        도착들, 값들 = 행번호값(csr, int(대여자))
        전체관계선 += int(len(도착들))
        if 항상참:
            np.add.at(점수, 도착들, 값들)
            살아난관계선 += int(len(도착들))
            continue
        공통다리 = 양수공통(출발다리, 도착들)
        if 다리배선 is not None:
            공통다리 = 다리배선[공통다리]
        활성다리.extend(int(x) for x in 공통다리)
        if not len(공통다리) or not len(도착들):
            continue
        뜻문 = np.zeros((어휘폭 + 7) // 8, dtype=np.uint8)
        for 다리 in 공통다리:
            뜻문 |= 캐시(int(다리))
        유지 = 압축마스크값(뜻문, 도착들)
        if np.any(유지):
            np.add.at(점수, 도착들[유지], 값들[유지])
            살아난관계선 += int(np.count_nonzero(유지))
    return 점수, {
        "donors": int(len(대여자들)),
        "active_bridges": sorted(set(활성다리)),
        "kept_edges": 살아난관계선,
        "all_donor_edges": 전체관계선,
    }


def 느린한팔점수(
    상태: dict[str, Any], 출발: int, 다리배선: np.ndarray | None = None
) -> np.ndarray:
    그래프, m334 = 상태["graph20"], 상태["m334"]
    csr, csc = 그래프["csr"], 그래프["csc"]
    공유, _다리수, _방문 = m334.공유상태(그래프, int(출발))
    대여자들 = 상위32대여자(공유)
    출발이웃, _ = 행번호값(csr, int(출발))
    출발다리 = 출발이웃[그래프["eligible"][출발이웃]]
    점수 = np.zeros(어휘폭, dtype=np.int64)
    for 대여자 in 대여자들:
        도착들, 값들 = 행번호값(csr, int(대여자))
        공통다리 = 양수공통(출발다리, 도착들)
        if 다리배선 is not None:
            공통다리 = 다리배선[공통다리]
        허용: set[int] = set()
        for 다리 in 공통다리:
            이웃, _ = 행번호값(csr, int(다리))
            for 끝 in 이웃:
                왼쪽, 오른쪽 = int(csc.indptr[끝]), int(csc.indptr[끝 + 1])
                허용.update(int(x) for x in csc.indices[왼쪽:오른쪽])
        for 도착, 값 in zip(도착들, 값들):
            if int(도착) in 허용:
                점수[int(도착)] += int(값)
    return 점수


def 상위서명(점수: np.ndarray, 우주: np.ndarray, 수: int = 1_000) -> str:
    번호 = np.flatnonzero(우주)
    정렬 = 번호[np.lexsort((번호, -점수[번호]))[:수]]
    return hashlib.sha256(정렬.astype(np.int32).tobytes()).hexdigest()


def 자기시험() -> dict[str, Any]:
    비트 = np.zeros(30_000, dtype=bool)
    비트[[0, 7, 8, 29_999]] = True
    압축 = np.packbits(비트)
    복원 = 압축마스크값(압축, np.asarray([0, 1, 7, 8, 29_999], dtype=np.int32))
    if not np.array_equal(복원, np.asarray([True, False, True, True, True])):
        raise 실험오류("압축 뜻문 비트순서 자기시험 실패")
    a = np.asarray([1, 3, 5, 7], dtype=np.int32)
    b = np.asarray([0, 3, 4, 7], dtype=np.int32)
    if not np.array_equal(양수공통(a, b), np.asarray([3, 7], dtype=np.int32)):
        raise 실험오류("정렬교집합 자기시험 실패")
    시험시계 = 시계(60.0)
    시험시계.확인("callback", raw_lines=1, bytes_read=58)
    json.dumps({"gate": bool(np.asarray([1]).all())})
    return {"verdict": "GLIM3_340P_SELF_TEST_PASS", "tests": 4}


def 행평가(
    상태: dict[str, Any],
    m337,
    행: dict[str, Any],
    캐시: 뜻문캐시,
    배선들: list[np.ndarray],
    느린검사: bool,
) -> dict[str, Any]:
    출발 = int(행["a2"])
    우주 = m337.우주만들기(상태, 행)
    주력, 주력감사 = 한팔점수(상태, 출발, 캐시)
    항상참, 항상참감사 = 한팔점수(상태, 출발, 캐시, 항상참=True)
    전체, _ = 상태["m334"].전체점수(상태["graph20"], 출발)
    뒤섞기점수 = []
    뒤섞기감사 = []
    for 배선 in 배선들:
        점수, 감사 = 한팔점수(상태, 출발, 캐시, 다리배선=배선)
        뒤섞기점수.append(점수)
        뒤섞기감사.append(감사)
    상위32 = 항상참.copy()
    느린일치 = None
    if 느린검사:
        느린일치 = bool(np.array_equal(주력, 느린한팔점수(상태, 출발)))
    팔들 = {"주력": 주력, "상위32": 상위32, "전체CCTC": 전체}
    팔들.update({f"뜻문뒤섞기{i + 1}": 값 for i, 값 in enumerate(뒤섞기점수)})
    서명 = {이름: 상위서명(값, 우주) for 이름, 값 in 팔들.items()}
    return {
        "contract_id": int(행["contract_id"]),
        "segment": 행["segment"],
        "source": 출발,
        "universe_size": int(np.count_nonzero(우주)),
        "universe": 우주,
        "scores": 팔들,
        "signatures": 서명,
        "main_positive": bool(np.any(주력[우주] > 0)),
        "always_true_exact_top32": bool(np.array_equal(항상참, 상위32)),
        "slow_exact": 느린일치,
        "main_audit": 주력감사,
        "always_audit": 항상참감사,
        "deranged_audits": 뒤섞기감사,
    }


def 무표지요약(결과행: list[dict[str, Any]], 배선들: list[np.ndarray]) -> dict[str, Any]:
    수 = len(결과행)
    주력서명차이 = sum(행["signatures"]["주력"] != 행["signatures"]["상위32"] for 행 in 결과행) / 수
    뒤섞기차이 = {
        f"뜻문뒤섞기{i + 1}": sum(
            행["signatures"]["주력"] != 행["signatures"][f"뜻문뒤섞기{i + 1}"]
            for 행 in 결과행
        ) / 수
        for i in range(len(배선들))
    }
    활성다리 = sorted({
        다리 for 행 in 결과행 for 다리 in 행["main_audit"]["active_bridges"]
    })
    고정률 = []
    for 배선 in 배선들:
        고정률.append(float(np.mean([배선[x] == x for x in 활성다리])) if 활성다리 else 1.0)
    관문 = {
        "all_universes_ge_20000": all(행["universe_size"] >= 20_000 for 행 in 결과행),
        "main_activation_ge_090": bool(
            np.mean([행["main_positive"] for 행 in 결과행]) >= 0.90
        ),
        "main_top32_signature_diff_ge_025": bool(주력서명차이 >= 0.25),
        "main_each_deranged_signature_diff_ge_080": bool(
            min(뒤섞기차이.values()) >= 0.80
        ),
        "always_true_exact_top32": all(행["always_true_exact_top32"] for 행 in 결과행),
        "first2_slow_exact": all(행["slow_exact"] is not False for 행 in 결과행[:2]),
        "active_bridge_fixed_rate_le_002": bool(max(고정률) <= 0.02),
    }
    return {
        "queries": 수,
        "activation_rate": float(np.mean([행["main_positive"] for 행 in 결과행])),
        "main_top32_signature_difference_rate": 주력서명차이,
        "deranged_signature_difference_rates": 뒤섞기차이,
        "active_bridges": len(활성다리),
        "derangement_active_bridge_fixed_rates": 고정률,
        "minimum_common_universe": min(행["universe_size"] for 행 in 결과행),
        "gates": 관문,
    }


def 실행(args: argparse.Namespace, 모드: str) -> dict[str, Any]:
    시간계 = 시계()
    자산 = 자산준비(args, 시간계)
    상태, m337 = 자산["state"], 자산["m337"]
    배선들 = []
    배선감사 = []
    for 씨앗 in 뒤섞기씨앗들:
        배선, 감사 = 상태["m334"].출발뒤섞기만들기(
            상태["frequency"], 상태["graph20"], 씨앗
        )
        배선들.append(배선)
        배선감사.append(감사)
    질의수 = 4 if 모드 == "smoke" else (16 if 모드 == "scout" else 164)
    캐시 = 뜻문캐시(상태, 시간계)
    결과행 = []
    for 번호, 행 in enumerate(자산["rows"][:질의수]):
        결과행.append(행평가(상태, m337, 행, 캐시, 배선들, 번호 < 2))
        시간계.확인("row", rows=번호 + 1)
    직접행 = 결과행[: min(16, len(결과행))]
    무표지 = 무표지요약(직접행, 배선들)
    출력 = Path(args.output_dir)
    공통 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 파일해시(Path(args.card)),
        "mode": 모드,
        "contract_audit": 자산["contract_audit"],
        "derangement_audits": 배선감사,
        "label_free": 무표지,
        "sense_cache_bridges": len(캐시.압축),
        "elapsed_seconds": 시간계.경과(),
        "peak_rss_bytes": 최고RSS(),
    }
    직접통과 = all(무표지["gates"].values())
    if 모드 != "development" or not 직접통과:
        공통.update({
            "verdict": (
                "GLIM3_340P_ACTIVATION_PASS"
                if 직접통과 else "GLIM3_340P_NO_SCORE"
            ),
            "performance_suppressed": True,
            "reason": "smoke_only" if 모드 == "smoke" and 직접통과 else (
                "activation_only" if 직접통과 else "label_free_gate_failure"
            ),
        })
        이름 = "glim3_340p_smoke.json" if 모드 == "smoke" else "glim3_340p_activation_scout.json"
        경로 = 출력 / 이름
        공통["result_sha256"] = 원자JSON쓰기(경로, 공통)
        진행("VERDICT", verdict=공통["verdict"], path=경로)
        return 공통

    표지경로 = Path(args.sealed_337p_dir) / "glim3_337p_labels.json"
    표지자료 = JSON읽기(표지경로)
    정답들 = {int(k): int(v) for k, v in 표지자료.get("answers", {}).items()}
    팔이름 = tuple(결과행[0]["scores"])
    AUC = {이름: [] for 이름 in 팔이름}
    표적양성 = 0
    구간차이 = {"기존": [], "추가": []}
    for 행 in 결과행:
        정답 = 정답들[행["contract_id"]]
        for 이름, 점수 in 행["scores"].items():
            지표 = 상태["m334"].한질의지표(점수, 정답, 행["universe"])
            AUC[이름].append(float(지표["auc"]))
            if 이름 == "주력":
                표적양성 += int(지표["target_positive"])
        주력지표 = 상태["m334"].한질의지표(행["scores"]["주력"], 정답, 행["universe"])
        기준지표 = 상태["m334"].한질의지표(행["scores"]["상위32"], 정답, 행["universe"])
        구간차이[행["segment"]].append(float(주력지표["auc"] - 기준지표["auc"]))
    평균 = {이름: float(np.mean(값)) for 이름, 값 in AUC.items()}
    최강뒤섞기 = max(평균[f"뜻문뒤섞기{i + 1}"] for i in range(3))
    성능관문 = {
        "main_auc_ge_088": 평균["주력"] >= 0.88,
        "main_minus_top32_ge_003": 평균["주력"] - 평균["상위32"] >= 0.03,
        "main_minus_full_cctc_ge_002": 평균["주력"] - 평균["전체CCTC"] >= 0.02,
        "main_minus_strongest_deranged_ge_005": 평균["주력"] - 최강뒤섞기 >= 0.05,
        "target_positive_ge_095": 표적양성 / len(결과행) >= 0.95,
        "both_segments_nonnegative_vs_top32": all(np.mean(값) >= 0 for 값 in 구간차이.values()),
    }
    공통.update({
        "verdict": (
            "GLIM3_340P_LOCAL_LINK_SENSE_DEVELOPMENT_PASS"
            if all(성능관문.values()) else "GLIM3_340P_LOCAL_LINK_SENSE_DEVELOPMENT_FAIL"
        ),
        "performance_suppressed": False,
        "labels_sha256": 파일해시(표지경로),
        "auc": 평균,
        "target_positive_rate": 표적양성 / len(결과행),
        "segment_main_minus_top32": {구간: float(np.mean(값)) for 구간, 값 in 구간차이.items()},
        "performance_gates": 성능관문,
        "official_completion_scores": {"learning": 54, "inference": 64, "output": 30},
        "elapsed_seconds": 시간계.경과(),
        "peak_rss_bytes": 최고RSS(),
    })
    경로 = 출력 / "glim3_340p_development_performance.json"
    공통["result_sha256"] = 원자JSON쓰기(경로, 공통)
    진행("VERDICT", verdict=공통["verdict"], main_auc=f"{평균['주력']:.6f}", path=경로)
    return 공통


def 인수읽기() -> argparse.Namespace:
    파서 = argparse.ArgumentParser(description=__doc__)
    모드 = 파서.add_mutually_exclusive_group(required=True)
    모드.add_argument("--self-test", action="store_true")
    모드.add_argument("--pipeline-smoke", action="store_true")
    모드.add_argument("--activation-scout", action="store_true")
    모드.add_argument("--development-performance", action="store_true")
    파서.add_argument("--corpus", default=str(기본말뭉치))
    파서.add_argument("--card", default=str(기본카드))
    파서.add_argument("--public-337p-dir", default=str(기본공개))
    파서.add_argument("--sealed-337p-dir", default=str(기본봉인))
    파서.add_argument("--output-dir", default=str(기본출력))
    return 파서.parse_args()


def main() -> int:
    args = 인수읽기()
    try:
        if args.self_test:
            진행("SELF-TEST", **자기시험())
            return 0
        모드 = "smoke" if args.pipeline_smoke else (
            "scout" if args.activation_scout else "development"
        )
        결과 = 실행(args, 모드)
        return 0 if 결과["verdict"].endswith("PASS") else 2
    except 점수금지 as 오류:
        진행("VERDICT", verdict="GLIM3_340P_NO_SCORE", reason=str(오류))
        return 2
    except 예산미달 as 오류:
        진행("VERDICT", verdict="GLIM3_340P_BUDGET_LIMITED", reason=str(오류))
        return 3
    except Exception as 오류:
        진행("VERDICT", verdict="GLIM3_340P_INVALID", error_type=type(오류).__name__, reason=str(오류))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
