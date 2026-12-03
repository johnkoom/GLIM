#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 338B — 양끝 부분열격자 의미 직접발동.

338P 경계 양쪽의 모든 정확 접미 58비트열→접두 58비트열 연결을 배우고, 열린
337P 자연관계에서 맞춤 경계뒤섞기·끝한음절·사람어절과 전체어휘 순위를 비교한다.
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
from typing import Any

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_338B_BIDIRECTIONAL_SUBSEQUENCE_LATTICE_SCOUT_V2"
뿌리 = Path(__file__).resolve().parent
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본카드 = 뿌리 / "GLIM3_338B_양끝부분열격자_의미직접발동카드.md"
기본출력 = 뿌리 / "_glim3_338b_local"
기본337공개 = 뿌리 / "_glim3_337p_contract"
기본337봉인 = 뿌리 / "_glim3_337p_sealed"

어휘폭 = 30_000
큰바이트 = 20_000_000
공통우주하한 = 20_000
다리진입상한 = 3_000
내부시한초 = 600.0
붓스트랩횟수 = 2_000

동결해시 = {
    "338A_code": "34f66973eeb674ae7db5c1202476e19ae7f277115b4ba45f17ea5c2316b0ab46",
    "338A_card": "39df12a541d4b4692f77eeef02ab3e878deee273a0f19bf5f357b507b0b30026",
    "338A_verdict": "b92fc0385847d7ccee746b49ee5341a9366922d515c4dfedec99fb22741ca23a",
}


class 실험오류(RuntimeError):
    pass


class 점수금지(실험오류):
    def __init__(self, 메시지: str, 감사: dict[str, Any] | None = None):
        super().__init__(메시지)
        self.감사 = 감사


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


def JSON읽기(경로: Path) -> Any:
    with 경로.open("r", encoding="utf-8") as 손잡이:
        return json.load(손잡이)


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


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise 실험오류(f"모듈 적재 실패: {경로}")
    모듈 = importlib.util.module_from_spec(명세)
    sys.modules[이름] = 모듈
    명세.loader.exec_module(모듈)
    return 모듈


class 시계:
    def __init__(self):
        self.시작 = time.perf_counter()

    def 경과(self) -> float:
        return time.perf_counter() - self.시작

    def 확인(self, 단계: str = "", **_정보: Any) -> None:
        if self.경과() > 내부시한초:
            raise 예산미달(f"{단계}: {self.경과():.3f}초가 {내부시한초:.1f}초를 넘음")


def 최고RSS() -> int | None:
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None


def 경로들(args: argparse.Namespace) -> dict[str, Path]:
    작업공간 = Path(args.workspace).resolve()
    공개 = Path(args.public_337p_dir).resolve()
    봉인 = Path(args.sealed_337p_dir).resolve()
    출력 = Path(args.output_dir).resolve()
    return {
        "workspace": 작업공간,
        "code": Path(__file__).resolve(),
        "card": Path(args.card).resolve(),
        "corpus": Path(args.corpus).resolve(),
        "338A_code": 작업공간 / "GLIM3_338A_자동조각_의미현금화_직접발동.py",
        "338A_card": 작업공간 / "GLIM3_338A_자동조각_의미현금화_직접발동카드.md",
        "338A_verdict": 작업공간 / "GLIM3_338A_자동조각_의미현금화_직접발동_최종판정.md",
        "337P_code": 작업공간 / "GLIM3_337P_두닻문맥합류_새자연표본재현.py",
        "337P_query": 공개 / "glim3_337p_unlabeled_queries.json",
        "337P_labels": 봉인 / "glim3_337p_labels.json",
        "smoke": 출력 / "glim3_338b_pipeline_smoke.json",
        "results": 출력 / "glim3_338b_activation_scout_results.json",
    }


def 동결검증(경로: dict[str, Path]) -> dict[str, Any]:
    for 이름 in ("code", "card", "corpus", *동결해시):
        if not 경로[이름].is_file():
            raise FileNotFoundError(경로[이름])
    for 이름, 기대 in 동결해시.items():
        실제 = 파일해시(경로[이름])
        if 실제 != 기대:
            raise 실험오류(f"{이름} SHA-256 불일치: {실제}")
    판정문 = 경로["338A_verdict"].read_text(encoding="utf-8")
    if "GLIM3_338A_NO_SCORE" not in 판정문 or "62.7367%" not in 판정문:
        raise 실험오류("338A NO_SCORE 판정 계약이 아님")
    return {이름: 기대 for 이름, 기대 in 동결해시.items()}


def 선행자산(args: argparse.Namespace, 시간: 시계) -> dict[str, Any]:
    경로 = 경로들(args)
    선행338감사 = 동결검증(경로)
    m338a = 모듈읽기(경로["338A_code"], "glim3_338a_frozen_utilities_for_338b")
    경로338a = m338a.경로들(args)
    하부감사 = m338a.동결검증(경로338a)
    m337, 상태337, 행들, 계약감사 = m338a.상태337준비(args, 경로338a, 시간)
    m338 = 모듈읽기(경로338a["338P_code"], "glim3_338p_frozen_for_338b")
    전수표, 글몸감사 = m338.글몸전수표()
    자동점수, 뒤섞기점수, _지지도, 엔트로피감사 = m338a.엔트로피학습(
        경로["corpus"], 상태337["m334"], m338, 전수표, 시간
    )
    return {
        "paths": 경로,
        "m338a": m338a,
        "m337": m337,
        "state337": 상태337,
        "rows": 행들,
        "contract_audit": 계약감사,
        "frames": 전수표,
        "frame_audit": 글몸감사,
        "auto_entropy": 자동점수,
        "deranged_entropy": 뒤섞기점수,
        "entropy_audit": 엔트로피감사,
        "frozen_audit": {"338a": 선행338감사, "underlying": 하부감사},
    }


def 접미들(구간: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(구간[시작:] for 시작 in range(len(구간)))


def 접두들(구간: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    return tuple(구간[:끝] for 끝 in range(1, len(구간) + 1))


class 격자작성기:
    def __init__(self, 이름: str, 끝한음절만: bool = False):
        self.이름 = 이름
        self.끝한음절만 = 끝한음절만
        self.단위빈도: collections.Counter[tuple[int, ...]] = collections.Counter()
        self.쌍빈도: collections.Counter[tuple[tuple[int, ...], tuple[int, ...]]] = collections.Counter()
        self.문서수 = 0
        self.경계수 = 0
        self.원시관계방문 = 0

    def 더하기(self, 구간들: tuple[tuple[int, ...], ...]) -> None:
        if len(구간들) < 2:
            return
        self.문서수 += 1
        for 왼쪽, 오른쪽 in zip(구간들, 구간들[1:]):
            왼열 = ((왼쪽[-1],),) if self.끝한음절만 else 접미들(왼쪽)
            오른열 = ((오른쪽[0],),) if self.끝한음절만 else 접두들(오른쪽)
            self.단위빈도.update(왼열)
            self.단위빈도.update(오른열)
            for 왼단위 in 왼열:
                for 오른단위 in 오른열:
                    self.쌍빈도[(왼단위, 오른단위)] += 1
                    self.원시관계방문 += 1
            self.경계수 += 1

    def 완성(self, Q8함수) -> dict[str, Any]:
        단위들 = sorted(self.단위빈도, key=lambda 단위: (-self.단위빈도[단위], 단위))
        번호 = {단위: i for i, 단위 in enumerate(단위들)}
        크기 = len(단위들)
        행합 = np.zeros(크기, dtype=np.int64)
        열합 = np.zeros(크기, dtype=np.int64)
        전체 = int(sum(self.쌍빈도.values()))
        for (왼단위, 오른단위), 횟수 in self.쌍빈도.items():
            행합[번호[왼단위]] += int(횟수)
            열합[번호[오른단위]] += int(횟수)
        행: list[int] = []
        열: list[int] = []
        값: list[int] = []
        for (왼단위, 오른단위), 횟수 in self.쌍빈도.items():
            i, j = 번호[왼단위], 번호[오른단위]
            Q8 = Q8함수(int(횟수) * 전체, int(행합[i]) * int(열합[j]))
            if Q8 > 0:
                행.append(i)
                열.append(j)
                값.append(Q8)
        csr = sparse.coo_matrix(
            (np.asarray(값, dtype=np.int64), (np.asarray(행), np.asarray(열))),
            shape=(크기, 크기), dtype=np.int64,
        ).tocsr()
        csr.sum_duplicates()
        csr.sort_indices()
        csc = csr.tocsc()
        csc.sort_indices()
        if np.any(csr.data <= 0) or not csr.has_canonical_format:
            raise 실험오류(f"{self.이름} Q8 CSR 계약 실패")
        진입 = np.diff(csc.indptr).astype(np.int64)
        적격 = (진입 > 0) & (진입 <= 다리진입상한)
        길이 = np.asarray([len(단위) for 단위 in 단위들], dtype=np.int64)
        return {
            "name": self.이름,
            "units": 단위들,
            "unit_to_id": 번호,
            "csr": csr,
            "csc": csc,
            "eligible": 적격,
            "max_value": int(csr.data.max()) if csr.nnz else 0,
            "max_column_sum": int(np.asarray(csc.sum(axis=0)).reshape(-1).max()) if csr.nnz else 0,
            "audit": {
                "documents_with_boundaries": self.문서수,
                "learned_boundaries": self.경계수,
                "raw_relation_visits": self.원시관계방문,
                "unique_units": 크기,
                "raw_distinct_edges": len(self.쌍빈도),
                "q8_positive_edges": int(csr.nnz),
                "eligible_bridges": int(np.count_nonzero(적격)),
                "unit_length_mean_unweighted": float(np.mean(길이)) if len(길이) else 0.0,
                "unit_length_max": int(np.max(길이)) if len(길이) else 0,
            },
        }


def 세격자만들기(선행: dict[str, Any], 시간: 시계) -> dict[str, dict[str, Any]]:
    m338a = 선행["m338a"]
    상태 = 선행["state337"]
    작성기 = {
        "자동양끝": 격자작성기("자동양끝"),
        "뒤섞기양끝": 격자작성기("뒤섞기양끝"),
        "끝한음절": 격자작성기("끝한음절", 끝한음절만=True),
    }
    for 번호, 글몸들 in enumerate(
        m338a.학습글몸문서들(선행["paths"]["corpus"], 상태["m334"], 선행["frames"], 시간)
    ):
        자동구간 = m338a.가변조각(글몸들, 선행["auto_entropy"])
        뒤구간 = m338a.가변조각(글몸들, 선행["deranged_entropy"])
        작성기["자동양끝"].더하기(자동구간)
        작성기["뒤섞기양끝"].더하기(뒤구간)
        작성기["끝한음절"].더하기(자동구간)
        if 번호 % 2_000 == 0:
            시간.확인("lattice_count", documents=번호)
    결과 = {
        이름: 빌더.완성(m338a.정수Q8로그비)
        for 이름, 빌더 in 작성기.items()
    }
    시간.확인("lattice_compile")
    return 결과


def 낱말글몸(낱말: str, 전수표: tuple[int, ...]) -> tuple[int, ...]:
    글몸들 = tuple(전수표[ord(글자) - 0xAC00] for 글자 in 낱말 if "가" <= 글자 <= "힣")
    if len(글몸들) != len(낱말):
        raise 실험오류(f"고정어휘에 비한글이 섞임: {낱말!r}")
    return 글몸들


def 방향사상(낱말들: list[str], 전수표: tuple[int, ...], 장: dict[str, Any]) -> dict[str, Any]:
    번호표 = 장["unit_to_id"]
    출발사상: list[tuple[int, ...]] = []
    도착사상: list[tuple[int, ...]] = []
    출발유효 = np.zeros(len(낱말들), dtype=np.bool_)
    도착유효 = np.zeros(len(낱말들), dtype=np.bool_)
    행: list[int] = []
    열: list[int] = []
    값: list[int] = []
    도착길이 = np.zeros(len(낱말들), dtype=np.int64)
    for 낱말번호, 낱말 in enumerate(낱말들):
        글몸들 = 낱말글몸(낱말, 전수표)
        출발 = tuple(번호표[단위] for 단위 in 접미들(글몸들) if 단위 in 번호표)
        도착 = tuple(번호표[단위] for 단위 in 접두들(글몸들) if 단위 in 번호표)
        출발사상.append(출발)
        도착사상.append(도착)
        출발유효[낱말번호] = bool(출발)
        도착유효[낱말번호] = bool(도착)
        도착길이[낱말번호] = len(도착)
        for 단위, 횟수 in collections.Counter(도착).items():
            행.append(int(단위))
            열.append(낱말번호)
            값.append(int(횟수))
    도착발생 = sparse.coo_matrix(
        (np.asarray(값, dtype=np.int64), (np.asarray(행), np.asarray(열))),
        shape=(len(장["units"]), len(낱말들)), dtype=np.int64,
    ).tocsr()
    도착발생.sum_duplicates()
    도착발생.sort_indices()
    return {
        "source_mapping": 출발사상,
        "target_mapping": 도착사상,
        "source_valid": 출발유효,
        "target_valid": 도착유효,
        "target_length": 도착길이,
        "target_incidence": 도착발생,
        "audit": {
            "source_valid_words": int(np.count_nonzero(출발유효)),
            "source_coverage": float(np.mean(출발유효)),
            "target_valid_words": int(np.count_nonzero(도착유효)),
            "target_coverage": float(np.mean(도착유효)),
            "target_incidence_nnz": int(도착발생.nnz),
            "mean_source_parts": float(np.mean([len(x) for x in 출발사상])),
            "mean_target_parts": float(np.mean(도착길이)),
        },
    }


def 단위전체점수조임(
    장: dict[str, Any],
    출발: int,
    느린검증: bool,
    느린함수,
) -> tuple[np.ndarray, dict[str, int]]:
    """같은 CCTC를 실제 상태 최댓값으로 안전하게 조여 계산한다.

    이전 전역 상계는 `출발행합×전역최댓값×전역최대열합`이라 서로 다른 곳에서
    나온 세 최악값을 한꺼번에 곱했다. 여기서는 먼저 상태 누적의 안전성을 증명하고,
    실제 상태 최댓값으로 두 번째 희소곱의 상계를 계산한다. 축소·정규화·포화연산은
    전혀 하지 않는다.
    """
    csr, csc = 장["csr"], 장["csc"]
    왼쪽, 오른쪽 = csr.indptr[출발], csr.indptr[출발 + 1]
    다리 = csr.indices[왼쪽:오른쪽]
    출발값 = csr.data[왼쪽:오른쪽]
    유지 = 장["eligible"][다리]
    다리 = 다리[유지]
    출발값 = 출발값[유지]

    출발행합 = sum(int(값) for 값 in 출발값)
    상태상계 = 출발행합 * int(장["max_value"])
    if 상태상계 >= 1 << 63:
        raise 점수금지(f"{장['name']} 실제상태 계산 전 int64 상계 초과")

    상태 = np.zeros(csr.shape[0], dtype=np.int64)
    for 가운데, 값 in zip(다리, 출발값):
        왼쪽2, 오른쪽2 = csc.indptr[가운데], csc.indptr[가운데 + 1]
        np.add.at(
            상태,
            csc.indices[왼쪽2:오른쪽2],
            int(값) * csc.data[왼쪽2:오른쪽2],
        )
    상태[출발] = 0
    if np.any(상태 < 0):
        raise 실험오류(f"{장['name']} CCTC 상태 음수 발생")

    실제상태최대 = int(np.max(상태)) if len(상태) else 0
    점수상계 = 실제상태최대 * int(장["max_column_sum"])
    if 점수상계 >= 1 << 63:
        raise 점수금지(f"{장['name']} 실제상태 기반 int64 점수상계 초과")
    점수 = np.asarray(csr.T.dot(상태), dtype=np.int64).reshape(-1)
    if np.any(점수 < 0):
        raise 실험오류(f"{장['name']} CCTC 점수 음수 발생")

    if 느린검증:
        느림 = 느린함수(장, int(출발))
        if not np.array_equal(점수, 느림):
            raise 실험오류(f"{장['name']} 느린 CCTC 참조 불일치")
    return 점수, {
        "source_row_sum": 출발행합,
        "state_prebound": 상태상계,
        "actual_state_max": 실제상태최대,
        "score_tight_bound": 점수상계,
        "actual_score_max": int(np.max(점수)) if len(점수) else 0,
    }


def 낱말점수(
    m338a,
    장: dict[str, Any],
    사상: dict[str, Any],
    출발낱말: int,
    느린검증: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    출발단위 = 사상["source_mapping"][출발낱말]
    if not 출발단위:
        raise 점수금지(f"{장['name']} 출발 부분열 0개")
    합 = np.zeros(장["csr"].shape[0], dtype=np.int64)
    단위감사: list[dict[str, int]] = []
    for 단위 in 출발단위:
        점수, 감사 = 단위전체점수조임(
            장, int(단위), 느린검증=느린검증, 느린함수=m338a.느린단위전체점수
        )
        if int(np.max(합)) + int(np.max(점수)) >= 1 << 63:
            raise 점수금지(f"{장['name']} 다중출발 실제최대합 int64 상계 초과")
        합 += 점수
        단위감사.append(감사)
    후보곱상계 = int(np.max(합)) * int(np.max(사상["target_length"]))
    if 후보곱상계 >= 1 << 63:
        raise 점수금지(f"{장['name']} 도착부분열합 int64 상계 초과")
    분자 = np.asarray(사상["target_incidence"].T.dot(합), dtype=np.int64).reshape(-1)
    분모 = np.maximum(1, 사상["target_length"].astype(np.int64))
    if int(np.max(분자)) * int(np.max(분모)) >= 1 << 63:
        raise 점수금지(f"{장['name']} 유리수 교차곱 상계 초과")
    if 느린검증:
        명시 = np.asarray(
            [sum(int(합[단위]) for 단위 in 단위들) for 단위들 in 사상["target_mapping"]],
            dtype=np.int64,
        )
        if not np.array_equal(분자, 명시):
            raise 실험오류(f"{장['name']} 도착발생행렬 참조 불일치")
    return 분자, 분모, {
        "source_units": len(출발단위),
        "max_state_prebound": max(감사["state_prebound"] for 감사 in 단위감사),
        "max_actual_state": max(감사["actual_state_max"] for 감사 in 단위감사),
        "max_score_tight_bound": max(감사["score_tight_bound"] for 감사 in 단위감사),
        "max_actual_unit_score": max(감사["actual_score_max"] for 감사 in 단위감사),
        "max_combined_unit_score": int(np.max(합)),
        "candidate_numerator_bound": 후보곱상계,
        "actual_candidate_numerator_max": int(np.max(분자)),
        "rational_cross_bound": int(np.max(분자)) * int(np.max(분모)),
    }


def 격자자산(args: argparse.Namespace, 시간: 시계) -> dict[str, Any]:
    선행 = 선행자산(args, 시간)
    장들 = 세격자만들기(선행, 시간)
    사상 = {
        이름: 방향사상(선행["state337"]["words"], 선행["frames"], 장)
        for 이름, 장 in 장들.items()
    }
    공통도착 = np.logical_and.reduce([사상[이름]["target_valid"] for 이름 in 장들])
    덮임 = float(np.mean(공통도착))
    if 덮임 < 0.90:
        raise 점수금지(f"세 격자 공통 도착표현 덮임 {덮임:.6f} < 0.90")
    질의출발 = [int(행["a2"]) for 행 in 선행["rows"]]
    출발유효율 = {
        이름: sum(bool(사상[이름]["source_valid"][출발]) for 출발 in 질의출발) / len(질의출발)
        for 이름 in 장들
    }
    if not all(값 == 1.0 for 값 in 출발유효율.values()):
        raise 점수금지(f"질의 출발 부분열 유효율 100% 미달: {출발유효율}")
    return {
        **선행,
        "graphs": 장들,
        "mappings": 사상,
        "common_target_valid": 공통도착,
        "common_target_coverage": 덮임,
        "query_source_valid_rates": 출발유효율,
    }


def 무표지점수(자산: dict[str, Any], 질의수: int, 시간: 시계) -> dict[str, Any]:
    행들 = 자산["rows"][:질의수]
    상태 = 자산["state337"]
    캐시: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, dict[str, int]]] = {}
    우주들: list[np.ndarray] = []
    점수행: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
    발동 = collections.Counter()
    정수감사 = collections.Counter()
    정수범위감사: dict[str, collections.Counter[str]] = {
        팔: collections.Counter() for 팔 in ("자동양끝", "뒤섞기양끝", "끝한음절")
    }
    서명차이 = 0
    최소우주 = 어휘폭
    for 순번, 행 in enumerate(행들):
        출발 = int(행["a2"])
        우주 = 자산["m337"].우주만들기(상태, 행) & 자산["common_target_valid"]
        우주크기 = int(np.count_nonzero(우주))
        최소우주 = min(최소우주, 우주크기)
        if 우주크기 < 공통우주하한:
            raise 점수금지(f"질의 {순번} 공통우주 {우주크기} < {공통우주하한}")
        팔점수: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for 팔 in ("자동양끝", "뒤섞기양끝", "끝한음절"):
            열쇠 = (팔, 출발)
            if 열쇠 not in 캐시:
                캐시[열쇠] = 낱말점수(
                    자산["m338a"], 자산["graphs"][팔], 자산["mappings"][팔],
                    출발, 느린검증=순번 < 4,
                )
                if 순번 < 4:
                    정수감사[팔] += 1
            분자, 분모, 범위 = 캐시[열쇠]
            팔점수[팔] = (분자, 분모)
            for 이름, 값 in 범위.items():
                정수범위감사[팔][이름] = max(정수범위감사[팔][이름], int(값))
            if np.any(팔점수[팔][0][우주] > 0):
                발동[팔] += 1
        사람, _ = 상태["m334"].전체점수(상태["graph20"], 출발)
        팔점수["사람어절"] = (사람, np.ones(어휘폭, dtype=np.int64))
        if np.any(사람[우주] > 0):
            발동["사람어절"] += 1
        자분, 자모 = 팔점수["자동양끝"]
        뒤분, 뒤모 = 팔점수["뒤섞기양끝"]
        if np.any(자분[우주] * 뒤모[우주] != 뒤분[우주] * 자모[우주]):
            서명차이 += 1
        우주들.append(우주)
        점수행.append(팔점수)
        시간.확인("label_free_lattice_scores", query=순번 + 1, queries=len(행들))
    발동률 = {팔: 발동[팔] / len(행들) for 팔 in ("자동양끝", "뒤섞기양끝", "끝한음절", "사람어절")}
    관문 = {
        "common_target_coverage_ge_090": 자산["common_target_coverage"] >= 0.90,
        "all_query_sources_valid": all(값 == 1.0 for 값 in 자산["query_source_valid_rates"].values()),
        "all_universes_ge_20000": 최소우주 >= 공통우주하한,
        "three_new_arms_activation_ge_080": all(발동률[팔] >= 0.80 for 팔 in ("자동양끝", "뒤섞기양끝", "끝한음절")),
        "auto_deranged_signatures_differ_ge_095": 서명차이 / len(행들) >= 0.95,
        "first4_slow_integer_exact": all(정수감사[팔] >= min(4, len(행들)) for 팔 in ("자동양끝", "뒤섞기양끝", "끝한음절")),
    }
    결과 = {
        "rows": 행들,
        "universes": 우주들,
        "scores": 점수행,
        "activation_rates": 발동률,
        "signature_difference_rate": 서명차이 / len(행들),
        "minimum_common_universe": 최소우주,
        "integer_reference_counts": dict(정수감사),
        "integer_range_audits": {
            팔: dict(감사) for 팔, 감사 in 정수범위감사.items()
        },
        "gates": 관문,
    }
    if not all(관문.values()):
        raise 점수금지(
            f"양끝격자 무표지 관문 실패: {관문}",
            감사={
                "queries": len(행들),
                "activation_rates": 발동률,
                "signature_difference_rate": 서명차이 / len(행들),
                "minimum_common_universe": 최소우주,
                "integer_reference_counts": dict(정수감사),
                "integer_range_audits": 결과["integer_range_audits"],
                "gates": 관문,
            },
        )
    return 결과


def 성능개봉(자산: dict[str, Any], 무표지: dict[str, Any], 반복: int, 시간: 시계) -> dict[str, Any]:
    표지자료 = JSON읽기(자산["paths"]["337P_labels"])
    표적들 = {int(k): int(v) for k, v in 표지자료.get("answers", {}).items()}
    if len(표적들) != 164:
        raise 실험오류("337P 표지 164개 계약 불일치")
    팔들 = ("자동양끝", "뒤섞기양끝", "끝한음절", "사람어절")
    AUC = {팔: [] for 팔 in 팔들}
    발동 = collections.Counter()
    짧은길이: list[float] = []
    긴길이: list[float] = []
    길이 = np.asarray([len(낱말) for 낱말 in 자산["state337"]["words"]], dtype=np.int64)
    for 번호, (행, 우주, 팔점수) in enumerate(zip(무표지["rows"], 무표지["universes"], 무표지["scores"])):
        표적 = 표적들[int(행["contract_id"])]
        if not bool(우주[표적]):
            raise 점수금지(f"질의 {번호} 정답이 공통우주 밖")
        for 팔 in 팔들:
            지표 = 자산["state337"]["m334"].한질의지표(팔점수[팔], 표적, 우주)
            AUC[팔].append(float(지표["auc"]))
            발동[팔] += int(지표["target_positive"])
        짧은길이.append(float(자산["state337"]["m334"].한질의지표(-길이, 표적, 우주)["auc"]))
        긴길이.append(float(자산["state337"]["m334"].한질의지표(길이, 표적, 우주)["auc"]))
    성분 = 자산["m337"].성분번호들(무표지["rows"], 표적들)
    비교 = {}
    for 대조, 씨앗 in (("뒤섞기양끝", 338_821), ("끝한음절", 338_822), ("사람어절", 338_823)):
        구간 = 자산["state337"]["m334"].끝점성분붓스트랩(
            AUC["자동양끝"], AUC[대조], 성분, 씨앗, 반복, 시간.확인
        )
        비교[대조] = {
            "mean_delta": float(np.mean(np.asarray(AUC["자동양끝"]) - np.asarray(AUC[대조]))),
            "component_bootstrap_95": 구간,
        }
    평균 = {팔: float(np.mean(AUC[팔])) for 팔 in 팔들}
    길이AUC = max(float(np.mean(짧은길이)), float(np.mean(긴길이)))
    발동률 = {팔: 발동[팔] / len(무표지["rows"]) for 팔 in 팔들}
    관문 = {
        "G1_auto_lattice_auc_ge_070": 평균["자동양끝"] >= 0.70,
        "G2_auto_minus_deranged_ge_005_ci_lower_gt_0": 비교["뒤섞기양끝"]["mean_delta"] >= 0.05
        and 비교["뒤섞기양끝"]["component_bootstrap_95"][0] > 0,
        "G3_auto_minus_endpoint_ge_003_ci_lower_gt_0": 비교["끝한음절"]["mean_delta"] >= 0.03
        and 비교["끝한음절"]["component_bootstrap_95"][0] > 0,
        "G4_auto_within_008_of_human": 평균["자동양끝"] >= 평균["사람어절"] - 0.08,
        "G5_auto_minus_candidate_length_ge_005": 평균["자동양끝"] - 길이AUC >= 0.05,
        "G6_auto_target_activation_ge_080": 발동률["자동양끝"] >= 0.80,
    }
    판정 = "GLIM3_338B_BIDIRECTIONAL_SUBSEQUENCE_LATTICE_GO" if all(관문.values()) else "GLIM3_338B_BIDIRECTIONAL_SUBSEQUENCE_LATTICE_FAIL"
    return {
        "verdict": 판정,
        "gates": 관문,
        "queries": len(무표지["rows"]),
        "auc": 평균,
        "target_activation_rates": 발동률,
        "comparisons": 비교,
        "candidate_length_controls": {
            "shorter_first_auc": float(np.mean(짧은길이)),
            "longer_first_auc": float(np.mean(긴길이)),
            "strongest_auc": 길이AUC,
            "auto_minus_strongest": 평균["자동양끝"] - 길이AUC,
        },
    }


def 자기시험() -> dict[str, Any]:
    if 접미들((1, 2, 3)) != ((1, 2, 3), (2, 3), (3,)):
        raise 실험오류("접미열 자기시험 실패")
    if 접두들((1, 2, 3)) != ((1,), (1, 2), (1, 2, 3)):
        raise 실험오류("접두열 자기시험 실패")
    작성 = 격자작성기("자기시험")
    작성.더하기(((1, 2), (3, 4)))
    기대 = {
        ((1, 2), (3,)), ((1, 2), (3, 4)), ((2,), (3,)), ((2,), (3, 4))
    }
    if set(작성.쌍빈도) != 기대:
        raise 실험오류("양끝 격자 교차곱 자기시험 실패")
    return {"verdict": "GLIM3_338B_SELF_TEST_PASS", "tests": 3}


def 영수증검증(args: argparse.Namespace) -> dict[str, Any]:
    경로 = 경로들(args)
    if not 경로["smoke"].is_file():
        raise 실험오류("성능 전 연기시험 영수증이 없음")
    영수증 = JSON읽기(경로["smoke"])
    if 영수증.get("verdict") != "GLIM3_338B_PIPELINE_SMOKE_PASS":
        raise 실험오류("연기시험 PASS가 없음")
    if 영수증.get("code_sha256") != 파일해시(경로["code"]):
        raise 실험오류("연기시험 뒤 코드가 바뀜")
    if 영수증.get("card_sha256") != 파일해시(경로["card"]):
        raise 실험오류("연기시험 뒤 카드가 바뀜")
    if not 영수증.get("performance_suppressed"):
        raise 실험오류("연기시험 성능 억제 실패")
    return 영수증


def 연기시험(args: argparse.Namespace) -> dict[str, Any]:
    시간 = 시계()
    자산 = 격자자산(args, 시간)
    경로 = 경로들(args)
    try:
        무표지 = 무표지점수(자산, 4, 시간)
    except 점수금지 as 오류:
        결과 = {
            "verdict": "GLIM3_338B_PIPELINE_SMOKE_NO_SCORE",
            "reason": str(오류),
            "code_version": 코드버전,
            "code_sha256": 파일해시(경로["code"]),
            "card_sha256": 파일해시(경로["card"]),
            "frozen_audit": 자산["frozen_audit"],
            "frame_audit": 자산["frame_audit"],
            "graph_audits": {팔: 장["audit"] for 팔, 장 in 자산["graphs"].items()},
            "mapping_audits": {팔: 사상["audit"] for 팔, 사상 in 자산["mappings"].items()},
            "common_target_coverage": 자산["common_target_coverage"],
            "query_source_valid_rates": 자산["query_source_valid_rates"],
            "label_free_activation": 오류.감사,
            "performance_suppressed": True,
            "elapsed_seconds": 시간.경과(),
            "peak_rss_bytes": 최고RSS(),
        }
        결과["result_sha256"] = 원자JSON쓰기(경로["smoke"], 결과)
        진행(
            "SMOKE-NO-SCORE",
            verdict=결과["verdict"],
            elapsed=f"{결과['elapsed_seconds']:.3f}",
            path=경로["smoke"],
        )
        raise
    결과 = {
        "verdict": "GLIM3_338B_PIPELINE_SMOKE_PASS",
        "code_version": 코드버전,
        "code_sha256": 파일해시(경로["code"]),
        "card_sha256": 파일해시(경로["card"]),
        "frozen_audit": 자산["frozen_audit"],
        "frame_audit": 자산["frame_audit"],
        "graph_audits": {팔: 장["audit"] for 팔, 장 in 자산["graphs"].items()},
        "mapping_audits": {팔: 사상["audit"] for 팔, 사상 in 자산["mappings"].items()},
        "common_target_coverage": 자산["common_target_coverage"],
        "query_source_valid_rates": 자산["query_source_valid_rates"],
        "label_free_activation": {
            "queries": len(무표지["rows"]),
            "activation_rates": 무표지["activation_rates"],
            "signature_difference_rate": 무표지["signature_difference_rate"],
            "minimum_common_universe": 무표지["minimum_common_universe"],
            "integer_reference_counts": 무표지["integer_reference_counts"],
            "integer_range_audits": 무표지["integer_range_audits"],
            "gates": 무표지["gates"],
        },
        "performance_suppressed": True,
        "elapsed_seconds": 시간.경과(),
        "peak_rss_bytes": 최고RSS(),
    }
    결과["result_sha256"] = 원자JSON쓰기(경로["smoke"], 결과)
    진행("SMOKE", verdict=결과["verdict"], elapsed=f"{결과['elapsed_seconds']:.3f}")
    진행("RESULTS", path=경로["smoke"])
    return 결과


def 발견실행(args: argparse.Namespace) -> dict[str, Any]:
    연기 = 영수증검증(args)
    시간 = 시계()
    자산 = 격자자산(args, 시간)
    무표지 = 무표지점수(자산, 164, 시간)
    성능 = 성능개봉(자산, 무표지, args.bootstrap_draws, 시간)
    경로 = 경로들(args)
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(경로["code"]),
        "card_sha256": 파일해시(경로["card"]),
        "smoke_sha256": 파일해시(경로["smoke"]),
        "frozen_audit": 자산["frozen_audit"],
        "frame_audit": 자산["frame_audit"],
        "entropy_audit": 자산["entropy_audit"],
        "graph_audits": {팔: 장["audit"] for 팔, 장 in 자산["graphs"].items()},
        "mapping_audits": {팔: 사상["audit"] for 팔, 사상 in 자산["mappings"].items()},
        "common_target_coverage": 자산["common_target_coverage"],
        "query_source_valid_rates": 자산["query_source_valid_rates"],
        "label_free_activation": {
            "queries": len(무표지["rows"]),
            "activation_rates": 무표지["activation_rates"],
            "signature_difference_rate": 무표지["signature_difference_rate"],
            "minimum_common_universe": 무표지["minimum_common_universe"],
            "integer_reference_counts": 무표지["integer_reference_counts"],
            "integer_range_audits": 무표지["integer_range_audits"],
            "gates": 무표지["gates"],
        },
        **성능,
        "execution": {
            "elapsed_seconds": 시간.경과(),
            "peak_rss_bytes": 최고RSS(),
            "stop_reason": "completed",
            "hardware": "local CPU",
            "corpus_bytes": 큰바이트,
            "bootstrap_draws": args.bootstrap_draws,
            "smoke_elapsed_seconds": 연기.get("elapsed_seconds"),
        },
        "claim_boundary": (
            "열린 337P 표본의 양끝 부분열격자 발견정찰이다. 독립 의미승격, BPC, "
            "자유생성, GLIM4, packed-XNOR 또는 초중종성 기하우월은 판정하지 않는다."
        ),
        "official_completion_scores": {"learning": 54, "inference": 64, "output": 30, "delta": [0, 0, 0]},
    }
    결과["result_sha256"] = 원자JSON쓰기(경로["results"], 결과)
    진행(
        "VERDICT",
        verdict=결과["verdict"],
        auto_auc=f"{결과['auc']['자동양끝']:.6f}",
        deranged_auc=f"{결과['auc']['뒤섞기양끝']:.6f}",
        endpoint_auc=f"{결과['auc']['끝한음절']:.6f}",
        human_auc=f"{결과['auc']['사람어절']:.6f}",
        elapsed=f"{결과['execution']['elapsed_seconds']:.3f}",
    )
    진행("RESULTS", path=경로["results"])
    return 결과


def 인수읽기() -> argparse.Namespace:
    파서 = argparse.ArgumentParser(description=__doc__)
    모드 = 파서.add_mutually_exclusive_group(required=True)
    모드.add_argument("--self-test", action="store_true")
    모드.add_argument("--pipeline-smoke", action="store_true")
    모드.add_argument("--activation-scout", action="store_true")
    파서.add_argument("--workspace", default=str(뿌리))
    파서.add_argument("--corpus", default=str(기본말뭉치))
    파서.add_argument("--card", default=str(기본카드))
    파서.add_argument("--public-337p-dir", default=str(기본337공개))
    파서.add_argument("--sealed-337p-dir", default=str(기본337봉인))
    파서.add_argument("--output-dir", default=str(기본출력))
    파서.add_argument("--bootstrap-draws", type=int, default=붓스트랩횟수)
    인수 = 파서.parse_args()
    if 인수.bootstrap_draws <= 0:
        raise SystemExit("--bootstrap-draws는 양수여야 함")
    return 인수


def main() -> int:
    args = 인수읽기()
    try:
        if args.self_test:
            결과 = 자기시험()
            진행("SELF-TEST", **결과)
            return 0
        if args.pipeline_smoke:
            연기시험(args)
            return 0
        if args.activation_scout:
            발견실행(args)
            return 0
        raise 실험오류("실행 모드가 없음")
    except 점수금지 as 오류:
        진행("VERDICT", verdict="GLIM3_338B_NO_SCORE", reason=str(오류))
        return 2
    except 예산미달 as 오류:
        진행("VERDICT", verdict="GLIM3_338B_BUDGET_LIMITED", reason=str(오류))
        return 3
    except Exception as 오류:
        진행("VERDICT", verdict="GLIM3_338B_INVALID", error_type=type(오류).__name__, reason=str(오류))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
