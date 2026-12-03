#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 338P — 연결발생 가변 글몸조각 독립재현.

고정 58비트 음절 흐름에서 공백·낱말표 없이 다음 음절 조건엔트로피를 배우고,
이미 열린 발견구간을 건너뛴 독립 자연문에서 경계 신호를 판정한다. 이 판은
자동 단위발견 정찰이며 단어 의미·관계 추론·출력 성능판이 아니다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

import glim_encoder


코드버전 = "GLIM3_338P_EMERGENT_VARIABLE_FRAME_CHUNKS_V1"
기본작업공간 = Path(__file__).resolve().parent
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본카드 = 기본작업공간 / "GLIM3_338P_연결발생_가변글몸조각_독립재현카드.md"
기본출력 = 기본작업공간 / "_glim3_338p_local"

한글시작 = 0xAC00
한글끝 = 0xD7A3
한글수 = 11_172
학습바이트들 = (2_000_000, 5_000_000, 10_000_000)
발견끝 = 12_000_000
시험끝 = 14_000_000
전체크기 = 2_345_562_482
내부시한초 = 600.0
붓스트랩횟수 = 5_000
붓스트랩씨앗 = 338_701
뒤섞기씨앗 = 338_401

접두기대해시 = {
    10_000_000: "6d7634067a9182c8e36014584d4108dfce6ea9bcdb125061f3ebd8d5b73e2e20",
    12_000_000: "565a3ed3ffdf69ce281da2d1e8328d696a90f616d96019566b082f45035933a3",
    14_000_000: "f3523abc5268346f8ad5a74874a86033265e353e25c0d381916410ee6282ca4f",
}


class 실험오류(RuntimeError):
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


def 바이트해시(자료: bytes) -> str:
    return hashlib.sha256(자료).hexdigest()


def 정규JSON쓰기(경로: Path, 내용: Any) -> str:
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
    return 바이트해시(원시)


def JSON읽기(경로: Path) -> Any:
    with 경로.open("r", encoding="utf-8") as 손잡이:
        return json.load(손잡이)


class 시계:
    def __init__(self, 한도초: float = 내부시한초):
        self.시작 = time.perf_counter()
        self.한도초 = 한도초

    def 경과(self) -> float:
        return time.perf_counter() - self.시작

    def 확인(self, 단계: str) -> None:
        if self.경과() > self.한도초:
            raise 예산미달(f"{단계}: {self.경과():.3f}초가 {self.한도초:.1f}초를 넘음")


def 최고RSS() -> int | None:
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None


def 한글인가(글자: str) -> bool:
    return 한글시작 <= ord(글자) <= 한글끝


def 한글열(문장: str) -> str:
    return "".join(글자 for 글자 in 문장 if 한글인가(글자))


def 완전행텍스트(자료: bytes, 시작: int, 끝: int) -> str:
    if not 0 <= 시작 < 끝 <= len(자료):
        raise 실험오류(f"잘못된 바이트구간: {시작}:{끝}/{len(자료)}")
    왼쪽 = 시작
    if 시작 and 자료[시작 - 1:시작] != b"\n":
        다음줄 = 자료.find(b"\n", 시작, 끝)
        if 다음줄 < 0:
            return ""
        왼쪽 = 다음줄 + 1
    오른쪽 = 끝
    if 자료[끝 - 1:끝] != b"\n":
        마지막줄 = 자료.rfind(b"\n", 왼쪽, 끝)
        if 마지막줄 < 0:
            return ""
        오른쪽 = 마지막줄 + 1
    return 자료[왼쪽:오른쪽].decode("utf-8", errors="strict")


def 입력읽기(말뭉치: Path) -> tuple[bytes, dict[str, Any]]:
    if not 말뭉치.is_file():
        raise FileNotFoundError(말뭉치)
    파일크기 = 말뭉치.stat().st_size
    if 파일크기 != 전체크기:
        raise 실험오류(f"말뭉치 크기 불일치: {파일크기} != {전체크기}")
    with 말뭉치.open("rb") as 손잡이:
        자료 = 손잡이.read(시험끝)
    if len(자료) != 시험끝:
        raise 실험오류("14MB 접두를 끝까지 읽지 못함")
    실제 = {접두크기: 바이트해시(자료[:접두크기]) for 접두크기 in 접두기대해시}
    for 접두크기, 기대 in 접두기대해시.items():
        if 실제[접두크기] != 기대:
            raise 실험오류(f"{접두크기}바이트 접두 SHA-256 불일치: {실제[접두크기]}")
    return 자료, {
        "path": str(말뭉치.resolve()),
        "size": 파일크기,
        "read_bytes": len(자료),
        "read_fraction": len(자료) / 파일크기,
        "prefix_sha256": {str(접두크기): 실제[접두크기] for 접두크기 in sorted(실제)},
    }


def 글몸전수표() -> tuple[tuple[int, ...], dict[str, int]]:
    글몸들: list[int] = []
    복호오류 = 0
    길이오류 = 0
    for 번호 in range(한글수):
        글자 = chr(한글시작 + 번호)
        비트 = glim_encoder.encode_syllable(글자)
        if 비트 is None or len(비트) != 58:
            길이오류 += 1
            continue
        글몸 = int(비트, 2)
        글몸들.append(글몸)
        if glim_encoder.decode_syllable(f"{글몸:058b}") != 글자:
            복호오류 += 1
    충돌 = len(글몸들) - len(set(글몸들))
    if len(글몸들) != 한글수 or 길이오류 or 복호오류 or 충돌:
        raise 실험오류(
            f"58비트 글몸 전수계약 실패: 수={len(글몸들)} 길이={길이오류} "
            f"복호={복호오류} 충돌={충돌}"
        )
    return tuple(글몸들), {
        "syllables": 한글수,
        "bits_per_syllable": 58,
        "collisions": 충돌,
        "roundtrip_errors": 복호오류,
        "length_errors": 길이오류,
    }


def 문장글몸들(문장: str, 전수표: tuple[int, ...]) -> list[int]:
    return [전수표[ord(글자) - 한글시작] for 글자 in 문장 if 한글인가(글자)]


def 문서해시집합(텍스트: str) -> set[str]:
    결과: set[str] = set()
    for 행 in 텍스트.splitlines():
        정규 = 한글열(행)
        if 정규:
            결과.add(바이트해시(정규.encode("utf-8")))
    return 결과


def 학습횟수표(텍스트: str, 전수표: tuple[int, ...], 시각: 시계) -> tuple[dict[int, collections.Counter[int]], dict[str, int]]:
    전이: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    문서수 = 0
    음절수 = 0
    전이수 = 0
    for 행번호, 행 in enumerate(텍스트.splitlines()):
        글몸들 = 문장글몸들(행, 전수표)
        if not 글몸들:
            continue
        문서수 += 1
        음절수 += len(글몸들)
        for 현재, 다음글몸 in zip(글몸들, 글몸들[1:]):
            전이[현재][다음글몸] += 1
            전이수 += 1
        if 행번호 % 4096 == 0:
            시각.확인("학습횟수표")
    return dict(전이), {
        "documents": 문서수,
        "syllables": 음절수,
        "transitions": 전이수,
        "source_frames": len(전이),
        "positive_edges": sum(len(행) for 행 in 전이.values()),
    }


@lru_cache(maxsize=None)
def 로그2Q8(값: int) -> int:
    if 값 <= 0:
        raise 실험오류(f"로그 정의역 위반: {값}")
    return int(math.floor(256.0 * math.log2(값)))


def 엔트로피표(전이: dict[int, collections.Counter[int]]) -> tuple[dict[int, int], dict[int, int]]:
    엔트로피: dict[int, int] = {}
    지지도: dict[int, int] = {}
    for 현재, 행 in 전이.items():
        합 = int(sum(행.values()))
        if 합 <= 0:
            continue
        조건합 = sum(int(횟수) * 로그2Q8(int(횟수)) for 횟수 in 행.values())
        엔트로피[현재] = max(0, 로그2Q8(합) - 조건합 // 합)
        지지도[현재] = 합
    return 엔트로피, 지지도


def Sattolo순열(길이: int, 난수: random.Random) -> list[int]:
    순열 = list(range(길이))
    for 위치 in range(길이 - 1, 0, -1):
        맞바꿈 = 난수.randrange(위치)
        순열[위치], 순열[맞바꿈] = 순열[맞바꿈], 순열[위치]
    return 순열


def 지지도칸(값: int) -> int:
    return ((값 + 1).bit_length() - 1) // 2


def 맞춤뒤섞기(엔트로피: dict[int, int], 지지도: dict[int, int]) -> tuple[dict[int, int], set[int], dict[str, int]]:
    칸들: dict[int, list[int]] = collections.defaultdict(list)
    for 글몸, 횟수 in 지지도.items():
        칸들[지지도칸(횟수)].append(글몸)
    난수 = random.Random(뒤섞기씨앗)
    대조: dict[int, int] = {}
    이동가능: set[int] = set()
    고정점 = 0
    for 칸 in sorted(칸들):
        글몸들 = sorted(칸들[칸])
        if len(글몸들) == 1:
            대조[글몸들[0]] = 엔트로피[글몸들[0]]
            고정점 += 1
            continue
        순열 = Sattolo순열(len(글몸들), 난수)
        if any(순열[번호] == 번호 for 번호 in range(len(글몸들))):
            raise 실험오류("Sattolo 순열에 고정점이 생김")
        for 번호, 글몸 in enumerate(글몸들):
            대조[글몸] = 엔트로피[글몸들[순열[번호]]]
            이동가능.add(글몸)
    return 대조, 이동가능, {
        "support_bins": len(칸들),
        "movable_frames": len(이동가능),
        "unavoidable_singletons": 고정점,
    }


def 시험계약(
    학습문서해시: set[str],
    발견문서해시: set[str],
    시험텍스트: str,
    전수표: tuple[int, ...],
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, int]]:
    문서들: list[dict[str, Any]] = []
    표지봉투: dict[str, str] = {}
    시험기등록: set[str] = set()
    제외 = collections.Counter()
    for 행번호, 행 in enumerate(시험텍스트.splitlines()):
        정규 = 한글열(행)
        if len(정규) < 3:
            제외["too_short"] += 1
            continue
        문서해시 = 바이트해시(정규.encode("utf-8"))
        if 문서해시 in 학습문서해시:
            제외["train_duplicate"] += 1
            continue
        if 문서해시 in 발견문서해시:
            제외["opened_discovery_duplicate"] += 1
            continue
        if 문서해시 in 시험기등록:
            제외["test_duplicate"] += 1
            continue
        시험기등록.add(문서해시)
        계약번호 = f"338P-{len(문서들):06d}-{문서해시[:16]}"
        글몸들 = 문장글몸들(행, 전수표)
        if len(글몸들) != len(정규):
            raise 실험오류("시험 계약의 한글열과 글몸열 길이 불일치")
        문서들.append({
            "contract_id": 계약번호,
            "source_line": 행번호,
            "normalized_sha256": 문서해시,
            "frames": tuple(글몸들),
        })
        표지봉투[계약번호] = 행
    if len(문서들) < 100:
        raise 실험오류(f"독립 시험문서가 너무 적음: {len(문서들)}")
    return 문서들, 표지봉투, {"included": len(문서들), **dict(제외)}


def 무표지점수(
    문서들: list[dict[str, Any]],
    주력표: dict[int, int],
    대조표: dict[int, int],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    주력: dict[str, np.ndarray] = {}
    대조: dict[str, np.ndarray] = {}
    for 문서 in 문서들:
        현재들 = 문서["frames"][:-1]
        주력[문서["contract_id"]] = np.asarray(
            [주력표.get(현재, -256) / 256.0 for 현재 in 현재들], dtype=np.float64
        )
        대조[문서["contract_id"]] = np.asarray(
            [대조표.get(현재, -256) / 256.0 for 현재 in 현재들], dtype=np.float64
        )
    return 주력, 대조


def 표지열기(문서들: list[dict[str, Any]], 표지봉투: dict[str, str]) -> dict[str, np.ndarray]:
    표지들: dict[str, np.ndarray] = {}
    for 문서 in 문서들:
        계약번호 = 문서["contract_id"]
        행 = 표지봉투[계약번호]
        위치들 = [번호 for 번호, 글자 in enumerate(행) if 한글인가(글자)]
        if len(위치들) != len(문서["frames"]):
            raise 실험오류("표지 개봉 뒤 글몸열 길이가 달라짐")
        표지들[계약번호] = np.asarray(
            [1 if 다음위치 > 현재위치 + 1 else 0 for 현재위치, 다음위치 in zip(위치들, 위치들[1:])],
            dtype=np.int8,
        )
    return 표지들


def AUC(표지: np.ndarray, 점수: np.ndarray) -> float:
    표지 = np.asarray(표지, dtype=np.int8)
    점수 = np.asarray(점수, dtype=np.float64)
    if 표지.size != 점수.size or 표지.size == 0:
        raise 실험오류("AUC 입력 길이 오류")
    양성수 = int(np.sum(표지 == 1))
    음성수 = int(np.sum(표지 == 0))
    if 양성수 == 0 or 음성수 == 0:
        raise 실험오류("AUC 한쪽 표지가 비어 있음")
    순서 = np.argsort(점수, kind="mergesort")
    정렬점수 = 점수[순서]
    순위 = np.empty(점수.size, dtype=np.float64)
    시작 = 0
    while 시작 < 점수.size:
        끝 = 시작 + 1
        while 끝 < 점수.size and 정렬점수[끝] == 정렬점수[시작]:
            끝 += 1
        평균순위 = (시작 + 1 + 끝) / 2.0
        순위[순서[시작:끝]] = 평균순위
        시작 = 끝
    양성순위합 = float(np.sum(순위[표지 == 1]))
    return (양성순위합 - 양성수 * (양성수 + 1) / 2.0) / (양성수 * 음성수)


def 연결배열(
    문서들: list[dict[str, Any]],
    표지들: dict[str, np.ndarray],
    점수들: dict[str, np.ndarray],
    지지도: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, int, int]:
    모든표지: list[np.ndarray] = []
    모든점수: list[np.ndarray] = []
    전체 = 0
    덮임 = 0
    for 문서 in 문서들:
        계약번호 = 문서["contract_id"]
        표지 = 표지들[계약번호]
        점수 = 점수들[계약번호]
        현재들 = 문서["frames"][:-1]
        마스크 = np.fromiter((현재 in 지지도 for 현재 in 현재들), dtype=np.bool_, count=len(현재들))
        전체 += len(현재들)
        덮임 += int(np.sum(마스크))
        if np.any(마스크):
            모든표지.append(표지[마스크])
            모든점수.append(점수[마스크])
    if not 모든표지:
        raise 실험오류("시험 덮임 위치가 0")
    return np.concatenate(모든표지), np.concatenate(모든점수), 전체, 덮임


def 문서쌍대차이(
    문서들: list[dict[str, Any]],
    표지들: dict[str, np.ndarray],
    주력점수: dict[str, np.ndarray],
    대조점수: dict[str, np.ndarray],
    지지도: dict[int, int],
    최소문서수: int,
) -> np.ndarray:
    차이: list[float] = []
    for 문서 in 문서들:
        계약번호 = 문서["contract_id"]
        표지 = 표지들[계약번호]
        현재들 = 문서["frames"][:-1]
        마스크 = np.fromiter((현재 in 지지도 for 현재 in 현재들), dtype=np.bool_, count=len(현재들))
        y = 표지[마스크]
        if y.size < 4 or len(np.unique(y)) != 2:
            continue
        차이.append(AUC(y, 주력점수[계약번호][마스크]) - AUC(y, 대조점수[계약번호][마스크]))
    if len(차이) < 최소문서수:
        raise 실험오류(f"문서쌍대 AUC가 가능한 문서가 너무 적음: {len(차이)}")
    return np.asarray(차이, dtype=np.float64)


def 붓스트랩구간(값들: np.ndarray, 횟수: int) -> tuple[float, float]:
    난수 = np.random.default_rng(붓스트랩씨앗)
    평균들 = np.empty(횟수, dtype=np.float64)
    for 번호 in range(횟수):
        표본 = 난수.integers(0, len(값들), size=len(값들))
        평균들[번호] = float(np.mean(값들[표본]))
    하한, 상한 = np.quantile(평균들, [0.025, 0.975])
    return float(하한), float(상한)


def 엄격미본측정(
    문서들: list[dict[str, Any]],
    표지들: dict[str, np.ndarray],
    점수들: dict[str, np.ndarray],
    전이: dict[int, collections.Counter[int]],
) -> tuple[int, float]:
    표지모음: list[int] = []
    점수모음: list[float] = []
    for 문서 in 문서들:
        계약번호 = 문서["contract_id"]
        글몸들 = 문서["frames"]
        for 번호, (현재, 다음글몸) in enumerate(zip(글몸들, 글몸들[1:])):
            if 현재 not in 전이:
                continue
            if 전이[현재].get(다음글몸, 0) != 0:
                continue
            표지모음.append(int(표지들[계약번호][번호]))
            점수모음.append(float(점수들[계약번호][번호]))
    if not 표지모음 or len(set(표지모음)) != 2:
        raise 실험오류("엄격미본 전이에 양·음 표지가 함께 없음")
    return len(표지모음), AUC(np.asarray(표지모음), np.asarray(점수모음))


def 봉우리조각(
    문서들: list[dict[str, Any]],
    표지들: dict[str, np.ndarray],
    점수들: dict[str, np.ndarray],
) -> dict[str, Any]:
    참양성 = 0
    거짓양성 = 0
    거짓음성 = 0
    길이들: list[int] = []
    for 문서 in 문서들:
        계약번호 = 문서["contract_id"]
        점수 = 점수들[계약번호]
        표지 = 표지들[계약번호]
        예측 = np.zeros(len(점수), dtype=np.int8)
        for 번호 in range(1, len(점수) - 1):
            if 점수[번호] > 점수[번호 - 1] and 점수[번호] >= 점수[번호 + 1]:
                예측[번호] = 1
        참양성 += int(np.sum((예측 == 1) & (표지 == 1)))
        거짓양성 += int(np.sum((예측 == 1) & (표지 == 0)))
        거짓음성 += int(np.sum((예측 == 0) & (표지 == 1)))
        앞 = 0
        음절수 = len(문서["frames"])
        for 경계 in np.flatnonzero(예측 == 1):
            끝 = int(경계) + 1
            길이들.append(끝 - 앞)
            앞 = 끝
        길이들.append(음절수 - 앞)
    정밀도 = 참양성 / max(1, 참양성 + 거짓양성)
    재현율 = 참양성 / max(1, 참양성 + 거짓음성)
    F1 = 2 * 정밀도 * 재현율 / max(1e-15, 정밀도 + 재현율)
    길이배열 = np.asarray(길이들, dtype=np.int64)
    return {
        "true_positive": 참양성,
        "false_positive": 거짓양성,
        "false_negative": 거짓음성,
        "precision": 정밀도,
        "recall": 재현율,
        "f1": F1,
        "chunks": len(길이들),
        "length_mean": float(np.mean(길이배열)),
        "length_p50": float(np.quantile(길이배열, 0.50)),
        "length_p90": float(np.quantile(길이배열, 0.90)),
        "length_max": int(np.max(길이배열)),
        "distinct_lengths": int(len(np.unique(길이배열))),
    }


def 규모점수(
    학습텍스트들: dict[int, str],
    전수표: tuple[int, ...],
    문서들: list[dict[str, Any]],
    표지들: dict[str, np.ndarray],
    시각: 시계,
) -> tuple[dict[str, Any], dict[int, dict[int, collections.Counter[int]]]]:
    결과: dict[str, Any] = {}
    횟수표들: dict[int, dict[int, collections.Counter[int]]] = {}
    for 바이트수 in 학습바이트들:
        전이, 통계 = 학습횟수표(학습텍스트들[바이트수], 전수표, 시각)
        횟수표들[바이트수] = 전이
        엔트로피, 지지도 = 엔트로피표(전이)
        점수들, _ = 무표지점수(문서들, 엔트로피, 엔트로피)
        표지, 점수, 전체, 덮임 = 연결배열(문서들, 표지들, 점수들, 지지도)
        결과[str(바이트수)] = {
            "train": 통계,
            "coverage": 덮임 / 전체,
            "covered_positions": 덮임,
            "total_positions": 전체,
            "auc": AUC(표지, 점수),
        }
        시각.확인(f"규모점수-{바이트수}")
    return 결과, 횟수표들


def 준비(args: argparse.Namespace, 시각: 시계) -> dict[str, Any]:
    자료, 입력계약 = 입력읽기(Path(args.corpus))
    시각.확인("입력")
    전수표, 글몸감사 = 글몸전수표()
    시각.확인("글몸전수")
    학습텍스트들 = {
        바이트수: 완전행텍스트(자료, 0, 바이트수) for 바이트수 in 학습바이트들
    }
    학습텍스트 = 학습텍스트들[10_000_000]
    발견텍스트 = 완전행텍스트(자료, 10_000_000, 발견끝)
    시험텍스트 = 완전행텍스트(자료, 발견끝, 시험끝)
    학습해시 = 문서해시집합(학습텍스트)
    발견해시 = 문서해시집합(발견텍스트)
    문서들, 표지봉투, 시험감사 = 시험계약(학습해시, 발견해시, 시험텍스트, 전수표)
    if args.smoke_docs:
        문서들 = sorted(문서들, key=lambda 문서: 문서["normalized_sha256"])[: args.smoke_docs]
        표지봉투 = {문서["contract_id"]: 표지봉투[문서["contract_id"]] for 문서 in 문서들}
    시각.확인("시험계약")
    return {
        "data": 자료,
        "input_contract": 입력계약,
        "frames": 전수표,
        "frame_audit": 글몸감사,
        "train_texts": 학습텍스트들,
        "documents": 문서들,
        "label_envelopes": 표지봉투,
        "test_audit": 시험감사,
    }


def 계산(
    상태: dict[str, Any],
    시각: 시계,
    붓스트랩수: int,
    최소문서수: int = 30,
) -> dict[str, Any]:
    문서들 = 상태["documents"]
    # 점수 선택에 표지를 쓰지 않는다. 규모별 점수를 먼저 만들기 위해 표지 개봉은
    # 이 함수 안에서 점수표가 고정된 뒤 한 번만 일어난다.
    전체전이: dict[int, collections.Counter[int]] | None = None
    규모초안: dict[str, Any] = {}
    점수표들: dict[int, tuple[dict[int, int], dict[int, int]]] = {}
    횟수표들: dict[int, dict[int, collections.Counter[int]]] = {}
    for 바이트수 in 학습바이트들:
        전이, 통계 = 학습횟수표(상태["train_texts"][바이트수], 상태["frames"], 시각)
        엔트로피, 지지도 = 엔트로피표(전이)
        횟수표들[바이트수] = 전이
        점수표들[바이트수] = (엔트로피, 지지도)
        규모초안[str(바이트수)] = {"train": 통계}
        if 바이트수 == 10_000_000:
            전체전이 = 전이
    if 전체전이 is None:
        raise 실험오류("10MB 전이표가 없음")

    주력표, 지지도 = 점수표들[10_000_000]
    대조표, 이동가능, 대조감사 = 맞춤뒤섞기(주력표, 지지도)
    주력점수, 대조점수 = 무표지점수(문서들, 주력표, 대조표)
    규모무표지 = {
        바이트수: 무표지점수(문서들, 점수표들[바이트수][0], 점수표들[바이트수][0])[0]
        for 바이트수 in 학습바이트들
    }
    시각.확인("무표지점수")

    표지들 = 표지열기(문서들, 상태["label_envelopes"])
    주력표지, 주력배열, 전체위치, 덮임위치 = 연결배열(
        문서들, 표지들, 주력점수, 지지도
    )
    대조표지, 대조배열, 대조전체, 대조덮임 = 연결배열(
        문서들, 표지들, 대조점수, 지지도
    )
    if not np.array_equal(주력표지, 대조표지) or (전체위치, 덮임위치) != (대조전체, 대조덮임):
        raise 실험오류("주력·대조 시험우주 불일치")

    주력AUC = AUC(주력표지, 주력배열)
    대조AUC = AUC(대조표지, 대조배열)
    문서차이 = 문서쌍대차이(
        문서들, 표지들, 주력점수, 대조점수, 지지도, 최소문서수
    )
    하한, 상한 = 붓스트랩구간(문서차이, 붓스트랩수)

    이동시험 = 0
    for 문서 in 문서들:
        이동시험 += sum(현재 in 이동가능 for 현재 in 문서["frames"][:-1])
    이동덮임 = 이동시험 / 전체위치

    미본수, 미본AUC = 엄격미본측정(문서들, 표지들, 주력점수, 전체전이)
    조각 = 봉우리조각(문서들, 표지들, 주력점수)

    규모: dict[str, Any] = {}
    for 바이트수 in 학습바이트들:
        _, 규모지지도 = 점수표들[바이트수]
        y, s, n, covered = 연결배열(
            문서들, 표지들, 규모무표지[바이트수], 규모지지도
        )
        규모[str(바이트수)] = {
            **규모초안[str(바이트수)],
            "coverage": covered / n,
            "covered_positions": covered,
            "total_positions": n,
            "auc": AUC(y, s),
        }

    표지양성 = int(np.sum(주력표지 == 1))
    관문 = {
        "G1_reversible_58bit": 상태["frame_audit"]["collisions"] == 0
        and 상태["frame_audit"]["roundtrip_errors"] == 0,
        "G2_test_coverage_ge_095": 덮임위치 / 전체위치 >= 0.95,
        "G3_boundary_auc_ge_075": 주력AUC >= 0.75,
        "G4_main_minus_deranged_ge_010": 주력AUC - 대조AUC >= 0.10,
        "G5_doc_paired_bootstrap_lower_gt_0": 하한 > 0.0,
        "G6_control_movable_coverage_ge_090": 이동덮임 >= 0.90,
        "G7_strict_unseen_n_ge_1000_auc_ge_060": 미본수 >= 1_000 and 미본AUC >= 0.60,
        "G8_local_peak_f1_ge_060": 조각["f1"] >= 0.60,
        "G9_variable_lengths": 조각["distinct_lengths"] >= 5
        and 조각["length_p90"] > 조각["length_p50"],
        "G10_10mb_not_regress_over_2mb": 규모["10000000"]["auc"]
        >= 규모["2000000"]["auc"] - 0.01,
    }
    판정 = "GLIM3_338P_EMERGENT_VARIABLE_FRAME_CHUNKS_PASS" if all(관문.values()) else "GLIM3_338P_EMERGENT_VARIABLE_FRAME_CHUNKS_FAIL"
    시각.확인("최종판정")
    return {
        "verdict": 판정,
        "gates": 관문,
        "test": {
            "documents": len(문서들),
            "positions": 전체위치,
            "covered_positions": 덮임위치,
            "coverage": 덮임위치 / 전체위치,
            "boundary_positives": 표지양성,
            "boundary_rate": 표지양성 / len(주력표지),
        },
        "primary": {
            "main_auc": 주력AUC,
            "deranged_auc": 대조AUC,
            "main_minus_deranged": 주력AUC - 대조AUC,
            "doc_paired_auc_documents": len(문서차이),
            "doc_paired_auc_mean_difference": float(np.mean(문서차이)),
            "doc_paired_bootstrap_95": [하한, 상한],
        },
        "control": {**대조감사, "movable_test_positions": 이동시험, "movable_test_coverage": 이동덮임},
        "strict_unseen_transition": {"positions": 미본수, "auc": 미본AUC},
        "local_peak_chunks": 조각,
        "scale": 규모,
    }


def 자기시험() -> dict[str, Any]:
    if 로그2Q8(4) != 512:
        raise 실험오류("Q8 로그 자기시험 실패")
    엔트, 지지 = 엔트로피표({1: collections.Counter({2: 2, 3: 2}), 4: collections.Counter({5: 4})})
    if 엔트[1] != 256 or 엔트[4] != 0 or 지지 != {1: 4, 4: 4}:
        raise 실험오류("Q8 엔트로피 자기시험 실패")
    y = np.asarray([0, 0, 1, 1], dtype=np.int8)
    if abs(AUC(y, np.asarray([0.1, 0.2, 0.8, 0.9])) - 1.0) > 1e-12:
        raise 실험오류("AUC 완전순위 자기시험 실패")
    if abs(AUC(y, np.ones(4)) - 0.5) > 1e-12:
        raise 실험오류("AUC 동점 자기시험 실패")
    순열 = Sattolo순열(17, random.Random(338))
    if sorted(순열) != list(range(17)) or any(순열[i] == i for i in range(17)):
        raise 실험오류("Sattolo 자기시험 실패")
    자료 = "가나다\n라마바\n".encode("utf-8")
    if 완전행텍스트(자료, 1, len(자료)) != "라마바\n":
        raise 실험오류("완전행 절단 자기시험 실패")
    return {"verdict": "GLIM3_338P_SELF_TEST_PASS", "tests": 6}


def 경로들(args: argparse.Namespace) -> dict[str, Path]:
    출력 = Path(args.output_dir).resolve()
    return {
        "code": Path(__file__).resolve(),
        "card": Path(args.card).resolve(),
        "smoke": 출력 / "glim3_338p_pipeline_smoke.json",
        "results": 출력 / "glim3_338p_independent_results.json",
    }


def 연기시험(args: argparse.Namespace) -> dict[str, Any]:
    시각 = 시계()
    상태 = 준비(args, 시각)
    계산결과 = 계산(
        상태, 시각, max(32, args.bootstrap_draws), 최소문서수=5
    )
    경로 = 경로들(args)
    결과 = {
        "verdict": "GLIM3_338P_PIPELINE_SMOKE_PASS",
        "code_version": 코드버전,
        "code_sha256": 파일해시(경로["code"]),
        "card_sha256": 파일해시(경로["card"]),
        "input_contract": 상태["input_contract"],
        "frame_audit": 상태["frame_audit"],
        "test_documents_executed": len(상태["documents"]),
        "actual_types": {
            "frame": "python int in uint64 range, exact 58-bit payload",
            "counter": "collections.Counter[int]",
            "score": "integer Q8 then numpy.float64 audit",
            "label": "numpy.int8 opened after score construction",
        },
        "performance_suppressed": True,
        "pipeline_completed_through_verdict": bool(계산결과.get("verdict")),
        "elapsed_seconds": 시각.경과(),
        "peak_rss_bytes": 최고RSS(),
    }
    결과["result_sha256"] = 정규JSON쓰기(경로["smoke"], 결과)
    진행("SMOKE", verdict=결과["verdict"], docs=결과["test_documents_executed"], elapsed=f"{결과['elapsed_seconds']:.3f}")
    진행("RESULTS", path=경로["smoke"])
    return 결과


def 연기영수증검증(args: argparse.Namespace) -> dict[str, Any]:
    경로 = 경로들(args)
    if not 경로["smoke"].is_file():
        raise 실험오류("공식 실행 전 연기시험 영수증이 없음")
    연기 = JSON읽기(경로["smoke"])
    if 연기.get("verdict") != "GLIM3_338P_PIPELINE_SMOKE_PASS":
        raise 실험오류("연기시험 PASS가 없음")
    if 연기.get("code_sha256") != 파일해시(경로["code"]):
        raise 실험오류("연기시험 뒤 코드가 바뀜")
    if 연기.get("card_sha256") != 파일해시(경로["card"]):
        raise 실험오류("연기시험 뒤 카드가 바뀜")
    if not 연기.get("performance_suppressed") or not 연기.get("pipeline_completed_through_verdict"):
        raise 실험오류("연기시험 종단계약 불충족")
    return 연기


def 공식실행(args: argparse.Namespace) -> dict[str, Any]:
    연기 = 연기영수증검증(args)
    시각 = 시계()
    상태 = 준비(args, 시각)
    계산결과 = 계산(상태, 시각, args.bootstrap_draws)
    경로 = 경로들(args)
    결과 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(경로["code"]),
        "card_sha256": 파일해시(경로["card"]),
        "smoke_sha256": 파일해시(경로["smoke"]),
        "input_contract": 상태["input_contract"],
        "frame_audit": 상태["frame_audit"],
        "test_contract_audit": 상태["test_audit"],
        **계산결과,
        "execution": {
            "elapsed_seconds": 시각.경과(),
            "peak_rss_bytes": 최고RSS(),
            "stop_reason": "completed",
            "hardware": "local CPU",
            "bootstrap_draws": args.bootstrap_draws,
            "smoke_elapsed_seconds": 연기.get("elapsed_seconds"),
        },
        "claim_boundary": (
            "자동 가변조각 경계 원리만 판정한다. 의미·엄격미본 관계추론·BPC·자유생성·"
            "GLIM4 가변음절·실행 packed-XNOR 성능은 판정하지 않는다."
        ),
        "official_completion_scores": {"learning": 54, "inference": 64, "output": 30, "delta": [0, 0, 0]},
    }
    결과["result_sha256"] = 정규JSON쓰기(경로["results"], 결과)
    진행(
        "VERDICT",
        verdict=결과["verdict"],
        main_auc=f"{결과['primary']['main_auc']:.6f}",
        deranged_auc=f"{결과['primary']['deranged_auc']:.6f}",
        gap=f"{결과['primary']['main_minus_deranged']:.6f}",
        unseen_auc=f"{결과['strict_unseen_transition']['auc']:.6f}",
        chunk_f1=f"{결과['local_peak_chunks']['f1']:.6f}",
        elapsed=f"{결과['execution']['elapsed_seconds']:.3f}",
    )
    진행("RESULTS", path=경로["results"])
    return 결과


def 인수읽기() -> argparse.Namespace:
    파서 = argparse.ArgumentParser(description=__doc__)
    모드 = 파서.add_mutually_exclusive_group(required=True)
    모드.add_argument("--self-test", action="store_true")
    모드.add_argument("--pipeline-smoke", action="store_true")
    모드.add_argument("--run-independent-performance", action="store_true")
    파서.add_argument("--corpus", default=str(기본말뭉치))
    파서.add_argument("--card", default=str(기본카드))
    파서.add_argument("--output-dir", default=str(기본출력))
    파서.add_argument("--smoke-docs", type=int, default=0)
    파서.add_argument("--bootstrap-draws", type=int, default=붓스트랩횟수)
    인수 = 파서.parse_args()
    if 인수.pipeline_smoke:
        if 인수.smoke_docs == 0:
            인수.smoke_docs = 16
        인수.bootstrap_draws = min(64, max(32, 인수.bootstrap_draws))
    elif 인수.smoke_docs:
        raise SystemExit("--smoke-docs는 --pipeline-smoke에서만 허용")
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
        if args.run_independent_performance:
            공식실행(args)
            return 0
        raise 실험오류("실행 모드가 없음")
    except 예산미달 as 오류:
        진행("VERDICT", verdict="GLIM3_338P_BUDGET_LIMITED", reason=str(오류))
        return 3
    except Exception as 오류:
        진행("VERDICT", verdict="GLIM3_338P_INVALID", error_type=type(오류).__name__, reason=str(오류))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
