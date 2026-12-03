#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 359P — GLIM58 낱말주소로 흐르는 이진 회수문맥의 20MB 직접판.

정체비트 닮음을 의미로 쓰지 않는다. 각 낱말이 실제 코퍼스에서 만난 직전
문맥을 4비트 포화 비트상태로 국소 누적하고, 낱말 재등장 때 그 상태를 현재
문맥으로 되넣는 인과선만 시험한다. 전역 역전파·옵티마이저·외부모델은 0이다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np


코드버전 = "GLIM3_359P_BINARY_RETRIEVED_CONTEXT_DIRECT_V2"
직접바이트 = 20_000_000
연기바이트 = 2_000_000
시험접기 = 4
보존접기 = (0, 1, 2, 3)
상위폭 = 100
비트폭 = 256
붓스트랩횟수 = 3_000
붓스트랩씨앗 = 359_701
뒤섞기씨앗 = 359_201
시한초 = 600.0

기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본출력 = Path("_glim3_359p_local")
카드이름 = "GLIM3_359P_글림비트_회수문맥_직접발동카드.md"
기반356이름 = "GLIM3_356P_CCTC_INFORMATION_RATIO_DIRECT.py"

전체마스크 = (1 << 비트폭) - 1
보존마스크 = sum(1 << 자리 for 자리 in range(비트폭) if 자리 % 4 != 0)
입력마스크 = 전체마스크 ^ 보존마스크
# V1의 홀짝마스크는 실제 주입위치와 위상이 겹쳐 정체기여가 0이었다.
# 4칸 묶음을 번갈아 정체/회수에 주어, 주입 64칸 안에서도 32:32로 맞춘다.
정체마스크 = sum(1 << 자리 for 자리 in range(비트폭) if (자리 // 4) % 2 == 0)
주입정체비트 = (정체마스크 & 입력마스크).bit_count()
주입회수비트 = ((전체마스크 ^ 정체마스크) & 입력마스크).bit_count()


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


def 현재RSS() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().rss)
    except Exception:
        return 0


def 왼쪽회전256(값: int, 수: int = 1) -> int:
    수 %= 비트폭
    if 수 == 0:
        return 값 & 전체마스크
    return ((값 << 수) | (값 >> (비트폭 - 수))) & 전체마스크


def 문맥전이(문맥: int, 입력값: int) -> int:
    """한 칸 회전한 과거 3/4과 새 입력 1/4을 정확 비트연산으로 합친다."""
    return (왼쪽회전256(문맥) & 보존마스크) | (입력값 & 입력마스크)


class 회수기:
    """낱말별 256칸 4비트 포화문맥을 비트평면 네 장으로 보관한다."""

    def __init__(self, 정체들: list[int], 되먹임: bool, 소유권: list[int] | None = None):
        self.정체들 = 정체들
        self.되먹임 = 되먹임
        self.소유권 = 소유권
        폭 = len(정체들)
        # 중립값 7(0111)에서 첫 관측 1은 8, 첫 관측 0은 6이 되어
        # 첫 관측 뒤 최상위 비트가 정확히 관측문맥이 된다.
        self.평면0 = [전체마스크] * 폭
        self.평면1 = [전체마스크] * 폭
        self.평면2 = [전체마스크] * 폭
        self.평면3 = [0] * 폭
        self.횟수 = [0] * 폭
        self.학습갱신 = 0
        self.회수발동 = 0

    def 원형주소(self, 낱말: int) -> int:
        return self.소유권[낱말] if self.소유권 is not None else 낱말

    def 원형(self, 낱말: int) -> tuple[int, bool]:
        주소 = self.원형주소(낱말)
        if self.횟수[주소] <= 0:
            return self.정체들[낱말], False
        return self.평면3[주소], True

    def 국소갱신(self, 낱말: int, 문맥: int) -> None:
        p0 = self.평면0[낱말]
        p1 = self.평면1[낱말]
        p2 = self.평면2[낱말]
        p3 = self.평면3[낱말]

        증가 = 문맥 & ~(p0 & p1 & p2 & p3) & 전체마스크
        운반 = 증가
        새0 = p0 ^ 운반
        운반 = p0 & 운반
        새1 = p1 ^ 운반
        운반 = p1 & 운반
        새2 = p2 ^ 운반
        운반 = p2 & 운반
        새3 = p3 ^ 운반

        p0, p1, p2, p3 = 새0, 새1, 새2, 새3
        감소 = (~문맥 & 전체마스크) & (p0 | p1 | p2 | p3)
        빌림 = 감소
        새0 = p0 ^ 빌림
        빌림 = (~p0 & 전체마스크) & 빌림
        새1 = p1 ^ 빌림
        빌림 = (~p1 & 전체마스크) & 빌림
        새2 = p2 ^ 빌림
        빌림 = (~p2 & 전체마스크) & 빌림
        새3 = p3 ^ 빌림

        self.평면0[낱말] = 새0
        self.평면1[낱말] = 새1
        self.평면2[낱말] = 새2
        self.평면3[낱말] = 새3
        self.횟수[낱말] += 1
        self.학습갱신 += 1

    def 한걸음(self, 낱말: int, 문맥: int, 깊이: int, 학습: bool) -> tuple[int, int, bool]:
        회수, 발동 = self.원형(낱말)
        if 학습 and 깊이 >= 4:
            self.국소갱신(낱말, 문맥)
        if self.되먹임 and 발동:
            입력값 = (self.정체들[낱말] & 정체마스크) | (회수 & (전체마스크 ^ 정체마스크))
            self.회수발동 += 1
        else:
            입력값 = self.정체들[낱말]
        return 문맥전이(문맥, 입력값), min(4, 깊이 + 1), 발동

    def 후보점수(self, 낱말: int, 문맥: int) -> int:
        주소 = self.원형주소(낱말)
        if self.횟수[주소] <= 0:
            return -1
        return 비트폭 - ((self.평면3[주소] ^ 문맥) & 전체마스크).bit_count()


def 빈도층소유권(빈도: np.ndarray, 씨앗: int) -> tuple[list[int], dict]:
    칸들: dict[int, list[int]] = collections.defaultdict(list)
    for 번호, 값 in enumerate(빈도.tolist()):
        if 값 > 0:
            칸들[int(math.log2(값))].append(번호)
    배선 = list(range(len(빈도)))
    난수 = random.Random(씨앗)
    적격 = 외톨이 = 0
    for 구성원 in 칸들.values():
        if len(구성원) < 2:
            외톨이 += len(구성원)
            continue
        순서 = 구성원[:]
        난수.shuffle(순서)
        # 한 칸 순환은 섞인 목록 안에서 고정점이 없는 전단사다.
        for 자리, 원래 in enumerate(순서):
            배선[원래] = 순서[(자리 + 1) % len(순서)]
        적격 += len(구성원)
    고정점 = sum(배선[i] == i for i in range(len(배선)) if 빈도[i] > 0 and len(칸들[int(math.log2(int(빈도[i])))]) >= 2)
    return 배선, {
        "bins": len(칸들), "eligible_words": 적격, "singleton_words": 외톨이,
        "eligible_fixed_points": 고정점,
        "bijection": len(set(배선)) == len(배선),
    }


def 정체무늬들(주소들: list[bytes]) -> tuple[list[int], dict]:
    결과 = []
    for 주소 in 주소들:
        다이제스트 = hashlib.sha256(b"GLIM3-359P-IDENTITY|" + 주소).digest()
        결과.append(int.from_bytes(다이제스트, "little"))
    return 결과, {
        "bits": 비트폭,
        "collisions": len(결과) - len(set(결과)),
        "mean_one_rate": float(np.mean([값.bit_count() / 비트폭 for 값 in 결과])),
        "identity_source": "SHA256(exact reversible GLIM58 word address); identity carrier only",
    }


def 준비(args, 바이트한계: int, 연기: bool):
    시작 = time.perf_counter()
    작업공간 = Path(__file__).resolve().parent
    m356 = 모듈읽기(작업공간 / 기반356이름, "glim3_359_base356")
    m356.시험접기 = 시험접기
    m356.보존접기 = 보존접기
    m355 = m356.모듈읽기(작업공간 / m356.기반355이름, "glim3_359_base355")
    m322 = m355.모듈읽기(작업공간 / m355.기반322이름, "glim3_359_base322")
    m334 = m355.모듈읽기(작업공간 / m355.기반334이름, "glim3_359_base334")
    시계 = m356.시한()
    낱말들, 어휘감사 = m356.어휘고정(Path(args.corpus), m334, 시계)
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    주소들, 주소감사 = m355.글림주소감사(낱말들, m322)
    정체들, 정체감사 = 정체무늬들(주소들)
    자료 = m356.자료스캔(Path(args.corpus), 바이트한계, 낱말번호, m334, 시계)
    열쇠, 횟수, 전체 = m355.거리쌍수(자료["train_docs"], 1)
    장 = m355.희소공기초과장(열쇠, 횟수, 전체, 1, m322)
    원시csr, 원시csc = m355.원시연접장(열쇠)
    질의들, 질의감사 = m355.질의고정(자료["test_docs"], 열쇠, 원시csr, 원시csc, 연기)

    구간수 = collections.Counter(질의["segment"] for 질의 in 질의들)
    누출 = 0
    최소우주 = min((질의["universe_size"] for 질의 in 질의들), default=0)
    for 질의 in 질의들:
        정방 = int(질의["source"]) * len(낱말들) + int(질의["target"])
        역방 = int(질의["target"]) * len(낱말들) + int(질의["source"])
        누출 += int(m355.포함(열쇠, 정방) or m355.포함(열쇠, 역방))
    입력관문 = {
        "query_contract": len(질의들) == m355.연기질의수 if 연기 else (구간수["기존"] >= 100 and 구간수["추가"] >= 100),
        "glim_address_roundtrip_zero": 주소감사["syllable_roundtrip_errors"] == 0,
        "glim_address_collision_zero": 주소감사["address_collisions"] == 0,
        "identity_collision_zero": 정체감사["collisions"] == 0,
        "strict_pair_leakage_zero": 누출 == 0,
        "minimum_universe_ge_20000": 최소우주 >= 20_000,
        "identity_retrieval_injection_exact_32_32": 주입정체비트 == 32 and 주입회수비트 == 32,
    }
    진행("READY", bytes=바이트한계, train_docs=len(자료["train_docs"]), test_docs=len(자료["test_docs"]), queries=len(질의들), elapsed=f"{time.perf_counter()-시작:.2f}")
    return {
        "m355": m355, "m334": m334, "words": 낱말들, "identity": 정체들,
        "data": 자료, "graph": 장, "pair_keys": 열쇠,
        "raw": (원시csr, 원시csc), "queries": 질의들,
        "vocab_audit": 어휘감사, "address_audit": 주소감사,
        "identity_audit": 정체감사, "query_audit": 질의감사,
        "input_gates": 입력관문, "segments": dict(구간수),
        "pair_leakage": 누출, "minimum_universe": 최소우주,
    }


def 세모형학습(상태, 시작시각: float):
    배선, 배선감사 = 빈도층소유권(상태["data"]["frequency"], 뒤섞기씨앗)
    주력 = 회수기(상태["identity"], True)
    회수끔 = 회수기(상태["identity"], False)
    뒤섞기 = 회수기(상태["identity"], True, 배선)
    모형들 = (주력, 회수끔, 뒤섞기)
    유효낱말 = 0
    for 문서번호, 문서 in enumerate(상태["data"]["train_docs"]):
        문맥들 = [0, 0, 0]
        깊이 = 0
        for 원값 in 문서:
            낱말 = int(원값)
            if 낱말 < 0:
                문맥들 = [0, 0, 0]
                깊이 = 0
                continue
            for 번호, 모형 in enumerate(모형들):
                문맥들[번호], _새깊이, _ = 모형.한걸음(낱말, 문맥들[번호], 깊이, True)
            깊이 = min(4, 깊이 + 1)
            유효낱말 += 1
        if 문서번호 % 5_000 == 0 and time.perf_counter() - 시작시각 > 시한초:
            raise TimeoutError("NOT_TESTED_BUDGET:training")
    표본 = [int(i) for i in np.flatnonzero(상태["data"]["frequency"] > 0)]
    표본.sort(key=lambda i: hashlib.sha256(f"359P-PROTO|{i}".encode("ascii")).digest())
    표본 = 표본[: min(4_096, len(표본))]
    원형건강 = {}
    for 이름, 모형 in zip(("main", "no_feedback", "ownership"), 모형들):
        주소들 = [모형.원형주소(i) for i in 표본 if 모형.횟수[모형.원형주소(i)] > 0]
        원형들 = [모형.평면3[주소] for 주소 in 주소들]
        원형건강[이름] = {
            "sampled_supported_words": len(원형들),
            "distinct_prototypes": len(set(원형들)),
            "mean_one_rate": float(np.mean([값.bit_count() / 비트폭 for 값 in 원형들])) if 원형들 else 0.0,
        }
    공통표본 = [i for i in 표본 if 주력.횟수[i] > 0 and 뒤섞기.횟수[뒤섞기.원형주소(i)] > 0]
    원형건강["main_vs_ownership"] = {
        "sampled_words": len(공통표본),
        "exact_equal_rate": float(np.mean([주력.평면3[i] == 뒤섞기.평면3[뒤섞기.원형주소(i)] for i in 공통표본])) if 공통표본 else 0.0,
        "mean_hamming": float(np.mean([(주력.평면3[i] ^ 뒤섞기.평면3[뒤섞기.원형주소(i)]).bit_count() for i in 공통표본])) if 공통표본 else 0.0,
    }
    return 모형들, 배선, {
        "ownership": 배선감사,
        "valid_word_steps": 유효낱말,
        "local_updates": {이름: 모형.학습갱신 for 이름, 모형 in zip(("main", "no_feedback", "ownership"), 모형들)},
        "retrieval_fires": {이름: 모형.회수발동 for 이름, 모형 in zip(("main", "no_feedback", "ownership"), 모형들)},
        "observed_words": {이름: sum(값 > 0 for 값 in 모형.횟수) for 이름, 모형 in zip(("main", "no_feedback", "ownership"), 모형들)},
        "prototype_health": 원형건강,
    }


def 질의문맥(질의, 모형: 회수기) -> tuple[int, int]:
    문맥 = 0
    깊이 = 0
    발동 = 0
    for _거리, 낱말 in sorted(((int(d), int(w)) for d, w in 질의["context"]), reverse=True):
        문맥, 깊이, 켜짐 = 모형.한걸음(낱말, 문맥, 깊이, False)
        발동 += int(켜짐)
    return 문맥, 발동


def 상위100재정렬(기준순서: np.ndarray, CCTC: np.ndarray, 모형: 회수기, 문맥: int) -> tuple[np.ndarray, np.ndarray]:
    앞 = 기준순서[:상위폭]
    점수 = np.asarray([모형.후보점수(int(후보), 문맥) for 후보 in 앞], dtype=np.int16)
    차례 = np.lexsort((앞, -CCTC[앞], -점수))
    return 앞[차례].astype(np.int32, copy=False), 점수


def 직접발동감사(상태, 모형들, 학습감사, 시작시각: float):
    주력, 회수끔, 뒤섞기 = 모형들
    원시csr, 원시csc = 상태["raw"]
    기록 = []
    문맥차이 = 끔순위차이 = 뒤섞기순위차이 = 0
    정답지지 = 상위지지 = 상위수 = 발동질의 = 0
    주력고유점수합 = 뒤섞기고유점수합 = 점수완전동률 = 0
    CCTC캐시: dict[int, np.ndarray] = {}
    for 번호, 질의 in enumerate(상태["queries"]):
        출발 = int(질의["source"])
        if 출발 not in CCTC캐시:
            CCTC캐시[출발] = 상태["m355"].CCTC점수(상태["graph"], 출발)
        CCTC = CCTC캐시[출발]
        우주 = 상태["m355"].평가우주(출발, 원시csr, 원시csc)
        후보 = np.flatnonzero(우주).astype(np.int32)
        기준순서 = 후보[np.lexsort((후보, -CCTC[후보]))]
        문맥들 = []
        발동들 = []
        for 모형 in 모형들:
            문맥, 발동 = 질의문맥(질의, 모형)
            문맥들.append(문맥)
            발동들.append(발동)
        재정렬 = [상위100재정렬(기준순서, CCTC, 모형, 문맥) for 모형, 문맥 in zip(모형들, 문맥들)]
        순서들 = [값[0] for 값 in 재정렬]
        점수들 = [값[1] for 값 in 재정렬]
        문맥차이 += int(문맥들[0] != 문맥들[1])
        끔순위차이 += int(not np.array_equal(순서들[0], 순서들[1]))
        뒤섞기순위차이 += int(not np.array_equal(순서들[0], 순서들[2]))
        발동질의 += int(발동들[0] > 0)
        주력고유점수합 += len(set(map(int, 점수들[0].tolist())))
        뒤섞기고유점수합 += len(set(map(int, 점수들[2].tolist())))
        점수완전동률 += int(np.array_equal(점수들[0], 점수들[2]))
        표적 = int(질의["target"])
        정답지지 += int(주력.횟수[표적] > 0)
        상위지지 += sum(주력.횟수[int(후보)] > 0 for 후보 in 기준순서[:상위폭])
        상위수 += min(상위폭, len(기준순서))
        기록.append({
            "query": 질의, "baseline_order": 기준순서,
            "top100": 순서들, "contexts": 문맥들,
        })
        if 번호 % 32 == 0 and time.perf_counter() - 시작시각 > 시한초:
            raise TimeoutError("NOT_TESTED_BUDGET:activation")
    질의수 = len(기록)
    감사 = {
        "query_count": 질의수,
        "target_prototype_support": 정답지지 / 질의수 if 질의수 else 0.0,
        "top100_prototype_support": 상위지지 / 상위수 if 상위수 else 0.0,
        "main_context_difference_vs_no_feedback": 문맥차이 / 질의수 if 질의수 else 0.0,
        "main_top100_order_difference_vs_no_feedback": 끔순위차이 / 질의수 if 질의수 else 0.0,
        "main_top100_order_difference_vs_ownership": 뒤섞기순위차이 / 질의수 if 질의수 else 0.0,
        "main_query_retrieval_activation": 발동질의 / 질의수 if 질의수 else 0.0,
        "main_mean_unique_top100_scores": 주력고유점수합 / 질의수 if 질의수 else 0.0,
        "ownership_mean_unique_top100_scores": 뒤섞기고유점수합 / 질의수 if 질의수 else 0.0,
        "main_ownership_exact_score_vector_rate": 점수완전동률 / 질의수 if 질의수 else 0.0,
        "ownership_eligible_fixed_points": 학습감사["ownership"]["eligible_fixed_points"],
    }
    관문 = {
        "target_prototype_support_ge_095": 감사["target_prototype_support"] >= 0.95,
        "top100_prototype_support_ge_095": 감사["top100_prototype_support"] >= 0.95,
        "main_context_difference_vs_no_feedback_ge_080": 감사["main_context_difference_vs_no_feedback"] >= 0.80,
        "main_top100_order_difference_vs_no_feedback_ge_080": 감사["main_top100_order_difference_vs_no_feedback"] >= 0.80,
        "main_top100_order_difference_vs_ownership_ge_080": 감사["main_top100_order_difference_vs_ownership"] >= 0.80,
        "ownership_eligible_fixed_points_zero": 감사["ownership_eligible_fixed_points"] == 0,
    }
    return 기록, 감사, 관문


def 층화붓스트랩(앞, 뒤, 구간들, 씨앗: int):
    앞 = np.asarray(앞, dtype=np.float64)
    뒤 = np.asarray(뒤, dtype=np.float64)
    구간들 = np.asarray(구간들)
    난수 = np.random.default_rng(씨앗)
    고유 = sorted(set(구간들.tolist()))
    결과 = np.empty(붓스트랩횟수, dtype=np.float64)
    for 반복 in range(붓스트랩횟수):
        번호들 = []
        for 구간 in 고유:
            후보 = np.flatnonzero(구간들 == 구간)
            번호들.append(난수.choice(후보, size=len(후보), replace=True))
        표본 = np.concatenate(번호들)
        결과[반복] = float(np.mean(앞[표본] - 뒤[표본]))
    return [float(np.quantile(결과, 0.025)), float(np.quantile(결과, 0.975))]


def 성능평가(상태, 기록):
    이름들 = ("회수문맥", "CCTC", "회수끔", "소유권뒤섞기")
    행들 = []
    원시csr, 원시csc = 상태["raw"]
    for 행 in 기록:
        질의 = 행["query"]
        출발, 표적 = int(질의["source"]), int(질의["target"])
        우주 = 상태["m355"].평가우주(출발, 원시csr, 원시csc)
        기준순서 = 행["baseline_order"]
        순서들 = [np.concatenate((앞, 기준순서[상위폭:])) for 앞 in 행["top100"]]
        모든순서 = (순서들[0], 기준순서, 순서들[1], 순서들[2])
        지표 = {}
        for 이름, 순서 in zip(이름들, 모든순서):
            점수 = np.zeros(len(상태["words"]), dtype=np.int64)
            점수[순서] = np.arange(len(순서), 0, -1, dtype=np.int64)
            지표[이름] = 상태["m334"].한질의지표(점수, 표적, 우주)
        행들.append({"query": 질의, **지표})

    지표이름 = ("auc", "mrr", "top1", "top10", "top100", "top1000", "target_positive")
    평균 = {이름: {지표: float(np.mean([행[이름][지표] for 행 in 행들])) for 지표 in 지표이름} for 이름 in 이름들}
    구간들 = [행["query"]["segment"] for 행 in 행들]
    CCTC구간 = 층화붓스트랩([행["회수문맥"]["top10"] for 행 in 행들], [행["CCTC"]["top10"] for 행 in 행들], 구간들, 붓스트랩씨앗)
    대조차이들 = {
        이름: 평균["회수문맥"]["top10"] - 평균[이름]["top10"]
        for 이름 in ("회수끔", "소유권뒤섞기")
    }
    강한대조 = min(대조차이들, key=대조차이들.get)
    대조구간 = 층화붓스트랩([행["회수문맥"]["top10"] for 행 in 행들], [행[강한대조]["top10"] for 행 in 행들], 구간들, 붓스트랩씨앗 + 1)
    구간차이 = {}
    for 구간 in sorted(set(구간들)):
        번호 = [i for i, 값 in enumerate(구간들) if 값 == 구간]
        구간차이[구간] = float(np.mean([행들[i]["회수문맥"]["top10"] - 행들[i]["CCTC"]["top10"] for i in 번호]))
    차이 = {
        "main_minus_cctc_top10": 평균["회수문맥"]["top10"] - 평균["CCTC"]["top10"],
        "main_minus_cctc_mrr": 평균["회수문맥"]["mrr"] - 평균["CCTC"]["mrr"],
        "main_minus_cctc_auc": 평균["회수문맥"]["auc"] - 평균["CCTC"]["auc"],
        "main_minus_strongest_control_top10": 대조차이들[강한대조],
        "strongest_control": 강한대조,
        "segment_main_minus_cctc_top10": 구간차이,
    }
    관문 = {
        "main_minus_cctc_top10_ge_001": 차이["main_minus_cctc_top10"] >= 0.01,
        "main_minus_cctc_top10_ci_lower_gt_0": CCTC구간[0] > 0,
        "main_minus_strongest_control_top10_ge_001": 차이["main_minus_strongest_control_top10"] >= 0.01,
        "main_minus_control_top10_ci_lower_gt_0": 대조구간[0] > 0,
        "both_segments_nonnegative": min(구간차이.values(), default=-1.0) >= 0,
    }
    return {
        "metrics": 평균, "differences": 차이,
        "bootstrap_ci95": {"vs_cctc_top10": CCTC구간, "vs_strongest_control_top10": 대조구간},
        "performance_gates": 관문,
    }


def 자기시험() -> dict:
    정체 = [int.from_bytes(hashlib.sha256(f"w{i}".encode()).digest(), "little") for i in range(8)]
    모형 = 회수기(정체, True)
    관측 = int.from_bytes(hashlib.sha256(b"context").digest(), "little")
    모형.국소갱신(0, 관측)
    if 모형.평면3[0] != 관측:
        raise AssertionError("첫 관측 원형 불일치")
    문맥 = 0
    for i in range(4):
        문맥 = 문맥전이(문맥, 정체[i])
    if 문맥 == 0:
        raise AssertionError("문맥 전이 미발동")
    빈도 = np.asarray([8, 8, 4, 4, 2, 2, 1, 1], dtype=np.int64)
    배선, 감사 = 빈도층소유권(빈도, 뒤섞기씨앗)
    if not 감사["bijection"] or 감사["eligible_fixed_points"] != 0 or any(배선[i] == i for i in range(8)):
        raise AssertionError("소유권 순열 파손")
    정체만 = 문맥전이(0, 정체마스크)
    회수만 = 문맥전이(0, 전체마스크 ^ 정체마스크)
    if 정체만.bit_count() != 32 or 회수만.bit_count() != 32:
        raise AssertionError("정체/회수 주입 위상 파손")
    return {
        "first_observation_exact": True,
        "context_active": True,
        "identity_retrieval_injection": [정체만.bit_count(), 회수만.bit_count()],
        "ownership": 감사,
    }


def 실행(args, 연기: bool) -> int:
    시작 = time.perf_counter()
    바이트 = 연기바이트 if 연기 else 직접바이트
    출력 = Path(args.output_dir).resolve()
    출력.mkdir(parents=True, exist_ok=True)
    연기경로 = 출력 / "glim3_359p_actual_type_smoke_results.json"
    결과경로 = 연기경로 if 연기 else 출력 / "glim3_359p_binary_retrieved_context_direct_results.json"
    연기해시 = None
    if not 연기:
        if not 연기경로.exists():
            결과 = {
                "code_version": 코드버전,
                "verdict": "GLIM3_359P_NOT_TESTED_SMOKE_REQUIRED",
                "scientific_scores_opened": False,
                "stop_reason": "invalid",
            }
            원자JSON쓰기(결과경로, 결과)
            진행("VERDICT", verdict=결과["verdict"])
            return 4
        연기내용 = json.loads(연기경로.read_text(encoding="utf-8"))
        if 연기내용.get("verdict") != "GLIM3_359P_ACTUAL_TYPE_SMOKE_NO_SCORE":
            결과 = {
                "code_version": 코드버전,
                "verdict": "GLIM3_359P_NOT_TESTED_SMOKE_INVALID",
                "scientific_scores_opened": False,
                "smoke_verdict": 연기내용.get("verdict"),
                "stop_reason": "invalid",
            }
            원자JSON쓰기(결과경로, 결과)
            진행("VERDICT", verdict=결과["verdict"])
            return 4
        현재코드해시 = 파일해시(Path(__file__).resolve())
        if 연기내용.get("code_sha256") != 현재코드해시:
            결과 = {
                "code_version": 코드버전,
                "verdict": "GLIM3_359P_NOT_TESTED_SMOKE_CODE_MISMATCH",
                "scientific_scores_opened": False,
                "smoke_code_sha256": 연기내용.get("code_sha256"),
                "current_code_sha256": 현재코드해시,
                "stop_reason": "invalid",
            }
            원자JSON쓰기(결과경로, 결과)
            진행("VERDICT", verdict=결과["verdict"])
            return 4
        연기해시 = 파일해시(연기경로)
    상태 = 준비(args, 바이트, 연기)
    공통 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(Path(__file__).resolve()),
        "card_sha256": 파일해시(Path(__file__).resolve().parent / 카드이름),
        "corpus": str(Path(args.corpus).resolve()),
        "corpus_sha256": 파일해시(Path(args.corpus)),
        "smoke_sha256": 연기해시,
        "bytes": 바이트, "test_fold": 시험접기, "reserved_folds": list(보존접기),
        "vocabulary_audit": 상태["vocab_audit"], "address_audit": 상태["address_audit"],
        "identity_audit": 상태["identity_audit"], "data_audit": 상태["data"]["audit"],
        "query_audit": 상태["query_audit"], "segments": 상태["segments"],
        "input_gates": 상태["input_gates"], "self_test": 자기시험(),
        "injection_audit": {"identity_bits": 주입정체비트, "retrieval_bits": 주입회수비트},
        "learning_contract": {
            "global_backprop_updates": 0, "optimizer_updates": 0,
            "external_pretrained_models": 0, "external_embeddings": 0,
            "state": "256-bit context + per-word 4-bit bit-sliced saturating retrieval state",
            "semantic_source": "corpus context ownership only; GLIM bits carry exact identity",
        },
    }
    if not all(상태["input_gates"].values()):
        결과 = {**공통, "verdict": "GLIM3_359P_NOT_TESTED_INPUT_GATE", "scientific_scores_opened": False}
    else:
        모형들, _배선, 학습감사 = 세모형학습(상태, 시작)
        기록, 직접감사, 직접관문 = 직접발동감사(상태, 모형들, 학습감사, 시작)
        if 연기:
            결과 = {
                **공통, "verdict": "GLIM3_359P_ACTUAL_TYPE_SMOKE_NO_SCORE",
                "scientific_scores_opened": False, "training_audit": 학습감사,
                "activation_audit": 직접감사, "activation_gates": 직접관문,
            }
        elif not all(직접관문.values()):
            결과 = {
                **공통, "verdict": "GLIM3_359P_BINARY_RETRIEVED_CONTEXT_NOT_TESTED_ACTIVATION",
                "scientific_scores_opened": False, "training_audit": 학습감사,
                "activation_audit": 직접감사, "activation_gates": 직접관문,
            }
        else:
            성능 = 성능평가(상태, 기록)
            통과 = all(성능["performance_gates"].values())
            결과 = {
                **공통,
                "verdict": "GLIM3_359P_BINARY_RETRIEVED_CONTEXT_DIRECT_PASS" if 통과 else "GLIM3_359P_BINARY_RETRIEVED_CONTEXT_DIRECT_FAIL",
                "scientific_scores_opened": True, "training_audit": 학습감사,
                "activation_audit": 직접감사, "activation_gates": 직접관문,
                "performance": 성능,
                "formula": "local word-owned 4-bit context memory -> recurrent 1/2 retrieval feedback -> XNOR rerank frozen CCTC top100",
                "claim_boundary": "20MB fold4 strict-unseen CCTC top100 내부에서 이 구체 이진 회수문맥만 판정했다.",
            }
    결과["elapsed_seconds"] = time.perf_counter() - 시작
    결과["peak_rss_proxy_bytes"] = 현재RSS()
    결과["stop_reason"] = "completed"
    원자JSON쓰기(결과경로, 결과)
    진행("VERDICT", verdict=결과["verdict"], scores=결과["scientific_scores_opened"], elapsed=f"{결과['elapsed_seconds']:.2f}")
    진행("RESULTS", path=str(결과경로))
    if 연기:
        return 0
    return 0 if 결과["verdict"].endswith("_PASS") else 2


def 명령행():
    파서 = argparse.ArgumentParser(description="GLIM3 359P 이진 회수문맥 직접판")
    파서.add_argument("--corpus", type=Path, default=기본말뭉치)
    파서.add_argument("--output-dir", type=Path, default=기본출력)
    파서.add_argument("--smoke", action="store_true")
    파서.add_argument("--self-test", action="store_true")
    return 파서.parse_args()


def main() -> int:
    args = 명령행()
    if args.self_test:
        print(json.dumps(자기시험(), ensure_ascii=False, indent=2))
        return 0
    try:
        return 실행(args, args.smoke)
    except TimeoutError as 오류:
        출력 = Path(args.output_dir).resolve()
        출력.mkdir(parents=True, exist_ok=True)
        경로 = 출력 / ("glim3_359p_actual_type_smoke_results.json" if args.smoke else "glim3_359p_binary_retrieved_context_direct_results.json")
        결과 = {
            "code_version": 코드버전, "verdict": "GLIM3_359P_NOT_TESTED_BUDGET",
            "scientific_scores_opened": False, "error": str(오류),
            "stop_reason": "budget-limited",
        }
        원자JSON쓰기(경로, 결과)
        진행("VERDICT", verdict=결과["verdict"])
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
